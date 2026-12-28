"""Run a local prequantized decoder with bounded VRAM and automatic placement."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch

from .decode import GreedyDecoder
from .nf4 import ResourceGuard, available_budget, load_nf4
from .v4 import MIB


@torch.inference_mode()
def main():
    os.environ.setdefault("USE_TF", "0")
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", action="append", help="Can be repeated to amortize graph setup")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--limit-mib", type=int, default=4800)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--route", type=Path, help="Optional calibration report for this checkpoint")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--v5", action="store_true", help="Mapped input lookup and dense projection paging")
    parser.add_argument("--int8-head", action="store_true", help="V5 only, lossy output matrix compression")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Do not apply the tokenizer's chat template")
    args = parser.parse_args()
    if not args.plan_only and not args.prompt:
        parser.error("provide --prompt or --plan-only")
    if not 1 <= args.context <= 2048 or not 1 <= args.max_new_tokens <= args.context:
        parser.error("use 1–2048 context tokens and a positive generation length within that budget")
    torch.set_num_threads(2)
    check = ResourceGuard()
    check()
    cap = available_budget(args.limit_mib, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    skip = []
    if args.route:
        report = json.loads(args.route.read_text(encoding="utf-8"))
        if report["model"] != args.checkpoint.name:
            parser.error("route checkpoint mismatch")
        skip = report["calibration"]["skip"]
    options = dict(limit_mib=args.limit_mib, max_tokens=args.context, skip=skip)
    if args.int8_head and not args.v5:
        parser.error("--int8-head requires --v5")
    if args.v5:
        if args.route or args.context > 256:
            parser.error("V5 uses the dense route and a maximum context of 256")
        options.update(v5=True, int8_head=args.int8_head, check=check)
    if args.plan_only:
        print(json.dumps(asdict(load_nf4(args.checkpoint, plan_only=True, **options)), indent=2))
        return
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
    prompts = []
    for prompt in args.prompt:
        if not args.raw and tokenizer.chat_template:
            ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                 add_generation_prompt=True, return_tensors="pt")
        else:
            ids = tokenizer(prompt, return_tensors="pt").input_ids
        if ids.size(1) + args.max_new_tokens > args.context:
            parser.error("prompt and generation exceed the context budget")
        prompts.append(ids)
    model, plan, pager = load_nf4(args.checkpoint, **options)
    check()
    if pager:
        pager.prefetch = args.prefetch
    graph = not args.v5 and not args.eager and not pager and model.config.model_type in ("llama", "qwen2", "mistral")
    decoder = GreedyDecoder(model, max_tokens=args.context, graph=graph)
    unit = "projections" if args.v5 else "MLPs"
    print(f"{len(plan.resident)} resident, {len(plan.streamed)} streamed, {len(skip)} skipped {unit}. "
          f"Graph replay {graph}. Allocator cap {cap / MIB:.0f} MiB.")
    for ids in prompts:
        check()
        scores = decoder.start(ids.cuda())
        tokens = []
        for i in range(args.max_new_tokens):
            token = scores.argmax(-1)
            value = token.item()
            if value == tokenizer.eos_token_id:
                break
            tokens.append(value)
            if i + 1 < args.max_new_tokens:
                check()
                scores = decoder.step(token)
        print(tokenizer.decode(tokens, skip_special_tokens=True))
    print(f"Peak PyTorch reserved {torch.cuda.max_memory_reserved()/MIB:.0f} MiB")


if __name__ == "__main__":
    main()
