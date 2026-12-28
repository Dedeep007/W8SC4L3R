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
from .v6 import read_route
from .verify import load_draft, verify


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
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v5", action="store_true", help="Mapped input lookup and dense projection paging")
    versions.add_argument("--v6", action="store_true", help="Calibrated projection paging with optional draft")
    parser.add_argument("--draft", type=Path, help="Small local Qwen2 BF16 draft checkpoint for V6")
    parser.add_argument("--width", type=int, default=3, choices=range(1, 7))
    parser.add_argument("--int8-head", action="store_true", help="V5/V6 lossy output matrix compression")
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
    if args.draft and (not args.v6 or args.plan_only):
        parser.error("--draft requires --v6 generation")
    if args.route and args.v6:
        skip = read_route(args.route, args.checkpoint, args.int8_head)
    elif args.route:
        report = json.loads(args.route.read_text(encoding="utf-8"))
        if report.get("version") == 6 or report["model"] != args.checkpoint.name:
            parser.error("route checkpoint mismatch")
        skip = report["calibration"]["skip"]
    options = dict(limit_mib=args.limit_mib, max_tokens=args.context, skip=skip)
    if args.int8_head and not (args.v5 or args.v6):
        parser.error("--int8-head requires --v5 or --v6")
    if args.v5 or args.v6:
        if (args.v5 and args.route) or args.context > 256:
            parser.error("V5 requires a dense route. V5 and V6 allow at most 256 tokens.")
        options.update(v5=args.v5, v6=args.v6, int8_head=args.int8_head, check=check)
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
    if args.draft:
        draft, remaining = load_draft(args.draft, tokenizer, cap, check)
        options["limit_mib"] = remaining / MIB
    model, plan, pager = load_nf4(args.checkpoint, **options)
    check()
    if pager:
        pager.prefetch = args.prefetch
    graph = not (args.v5 or args.v6 or args.eager or pager) and model.config.model_type in ("llama", "qwen2", "mistral")
    decoder = GreedyDecoder(model, max_tokens=args.context, graph=graph)
    unit = "projections" if args.v5 or args.v6 else "MLPs"
    print(f"{len(plan.resident)} resident, {len(plan.streamed)} streamed, {len(plan.skipped)} skipped {unit}. "
          f"Graph replay {graph}. Allocator cap {cap / MIB:.0f} MiB.")
    for ids in prompts:
        check()
        ids = ids.cuda()
        scores = decoder.start(ids)
        if args.draft:
            tokens, _ = verify(decoder, draft, ids, scores.argmax(-1), args.max_new_tokens - 1,
                               width=args.width, eos=tokenizer.eos_token_id)
            print(tokenizer.decode(tokens, skip_special_tokens=True))
            continue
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
