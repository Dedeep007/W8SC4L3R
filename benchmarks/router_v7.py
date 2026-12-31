"""V7/V8 wall-clock timing and full-vocabulary greedy parity, one process per mode."""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import bitsandbytes
import torch
import transformers

from w8sc4l3r.router.data import load_wikitext_splits
from w8sc4l3r.router.decode import GreedyDecoder
from w8sc4l3r.router.nf4 import ResourceGuard, available_budget
from w8sc4l3r.router.v4 import MIB
from w8sc4l3r.router.v5 import load_v5
from w8sc4l3r.router.v7 import enable_layer_graphs, load_v7, verify_v7
from w8sc4l3r.router.v8 import load_v8, verify_v8
from w8sc4l3r.router.verify import load_draft
from .router_v6 import summarize


def digest(parts):
    data = torch.cat(parts, dim=1).contiguous().view(torch.uint8)
    return hashlib.sha256(data.cpu().numpy().tobytes()).hexdigest()


def sample(decoder, draft, pager, plan, prompt, steps, args):
    before = pager.bytes if pager else 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    scores = decoder.start(prompt)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    logits = [scores]
    if draft is None:
        tokens = [scores.argmax(-1)]
        for _ in range(steps):
            scores = decoder.step(tokens[-1])
            logits.append(scores)
            tokens.append(scores.argmax(-1))
        tokens = torch.cat(tokens, 1)[0].tolist()
        rounds = []
        passes = steps
    elif args.v8:
        tokens, rounds = verify_v8(decoder, draft, prompt, scores.argmax(-1), steps,
                                   width=args.width, alternatives=args.alternatives, observe=logits.append)
        passes = len(rounds)
    else:
        tokens, rounds = verify_v7(decoder, draft, prompt, scores.argmax(-1), steps,
                                   width=args.width, adaptive=not args.fixed, observe=logits.append)
        passes = len(rounds)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    moved = pager.bytes - before if pager else 0
    if moved != (1 + passes) * plan.transfer_bytes or len(tokens) != steps + 1:
        raise AssertionError("Incorrect weight transfer or token count")
    if decoder.length != prompt.size(1) + steps or sum(x.size(1) for x in logits) != len(tokens):
        raise AssertionError("Incorrect committed cache or logit length")
    return dict(prefill_ms=1000 * (t1 - t0), decode_ms_per_token=1000 * (t2 - t1) / steps,
                combined_ms=1000 * (t2 - t0), greedy_ids=tokens, rounds=rounds, passes=passes,
                packed_bytes=moved, logits_sha256=digest(logits),
                kv_sha256=digest(decoder.cache.key_cache + decoder.cache.value_cache))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/Qwen2.5-14B-Instruct-bnb-4bit"))
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--width", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--compact-draft", action="store_true")
    parser.add_argument("--pin-mib", type=int)
    parser.add_argument("--v8", action="store_true")
    parser.add_argument("--alternatives", type=int, choices=range(5), default=3)
    parser.add_argument("--two-slots", action="store_true")
    parser.add_argument("--bf16-head", action="store_true")
    parser.add_argument("--blocks", type=int, nargs="+", default=[16, 20, 24])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.v8 and (not args.draft or args.fixed or not args.bf16_head):
        parser.error("Use --draft and --bf16-head with adaptive V8")
    if args.two_slots and not args.v8:
        parser.error("--two-slots is a V8 option")
    if args.pin_mib is None:
        args.pin_mib = 0 if args.v8 else 512
    if not args.draft and (args.graphs or args.compact_draft or args.fixed):
        parser.error("Draft settings require --draft")
    if not 1 <= args.steps <= 48 or min(args.blocks) < 0 or max(args.blocks) > 127:
        parser.error("Use 1–48 steps and test blocks 0–127")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    check = ResourceGuard()
    check()
    cap = available_budget(4480, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    _, _, test, _ = load_wikitext_splits(tokenizer, seq_len=64, max_train_tokens=128,
                                         max_val_tokens=128, max_test_tokens=8192)
    draft, remaining = None, cap
    if args.draft:
        draft, remaining = load_draft(args.draft, tokenizer, cap, check, compact=args.compact_draft)
    del tokenizer
    gc.collect()
    import psutil
    available = psutil.virtual_memory().available
    print("Available RAM MiB before loading", available / MIB)
    loader = load_v8 if args.v8 else load_v7 if draft is not None else load_v5
    options = dict(single_slot=not args.two_slots) if args.v8 else {}
    model, plan, pager = loader(args.checkpoint, limit_mib=remaining / MIB, max_tokens=128,
                                int8_head=not args.bf16_head, check=check, max_pin_mib=args.pin_mib, **options)
    decoder = GreedyDecoder(model, 128)
    if args.graphs:
        enable_layer_graphs(model)
    blocks = test.blocks.cuda()
    print("Target budget, streamed MiB", remaining / MIB, plan.transfer_bytes / MIB)
    warmup = sample(decoder, draft, pager, plan, blocks[:1], 4, args)
    print("Warmup ms", warmup["combined_ms"], "peak reserved MiB", torch.cuda.max_memory_reserved()/MIB)
    samples = []
    for idx in args.blocks:
        row = sample(decoder, draft, pager, plan, blocks[idx:idx+1], args.steps, args)
        samples.append(dict(block=idx, **row))
        print(idx, round(row["decode_ms_per_token"], 2), "ms/token", row["passes"], "passes", row["greedy_ids"])
    check()
    passes = sum(r["passes"] for r in samples)
    report = dict(model=args.checkpoint.name, draft=args.draft.name if args.draft else None,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                  bitsandbytes=bitsandbytes.__version__, dataset="Salesforce/wikitext wikitext-2-raw-v1 test",
                  block_size=64, steps=args.steps, context=128, int8_head=not args.bf16_head,
                  cap_bytes=cap, compact_draft=args.compact_draft,
                  version=8 if args.v8 else 7 if draft else 5, alternatives=args.alternatives if args.v8 else 0,
                  resident=len(plan.resident), streamed=len(plan.streamed), slots=len(pager.slots) if pager else 0,
                  target_limit_mib=remaining / MIB, width=args.width if draft else 0,
                  adaptive=bool(draft) and not args.fixed, graphs=args.graphs, warmup_ms=warmup["combined_ms"],
                  packed_bytes_per_forward=plan.transfer_bytes,
                  packed_decode_bytes_per_token=passes * plan.transfer_bytes / (len(samples) * args.steps),
                  available_before_load=available, pinned_bytes=pager.pinned_bytes if pager else 0, decode_passes=passes,
                  timing=summarize(samples), peak_reserved=torch.cuda.max_memory_reserved(),
                  peak_allocated=torch.cuda.max_memory_allocated(), min_sampled_free_vram=check.min_vram,
                  min_sampled_available_ram=check.min_ram, peak_sampled_gpu_c=check.peak)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
