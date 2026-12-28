"""Isolated NF4 benchmark. Run once per placement to release the CUDA context."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import bitsandbytes
import torch
import transformers
from transformers import AutoTokenizer

from w8sc4l3r.__main__ import write_json
from w8sc4l3r.router.data import load_wikitext_splits
from w8sc4l3r.router.nf4 import ResourceGuard, available_budget, load_nf4
from w8sc4l3r.router.v4 import MIB, calibrate


check = ResourceGuard()


def benchmark(model, blocks, pager, repeats, steps):
    def forward(ids, past=None):
        return model(input_ids=ids, past_key_values=past, use_cache=True)

    def timed(ids):
        check()
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = forward(ids)
        torch.cuda.synchronize()
        split = time.perf_counter()
        for _ in range(steps):
            nxt = out.logits[:, -1:].argmax(-1)
            out = forward(nxt, out.past_key_values)
        torch.cuda.synchronize()
        end = time.perf_counter()
        return [(split - start) * 1000, (end - split) * 1000 / steps, (end - start) * 1000]

    timed(blocks[:1])
    before = pager.bytes if pager else 0
    samples = [timed(blocks[i:i+1]) for _ in range(repeats) for i in (0, 4, 8)]
    transferred = pager.bytes - before if pager else 0
    return dict(zip(("prefill_ms", "decode_ms_per_token", "combined_ms"), map(statistics.median, zip(*samples))),
                samples_ms=samples, steps=steps, bytes_per_forward=transferred // (len(samples) * (steps + 1)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mistral-7b-instruct-v0.3-bnb-4bit"))
    parser.add_argument("--limit-mib", type=int, default=4800)
    parser.add_argument("--route", type=Path)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--contiguous", action="store_true", help="Reproduce the consecutive tail paging baseline")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--steps", type=int, default=6)
    args = parser.parse_args()
    if args.fit and args.route:
        parser.error("Fit using the full resident model")
    if not 1 <= args.steps <= 32 or args.repeats < 1:
        parser.error("Use 1–32 steps and at least one repeat")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    check()
    cap = available_budget(args.limit_mib, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    report = dict(model=args.checkpoint.name, cap_bytes=cap, torch=torch.__version__,
                  transformers=transformers.__version__, bitsandbytes=bitsandbytes.__version__,
                  gpu=torch.cuda.get_device_name(), dataset="wikitext-2-raw-v1", block_size=64)
    print("Allocator cap MiB", cap / MIB)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    _, val, test, _ = load_wikitext_splits(tokenizer, seq_len=64, max_train_tokens=128,
                                           max_val_tokens=4096, max_test_tokens=8192)
    skip = []
    if args.route:
        source = json.loads(args.route.read_text(encoding="utf-8"))
        if source["model"] != args.checkpoint.name:
            raise ValueError("Route checkpoint mismatch")
        skip = source["calibration"]["skip"]
    model, plan, pager = load_nf4(args.checkpoint, limit_mib=args.limit_mib, max_tokens=128, skip=skip,
                                 spread=not args.contiguous)
    report["placement"] = asdict(plan)
    report["pinned_bytes"] = pager.pinned_bytes if pager else 0
    print("Loaded", len(plan.resident), "resident,", len(plan.streamed), "paged, skip", skip)
    check()
    if pager:
        pager.prefetch = True
    ids = test.blocks[:16].cuda()
    if args.fit:
        report["calibration"] = calibrate(model, [val[i].unsqueeze(0).cuda() for i in (0, 8, 16, 24)],
                                          check=check)
        print("Selected", report["calibration"]["skip"])
        write_json(args.out, report)
    loss = 0.
    digest = hashlib.sha256()
    for block in ids.split(1):
        check()
        logits = model(input_ids=block, use_cache=True).logits[:, :-1].float()
        loss += torch.nn.functional.cross_entropy(logits[0], block[0, 1:], reduction="sum").item()
        digest.update(logits.cpu().numpy().tobytes())
    report.update(test_targets=ids.size(0) * (ids.size(1) - 1), test_logits_sha256=digest.hexdigest())
    report["test_ppl"] = math.exp(loss / report["test_targets"])
    print("PPL", report["test_ppl"])
    if pager:
        pager.prefetch = False
        report["on_demand"] = benchmark(model, ids, pager, args.repeats, args.steps)
        pager.prefetch = True
    report["timing"] = benchmark(model, ids, pager, args.repeats, args.steps)
    report.update(peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                  peak_sampled_gpu_c=check.peak)
    print("timing", report["timing"]["decode_ms_per_token"], "peak MiB", report["peak_reserved"] / MIB)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
