"""Compare exact NF4 paging policies in one bounded process using local weights."""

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

from w8sc4l3r.router import GreedyDecoder, load_v5
from w8sc4l3r.router.data import load_wikitext_splits
from w8sc4l3r.router.nf4 import ResourceGuard, available_budget
from w8sc4l3r.router.v4 import MIB


def quality(model, blocks):
    loss = 0.
    digest = hashlib.sha256()
    predictions = []
    for block in blocks.split(1):
        logits = model(input_ids=block, use_cache=True).logits[0, :-1].float()
        loss += torch.nn.functional.cross_entropy(logits, block[0, 1:], reduction="sum").item()
        digest.update(logits.cpu().numpy().tobytes())
        predictions.extend(logits.argmax(-1).tolist())
        del logits
    return dict(targets=len(predictions), ppl=math.exp(loss / len(predictions)),
                logits_sha256=digest.hexdigest(), top1=predictions)


def timed(decoder, ids, steps, pager, plan):
    before = pager.bytes if pager else 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    scores = decoder.start(ids)
    torch.cuda.synchronize()
    split = time.perf_counter()
    tokens = []
    for _ in range(steps):
        token = scores.argmax(-1)
        tokens.append(token)
        scores = decoder.step(token)
    tokens.append(scores.argmax(-1))
    torch.cuda.synchronize()
    end = time.perf_counter()
    transferred = pager.bytes - before if pager else 0
    if transferred != plan.transfer_bytes * (1 + steps):
        raise RuntimeError("Measured packed projection copies disagree with placement")
    return dict(prefill_ms=1000 * (split - start), decode_ms_per_token=1000 * (end - split) / steps,
                combined_ms=1000 * (end - start), packed_bytes=transferred,
                greedy_ids=torch.cat(tokens, 1)[0].tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/Qwen2.5-14B-Instruct-bnb-4bit"))
    parser.add_argument("--limit-mib", type=int, default=4480)
    parser.add_argument("--pin-mib", type=int, default=512)
    parser.add_argument("--int8-head", action="store_true")
    parser.add_argument("--stage-pageable", action="store_true")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 32 or not 1 <= args.repeats <= 8:
        parser.error("Choose 1–32 steps and 1–8 repeats")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    check = ResourceGuard()
    check()
    cap = available_budget(args.limit_mib, "cuda:0")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(cap / total)
    report = dict(model=args.checkpoint.name, gpu=torch.cuda.get_device_name(), total_bytes=total,
                  torch=torch.__version__, transformers=transformers.__version__, bitsandbytes=bitsandbytes.__version__,
                  cap_bytes=cap, pin_limit_mib=args.pin_mib, int8_head=args.int8_head,
                  dataset="Salesforce/wikitext wikitext-2-raw-v1", stage_pageable=args.stage_pageable,
                  split="test", block_size=64, context=128, steps=args.steps, repeats=args.repeats)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    _, _, test, _ = load_wikitext_splits(tokenizer, seq_len=64, max_train_tokens=128,
                                         max_val_tokens=128, max_test_tokens=1024)
    blocks = test.blocks[:16].cuda()
    print("Cap MiB", cap / MIB, "available RAM MiB", check.min_ram / MIB)
    model, plan, pager = load_v5(args.checkpoint, limit_mib=cap / MIB, max_tokens=128,
                                 max_pin_mib=args.pin_mib, int8_head=args.int8_head, check=check,
                                 stage_pageable=args.stage_pageable)
    decoder = GreedyDecoder(model, 128)
    report.update(placement=asdict(plan), pinned_bytes=pager.pinned_bytes if pager else 0,
                  embedding_bytes_per_token=2 * model.config.hidden_size)
    print("Streamed projections", len(plan.streamed), "MiB/forward", plan.transfer_bytes / MIB)
    modes = ("demand", "prefetch") if pager else ("resident",)
    for mode in modes:
        if pager:
            pager.prefetch = mode == "prefetch"
        report[mode] = dict(samples=[], quality=quality(model, blocks))
        print(mode, "PPL", report[mode]["quality"]["ppl"])
        timed(decoder, blocks[:1], args.steps, pager, plan)
    # Alternate the order to reduce thermal and cache bias.
    for repeat in range(args.repeats):
        for i in (0, 4, 8):
            for mode in modes[::1 if (repeat + i // 4) % 2 == 0 else -1]:
                if pager:
                    pager.prefetch = mode == "prefetch"
                row = timed(decoder, blocks[i:i+1], args.steps, pager, plan)
                report[mode]["samples"].append(dict(block=i, **row))
                print(mode, i, round(row["decode_ms_per_token"], 2), "ms/token")
    for mode in modes:
        data = report[mode]
        for k in ("prefill_ms", "decode_ms_per_token", "combined_ms"):
            data[k] = statistics.median(s[k] for s in data["samples"])
        data["tokens_per_second"] = 1000 / data["decode_ms_per_token"]
    if pager:
        a, b = report["demand"], report["prefetch"]
        if (a["quality"] != b["quality"] or
                any(x["greedy_ids"] != y["greedy_ids"] for x, y in zip(a["samples"], b["samples"]))):
            raise RuntimeError("Prefetch changed model outputs")
        report["prefetch_parity"] = True
        del b["quality"]
    check()
    report.update(peak_reserved=torch.cuda.max_memory_reserved(), peak_allocated=torch.cuda.max_memory_allocated(),
                  min_sampled_free_vram=check.min_vram, min_sampled_available_ram=check.min_ram,
                  peak_sampled_gpu_c=check.peak)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Peak MiB", report["peak_reserved"] / MIB, "max sampled °C", check.peak)


if __name__ == "__main__":
    main()
