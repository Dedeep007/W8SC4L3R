"""Fit V6 on WikiText validation data and evaluate on separate test blocks."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import torch
import transformers

from w8sc4l3r.router.data import load_wikitext_splits
from w8sc4l3r.router.nf4 import ResourceGuard, available_budget
from w8sc4l3r.router.v4 import MIB
from w8sc4l3r.router.v5 import load_v5
from w8sc4l3r.router.v6 import fit_route, load_v6, read_route
from w8sc4l3r.router.decode import GreedyDecoder
from w8sc4l3r.router.verify import load_draft, verify
from .router_v5 import quality, timed


def summarize(samples):
    metrics = {key: statistics.median(row[key] for row in samples)
               for key in ("prefill_ms", "decode_ms_per_token", "combined_ms")}
    return dict(**metrics, tokens_per_second=1000 / metrics["decode_ms_per_token"], samples=samples)


def timed_verify(decoder, draft, ids, steps, pager, plan, width):
    before = pager.bytes if pager else 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    scores = decoder.start(ids)
    torch.cuda.synchronize()
    split = time.perf_counter()
    predicted, rounds = verify(decoder, draft, ids, scores.argmax(-1), steps, width=width)
    torch.cuda.synchronize()
    end = time.perf_counter()
    transferred = pager.bytes - before if pager else 0
    if transferred != plan.transfer_bytes * (1 + len(rounds)) or len(predicted) != steps + 1:
        raise RuntimeError("Verifier transfer or token counts disagree")
    return dict(prefill_ms=1000 * (split - start), decode_ms_per_token=1000 * (end - split) / steps,
                combined_ms=1000 * (end - start), packed_bytes=transferred,
                greedy_ids=predicted, rounds=rounds)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/Qwen2.5-14B-Instruct-bnb-4bit"))
    parser.add_argument("--limit-mib", type=int, default=4480)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--candidates", type=int, default=46)
    parser.add_argument("--route", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--long", action="store_true", help="16-step follow-up on three new prompts")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    check = ResourceGuard()
    check()
    cap = available_budget(args.limit_mib, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    _, val, test, _ = load_wikitext_splits(tokenizer, seq_len=64, max_train_tokens=128,
                                           max_val_tokens=2048, max_test_tokens=2048 if args.long else 1024)
    report = dict(version=6, model=args.checkpoint.name, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, transformers=transformers.__version__,
                  dataset="Salesforce/wikitext wikitext-2-raw-v1", int8_head=True,
                  context=128, block_size=64, cap_bytes=cap)
    options = dict(limit_mib=cap / MIB, max_tokens=128, int8_head=True, check=check)
    if args.fit and (args.route or args.draft or args.long):
        parser.error("Fit on a dense model")
    if args.fit:
        model, _, _ = load_v5(args.checkpoint, **options)
        indices = [0, 8, 16, 24]
        print("Fitting on validation blocks", indices)
        fit = fit_route(model, val.blocks[indices].cuda(), candidates=args.candidates)
        print("Selected", fit["skip"])
        report.update(split="validation", blocks=indices, calibration=fit)
    else:
        skip = read_route(args.route, args.checkpoint, True) if args.route else ()
        if args.draft:
            draft, available = load_draft(args.draft, tokenizer, cap, check)
            options["limit_mib"] = available / MIB
            report.update(draft=args.draft.name, target_limit_mib=available / MIB, width=args.width)
            print("Draft loaded, target budget MiB", available / MIB)
        model, plan, pager = load_v6(args.checkpoint, skip=skip, **options)
        decoder = GreedyDecoder(model, 128)
        blocks = test.blocks.cuda()
        steps, repeats, indices = (16, 1, (16, 20, 24)) if args.long else (6, 2, (0, 4, 8))
        packed = sum(m.weight.numel() for m in model.modules()
                     if isinstance(m, torch.nn.Linear) and m.weight.dtype == torch.uint8)
        report.update(split="test", skip=skip, packed_parameters=2 * packed,
                      packed_bytes_per_forward=plan.transfer_bytes, resident=len(plan.resident),
                      streamed=len(plan.streamed), skipped_projections=list(plan.skipped),
                      pinned_bytes=pager.pinned_bytes if pager else 0, steps=steps, repeats=repeats)
        print("Skip", skip, "active NF4 weights", 2 * packed, "MiB per forward", plan.transfer_bytes / MIB)
        if not args.long:
            report["quality"] = quality(model, blocks)
            print("Test PPL", report["quality"]["ppl"])

        def sample(ids, length):
            if args.draft:
                return timed_verify(decoder, draft, ids, length, pager, plan, args.width)
            return timed(decoder, ids, length, pager, plan)

        sample(blocks[:1], 6)
        samples = []
        for i in indices * repeats:
            row = sample(blocks[i:i+1], steps)
            samples.append(dict(block=i, **row))
            print(i, round(row["decode_ms_per_token"], 2), "ms/token")
        report["greedy"] = summarize(samples)
        if args.draft:
            rounds = [r for row in samples for r in row["rounds"]]
            report.update(target_decode_passes=len(rounds), proposed=sum(r["proposed"] for r in rounds),
                          accepted=sum(r["accepted"] for r in rounds),
                          packed_decode_bytes_per_token=plan.transfer_bytes * len(rounds) / (steps * len(samples)))
    check()
    report.update(peak_reserved=torch.cuda.max_memory_reserved(), peak_allocated=torch.cuda.max_memory_allocated(),
                  min_sampled_free_vram=check.min_vram, min_sampled_available_ram=check.min_ram,
                  peak_sampled_gpu_c=check.peak)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
