"""Compare two V5 paging reports produced with the same inputs and budget."""

import argparse
import json
from pathlib import Path


def compare(original, compressed):
    for field in ("model", "gpu", "torch", "transformers", "bitsandbytes", "cap_bytes", "pin_limit_mib",
                  "dataset", "split", "block_size", "context", "steps", "repeats"):
        if original[field] != compressed[field]:
            raise ValueError(f"Benchmark mismatch in {field}")
    if original["int8_head"] or not compressed["int8_head"]:
        raise ValueError("Supply the BF16 head report first and INT8 second")
    if not all(row.get("prefetch_parity") for row in (original, compressed)):
        raise ValueError("Each placement must pass demand vs prefetch parity")
    a, b = (row["demand"]["quality"] for row in (original, compressed))
    if len(a["top1"]) != len(b["top1"]) or not a["top1"]:
        raise ValueError("Expected equal, non-empty prediction counts")
    same = sum(x == y for x, y in zip(a["top1"], b["top1"]))
    result = dict(targets=len(a["top1"]), top1_matches=same, top1_fraction=same / len(a["top1"]),
                  ppl_ratio=b["ppl"] / a["ppl"],
                  packed_transfer_reduction=1 - compressed["placement"]["transfer_bytes"]
                  / original["placement"]["transfer_bytes"])
    for mode in ("demand", "prefetch"):
        ref, variant = original[mode], compressed[mode]
        if [s["block"] for s in ref["samples"]] != [s["block"] for s in variant["samples"]]:
            raise ValueError("Benchmark prompts differ")
        result[mode] = dict(decode_speedup=ref["decode_ms_per_token"] / variant["decode_ms_per_token"],
                            prefill_speedup=ref["prefill_ms"] / variant["prefill_ms"],
                            combined_speedup=ref["combined_ms"] / variant["combined_ms"],
                            greedy_sequences_equal=sum(
                                x["greedy_ids"] == y["greedy_ids"]
                                for x, y in zip(ref["samples"], variant["samples"])),
                            sequences=len(ref["samples"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("compressed", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = compare(*(json.loads(path.read_text(encoding="utf-8")) for path in (args.original, args.compressed)))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
