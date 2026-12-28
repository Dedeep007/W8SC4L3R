"""Compare matched V6 reports, including the draft cost in decode time."""

import argparse
import json
from pathlib import Path


def compare(baseline, candidate):
    for key in ("model", "version", "gpu", "torch", "transformers", "dataset", "int8_head", "context",
                "cap_bytes", "block_size", "steps", "repeats", "split"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Report mismatch in {key}")
    a, b = baseline["greedy"], candidate["greedy"]
    if [r["block"] for r in a["samples"]] != [r["block"] for r in b["samples"]]:
        raise ValueError("Expected matching prompts")
    quality = {}
    if "quality" in baseline:
        ref, trial = baseline["quality"], candidate["quality"]
        if len(ref["top1"]) != len(trial["top1"]):
            raise ValueError("Expected matching targets")
        same = sum(x == y for x, y in zip(ref["top1"], trial["top1"]))
        quality = dict(targets=ref["targets"], same_top1=same, top1_fraction=same / ref["targets"],
                       ppl_ratio=trial["ppl"] / ref["ppl"],
                       identical_quality_logits=ref["logits_sha256"] == trial["logits_sha256"])
    sequences = sum(x["greedy_ids"] == y["greedy_ids"] for x, y in zip(a["samples"], b["samples"]))
    traffic = candidate.get("packed_decode_bytes_per_token", candidate["packed_bytes_per_forward"])
    return dict(decode_speedup=a["decode_ms_per_token"] / b["decode_ms_per_token"],
                combined_speedup=a["combined_ms"] / b["combined_ms"],
                **quality,
                matching_greedy_sequences=sequences, sequences=len(a["samples"]),
                target_projection_weights_removed=baseline["packed_parameters"] - candidate["packed_parameters"],
                packed_target_transfer_reduction=1 - traffic / baseline["packed_bytes_per_forward"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    results = {k: json.loads((args.folder / f"{k}.json").read_text(encoding="utf-8"))
               for k in ("dense", "routed", "draft", "routed-draft", "long-dense", "long-3", "long-5")}
    comparison = {k: compare(results["dense"], results[k]) for k in ("routed", "draft", "routed-draft")}
    comparison["draft_vs_routed_same_target"] = compare(results["routed"], results["routed-draft"])
    for width in ("long-3", "long-5"):
        comparison[width] = compare(results["long-dense"], results[width])
    (args.folder / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
