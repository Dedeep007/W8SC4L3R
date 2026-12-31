"""Validate the full greedy path and summarize transfer and timing tradeoffs."""

import argparse
import json
from pathlib import Path

from .v7_capacity import MODELS, estimate
from .v7_compare import compare


def summary(run):
    rows = run["timing"]["samples"]
    rounds = [r for sample in rows for r in sample["rounds"]]
    steps = run["steps"] * len(rows)
    if any(s["packed_bytes"] != (s["passes"] + 1) * run["packed_bytes_per_forward"] for s in rows):
        raise ValueError("Inconsistent transfer count")
    if sum(s["passes"] for s in rows) != run["decode_passes"]:
        raise ValueError("Inconsistent decode pass count")
    return dict(decode_steps=steps, passes=run["decode_passes"],
                packed_decode_mib_per_token=run["packed_decode_bytes_per_token"] / 2**20,
                tokens_per_second=run["timing"]["tokens_per_second"],
                aggregate_tokens_per_second=1000 * len(rows) / sum(s["decode_ms_per_token"] for s in rows),
                median_prefill_plus_decode_ms=run["timing"]["combined_ms"],
                alternative_rows=sum(r.get("alternatives", 0) for r in rounds),
                alternate_hits=sum(r.get("alternate_hit", False) for r in rounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("variants", nargs="*", default=["v8"])
    args = parser.parse_args()
    runs = {key: json.loads((args.folder / f"{key}.json").read_text(encoding="utf-8"))
            for key in ["greedy", "v7", *args.variants]}
    checks = {"v7_vs_greedy": compare(runs["greedy"], runs["v7"])}
    estimates = []
    for name in ["v7", *args.variants]:
        run = runs[name]
        if run["int8_head"] or run["pinned_bytes"] or run["context"] != 128:
            raise ValueError("Expected original output head, no pinned weights and 128-token context")
        if name != "v7":
            for key in ("draft", "compact_draft", "graphs", "target_limit_mib"):
                if run[key] != runs["v7"][key]:
                    raise ValueError(f"Draft comparison mismatch in {key}")
            for baseline in ("greedy", "v7"):
                checks[f"{name}_vs_{baseline}"] = compare(runs[baseline], run)
        for size in MODELS:
            info = estimate(size, run["target_limit_mib"], slots=run.get("slots", 2), pin_mib=0)
            if size == "14B" and info["per_pass_bytes"] != run["packed_bytes_per_forward"]:
                raise ValueError("Placement mismatch")
            estimates.append(dict(run=name, **info))
    result = dict(summary={name: summary(run) for name, run in runs.items()},
                  comparisons=checks, capacity_estimates_only=estimates)
    (args.folder / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                 encoding="utf-8")
    if not all(check["parity"] for check in checks.values()):
        raise SystemExit("Greedy parity check failed")


if __name__ == "__main__":
    main()
