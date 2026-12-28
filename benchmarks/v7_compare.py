"""Compare V7 speculative output with the corresponding ordinary greedy run."""

import argparse
import json
from pathlib import Path


def compare(ref, test):
    for key in ("gpu", "model", "torch", "transformers", "bitsandbytes", "int8_head", "cap_bytes",
                "dataset", "steps", "block_size", "context"):
        if ref[key] != test[key]:
            raise ValueError(f"Run mismatch: {key}")
    a, b = ref["timing"], test["timing"]
    if [s["block"] for s in a["samples"]] != [s["block"] for s in b["samples"]]:
        raise ValueError("Run mismatch in prompt order")
    rows = []
    for x, y in zip(a["samples"], b["samples"]):
        if len(x["greedy_ids"]) != ref["steps"] + 1:
            raise ValueError("Incomplete reference generation")
        rows.append(dict(block=x["block"], identical_ids=x["greedy_ids"] == y["greedy_ids"],
                         identical_logits=x["logits_sha256"] == y["logits_sha256"],
                         identical_kv=x["kv_sha256"] == y["kv_sha256"],
                         decode_speedup=x["decode_ms_per_token"] / y["decode_ms_per_token"]))
    rounds = [r for sample in b["samples"] for r in sample["rounds"]]
    return dict(parity=all(r["identical_ids"] and r["identical_logits"] and r["identical_kv"] for r in rows),
                checked_positions=len(rows) * (ref["steps"] + 1),
                decode_speedup=b["tokens_per_second"] / a["tokens_per_second"],
                combined_speedup=a["combined_ms"] / b["combined_ms"],
                transfer_reduction=1 - test["packed_decode_bytes_per_token"] / ref["packed_decode_bytes_per_token"],
                accepted=sum(r["accepted"] for r in rounds), proposed=sum(r["proposed"] for r in rounds),
                blocks=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()

    def read(name):
        return json.loads((args.folder / f"{name}.json").read_text(encoding="utf-8"))

    checks = {name: compare(read(reference), read(name)) for reference, name in (
        ("reference", "eager"), ("reference", "graphs"), ("bf16-greedy", "bf16-v7"),
        ("bf16-greedy", "compact"))}
    path = args.folder / "comparison.json"
    path.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not all(result["parity"] for result in checks.values()):
        raise SystemExit("V7 parity check failed")


if __name__ == "__main__":
    main()
