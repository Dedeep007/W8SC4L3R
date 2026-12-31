"""Metadata-only budget check for full NF4 layers and the original output head."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from w8sc4l3r.router.v4 import MIB, kv_bytes, plan_placement
from .v5_capacity import MODELS


def estimate(size, target_mib, *, slots=2, pin_mib=512):
    revision, checkpoint, depth, intermediate = MODELS[size]
    config = SimpleNamespace(num_attention_heads=40, num_key_value_heads=8,
                             num_hidden_layers=depth, hidden_size=5120)
    width = config.hidden_size
    kv = width * config.num_key_value_heads // config.num_attention_heads
    layer = width * (2 * width + 2 * kv + 3 * intermediate) // 2
    fixed = checkpoint - depth * layer - 2 * width * 152064
    budget = int(target_mib * MIB) - 640 * MIB - kv_bytes(config, 128)
    plan = plan_placement([layer] * depth, fixed, budget, slots=slots)
    return dict(size=size, revision=revision, target_limit_mib=target_mib, group_bytes=layer,
                resident=len(plan.resident), streamed=len(plan.streamed), per_pass_bytes=plan.transfer_bytes,
                minimum_available_ram_bytes=plan.transfer_bytes + min(plan.transfer_bytes, pin_mib * MIB)
                + 3072 * MIB)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    rows = []
    for file in ("bf16-v7", "compact"):
        run = json.loads((args.folder / f"{file}.json").read_text(encoding="utf-8"))
        for size in MODELS:
            row = estimate(size, run["target_limit_mib"])
            if size == "14B" and row["per_pass_bytes"] != run["packed_bytes_per_forward"]:
                raise ValueError("14B sizing disagrees with loaded weights")
            rows.append(dict(draft_run=file, **row))
    result = dict(type="planning only, original BF16 output, 128 tokens", estimates=rows)
    (args.folder / "capacity.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
