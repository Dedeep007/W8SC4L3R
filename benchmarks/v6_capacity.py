"""Estimate 32B transfer needs without loading a model or applying a 14B route."""

import argparse
import json
import math
from pathlib import Path

from .v5_capacity import MODELS, estimate
from w8sc4l3r.router.v4 import MIB


def scenario(limit_mib, available):
    base = estimate("32B", limit_mib * MIB, True)
    _, _, depth, intermediate = MODELS["32B"]
    # Hold metadata, GPU placement and the two buffers fixed. Each omitted
    # group of three streamed projections removes its packed bytes. No claim
    # that any such skip is safe for quality on a different checkpoint.
    mlp_bytes = 3 * 5120 * intermediate // 2
    gap = base["required_available_host_bytes"] - available
    skips = max(0, math.ceil(gap / mlp_bytes))
    return dict(kind="hypothetical sizing only, no 32B execution", layers=depth,
                target_limit_mib=limit_mib, assumed_available_host_bytes=available,
                checkpoint=base["model"], revision=base["revision"], int8_head=True,
                packed_target_bytes_per_pass=base["packed_projection_bytes_per_forward"],
                required_available_host_bytes=base["required_available_host_bytes"],
                packed_bytes_per_streamed_mlp=mlp_bytes,
                skips_to_cover_ram_gap_at_fixed_placement=skips,
                packed_bytes_after_one_streamed_skip=base["packed_projection_bytes_per_forward"] - mlp_bytes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-mib", type=int, default=11520)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(scenario(4480, args.available_mib * MIB), indent=2) + "\n", encoding="utf-8")
