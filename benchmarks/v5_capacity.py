"""Allocation-free V5 projection sizing from pinned Qwen configs and indexes."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from w8sc4l3r.router.v4 import MIB, kv_bytes
from w8sc4l3r.router.v5 import Int8Head, plan_projections, projection_paths


# The sizes come from model.safetensors.index.json metadata.total_size.
# Both checkpoints have untied BF16 vocabulary matrices and seven NF4
# projections per layer. Use the remainder for all scales, biases and norms.
MODELS = {
    "14B": ("63af63299c76dc5f79e0b0801e11304f95760ec2", 9_932_068_504, 48, 13824),
    "32B": ("aa79e3472818bdec779075d80928602591d9f2a0", 19_215_091_205, 64, 27648),
}


def estimate(size, cap_bytes, int8_head):
    revision, total, depth, intermediate = MODELS[size]
    width, vocab = 5120, 152064
    config = SimpleNamespace(num_attention_heads=40, num_key_value_heads=8,
                             num_hidden_layers=depth, hidden_size=width)
    kv_width = width * config.num_key_value_heads // config.num_attention_heads
    shapes = [width, kv_width, kv_width, width, intermediate, intermediate, intermediate]
    sizes = [width * dim // 2 for dim in shapes] * depth
    names = projection_paths("qwen2", [f"model.layers.{i}.mlp" for i in range(depth)])
    fixed = total - sum(sizes) - 2 * width * vocab
    if int8_head:
        fixed += Int8Head.storage_bytes(vocab, width) - 2 * width * vocab
    budget = cap_bytes - 640 * MIB - kv_bytes(config, 128)
    plan = plan_projections(names, sizes, fixed, budget)
    return dict(model=f"unsloth/Qwen2.5-{size}-Instruct-bnb-4bit", revision=revision,
                checkpoint_bytes=total, int8_head=int8_head, weight_budget_bytes=budget,
                planned_weight_bytes=plan.weight_bytes, slot_bytes=plan.slot_bytes,
                resident=len(plan.resident), streamed=len(plan.streamed),
                streamed_attention=sum(".self_attn." in names[i] for i in plan.streamed),
                packed_projection_bytes_per_forward=plan.transfer_bytes,
                required_available_host_bytes=3072 * MIB + min(512 * MIB, plan.transfer_bytes) + plan.transfer_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-mib", default=4480, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = dict(kind="planning only, no inference", context=128, limit_mib=args.limit_mib, pin_mib=512,
                  estimates=[estimate(size, args.limit_mib * MIB, head) for size in MODELS for head in (False, True)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
