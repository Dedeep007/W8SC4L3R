"""Reproducible baseline-vs-router profiler FLOPs and latency benchmark.

Run with:
    python -u -m w8sc4l3r.router.profile_bench
"""

import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("USE_TF", "0")

import torch
import transformers
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..__main__ import write_json
from .adapter import RoutedCausalLM
from .data import load_wikitext_splits
from .model import WeightScaleRouter


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _profile_cpu_dispatch_flops(fn, device: torch.device) -> Dict:
    """Collect PyTorch profiler CPU-dispatched operator FLOPs.

    Note: on environments where CUPTI is unavailable, this captures CPU-side
    PyTorch operator dispatch FLOP estimates (``ProfilerActivity.CPU`` with
    ``with_flops=True``), not GPU hardware performance counters.
    """
    _sync(device)
    with profile(activities=[ProfilerActivity.CPU], with_flops=True, record_shapes=False) as prof:
        fn()
        _sync(device)
    total_flops = 0
    by_op: Dict[str, int] = {}
    for evt in prof.key_averages():
        if evt.flops and evt.flops > 0:
            total_flops += int(evt.flops)
            by_op[evt.key] = by_op.get(evt.key, 0) + int(evt.flops)
    top_ops = sorted(by_op.items(), key=lambda kv: kv[1], reverse=True)[:6]
    return {
        "total_flops": total_flops,
        "top_ops": [{"op": k, "flops": v} for k, v in top_ops],
        "source": "torch.profiler(ProfilerActivity.CPU, with_flops=True)",
    }


def _time_cuda(fn, device: torch.device, warmup: int, repeats: int) -> Dict:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples_ms: List[float] = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    ordered = sorted(samples_ms)
    p95_idx = min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)
    return {
        "median_ms": statistics.median(ordered),
        "mean_ms": statistics.mean(ordered),
        "p95_ms": ordered[p95_idx],
        "min_ms": ordered[0],
        "warmup": warmup,
        "repeats": repeats,
    }


@torch.inference_mode()
def run_benchmark(
    checkpoint_dir: str = "checkpoints/SmolLM2-135M",
    router_dir: str = "lfs",
    out_path: str = "lfs_v2/compat_benchmark_v2.json",
    device_str: str = "cuda",
    seq_len: int = 128,
    warmup: int = 10,
    repeats: int = 25,
    seed: int = 42,
    match_router_dtype: bool = True,
    collect_stats_in_timed_loop: bool = False,
) -> Dict:
    torch.manual_seed(seed)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    router_dtype = (amp_dtype if (amp_enabled and match_router_dtype) else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True, use_fast=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=amp_dtype if amp_enabled else torch.float32,
    ).to(device).eval()
    router = WeightScaleRouter.from_pretrained(router_dir, device=str(device), dtype=router_dtype)

    _, _, test_ds, _ = load_wikitext_splits(
        tokenizer, seq_len=seq_len, max_train_tokens=2000, max_val_tokens=2000, max_test_tokens=40000
    )

    configs = [
        {"batch_size": 1, "scope": "token", "label": "bs1_token"},
        {"batch_size": 1, "scope": "prefix", "label": "bs1_prefix"},
        {"batch_size": 4, "scope": "prefix", "label": "bs4_prefix"},
    ]
    results = []

    for cfg in configs:
        bsz = cfg["batch_size"]
        scope = cfg["scope"]
        inputs = torch.stack([test_ds[i] for i in range(bsz)], dim=0).to(device)
        tokens = bsz * seq_len

        def run_base():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                base_model(input_ids=inputs, use_cache=False)

        routed = RoutedCausalLM(base_model, router, mode="sparse_eval", freeze_base=True)
        routed.set_schedule_state(scope=scope, noise_std=0.0)

        def run_routed():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                routed(input_ids=inputs, use_cache=False)

        h_dummy = torch.randn(bsz, seq_len, router.config.hidden_size, device=device,
                              dtype=router.trunk[0].weight.dtype)

        def run_router_only():
            for lidx in range(router.config.num_layers):
                router.forward_layer(lidx, h_dummy, hard=True, scope=scope)

        # Warm up before profiling.
        run_base()
        _sync(device)
        base_flops = _profile_cpu_dispatch_flops(run_base, device)
        base_time = _time_cuda(run_base, device, warmup, repeats)

        routed.attach()
        routed.collect_stats = True
        run_routed()
        _sync(device)
        sparse_stats = routed.last_stats.summary_dict()

        routed.collect_stats = collect_stats_in_timed_loop
        run_routed()
        _sync(device)
        sparse_flops = _profile_cpu_dispatch_flops(run_routed, device)
        sparse_time = _time_cuda(run_routed, device, warmup, repeats)

        routed.set_mode("dense_hard")
        run_routed()
        _sync(device)
        dense_hard_flops = _profile_cpu_dispatch_flops(run_routed, device)
        dense_hard_time = _time_cuda(run_routed, device, warmup, repeats)
        routed.collect_stats = True
        routed.detach()

        router_flops = _profile_cpu_dispatch_flops(run_router_only, device)
        router_time = _time_cuda(run_router_only, device, warmup, repeats)

        b_fl = max(1, base_flops["total_flops"])
        row = {
            "label": cfg["label"],
            "batch_size": bsz,
            "seq_len": seq_len,
            "scope": scope,
            "use_cache": False,
            "profiler_flops": {
                "base": base_flops["total_flops"],
                "dense_hard": dense_hard_flops["total_flops"],
                "sparse_eval": sparse_flops["total_flops"],
                "router_only": router_flops["total_flops"],
                "sparse_vs_base_ratio": sparse_flops["total_flops"] / b_fl,
                "sparse_saved_pct": 100.0 * (1.0 - sparse_flops["total_flops"] / b_fl),
                "router_pct_of_base": 100.0 * router_flops["total_flops"] / b_fl,
                "source": base_flops["source"],
                "base_top_ops": base_flops["top_ops"],
                "sparse_top_ops": sparse_flops["top_ops"],
            },
            "modeled_branch_work_estimate": {
                "logical_flops_fraction": sparse_stats["logical_flops_fraction"],
                "executed_flops_fraction": sparse_stats["executed_flops_fraction"],
                "executed_mlp_fraction": sparse_stats["executed_mlp_fraction"],
                "executed_attn_fraction": sparse_stats["executed_attn_fraction"],
                "mlp_sublayers_skipped": sparse_stats["mlp_sublayers_skipped"],
                "attn_sublayers_skipped": sparse_stats["attn_sublayers_skipped"],
                "mlp_blocks_skipped": sparse_stats["mlp_blocks_skipped"],
                "mlp_blocks_total": sparse_stats["mlp_blocks_total"],
            },
            "latency": {
                "base": base_time,
                "dense_hard": dense_hard_time,
                "sparse_eval": sparse_time,
                "router_only": router_time,
                "sparse_speed_ratio_vs_base": base_time["median_ms"] / max(1e-9, sparse_time["median_ms"]),
                "base_tok_per_s": tokens / max(1e-9, base_time["median_ms"] / 1000.0),
                "sparse_tok_per_s": tokens / max(1e-9, sparse_time["median_ms"] / 1000.0),
                "router_pct_of_base_time": 100.0 * router_time["median_ms"] / max(1e-9, base_time["median_ms"]),
            },
        }
        results.append(row)
        print(
            f"[{cfg['label']}] profiler FLOPs: base={base_flops['total_flops']/1e9:.3f}G "
            f"sparse={sparse_flops['total_flops']/1e9:.3f}G "
            f"({row['profiler_flops']['sparse_saved_pct']:.1f}% saved, "
            f"router={row['profiler_flops']['router_pct_of_base']:.2f}%) | "
            f"modeled exec={sparse_stats['executed_flops_fraction']:.3f} | "
            f"latency: base={base_time['median_ms']:.2f}ms sparse={sparse_time['median_ms']:.2f}ms "
            f"dense_hard={dense_hard_time['median_ms']:.2f}ms "
            f"({row['latency']['sparse_speed_ratio_vs_base']:.2f}x, "
            f"router={router_time['median_ms']:.2f}ms)"
        )

    payload = {
        "schema_version": 1,
        "checkpoint": checkpoint_dir,
        "router_dir": router_dir,
        "prompt_source": "wikitext-2-raw-v1:test[0:batch_size]",
        "settings": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "amp_enabled": amp_enabled,
            "amp_dtype": str(amp_dtype) if amp_enabled else "none",
            "router_dtype": str(router_dtype),
            "collect_stats_in_timed_loop": collect_stats_in_timed_loop,
            "seq_len": seq_len,
            "warmup": warmup,
            "repeats": repeats,
            "seed": seed,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
        "profiler_note": (
            "FLOPs come from torch.profiler(ProfilerActivity.CPU, with_flops=True) "
            "(CPU-dispatched operator FLOPs). CUPTI GPU hardware counters were unavailable "
            "on this host."
        ),
        "results": results,
    }
    write_json(Path(out_path), payload)
    print(f"Saved {out_path}")
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/SmolLM2-135M")
    parser.add_argument("--router-dir", default="lfs")
    parser.add_argument("--out", default="lfs_v2/compat_benchmark_v2.json")
    parser.add_argument("--fp32-router", action="store_true")
    parser.add_argument("--collect-stats-in-timed-loop", action="store_true")
    args = parser.parse_args()
    run_benchmark(
        checkpoint_dir=args.checkpoint,
        router_dir=args.router_dir,
        out_path=args.out,
        match_router_dtype=not args.fp32_router,
        collect_stats_in_timed_loop=args.collect_stats_in_timed_loop,
    )
