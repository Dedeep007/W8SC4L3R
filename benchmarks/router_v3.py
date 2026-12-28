"""Compare the cache-safe SmolLM2 router runs using the same test inputs.

Run from the repository root with python -m benchmarks.router_v3.
"""

import hashlib
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from w8sc4l3r.__main__ import write_json
from w8sc4l3r.router import WeightScaleRouter, benchmark_latency, evaluate_router
from w8sc4l3r.router.data import load_wikitext_splits


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    checkpoint = "checkpoints/SmolLM2-135M"
    base = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16
    ).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    _, _, test, meta = load_wikitext_splits(
        tokenizer, seq_len=128, max_train_tokens=2000, max_val_tokens=2000, max_test_tokens=120000
    )
    indices = [0, 312, 624, 936]
    prompts = [test[i].unsqueeze(0) for i in indices]
    report = {
        "checkpoint": checkpoint,
        "dataset": meta,
        "test_block_range": [0, 100],
        "latency_prompt_indices": indices,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "runs": {},
    }
    for name, path, scope in [
        ("previous_prefix", "lfs_v2/no_attn_skip", "prefix"),
        ("previous_token", "lfs_v2/no_attn_skip", "token"),
        ("calibrated_prefix", "lfs_v3/calibrated", "prefix"),
        ("token", "lfs_v3/token", "token"),
    ]:
        router = WeightScaleRouter.from_pretrained(path, device="cuda").eval()
        quality = evaluate_router(
            base, router, test, scope=scope, use_cache=True, batch_size=1, max_batches=100,
        )
        run = {
            "router_dir": path,
            "weights_sha256": hashlib.sha256((Path(path) / "best_router.safetensors").read_bytes()).hexdigest(),
            "quality": quality,
        }
        print(name, "PPL", quality["routed_ppl"], "KL", quality["mean_kl_vs_base"])
        report["runs"][name] = run
        write_json("lfs_v3/comparison.json", report)
    for name in ("calibrated_prefix", "token"):
        run = report["runs"][name]
        router = WeightScaleRouter.from_pretrained(run["router_dir"], device="cuda").eval()
        run["latency"] = benchmark_latency(
            base, router, prompts=prompts, prompt_source="wikitext-2-raw-v1:test",
            decode_steps=8, warmup_iters=4, measure_iters=12,
        )
        print(name, "decode speed ratio", run["latency"]["incremental_decode_only"]["sparse_speedup_vs_base"])
        write_json("lfs_v3/comparison.json", report)


if __name__ == "__main__":
    main()
