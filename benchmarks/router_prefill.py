"""Compare matched eager and CUDA graph inference on the V3 token checkpoint."""

import hashlib
import os
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from w8sc4l3r.__main__ import write_json
from w8sc4l3r.router import CudaGraphPrefill, RoutedCausalLM, WeightScaleRouter
from w8sc4l3r.router.data import load_wikitext_splits


def measure(fn, ids):
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = fn(ids)
    torch.cuda.synchronize()
    return output, (time.perf_counter() - start) * 1000


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    checkpoint = "checkpoints/SmolLM2-135M"
    weights = Path("lfs_v3/token")
    base = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16
    ).cuda().eval()
    router = WeightScaleRouter.from_pretrained(weights, device="cuda", dtype=torch.bfloat16).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    _, _, test, _ = load_wikitext_splits(
        tokenizer, seq_len=128, max_train_tokens=2000, max_val_tokens=2000, max_test_tokens=120000
    )
    indices = [0, 312, 624, 936]
    prompts = [test[i].unsqueeze(0).cuda() for i in indices]
    report = {
        "checkpoint": checkpoint,
        "weights_sha256": hashlib.sha256((weights / "best_router.safetensors").read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "transformers": transformers.__version__, "dtype": "bfloat16", "use_cache": False,
        "dataset": "wikitext-2-raw-v1:test", "prompt_indices": indices, "shape": [1, 128],
        "repeats_per_prompt": 4, "warmup_per_mode": 3, "capture_with_warmup_ms": {},
    }
    eager = lambda ids: base(input_ids=ids, use_cache=False).logits
    modes = {"base": eager, "sparse_eval": eager, "hybrid_eval": eager}
    for name, selected in [("graph_base", None), ("graph_token", router)]:
        modes[name], setup = measure(lambda ids: CudaGraphPrefill(base, ids, selected), prompts[0])
        report["capture_with_warmup_ms"][name] = setup
        print(name, "setup ms", setup)

    def context(name):
        if name not in ("sparse_eval", "hybrid_eval"):
            return nullcontext()
        routed = RoutedCausalLM(base, router, mode=name, freeze_base=False)
        routed.collect_stats = False
        return routed

    # Check all vocabulary logits on changing inputs, including a retained first result.
    outputs = {}
    for name, fn in modes.items():
        with context(name):
            for _ in range(report["warmup_per_mode"]):
                fn(prompts[0])
            outputs[name] = [fn(ids) for ids in prompts]
    errors = {}
    for name, reference in [
        ("graph_base", "base"), ("graph_token", "hybrid_eval"), ("hybrid_eval", "sparse_eval")
    ]:
        pairs = list(zip(outputs[name], outputs[reference]))
        max_diff = max((a - b).abs().max().item() for a, b in pairs)
        agreement = sum((a.argmax(-1) == b.argmax(-1)).sum().item() for a, b in pairs)
        errors[name] = {"reference": reference, "max_abs_diff": max_diff, "top1_matches": agreement,
                        "positions": sum(ids.numel() for ids in prompts)}
        if name.startswith("graph") and not all(torch.equal(a, b) for a, b in pairs):
            raise AssertionError(f"{name} replay differs from {reference}")
    report["equivalence"] = errors
    del outputs
    samples = {name: [] for name in modes}
    names = list(modes)
    for rep in range(report["repeats_per_prompt"]):
        for i, ids in enumerate(prompts):
            offset = (rep * len(prompts) + i) % len(names)
            for name in names[offset:] + names[:offset]:
                with context(name):
                    _, elapsed = measure(modes[name], ids)
                samples[name].append(elapsed)
    report["latency"] = {
        name: {"median_ms": statistics.median(times), "samples_ms": times}
        for name, times in samples.items()
    }
    print(errors, {name: statistics.median(times) for name, times in samples.items()})
    write_json("lfs_v3/prefill.json", report)


if __name__ == "__main__":
    main()
