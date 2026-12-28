"""Paired eager vs CUDA-graph 7B decode with a fixed-capacity KV cache."""

import argparse
import statistics
import time
from pathlib import Path

from .router_v4 import AutoTokenizer, available_budget, check, load_nf4, load_wikitext_splits, torch, write_json
from w8sc4l3r.router.decode import GreedyDecoder


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mistral-7b-instruct-v0.3-bnb-4bit"))
    parser.add_argument("--out", type=Path, default=Path("lfs_v4/graph.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    check()
    cap = available_budget(4800, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    _, _, test, _ = load_wikitext_splits(tokenizer, seq_len=64, max_train_tokens=128,
                                          max_val_tokens=4096, max_test_tokens=8192)
    model, plan, pager = load_nf4(args.checkpoint, max_tokens=128)
    if pager:
        raise MemoryError("Cannot replay CPU-backed weights")
    check()
    prompts = [test[i].unsqueeze(0).cuda() for i in (0, 4, 8)]
    eager = GreedyDecoder(model)
    torch.cuda.synchronize()
    start = time.perf_counter()
    graph = GreedyDecoder(model, graph=True)
    torch.cuda.synchronize()
    setup = (time.perf_counter() - start) * 1000
    print("Graph setup ms", setup)
    pairs = {"eager": eager, "graph": graph}
    errors = []
    steps = 8
    for ids in prompts:
        check()
        ref = eager.start(ids)
        other = graph.start(ids)
        # Compare all vocab logits across a shared continuation, not just argmax.
        for _ in range(steps):
            token = ref.argmax(-1)
            ref = eager.step(token)
            other = graph.step(token)
            errors.append((ref - other).abs().max())
    error = torch.stack(errors).max().item()
    if error != 0:
        raise AssertionError(f"Decode graph mismatch: {error}")
    results = {key: [] for key in pairs}
    for rep in range(3):
        for idx, ids in enumerate(prompts):
            check()
            for key in (list(pairs) if (rep + idx) % 2 else list(reversed(pairs))):
                decoder = pairs[key]
                torch.cuda.synchronize()
                start = time.perf_counter()
                logits = decoder.start(ids)
                torch.cuda.synchronize()
                split = time.perf_counter()
                for _ in range(steps):
                    logits = decoder.step(logits.argmax(-1))
                torch.cuda.synchronize()
                end = time.perf_counter()
                results[key].append([(split-start)*1000, (end-split)*1000/steps, (end-start)*1000])
    medians = {k: list(map(statistics.median, zip(*v))) for k, v in results.items()}
    print("Medians", medians)
    write_json(args.out, dict(model=args.checkpoint.name, gpu=torch.cuda.get_device_name(), setup_ms=setup,
                              cap_bytes=cap, peak_reserved=torch.cuda.max_memory_reserved(),
                              peak_allocated=torch.cuda.max_memory_allocated(), peak_sampled_gpu_c=check.peak,
                              max_abs_diff=error, positions_checked=len(errors), steps=steps, prompt_size=64,
                              test_blocks=[0, 4, 8], columns=["prefill_ms", "decode_ms_per_token", "combined_ms"],
                              medians=medians, samples=results))


if __name__ == "__main__":
    main()
