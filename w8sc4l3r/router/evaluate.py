"""Disjoint held-out evaluation, Pareto sweep, and CUDA latency benchmarking."""

import copy
import math
import statistics
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .adapter import RoutedCausalLM
from .model import WeightScaleRouter


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _normalize_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    if device.type == "cpu":
        return torch.device("cpu")
    return device


def _device_bf16_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    prev = torch.cuda.current_device()
    target_idx = prev if device.index is None else device.index
    if target_idx == prev:
        return bool(torch.cuda.is_bf16_supported())
    torch.cuda.set_device(target_idx)
    try:
        return bool(torch.cuda.is_bf16_supported())
    finally:
        torch.cuda.set_device(prev)


@torch.inference_mode()
def evaluate_router(
    base_model,
    router: WeightScaleRouter,
    test_dataset,
    *,
    device: str = "cuda",
    batch_size: int = 1,
    max_batches: Optional[int] = None,
    mode: str = "sparse_eval",
    scope: Optional[str] = None,
    threshold: Optional[float] = None,
    prefix_length: Optional[int] = None,
    use_amp: bool = True,
    use_cache: bool = False,
) -> Dict:
    """Teacher-forced quality on a held-out split, optionally with KV caching enabled."""
    scope = scope or router.config.routing_scope
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    amp_enabled = use_amp and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and _device_bf16_supported(dev)) else torch.float16

    base_model = base_model.to(dev).eval()
    router = router.to(dev).eval()
    routed = RoutedCausalLM(base_model, router, mode=mode, freeze_base=False)
    routed.set_schedule_state(threshold=threshold, noise_std=0.0, scope=scope, prefix_length=prefix_length)

    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    base_nll_sum = 0.0
    routed_nll_sum = 0.0
    kl_sum = 0.0
    top1_match = 0
    top5_match = 0
    total_tokens = 0
    total_logical_flops = 0.0
    total_logical_mlp = 0.0
    total_logical_attn = 0.0
    total_executed_flops = 0.0
    total_executed_mlp = 0.0
    total_executed_attn = 0.0
    total_mlp_skipped = 0
    total_attn_skipped = 0
    total_blocks_skipped = 0
    total_blocks_possible = 0
    batches = 0

    for idx, input_ids in enumerate(loader):
        if max_batches is not None and idx >= max_batches:
            break
        input_ids = input_ids.to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            base_logits = base_model(input_ids=input_ids, use_cache=use_cache).logits
            with routed:
                routed_logits = routed(input_ids=input_ids, use_cache=use_cache).logits

        stats = routed.last_stats
        sb = base_logits[:, :-1, :].float()
        sr = routed_logits[:, :-1, :].float()
        labels = input_ids[:, 1:].contiguous()
        n_tok = labels.numel()

        base_nll_sum += float(F.cross_entropy(sb.reshape(-1, sb.size(-1)), labels.reshape(-1), reduction="sum").item())
        routed_nll_sum += float(F.cross_entropy(sr.reshape(-1, sr.size(-1)), labels.reshape(-1), reduction="sum").item())

        log_pr = F.log_softmax(sr, dim=-1)
        pb = F.softmax(sb, dim=-1)
        kl_sum += float(F.kl_div(log_pr, pb, reduction="sum").item())

        base_top1 = sb.argmax(dim=-1)
        routed_top1 = sr.argmax(dim=-1)
        top1_match += int((base_top1 == routed_top1).sum().item())
        routed_top5 = sr.topk(min(5, sr.size(-1)), dim=-1).indices
        top5_match += int((routed_top5 == base_top1.unsqueeze(-1)).any(dim=-1).sum().item())

        total_tokens += n_tok
        total_logical_flops += stats.logical_flops_fraction
        total_logical_mlp += stats.logical_mlp_fraction
        total_logical_attn += stats.logical_attn_fraction
        total_executed_flops += stats.executed_flops_fraction
        total_executed_mlp += stats.executed_mlp_fraction
        total_executed_attn += stats.executed_attn_fraction
        total_mlp_skipped += stats.mlp_sublayers_skipped
        total_attn_skipped += stats.attn_sublayers_skipped
        total_blocks_skipped += stats.mlp_blocks_skipped
        total_blocks_possible += stats.mlp_blocks_total
        batches += 1

    if batches == 0 or total_tokens == 0:
        raise ValueError("Evaluation yielded zero tokens.")

    base_nll = base_nll_sum / total_tokens
    routed_nll = routed_nll_sum / total_tokens
    base_ppl = math.exp(min(20.0, base_nll))
    routed_ppl = math.exp(min(20.0, routed_nll))
    logical_flops = total_logical_flops / batches
    executed_flops = total_executed_flops / batches

    return {
        "mode": mode,
        "use_cache": use_cache,
        "scope": scope,
        "threshold": router.config.threshold if threshold is None else threshold,
        "prefix_length": prefix_length,
        "batches": batches,
        "tokens_evaluated": total_tokens,
        "base_nll": base_nll,
        "base_ppl": base_ppl,
        "routed_nll": routed_nll,
        "routed_ppl": routed_ppl,
        "ppl_delta": routed_ppl - base_ppl,
        "ppl_ratio": routed_ppl / max(1e-12, base_ppl),
        "mean_kl_vs_base": kl_sum / total_tokens,
        "top1_agreement": top1_match / total_tokens,
        "top5_agreement": top5_match / total_tokens,
        "logical_flops_fraction": logical_flops,
        "logical_flops_saved_fraction": 1.0 - logical_flops,
        "logical_mlp_fraction": total_logical_mlp / batches,
        "logical_attn_fraction": total_logical_attn / batches,
        "executed_flops_fraction": executed_flops,
        "executed_flops_saved_fraction": 1.0 - executed_flops,
        "executed_mlp_fraction": total_executed_mlp / batches,
        "executed_attn_fraction": total_executed_attn / batches,
        "active_flops_fraction": executed_flops,
        "flops_saved_fraction": 1.0 - executed_flops,
        "active_mlp_fraction": total_executed_mlp / batches,
        "active_attn_fraction": total_executed_attn / batches,
        "avg_mlp_sublayers_skipped": total_mlp_skipped / batches,
        "avg_attn_sublayers_skipped": total_attn_skipped / batches,
        "avg_mlp_blocks_skipped_ratio": (
            total_blocks_skipped / total_blocks_possible if total_blocks_possible > 0 else 0.0
        ),
    }


@torch.inference_mode()
def benchmark_latency(
    base_model,
    router: WeightScaleRouter,
    *,
    prompts: Optional[List[torch.Tensor]] = None,
    prompt_source: str = "synthetic_random",
    device: str = "cuda",
    seq_len: int = 128,
    batch_size: int = 1,
    decode_steps: int = 32,
    warmup_iters: int = 10,
    measure_iters: int = 30,
    scope: Optional[str] = None,
    prefix_length: Optional[int] = None,
    threshold: Optional[float] = None,
    use_amp: bool = True,
) -> Dict:
    """Measure honest end-to-end latency with warmup and CUDA synchronization.

    Preserves the caller's ``router`` (benchmarks a private copy), ``base_model``
    per-module ``.training`` flags, parameter ``requires_grad`` flags, and layer
    ``forward`` bindings even if a setup or runtime exception is raised.
    Requires ``base_model`` (all parameters and buffers) to already reside on
    ``device`` so this function never mutates device placement under
    ``inference_mode`` or duplicates a large model.

    Separately times:
      1. ``prefill_only``: uncached full prompt forward (``use_cache=False``; both
         attention and MLP skipping enabled in ``sparse_eval``).
      2. ``incremental_decode_only``: cached autoregressive token steps ONLY
         (prefill runs outside the timed window; attention stays active for
         KV-cache correctness while MLP sublayer/block skipping stays active).
      3. ``combined_prefill_plus_decode``: full prompt-to-completion time
         including both prefill and ``decode_steps`` cached decode steps.
      4. ``router_overhead``: standalone forward pass time of the router across
         all layers for the same hidden-state shape.
    """
    scope = scope or router.config.routing_scope
    dev = _normalize_device(
        torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    )
    amp_enabled = use_amp and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and _device_bf16_supported(dev)) else torch.float16

    all_devices = {
        _normalize_device(t.device)
        for t in (*base_model.parameters(), *base_model.buffers())
    }
    if all_devices and all_devices != {dev}:
        dev_list = sorted(str(d) for d in all_devices)
        raise ValueError(
            f"base_model parameters/buffers must already reside on {dev} (found {dev_list}). "
            "Move the model before calling benchmark_latency so inference_mode cannot alter "
            "caller tensor placement or autograd usability."
        )

    orig_training = {mod: mod.training for mod in base_model.modules()}
    router_eval_dtype = amp_dtype if amp_enabled else torch.float32

    try:
        base_model.eval()
        # Benchmark a private copy so casting to bf16/fp16 never mutates or rounds the caller's router.
        bench_router = copy.deepcopy(router).to(device=dev, dtype=router_eval_dtype).eval()
        vocab = base_model.config.vocab_size
        if prompts:
            prompt_list = [p.to(dev) for p in prompts]
            actual_source = prompt_source
            seq_len = int(prompt_list[0].size(-1))
            batch_size = int(prompt_list[0].size(0))
        else:
            prompt_list = [torch.randint(0, vocab, (batch_size, seq_len), device=dev)]
            actual_source = "synthetic_random"

        def summarize_ms(samples_ms: List[float]) -> Dict:
            ordered = sorted(samples_ms)
            p95_idx = min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)
            return {
                "median_ms": statistics.median(ordered),
                "mean_ms": statistics.mean(ordered),
                "p95_ms": ordered[p95_idx],
                "min_ms": ordered[0],
                "samples": len(ordered),
            }

        def time_over_prompts(fn, warm: int, iters_per_prompt: int) -> Dict:
            for p in prompt_list:
                for _ in range(warm):
                    fn(p)
            _sync(dev)
            samples_ms: List[float] = []
            for _ in range(iters_per_prompt):
                for p in prompt_list:
                    _sync(dev)
                    t0 = time.perf_counter()
                    fn(p)
                    _sync(dev)
                    samples_ms.append((time.perf_counter() - t0) * 1000.0)
            return summarize_ms(samples_ms)

        def time_decode_only(prefill_fn, step_fn, warm: int, iters_per_prompt: int) -> Dict:
            for p in prompt_list:
                for _ in range(warm):
                    past, nxt = prefill_fn(p)
                    for _ in range(decode_steps):
                        past, nxt = step_fn(past, nxt)
            _sync(dev)
            samples_ms: List[float] = []
            for _ in range(iters_per_prompt):
                for p in prompt_list:
                    # Prefill executes strictly outside the timed decode window.
                    past, nxt = prefill_fn(p)
                    _sync(dev)
                    t0 = time.perf_counter()
                    for _ in range(decode_steps):
                        past, nxt = step_fn(past, nxt)
                    _sync(dev)
                    samples_ms.append((time.perf_counter() - t0) * 1000.0)
            return summarize_ms(samples_ms)

        # Compute per-prompt iterations so total timed samples match measure_iters scale.
        prefill_iters = max(2, int(math.ceil(measure_iters / max(1, len(prompt_list)))))
        decode_iters = max(2, int(math.ceil(max(6, measure_iters // 2) / max(1, len(prompt_list)))))
        prefill_warm = max(2, warmup_iters // max(1, len(prompt_list)))
        decode_warm = max(1, max(2, warmup_iters // 2) // max(1, len(prompt_list)))

        stat_keys = (
            "logical_flops_fraction", "logical_flops_saved_fraction",
            "logical_mlp_fraction", "logical_attn_fraction",
            "executed_flops_fraction", "executed_flops_saved_fraction",
            "executed_mlp_fraction", "executed_attn_fraction",
            "active_flops_fraction", "flops_saved_fraction",
            "active_mlp_fraction", "active_attn_fraction",
            "mlp_sublayers_skipped", "attn_sublayers_skipped",
            "mlp_blocks_skipped", "mlp_blocks_total",
        )

        # --- 1. Uncached prefill only (use_cache=False; attn + MLP skipping active) ---
        def run_base_prefill(p):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                base_model(input_ids=p, use_cache=False)

        routed_prefill = RoutedCausalLM(base_model, bench_router, mode="sparse_eval", freeze_base=False)
        routed_prefill.set_schedule_state(
            threshold=threshold, noise_std=0.0, scope=scope, prefix_length=prefix_length
        )

        def run_routed_prefill(p):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                routed_prefill(input_ids=p, use_cache=False)

        base_prefill = time_over_prompts(run_base_prefill, prefill_warm, prefill_iters)

        with routed_prefill:
            routed_prefill.collect_stats = False
            sparse_prefill = time_over_prompts(run_routed_prefill, prefill_warm, prefill_iters)
            routed_prefill.collect_stats = True
            prefill_stats_list = []
            for p in prompt_list:
                run_routed_prefill(p)
                if routed_prefill.last_stats is not None:
                    prefill_stats_list.append(routed_prefill.last_stats.summary_dict())
            avg_prefill_stats = {
                k: statistics.mean(d[k] for d in prefill_stats_list) for k in stat_keys
            } if prefill_stats_list else {}

            routed_prefill.set_mode("dense_hard")
            routed_prefill.collect_stats = False
            dense_hard_prefill = time_over_prompts(run_routed_prefill, prefill_warm, prefill_iters)
            routed_prefill.collect_stats = True

        # --- 2. Pure cached incremental decode ONLY (prefill outside timed window) ---
        def base_prefill_kv(p):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                out = base_model(input_ids=p, use_cache=True)
                return out.past_key_values, out.logits[:, -1:].argmax(dim=-1)

        def base_step_kv(past, nxt):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                out = base_model(input_ids=nxt, past_key_values=past, use_cache=True)
                return out.past_key_values, out.logits[:, -1:].argmax(dim=-1)

        routed_decode = RoutedCausalLM(base_model, bench_router, mode="sparse_eval", freeze_base=False)
        routed_decode.set_schedule_state(threshold=threshold, noise_std=0.0, scope=scope)

        def routed_prefill_kv(p):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                routed_decode.reset_prefix_cache()
                out = routed_decode(input_ids=p, use_cache=True)
                return out.past_key_values, out.logits[:, -1:].argmax(dim=-1)

        def routed_step_kv(past, nxt):
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                out = routed_decode(input_ids=nxt, past_key_values=past, use_cache=True)
                return out.past_key_values, out.logits[:, -1:].argmax(dim=-1)

        base_inc_decode = time_decode_only(base_prefill_kv, base_step_kv, decode_warm, decode_iters)

        with routed_decode:
            routed_decode.collect_stats = False
            sparse_inc_decode = time_decode_only(routed_prefill_kv, routed_step_kv, decode_warm, decode_iters)
            routed_decode.collect_stats = True
            decode_stats_list = []
            for p in prompt_list:
                past, nxt = routed_prefill_kv(p)
                for _ in range(decode_steps):
                    past, nxt = routed_step_kv(past, nxt)
                    if routed_decode.last_stats is not None:
                        decode_stats_list.append(routed_decode.last_stats.summary_dict())
            avg_decode_stats = (
                {
                    "steps_sampled": len(decode_stats_list),
                    **{k: statistics.mean(d[k] for d in decode_stats_list) for k in stat_keys},
                }
                if decode_stats_list
                else {}
            )

        # --- 3. Combined end-to-end prefill + cached decode ---
        def run_base_combined(p):
            past, nxt = base_prefill_kv(p)
            for _ in range(decode_steps):
                past, nxt = base_step_kv(past, nxt)

        def run_routed_combined(p):
            past, nxt = routed_prefill_kv(p)
            for _ in range(decode_steps):
                past, nxt = routed_step_kv(past, nxt)

        base_combined = time_over_prompts(run_base_combined, decode_warm, decode_iters)
        with routed_decode:
            routed_decode.collect_stats = False
            sparse_combined = time_over_prompts(run_routed_combined, decode_warm, decode_iters)
            routed_decode.collect_stats = True

        # --- 4. Standalone router overhead (all layers) ---
        dummy_prefill_h = torch.randn(batch_size, seq_len, bench_router.config.hidden_size, device=dev,
                                      dtype=bench_router.trunk[0].weight.dtype)
        dummy_decode_h = torch.randn(batch_size, 1, bench_router.config.hidden_size, device=dev,
                                     dtype=bench_router.trunk[0].weight.dtype)

        def run_router_all(h, active_scope):
            for layer_idx in range(bench_router.config.num_layers):
                bench_router.forward_layer(layer_idx, h, hard=True, threshold=threshold, scope=active_scope)

        router_prefill_ms = time_over_prompts(lambda _: run_router_all(dummy_prefill_h, scope), 5, 5)
        router_decode_step_ms = time_over_prompts(lambda _: run_router_all(dummy_decode_h, "token"), 5, 5)

        gpu_info = {}
        if dev.type == "cuda":
            gpu_info = {
                "name": torch.cuda.get_device_name(dev),
                "memory_allocated_mb": torch.cuda.memory_allocated(dev) / (1024 ** 2),
            }

        return {
            "device": str(dev),
            "gpu": gpu_info,
            "amp": amp_enabled,
            "amp_dtype": str(amp_dtype) if amp_enabled else "none",
            "router_dtype": str(router_eval_dtype),
            "stats_collection_in_timed_loop": False,
            "prompt_source": actual_source,
            "num_prompts": len(prompt_list),
            "batch_size": batch_size,
            "seq_len": seq_len,
            "decode_steps": decode_steps,
            "scope": scope,
            "warmup_iters": warmup_iters,
            "measure_iters": measure_iters,
            "prefill_only": {
                "use_cache": False,
                "scope": scope,
                "base": base_prefill,
                "dense_hard": dense_hard_prefill,
                "sparse_eval": sparse_prefill,
                "sparse_speedup_vs_base": base_prefill["median_ms"] / max(1e-9, sparse_prefill["median_ms"]),
                "base_tok_per_s": (batch_size * seq_len) / max(1e-9, base_prefill["median_ms"] / 1000.0),
                "sparse_tok_per_s": (batch_size * seq_len) / max(1e-9, sparse_prefill["median_ms"] / 1000.0),
                "avg_routing_stats": avg_prefill_stats,
            },
            "incremental_decode_only": {
                "use_cache": True,
                "prefill_included_in_timing": False,
                "attn_skip_enabled": False,
                "scope": scope,
                "base": base_inc_decode,
                "sparse_eval": sparse_inc_decode,
                "sparse_speedup_vs_base": base_inc_decode["median_ms"] / max(1e-9, sparse_inc_decode["median_ms"]),
                "base_ms_per_token": base_inc_decode["median_ms"] / max(1, decode_steps),
                "sparse_ms_per_token": sparse_inc_decode["median_ms"] / max(1, decode_steps),
                "base_tok_per_s": (batch_size * decode_steps) / max(1e-9, base_inc_decode["median_ms"] / 1000.0),
                "sparse_tok_per_s": (batch_size * decode_steps) / max(1e-9, sparse_inc_decode["median_ms"] / 1000.0),
                "avg_decode_trajectory_routing_stats": avg_decode_stats,
            },
            "combined_prefill_plus_decode": {
                "use_cache": True,
                "prefill_included_in_timing": True,
                "base": base_combined,
                "sparse_eval": sparse_combined,
                "sparse_speedup_vs_base": base_combined["median_ms"] / max(1e-9, sparse_combined["median_ms"]),
            },
            "router_overhead": {
                "all_layers_prefill": router_prefill_ms,
                "all_layers_single_decode_step": router_decode_step_ms,
                "prefill_pct_of_base": 100.0 * router_prefill_ms["median_ms"] / max(1e-9, base_prefill["median_ms"]),
                "decode_step_pct_of_base": 100.0 * router_decode_step_ms["median_ms"] / max(1e-9, base_inc_decode["median_ms"] / max(1, decode_steps)),
            },
        }
    finally:
        for mod, was_training in orig_training.items():
            mod.training = was_training


@torch.inference_mode()
def pareto_sweep(
    base_model,
    router: WeightScaleRouter,
    test_dataset,
    thresholds: List[float],
    *,
    device: str = "cuda",
    batch_size: int = 1,
    max_batches: int = 40,
    scope: Optional[str] = None,
    prefix_length: Optional[int] = None,
    use_cache: bool = False,
) -> List[Dict]:
    """Sweep routing threshold to measure the compute-vs-quality Pareto frontier."""
    return [
        evaluate_router(
            base_model,
            router,
            test_dataset,
            device=device,
            batch_size=batch_size,
            max_batches=max_batches,
            mode="sparse_eval",
            scope=scope,
            threshold=t,
            prefix_length=prefix_length,
            use_cache=use_cache,
        )
        for t in thresholds
    ]


@torch.inference_mode()
def check_input_sensitivity(
    base_model,
    router: WeightScaleRouter,
    tokenizer,
    prompts: List[str],
    *,
    device: str = "cuda",
) -> Dict:
    """Verify the router produces genuinely input-dependent gates across prompts."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    base_model = base_model.to(dev).eval()
    router = router.to(dev).eval()
    routed = RoutedCausalLM(base_model, router, mode="sparse_eval", freeze_base=True)
    routed.set_schedule_state(scope="token", noise_std=0.0)
    routed.attach()

    vectors: List[torch.Tensor] = []
    summaries: List[Dict] = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_special_tokens=True, return_tensors="pt").to(dev)
        routed(input_ids=ids, use_cache=False)
        stats = routed.last_stats
        layer_probs = [
            layer.mlp_block_prob for layer in stats.layers if not layer.forced
        ]
        layer_attn = [
            layer.attn_sublayer_prob if layer.attn_sublayer_prob is not None else 1.0
            for layer in stats.layers
            if not layer.forced
        ]
        vectors.append(torch.tensor(layer_probs + layer_attn, dtype=torch.float32))
        summaries.append({
            "prompt": prompt,
            "active_flops_fraction": stats.active_flops_fraction,
            "mlp_sublayers_skipped": stats.mlp_sublayers_skipped,
            "attn_sublayers_skipped": stats.attn_sublayers_skipped,
        })

    routed.detach()
    diffs: List[float] = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            diffs.append(float((vectors[i] - vectors[j]).abs().mean().item()))
    return {
        "prompts": summaries,
        "mean_pairwise_l1_gate_diff": statistics.mean(diffs) if diffs else 0.0,
        "max_pairwise_l1_gate_diff": max(diffs) if diffs else 0.0,
    }
