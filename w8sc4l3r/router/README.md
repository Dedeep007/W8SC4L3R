# Weight Scaling Router (`w8sc4l3r.router`)

For full-target Qwen2.5-14B decoding on a 6 GB GPU with branch-aware sibling verification and single-slot paging, start with [V8](V8.md). It cut packed decode transfers to **2,649.61 MiB/token** (**-21.12%** vs V7, **-37.69%** vs ordinary greedy) with exact ID, full-logits, and KV-cache parity across all 136 checked positions; [V8.md](V8.md) separates deterministic byte savings from cross-run wall-clock variance and compares single-slot vs two-slot runs.

For the earlier V7 adaptive drafting baseline, see [V7 adaptive drafting and CUDA graph replay](V7.md). The benchmark includes token, logit and cache comparisons with ordinary greedy decoding.

See [V6 calibrated routing and draft verification](V6.md) for Qwen2.5-14B on a 6 GB GPU, including separate measurements for skipping MLPs and verifying multiple tokens per pass.

For models larger than VRAM, see [V5 projection paging](V5.md). It keeps the input embedding table in host memory and can page individual attention and MLP projections.

For 4-bit inference, see [V4 on a 6 GB GPU](V4.md). It includes automatic memory placement, calibrated whole-MLP routing and cached CUDA graph generation, with a measured Mistral 7B comparison. The floating-point router below uses a different weight layout.

This router attaches to a frozen language model and selects MLP blocks and sublayers at runtime. The SmolLM2-135M version has 79,000 parameters with attention gates and 75,100 without them.

## Faster token inference

Use `hybrid_eval` to apply hard gates directly on the GPU during multi-token prompt processing. With statistics off, this avoids reading per-layer masks back to the CPU. It executes all blocks for these calls, so it works best when prompts already touch most blocks. Single-token calls and prefix routing still use sparse dispatch. With statistics enabled, `last_stats.mode` shows the actual path and dense calls report 100% executed branch work.

```python
from w8sc4l3r.router import CudaGraphPrefill, RoutedCausalLM

# base and router are already on the same device and in eval mode.
with RoutedCausalLM(base, router, mode="hybrid_eval", freeze_base=False) as routed:
    routed.collect_stats = False
    out = routed(input_ids=ids, use_cache=True)
    next_ids = out.logits[:, -1:].argmax(dim=-1)
    step = routed(input_ids=next_ids, past_key_values=out.past_key_values, use_cache=True)

# For repeated scoring of unpadded, fixed-size CUDA prompts without KV caching.
# Capture once outside the loop. Pass the unwrapped model after leaving the context.
score = CudaGraphPrefill(base, ids, router)
logits = score(ids)
```

Graph replay returns full logits and accepts new token values with the original shape, device and `torch.long` dtype. Use a dedicated, graph-compatible model with fixed parameters and configuration on one CUDA stream. Rebuild after changes. Capture uses dense hard token gates and does not support prefix routing, KV caching, sparse dispatch, padding masks or training.

### Matched prompt latency

[Raw samples and logit checks](../../benchmarks/router_prefill.json) from `python -m benchmarks.router_prefill` on the RTX 4050 Laptop GPU. Each mode scored four WikiText-2 test prompts of shape `[1, 128]` four times each, in rotating order. Timings used CUDA synchronization, BF16 model and router weights, no KV cache and no statistics. Graph replay includes copying the input and cloning the full output. One-time setup includes warmup and is excluded from medians.

| Mode | Median (ms) | Graph setup (ms) |
|---|---:|---:|
| Dense base, eager | 57.71 | — |
| Token router, sparse | 100.21 | — |
| Token router, hybrid | 88.06 | — |
| Dense base, graph | 10.13 | 1,335.94 |
| Token router, graph | 12.38 | 754.39 |

All routed modes produced identical logits across these 512 positions. The graph base also matched the eager base. Graph replay was 8.10× faster than eager sparse routing here, while the same optimization on the base model was faster still. These are repeated scoring measurements on four prompts. They do not measure cached generation speed. Inputs that activate partial block sets can produce rounding differences between sparse and dense evaluation.

## Fine-tuning for cached inference

The three runs below started from the same 75,100-parameter `lfs_v2/no_attn_skip` checkpoint. Attention stays enabled at training and inference. For each run the trainer selected the best validation objective from the first 320 validation blocks, using hard gates, a fresh optimizer, initial gate noise of 0.04 and the saved temperature. The 0.5 gate threshold was fixed before test evaluation.

| Run | Initial LayerNorm gain multiplier | Target work | Steps | Selected step | Validation PPL | Logical work |
|---|---:|---:|---:|---:|---:|---:|
| Prefix, uncalibrated | 0.85 | 82% | 240 | 160 | 76.06 | 95.84% |
| Prefix, initialized to skip MLPs 17 and 16 | 0.20 | 95% | 160 | 160 | 45.47 | 95.10% |
| Token | 0.90 | 88% | 160 | 40 | 34.36 | 93.90% |

The first prefix run had two validation spikes. To find a more stable starting point, we measured the change from zeroing each internal MLP output on the first 32 validation blocks. [Layers 17 and 16](../../benchmarks/ablation.json) had the smallest individual effect. Joint ablation raised perplexity from 32.85 to 39.08 on those blocks. We initialized their gate biases to −6 and left all router parameters trainable. The two prefix runs also differ in input gain, learning rate and compute target, so the comparison cannot isolate the effect of layer selection. For token routing, the final step reduced logical work to 89.9% but raised validation perplexity to 36.63. The selected checkpoint favors quality.

### Held-out comparison

The [benchmark report](../../benchmarks/router_v3.json) uses the first 100 contiguous WikiText-2 raw test blocks, 128 tokens per block, batch size 1 and 12,700 next-token targets. All four evaluations used teacher forcing with KV caching enabled, FP32 router weights under BF16 autocast, and an RTX 4050 Laptop GPU. The dense base scored **45.13 PPL**. Lower PPL and KL are better. Top-1 agreement counts matches with the dense model's prediction.

| Router | PPL | KL vs base | Top-1 agreement | Logical work | Executed branch work |
|---|---:|---:|---:|---:|---:|
| Previous token | 46.78 | 0.3909 | 64.7% | 82.3% | 100% |
| Fine-tuned token | **39.21** | **0.1281** | **79.9%** | 94.0% | 100% |
| Previous token evaluated as prefix | 1,366.13 | 3.4655 | 15.6% | 59.1% | 59.1% |
| Calibrated prefix | 52.72 | 0.1741 | 75.8% | 95.1% | 95.1% |

The token router is the quality choice on this subset. It keeps more gates open than before. Across a full prompt their union still touches every MLP block. The calibrated prefix router skips two full MLPs on average and has a 16.8% perplexity penalty versus the base. Both work columns are analytical estimates. This comparison covers a subset used by earlier evaluations and does not establish generalization to other corpora or generated text.

### Inference latency

Median wall time in milliseconds on the same four 128-token prompts. Each row compares a separately timed dense baseline with the indicated router. Prefill used 12 samples without caching. Decode and combined timing each used eight samples with caching. Each model generated its own greedy continuation for eight steps. The benchmark synchronized CUDA, used a BF16 copy of the router and collected routing statistics outside the timed loop.

| Router | Phase | Dense (ms) | Routed (ms) | Dense / routed |
|---|---|---:|---:|---:|
| Calibrated prefix | Prefill | 89.86 | 158.85 | 0.57× |
| Calibrated prefix | Decode only | 798.05 | 703.99 | 1.13× |
| Calibrated prefix | Prefill + decode | 875.01 | 1,001.63 | 0.87× |
| Fine-tuned token | Prefill | 80.28 | 150.36 | 0.53× |
| Fine-tuned token | Decode only | 753.77 | 1,251.19 | 0.60× |
| Fine-tuned token | Prefill + decode | 773.65 | 857.25 | 0.90× |

Only the prefix decode-only median beat its dense baseline. Both routers were slower end to end. The phases were timed independently, so their medians need not add up. The sample is small and baseline timings varied across runs.

The [validation history](../../benchmarks/router_v3_validation.json) records all three training runs. The [test report](../../benchmarks/router_v3.json) includes checkpoint hashes, prompt indices, latency distributions and routing statistics.

### Reproduce the runs

Install `requirements-router.txt` and supply a local SmolLM2-135M base checkpoint and the previous router. To produce a similar starting router from scratch, run the Quickstart training command below with `--no-attn-skip --lfs-dir lfs_v2/no_attn_skip --checkpoint-dir lfs_v2/no_attn_skip/checkpoints` replacing its output paths, and omit `--out`. The original weights are local and a new training run may differ. Each training directory gets its own `training_summary.json`, `training_history.json`, router config, safetensors weights and resumable checkpoints.

```powershell
python -m benchmarks.ablate_mlp
python -u -m w8sc4l3r router-train checkpoints/SmolLM2-135M --init-router lfs_v2/no_attn_skip --scope prefix --init-input-scale 0.85 --seq-len 128 --max-train-tokens 800000 --max-val-tokens 80000 --max-test-tokens 120000 --target-compute 0.82 --max-steps 240 --batch-size 8 --grad-accum 1 --lr 0.00035 --eval-every 40 --patience 5 --lfs-dir lfs_v3/prefix --device cuda
python -u -m w8sc4l3r router-train checkpoints/SmolLM2-135M --init-router lfs_v2/no_attn_skip --scope prefix --init-input-scale 0.2 --init-skip-mlp 17 16 --seq-len 128 --max-train-tokens 800000 --max-val-tokens 80000 --max-test-tokens 120000 --target-compute 0.95 --max-steps 160 --batch-size 8 --grad-accum 1 --lr 0.0005 --eval-every 40 --patience 5 --lfs-dir lfs_v3/calibrated --device cuda
python -u -m w8sc4l3r router-train checkpoints/SmolLM2-135M --init-router lfs_v2/no_attn_skip --scope token --init-input-scale 0.90 --seq-len 128 --max-train-tokens 800000 --max-val-tokens 80000 --max-test-tokens 120000 --target-compute 0.88 --max-steps 160 --batch-size 8 --grad-accum 1 --lr 0.0002 --eval-every 40 --patience 5 --lfs-dir lfs_v3/token --device cuda
python -m benchmarks.router_v3
```

`--init-router` loads the saved architecture and weights. The optional `--scope` overrides its routing policy. Use `--resume` with a trusted training checkpoint and its original training settings to resume optimization. Keep the original checkpoint directory for best-step restoration. Evaluation uses the saved scope by default. Add `--use-cache` to `router-eval` for cache-enabled teacher-forced quality. During cached prefix decoding, the adapter reuses the position-zero decisions and host-side sparse flags and checks the KV position once per forward.

## Architecture

- **Shared bottleneck trunk** (`LayerNorm -> Linear(hidden_size, router_dim)`) + learned layer embeddings + per-layer heads predicting:
  - `G` contiguous MLP block gates + optional learned continuous scales in `(0, 2)` (initialized at `1.0`).
  - Optional MLP sublayer skip gate.
  - Optional Attention sublayer skip gate (automatically disabled whenever `use_cache=True` so KV-cache state stays valid and aligned).
- **Strict autoregressive causality**:
  - `routing_scope="token"`: position `t` is routed strictly from `hidden_states[:, t, :]`.
  - `routing_scope="prefix"`: restricted to `prefix_length=1` (`hidden_states[:, :1, :]`) so earlier tokens never see later suffix tokens. Cached incremental decoding persists the position-0 decisions across steps and resets automatically at sequence start (`past_key_values=None` / `cache_position[0] == 0`).
- **Execution modes**:
  - `dense_soft` / `dense_hard`: vectorized dense masking for training and ablation (executed FLOPs always reported as `1.0`).
  - `sparse_eval`: true conditional execution — skips calling `self_attn` / `mlp` completely when sublayer gates are off, and runs only active contiguous block views (`_BlockViews.forward_sparse` / `forward_sparse_per_token`) without executing inactive MLP blocks.
- **Separate accounting (modeled branch-work estimates, not hardware FLOP measurements)**:
  - `logical_*` reports true per-position gate sparsity: elementwise `mean(sublayer_mask * block_mask)`.
  - `executed_*` reports **modeled analytical branch-work estimates** from control-flow branches taken (`0.0` when skipped, `1.0` for unskipped attention, `len(active_union_blocks) / G` for unskipped MLP) — **not** profiler/cuBLAS hardware FLOP counts.
  - Model assumptions in `_estimate_layer_flops()`: equal-cost MLP blocks, simplified linear/attention cost terms (`2 * d * d_proj` + `2 * n_q * head_dim * seq_len`) using the call's `seq_len` (so during single-token incremental decode `seq_len=1` rather than the actual growing KV-cache length), and omitting LayerNorm/RMSNorm, activation, router, and LM-head FLOPs.

## Package Layout

- `model.py`: `RouterConfig`, `LayerDecision`, `WeightScaleRouter` (`save_pretrained` / `from_pretrained` via `safetensors`).
- `adapter.py`: `RoutedCausalLM`, `RoutingStats`, `attach_router` (with clean `detach()` restoration).
- `losses.py`: `RouterLossConfig`, `budget_weight_scale`, `compute_router_loss` (KD + LM CE + budget surrogate + diversity).
- `data.py`: `TokenBlockDataset`, `load_wikitext_splits`, `load_local_text_splits`.
- `trainer.py`: `TrainConfig`, `train_router` (atomic checkpoints with optimizer/scheduler/scaler/RNG/`batches_in_epoch`/`dataloader_epoch_gen_state` for exact mid-epoch resume, linear warmup + cosine decay, validation-loss-spike rollback, early stopping with `patience` and automatic best-checkpoint restore, `try/finally: routed.detach()`). Older checkpoints lacking `batches_in_epoch` / `dataloader_epoch_gen_state` still resume model/optimizer/scheduler/scaler/RNG state, but **cannot resume exact mid-epoch data order**.
- `evaluate.py`: `evaluate_router`, `benchmark_latency` (separating `prefill_only`, `incremental_decode_only`, `combined_prefill_plus_decode`, and `router_overhead`), `pareto_sweep`, `check_input_sensitivity`.

- `generic.py`: `inspect_model_compatibility` (fail-closed class + structure check), `MlpBlockSpec`, `GenericBlockSpec`, `GenericRoutedModel` (opt-in model-agnostic adapter for explicit additive shape-preserving residual stacks).
- `profile_bench.py`: reproducible `torch.profiler` (`ProfilerActivity.CPU, with_flops=True`) + CUDA latency benchmark (`python -u -m w8sc4l3r.router.profile_bench`).

## Compatibility Matrix

`inspect_model_compatibility(model)` fails closed: it verifies exact Hugging Face class identity (`type(model) is expected_cls`), `config.architectures` (when present), and required layer/MLP submodule attributes instead of trusting `config.model_type` alone. Remote-code (`auto_map`) and spoofed models are rejected as `unsupported`.

| Architecture / Model | Status | Adapter | MLP Block Slicing | Whole-Block Skip | Test Coverage |
|---|---|---|---|---|---|
| `LlamaForCausalLM` (`llama`) | Built-in verified | `RoutedCausalLM` | Yes (SwiGLU) | Sublayer skip | Trained & benchmarked on `SmolLM2-135M`; unit-tested at 2L/16H MHA & 6L/32H GQA |
| `MistralForCausalLM` (`mistral`) | Built-in verified | `RoutedCausalLM` | Yes (SwiGLU) | Sublayer skip | Synthetic unit-tested at 4L/32H GQA (no full checkpoint trained) |
| `Qwen2ForCausalLM` (`qwen2`) | Built-in verified | `RoutedCausalLM` | Yes (SwiGLU) | Sublayer skip | Synthetic unit-tested at 4L/32H GQA (no full checkpoint trained) |
| `GPTNeoXForCausalLM` (`gpt_neox`) | Built-in verified | `RoutedCausalLM` | Yes (2-layer) | Sublayer skip | Synthetic unit-tested at 3L/16H parallel & sequential residual (no full checkpoint trained) |
| Custom additive residual models (2D/3D/4D) | Opt-in only | `GenericRoutedModel` | Yes with explicit `MlpBlockSpec` | Yes with `certify_skip_no_side_effects=True` (in both `"tensor"` and `"singleton_tuple"` modes) | Synthetic 3D causal residual MLP + 4D vision Conv block stack |
| `GPT2LMHeadModel` / other HF models | Opt-in spec required | None built-in | Not built-in | Only via explicit verified `GenericBlockSpec` | Registry status verified; rejected by `RoutedCausalLM` |
| `auto_map` / spoofed `config.model_type` | Unsupported (fail-closed) | Rejected | No | No | Rejected by both `inspect_model_compatibility` and `RoutedCausalLM` |

**`GenericBlockSpec` safety contract**:
- `output_mode="tensor"` (default) rejects any tuple return; `output_mode="singleton_tuple"` enforces `len(out) == 1` **unconditionally** (even if `cache_safe=True` — auxiliary outputs are never discarded).
- Whole-block skipping requires `certify_skip_no_side_effects=True` in **both** `output_mode="tensor"` and `output_mode="singleton_tuple"`. This is an **integrator assertion**, not automatic validation: because skipped layers are not executed, misdeclared outputs or side effects cannot be detected automatically on a skipped call.
- Cache-bearing calls (`use_cache=True`, `past_key_value`, `layer_past`, `output_attentions`) and positional extra args on whole-block skip are rejected when `cache_safe=False`.
- Duplicate/shared layer objects, non-additive `residual_mode`, and shape-changing layers are rejected.

## Quickstart (in `EPOCH` env)

```powershell
# Train (saves resumable checkpoints to lfs/checkpoints/ and best weights to lfs/best_router.safetensors)
python -u -m w8sc4l3r router-train checkpoints/SmolLM2-135M `
  --seq-len 128 --max-train-tokens 800000 --max-val-tokens 80000 --max-test-tokens 120000 `
  --num-mlp-blocks 8 --router-dim 64 --target-compute 0.65 `
  --max-steps 500 --batch-size 8 --grad-accum 2 --lr 2e-3 --eval-every 40 --patience 6 `
  --lfs-dir lfs --checkpoint-dir lfs/checkpoints --device cuda --out lfs/training_summary.json

# Evaluate on held-out wikitext-2-raw-v1 test split + latency benchmark + Pareto sweep
python -u -m w8sc4l3r router-eval checkpoints/SmolLM2-135M `
  --router-dir lfs --seq-len 128 --max-test-tokens 120000 --scope token --device cuda --out lfs/eval_report.json
```

All artifacts under `lfs/` and `checkpoints/` are gitignored.

### Plug-in Python API

```python
from w8sc4l3r.router import RoutedCausalLM, WeightScaleRouter

router = WeightScaleRouter.from_pretrained("lfs", device="cuda")
routed = RoutedCausalLM(base_model, router, mode="sparse_eval")
with routed:
    logits = routed(input_ids=ids, use_cache=False).logits
    stats = routed.last_stats.summary_dict()
# Exiting the context manager restores the untouched base model forwards.
```

## Measured Results (`SmolLM2-135M`, `wikitext-2-raw-v1`)

Trained on **NVIDIA GeForce RTX 4050 Laptop GPU** (`6.14 GiB`, `bf16` AMP, `EPOCH` env: `torch 2.7.1+cu118`, `transformers 4.46.1`, `safetensors 0.5.2`) in **325.6 s** (500 steps, effective batch 16 x 128 tokens, 800K train / 80K val / 120K held-out test tokens).

- **Router size**: `79,000` params (`0.059%` of `134,515,008` base params), `321,064` bytes in `lfs/best_router.safetensors`.
- **Best checkpoint**: step `360`, `val_loss = 1.4455`, `val_ppl = 37.38`, `val_kd = 0.4157`.
- **Validation-loss-spike fallback observed in training**: step `480` spiked to `val_loss = 1.6155` (`val_ppl = 44.17`); trainer rolled back to step `360`, reduced LR to `1.00e-04`, recovered to `1.5083` at step `500`, and saved step `360` to `lfs/best_router.safetensors`.
- **Training surrogate note**: the completed run (`task-175`, step `360` weights) used the earlier factorized `mean(sub) * mean(block)` STE budget surrogate. The codebase now uses the elementwise `(sub_ste * block_ste).mean()` surrogate and elementwise `logical_mlp_fraction` accounting; all token-scope `logical_*` figures below were regenerated with the corrected elementwise calculation.

### Held-out test quality — `use_cache=False` (attention skipping & scaling allowed; matches training)

Evaluated on full `wikitext-2-raw-v1:test` (`118,999` target tokens, `batch_size=1`, `seq_len=128`, `use_cache=False`). All FLOP columns below are **modeled branch-work estimates**, not hardware measurements.

| Scope | Base PPL | Routed PPL | KL vs base | Top-1 | Top-5 | Modeled Logical FLOPs | Modeled Executed FLOPs | Avg skipped (MLP / Attn / blocks of 240) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `token` (`sparse_eval`) | 41.78 | **40.48** | 0.2929 | 70.3% | 94.3% | 0.808 (MLP 0.784, Attn 0.875) | **1.000** | 0.0 / 0.0 / 0.0 |
| `prefix` (`k=1`, `sparse_eval`) | 41.78 | 1,625.35 | 3.6843 | 16.0% | 38.1% | 0.468 (MLP 0.414, Attn 0.618) | **0.468** | 16.03 / 11.45 / 140.7 |

### Matched cached / attention-forced quality — `use_cache=True` (`attn_skip_enabled=False`)

Unlike the uncached evaluation above, the cached latency decode forces attention ON at scale `1.0` for KV-cache correctness. Evaluated on the first 100 contiguous blocks of `wikitext-2-raw-v1:test` (`test[0:100]`, `12,700` target tokens, `batch_size=1`, `seq_len=128`, teacher-forced `use_cache=True`):

| Scope | Base PPL | Routed PPL | PPL Δ | KL vs base | Top-1 | Top-5 | Modeled Logical FLOPs | Modeled Executed FLOPs | Avg skipped (MLP / Attn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `token` (`sparse_eval`, `use_cache=True`) | 45.13 | 70.89 | +25.76 | 0.6195 | 59.0% | 87.1% | 0.843 (MLP 0.787) | 1.000 (Attn 1.000) | 0.0 / 0.0 |
| `prefix` (`k=1`, `sparse_eval`, `use_cache=True`) | 45.13 | 4,333.72 | +4,288.59 | 4.6511 | 9.1% | 24.1% | 0.570 (MLP 0.414) | 0.570 (Attn 1.000) | 16.04 / 0.0 |

*(For direct comparison on the same `test[0:100]` subset with `use_cache=False`, the `thr=0.50` Pareto row below gives `routed_ppl = 43.69`, `KL = 0.3090`, `top1 = 69.0%`. Because this router was trained with `enable_attn_skip=True` and learned attention scaling, forcing attention ON at `1.0` for KV caching introduces a clear quality penalty; cached-decode deployments should train with `--no-attn-skip`.)*

### Token-scope Pareto sweep (`test[0:100]`, `use_cache=False`, `batch_size=1`, `seq_len=128`, elementwise logical)

| Threshold | Base PPL | Routed PPL | KL vs base | Top-1 | Modeled Logical FLOPs (MLP) | Modeled Executed FLOPs |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 45.13 | 38.19 | 0.1455 | 78.3% | 0.972 (0.962) | 1.000 |
| 0.35 | 45.13 | 39.20 | 0.1615 | 77.4% | 0.937 (0.918) | 1.000 |
| 0.50 | 45.13 | 43.69 | 0.3090 | 69.0% | 0.804 (0.778) | 1.000 |
| 0.65 | 45.13 | 2,885,867.22 | 11.3150 | 0.3% | 0.105 (0.098) | 0.566 |
| 0.80 | 45.13 | 485,165,195.41 | 20.5102 | 0.0% | 0.069 (0.067) | 0.090 |

### End-to-end idle-GPU latency (8 held-out `wikitext-2-raw-v1:test` prompts, `seq_len=128`, `decode_steps=32`, CUDA synchronized)

| Metric | Scope | Base median | Routed `sparse_eval` median | Speed ratio vs base | Modeled Executed FLOPs |
|---|---|---:|---:|---:|---:|
| `prefill_only` (`use_cache=False`) | `token` | 25.58 ms | 73.68 ms (`dense_hard`: 70.06 ms) | **0.35x** | 1.000 (logical 0.790) |
| `incremental_decode_only` (`use_cache=True`, 32 steps/prompt; stats avg over 8×32=256 steps) | `token` | 901.83 ms (28.18 ms/tok) | 2,262.31 ms (70.70 ms/tok) | **0.40x** | 0.800 (MLP 0.733, Attn 1.000) |
| `combined_prefill_plus_decode` (`use_cache=True`) | `token` | 759.58 ms | 2,123.43 ms | **0.36x** | — |
| `prefill_only` (`use_cache=False`) | `prefix` | 22.11 ms | 48.00 ms (`dense_hard`: 52.77 ms) | **0.46x** | 0.473 (MLP 0.421, Attn 0.617) |
| `incremental_decode_only` (`use_cache=True`, 32 steps/prompt; stats avg over 8×32=256 steps) | `prefix` | 744.86 ms (23.28 ms/tok) | 1,434.90 ms (44.84 ms/tok) | **0.52x** | 0.565 (MLP 0.420, Attn 1.000) |
| `combined_prefill_plus_decode` (`use_cache=True`) | `prefix` | 800.45 ms | 1,382.61 ms | **0.58x** | — |

- **Standalone router overhead** (30 eager Python layer calls): `10.3–11.0 ms` (**36–50%** of the entire 135M base model pass).
- **Input sensitivity** (5 diverse prompts — logic, code, Hindi, factual, arithmetic): mean pairwise L1 gate difference `0.0222`, max `0.0423`; the arithmetic prompt skipped 2 MLP sublayers (`executed_flops = 0.928`) while the other 4 kept `1.000`.

### Reproducible `torch.profiler` FLOPs vs Modeled Estimates (`python -u -m w8sc4l3r.router.profile_bench`)

Settings: `checkpoints/SmolLM2-135M`, `lfs/best_router.safetensors`, `wikitext-2-raw-v1:test[0:batch_size]`, `seq_len=128`, `use_cache=False`, `bf16` AMP, `warmup=10`, `repeats=25`, `seed=42`, RTX 4050 Laptop GPU (`torch 2.7.1+cu118`, `transformers 4.46.1`, `CUDA 11.8`). Saved to `lfs/compat_benchmark.json`.

**Profiler scope note**: CUPTI GPU hardware counters were unavailable on this host (`CUPTI_ERROR_INVALID_DEVICE`), so FLOPs come from `torch.profiler(ProfilerActivity.CPU, with_flops=True)` (CPU-dispatched operator FLOPs, not hardware counters).

| Config | Base prof FLOPs | Sparse prof FLOPs | Prof saved | Router prof FLOPs | Modeled exec estimate | Base / Dense-hard / Sparse median | Speed ratio | Base / Sparse tok/s | Router time |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| `bs1_token` | 34.451 G | 34.734 G | -0.8% | 0.79% | 1.000 (logical 0.798) | 25.81 / 59.52 / 76.63 ms | **0.34x** | 4,959 / 1,670 | 13.23 ms |
| `bs1_prefix` | 34.451 G | 18.308 G | **46.9%** | 0.01% | 0.410 (18 MLP, 12 Attn, 158/240 blk skipped) | 25.98 / 62.89 / 66.55 ms | **0.39x** | 4,926 / 1,923 | 12.02 ms |
| `bs4_prefix` | 137.802 G | 84.004 G | **39.0%** | 0.01% | 0.508 (15 MLP, 11 Attn, 129/240 blk skipped) | 26.83 / 74.27 / 59.04 ms | **0.45x** | 19,085 / 8,672 | 13.67 ms |

- In `bs1_token`, modeled `1.000` matches profiler `1.008` (base + `0.79%` router FLOPs).
- In `bs1_prefix` / `bs4_prefix`, router FLOPs are only `0.01%` of base, and `sparse_eval` skips **39–47%** of CPU-dispatched operator FLOPs. The gap vs modeled estimates (`0.410` vs `0.531` for `bs1_prefix`) comes from unmodeled fixed ops (LM head `49,152 × 576`, norms, activations, attention ops).
- At `bs4_prefix`, `sparse_eval` (`59.04 ms`) beats `dense_hard` (`74.27 ms`) by **15.2 ms**, confirming real skipped compute, yet remains **0.45x** vs the untouched dense baseline (`26.83 ms`) because 30 eager-Python router dispatches + host syncs take `13.67 ms` (`50.9%` of base wall time).

### Before/After Optimization & Matched `--no-attn-skip` Follow-Up (`lfs_v2/`, original `lfs/` preserved)

All original `lfs/` artifacts were preserved untouched. Optimizations applied: packed single-transfer sparse flag unpacking (`_unpack_sparse_flags`), zero-overhead forced-layer fast path when `collect_stats=False`, non-contiguous `torch.cat` active-block fusion, optional `bf16` router eval copy (never mutating caller weights/dtype), disabling per-layer `.item()` stats stalls inside timed loops, transactional `attach()` rollback, pre-positioned device validation with alias normalization and per-target `bf16` detection, and forward-mode AD STE preservation under `torch.no_grad()`.

**Controlled latency ablation on the original `lfs/best_router.safetensors` (`seq_len=128`, `use_cache=False`, `bf16` AMP, `warmup=10`, `repeats=25`, RTX 4050; CPU-dispatched profiler FLOPs — CUPTI unavailable):**

| Config | Original `lfs/compat_benchmark.json` (`fp32`, `stats=True`, old adapter) | `fp32`, `stats=True`, opt adapter (`lfs_v2/ablation_fp32_stats.json`) | `fp32`, `stats=False`, opt adapter (`lfs_v2/ablation_fp32_fast.json`) | `bf16`, `stats=False`, opt adapter (`lfs_v2/compat_benchmark_v2.json`) | Base median (v2) | Speed ratio vs base (v2) |
|---|---:|---:|---:|---:|---:|---:|
| `bs1_token` sparse | 76.63 ms | 79.36 ms | 55.24 ms | **51.14 ms** | 25.53 ms | **0.50x** |
| `bs1_prefix` sparse | 66.55 ms | 62.54 ms | 42.17 ms | **38.53 ms** | 26.88 ms | **0.70x** (beats `dense_hard` 49.76 ms) |
| `bs4_prefix` sparse | 59.04 ms | 67.83 ms | 46.05 ms | **42.91 ms** | 26.35 ms | **0.61x** (beats `dense_hard` 50.55 ms) |

*(Note: removing per-layer `.item()` stats collection in timed loops accounts for ~20–24 ms; matching router dtype to `bf16` accounts for ~3.1–4.1 ms; the remaining ~12.5 ms gap vs base on `bs1_prefix` matches `router_only` eager Python dispatch.)*

**Optimized `benchmark_latency` on `lfs/best_router.safetensors` (8 prompts, `seq_len=128`, `decode_steps=32`):**
*(Greedy incremental decode starts from matched prompts, and each model chooses its own argmax tokens step-by-step, so generated trajectories can diverge.)*

| Metric | Scope | Before (`fp32`, `stats=True`) | After (`bf16` copy, `stats=False`, opt adapter) | Ratio vs base (after) |
|---|---|---:|---:|---:|
| `prefill_only` (`use_cache=False`) | `prefix` | 48.00 ms (`0.46x`) | **40.38 ms** | **0.65x** |
| `incremental_decode_only` (`use_cache=True`, 32 steps/prompt) | `prefix` | 1,434.90 ms (`0.52x`) | **1,051.55 ms** | **0.89x** |
| `prefill_only` (`use_cache=False`) | `token` | 73.68 ms (`0.35x`) | **48.78 ms** | **0.48x** |
| `incremental_decode_only` (`use_cache=True`, 32 steps/prompt) | `token` | 2,262.31 ms (`0.40x`) | **1,606.51 ms** | **0.56x** |

**Router dtype check (`fp32` vs `bf16` on `lfs/best_router.safetensors`, `test[0:100]`, `use_cache=False`):**
- `token`: `fp32` PPL `43.69` vs `bf16` PPL `43.73`; layer-level execution summary tuple agreement = `3,000 / 3,000 (100.00%)`.
- `prefix` (`k=1`): `fp32` PPL `1,685.50` vs `bf16` PPL `1,688.04`; layer-level execution summary tuple agreement = `2,973 / 3,000 (99.10%)`.
*(Agreement compares layer-level `(mlp_skipped_in_sparse, attn_skipped_in_sparse, active_mlp_blocks_list)` summary tuples, not every elementwise per-token gate.)*

**Matched `--no-attn-skip` + elementwise STE surrogate training (`lfs_v2/no_attn_skip/`, 500 steps, 328 s, best step `400`, includes `batches_in_epoch` & `dataloader_epoch_gen_state`):**
*(Full-sequence teacher-forced `use_cache=True` quality below is distinct from autoregressive incremental decoding quality.)*

| Checkpoint | Scope | Mode | Base PPL | Routed PPL | KL vs base | Top-1 | Top-5 | Modeled Exec FLOPs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `lfs/` (orig, `attn_skip=True`) | `token` | `use_cache=True` | 45.13 | 70.89 | 0.6195 | 59.0% | 87.1% | 1.000 |
| `lfs_v2/no_attn_skip/` | `token` | `use_cache=True` | 45.13 | **46.78** | 0.3909 | 64.7% | 92.1% | 1.000 (logical 0.823) |
| `lfs_v2/no_attn_skip/` | `token` | `use_cache=False` | 45.13 | **46.78** | 0.3909 | 64.7% | 92.1% | 1.000 (logical 0.823) |
| `lfs_v2/no_attn_skip/` | `prefix` (`k=1`) | `use_cache=True` | 45.13 | **1,366.13** | 3.4655 | 15.6% | 38.0% | 0.591 (11.01 MLP skipped) |

- Spike rollback fired three times during `lfs_v2/no_attn_skip/` training (step `120` spiked to `val_loss=7.0830`, recovered to `1.8888` at step `400`).
- `lfs_v2/no_attn_skip/` profiler FLOPs (`lfs_v2/no_attn_skip/compat_benchmark.json`): `bs1_token` `34.731G` (`-0.8%`), `bs1_prefix` `23.070G` (**`33.0%` saved**, `0.55x` latency), `bs4_prefix` `93.310G` (**`32.3%` saved**, `0.47x` latency).
- `prefix` (`k=1`) PPL remains **severely degraded** (`1,366.13` vs `45.13` base) with a router trained in `token` scope (the cause has not been isolated); this prototype is **not production-ready** for quality-critical `prefix`-scope deployment or latency-critical small-model inference.

## Limitations of the original runs

1. **No wall-clock speedup on `SmolLM2-135M` in eager PyTorch** (`0.35x–0.58x` vs base) even when skipping `20–53%` of modeled branch work. Launching 30 uncompiled Python router calls plus `.item()` host-device synchronizations and block-loop `F.linear` launches dominates a tiny 135M model (`router_overhead ≈ 10.3–11.0 ms` vs `22–28 ms` base). `sparse_eval` (`48.0 ms`) runs faster than `dense_hard` (`52.8 ms`) in `prefix` prefill, confirming branches are actually skipped, but neither beats the untouched dense baseline here.
2. **Train/inference mismatch under KV caching (`use_cache=True`)**: the saved `task-175` checkpoint was trained with `enable_attn_skip=True` and learned attention scaling under `use_cache=False`. Forcing attention ON at scale `1.0` for KV-cache correctness increases `test[0:100]` `token`-scope PPL from `43.69` to `70.89` (`base = 45.13`) and `prefix`-scope PPL to `4,333.72`. Cached-decode deployments should train with `--no-attn-skip`.
3. **Multi-token `token`-scope union execution**: across a 128-token prompt, the union of active blocks/sublayers covers every layer (modeled `executed_flops = 1.000` despite `logical_flops = 0.808`). Executed skipping in `token` scope appears during single-token incremental decode (modeled `0.800`, 6.38 MLP sublayers & 63.96/240 blocks skipped on average).
4. **Training/inference scope mismatch for `prefix` (`k=1`)**: the router was trained in `token` scope, so evaluating it in `prefix` (`k=1`) scope degrades PPL sharply (`41.78 -> 1,625.35` uncached, `45.13 -> 4,333.72` cached) because position 0 alone cannot represent the rest of a 128-token sequence.
5. **Sharp threshold cliff**: moving `threshold` from `0.50` to `0.65` collapses perplexity because gate probabilities cluster tightly between `0.40` and `0.65`.
6. **Legacy checkpoint loader state**: `lfs/checkpoints/best.pt` and `latest.pt` from `task-175` predate `batches_in_epoch` / `dataloader_epoch_gen_state` tracking, so resuming them restores model/optimizer/scheduler/scaler/RNG state but **not** exact mid-epoch data order.
7. **Architecture & measurement scope**: trained and benchmarked end-to-end only on `SmolLM2-135M` (`LlamaForCausalLM`). `Mistral`, `Qwen2`, `GPTNeoX` (parallel/sequential), and opt-in `GenericRoutedModel` (3D residual MLP & 4D vision Conv) are verified by synthetic unit tests only. Arbitrary architectures are **not** universally supported. Modeled FLOP figures are branch-work estimates (equal-cost MLP blocks, call `seq_len` instead of KV-cache length during incremental decode, omitting norms/activations/router/LM-head), and profiler FLOPs reflect CPU-dispatched PyTorch ops (`CUPTI` unavailable on this host), not GPU hardware counters.
