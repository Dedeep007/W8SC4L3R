"""Pluggable intermediary adapter attaching WeightScaleRouter to causal LMs.

Supports Hugging Face ``LlamaForCausalLM`` and ``GPTNeoXForCausalLM`` without
mutating frozen base weights. Restores the exact original layer forwards on
``detach()``.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .model import LayerDecision, RouterConfig, WeightScaleRouter


SUPPORTED_MODEL_TYPES = ("llama", "mistral", "qwen2", "gpt_neox")
_LLAMA_STYLE_TYPES = ("llama", "mistral", "qwen2")


@dataclass
class LayerStats:
    layer_idx: int
    forced: bool
    mlp_sublayer_prob: float
    mlp_sublayer_active: float
    mlp_block_prob: float
    mlp_block_active: float
    attn_sublayer_prob: Optional[float]
    attn_sublayer_active: Optional[float]
    mlp_skipped_in_sparse: bool = False
    attn_skipped_in_sparse: bool = False
    active_mlp_blocks_list: Optional[List[int]] = None
    logical_mlp_fraction: float = 1.0
    logical_attn_fraction: float = 1.0
    logical_flops_fraction: float = 1.0
    executed_mlp_fraction: float = 1.0
    executed_attn_fraction: float = 1.0
    executed_flops_fraction: float = 1.0
    active_flops_fraction: float = 1.0


@dataclass
class RoutingStats:
    """Per-forward compute and routing summary.

    Keeps *logical* gate sparsity (mean per-position mask rates) strictly separate
    from *executed* work (actual matmul/sublayer branches taken during forward).
    In dense modes (``dense_soft`` / ``dense_hard``), executed fractions are always
    ``1.0`` because dense operations are masked rather than skipped.
    """

    mode: str
    soft_compute_fraction: Optional[torch.Tensor] = None
    hard_compute_fraction: float = 1.0
    logical_mlp_fraction: float = 1.0
    logical_attn_fraction: float = 1.0
    logical_flops_fraction: float = 1.0
    executed_mlp_fraction: float = 1.0
    executed_attn_fraction: float = 1.0
    executed_flops_fraction: float = 1.0
    active_mlp_fraction: float = 1.0
    active_attn_fraction: float = 1.0
    active_flops_fraction: float = 1.0
    mlp_blocks_skipped: int = 0
    mlp_blocks_total: int = 0
    mlp_sublayers_skipped: int = 0
    attn_sublayers_skipped: int = 0
    layers: List[LayerStats] = field(default_factory=list)
    # Kept during training for diversity / anti-collapse regularization.
    _prob_samples: List[torch.Tensor] = field(default_factory=list, repr=False)

    def summary_dict(self) -> Dict:
        return {
            "mode": self.mode,
            "logical_mlp_fraction": self.logical_mlp_fraction,
            "logical_attn_fraction": self.logical_attn_fraction,
            "logical_flops_fraction": self.logical_flops_fraction,
            "logical_flops_saved_fraction": 1.0 - self.logical_flops_fraction,
            "executed_mlp_fraction": self.executed_mlp_fraction,
            "executed_attn_fraction": self.executed_attn_fraction,
            "executed_flops_fraction": self.executed_flops_fraction,
            "executed_flops_saved_fraction": 1.0 - self.executed_flops_fraction,
            "active_mlp_fraction": self.active_mlp_fraction,
            "active_attn_fraction": self.active_attn_fraction,
            "active_flops_fraction": self.active_flops_fraction,
            "flops_saved_fraction": 1.0 - self.active_flops_fraction,
            "mlp_blocks_skipped": self.mlp_blocks_skipped,
            "mlp_blocks_total": self.mlp_blocks_total,
            "mlp_sublayers_skipped": self.mlp_sublayers_skipped,
            "attn_sublayers_skipped": self.attn_sublayers_skipped,
        }


def _estimate_layer_flops(base_config, seq_len: int) -> Tuple[float, float]:
    """Estimate per-token relative FLOPs of (attention, mlp) for one layer.

    Uses standard transformer linear projection + quadratic attention term so
    the compute-budget loss weights MLP vs Attention proportionally to real work.
    """
    d = float(base_config.hidden_size)
    d_ff = float(base_config.intermediate_size)
    model_type = getattr(base_config, "model_type", "llama")
    if model_type in _LLAMA_STYLE_TYPES:
        n_q = float(base_config.num_attention_heads)
        n_kv = float(getattr(base_config, "num_key_value_heads", n_q))
        head_dim = float(getattr(base_config, "head_dim", d / n_q))
        # Q + O + K + V projections + approximate QK^T / AV term.
        attn_flops = 2.0 * d * (2.0 * n_q * head_dim + 2.0 * n_kv * head_dim) + 2.0 * n_q * head_dim * max(1, seq_len)
        # SwiGLU: gate_proj, up_proj, down_proj (3 matmuls).
        mlp_flops = 3.0 * 2.0 * d * d_ff
    else:
        # GPTNeoX: fused QKV + O projections + QK^T / AV.
        attn_flops = 4.0 * 2.0 * d * d + 2.0 * d * max(1, seq_len)
        # Standard 2-layer MLP: h->4h, 4h->h.
        mlp_flops = 2.0 * 2.0 * d * d_ff
    return attn_flops, mlp_flops


def _expand_block_gates(gates: torch.Tensor, block_size: int) -> torch.Tensor:
    """Expand (..., G) block gates into (..., G * block_size) channel gates."""
    return gates.repeat_interleave(block_size, dim=-1)


def _contiguous_span(indices: List[int]) -> Optional[Tuple[int, int]]:
    if not indices:
        return None
    if indices[-1] - indices[0] == len(indices) - 1:
        return indices[0], indices[-1] + 1
    return None


def _unpack_sparse_flags(decision: LayerDecision) -> Tuple[bool, bool, List[int]]:
    """Pack attn/mlp/block active flags into ONE small device->host transfer.

    Replaces up to three separate ``.any().item()`` / ``.nonzero().tolist()``
    host synchronizations per layer with a single tiny boolean vector transfer.
    """
    attn_on = (
        decision.attn_sublayer_mask.any().view(1)
        if decision.attn_sublayer_mask is not None
        else decision.mlp_sublayer_mask.new_ones(1)
    )
    mlp_on = decision.mlp_sublayer_mask.any().view(1)
    if decision.mlp_block_mask.dim() > 1:
        reduce_dims = tuple(range(decision.mlp_block_mask.dim() - 1))
        block_union = decision.mlp_block_mask.any(dim=reduce_dims)
    else:
        block_union = decision.mlp_block_mask
    packed = torch.cat([attn_on, mlp_on, block_union.to(dtype=attn_on.dtype)], dim=0)
    flags = packed.bool().tolist()
    attn_keep = bool(flags[0])
    mlp_keep = bool(flags[1])
    active_blocks = [i for i, on in enumerate(flags[2:]) if on] if mlp_keep else []
    return attn_keep, mlp_keep and bool(active_blocks), active_blocks


class _BlockViews:
    """Zero-copy contiguous weight slices per MLP block for real sparse execution."""

    def __init__(self, model_type: str, mlp_module, num_blocks: int, block_size: int):
        self.model_type = model_type
        self.num_blocks = num_blocks
        self.block_size = block_size
        if model_type in _LLAMA_STYLE_TYPES:
            self.gate_w = mlp_module.gate_proj.weight
            self.up_w = mlp_module.up_proj.weight
            self.down_w = mlp_module.down_proj.weight
            self.act_fn = mlp_module.act_fn
            self.gate_blocks = [self.gate_w[i * block_size : (i + 1) * block_size] for i in range(num_blocks)]
            self.up_blocks = [self.up_w[i * block_size : (i + 1) * block_size] for i in range(num_blocks)]
            self.down_blocks = [self.down_w[:, i * block_size : (i + 1) * block_size] for i in range(num_blocks)]
        else:
            self.h_to_4h_w = mlp_module.dense_h_to_4h.weight
            self.h_to_4h_b = mlp_module.dense_h_to_4h.bias
            self.h_from_4h_w = mlp_module.dense_4h_to_h.weight
            self.h_from_4h_b = mlp_module.dense_4h_to_h.bias
            self.act_fn = mlp_module.act
            self.in_w_blocks = [self.h_to_4h_w[i * block_size : (i + 1) * block_size] for i in range(num_blocks)]
            self.in_b_blocks = [
                self.h_to_4h_b[i * block_size : (i + 1) * block_size] if self.h_to_4h_b is not None else None
                for i in range(num_blocks)
            ]
            self.out_w_blocks = [self.h_from_4h_w[:, i * block_size : (i + 1) * block_size] for i in range(num_blocks)]

    def forward_sparse(
        self,
        x: torch.Tensor,
        active_indices: List[int],
        scales: torch.Tensor,
    ) -> torch.Tensor:
        """Execute only the active MLP blocks without running inactive weights.

        Args:
            x: Input tensor ``(batch, seq_len, hidden_size)``.
            active_indices: Sorted list of active block IDs in ``[0, G)``.
            scales: 1D tensor of length ``G`` with scaling weights for active blocks.
        """
        if not active_indices:
            return torch.zeros_like(x)

        bs = self.block_size
        span = _contiguous_span(active_indices)
        x_dtype = x.dtype
        scale_list = scales.to(dtype=x_dtype)

        if self.model_type in _LLAMA_STYLE_TYPES:
            if span is not None:
                start, end = span
                r0, r1 = start * bs, end * bs
                g = F.linear(x, self.gate_w[r0:r1])
                u = F.linear(x, self.up_w[r0:r1])
                act = self.act_fn(g) * u
                chan_scales = scale_list[start:end].repeat_interleave(bs)
                act = act * chan_scales
                return F.linear(act, self.down_w[:, r0:r1])

            gate_w = torch.cat([self.gate_blocks[i] for i in active_indices], dim=0)
            up_w = torch.cat([self.up_blocks[i] for i in active_indices], dim=0)
            down_w = torch.cat([self.down_blocks[i] for i in active_indices], dim=1)
            act = self.act_fn(F.linear(x, gate_w)) * F.linear(x, up_w)
            idx_t = torch.tensor(active_indices, device=x.device, dtype=torch.long)
            chan_scales = scale_list.index_select(0, idx_t).repeat_interleave(bs)
            return F.linear(act * chan_scales, down_w)

        # GPTNeoX two-layer MLP
        if span is not None:
            start, end = span
            r0, r1 = start * bs, end * bs
            bias_slice = self.h_to_4h_b[r0:r1] if self.h_to_4h_b is not None else None
            h = self.act_fn(F.linear(x, self.h_to_4h_w[r0:r1], bias_slice))
            chan_scales = scale_list[start:end].repeat_interleave(bs)
            h = h * chan_scales
            return F.linear(h, self.h_from_4h_w[:, r0:r1], self.h_from_4h_b)

        in_w = torch.cat([self.in_w_blocks[i] for i in active_indices], dim=0)
        in_b = (
            torch.cat([self.in_b_blocks[i] for i in active_indices], dim=0)
            if self.h_to_4h_b is not None
            else None
        )
        out_w = torch.cat([self.out_w_blocks[i] for i in active_indices], dim=1)
        h = self.act_fn(F.linear(x, in_w, in_b))
        idx_t = torch.tensor(active_indices, device=x.device, dtype=torch.long)
        chan_scales = scale_list.index_select(0, idx_t).repeat_interleave(bs)
        return F.linear(h * chan_scales, out_w, self.h_from_4h_b)

    def forward_sparse_per_token(
        self,
        x: torch.Tensor,
        active_indices: List[int],
        block_gates: torch.Tensor,
    ) -> torch.Tensor:
        """Execute only the union of active MLP blocks while preserving per-token gates.

        Inactive blocks are never evaluated. Active block outputs are scaled by each
        position's own causal gate ``block_gates[:, t, idx]`` so zero future token
        information leaks into earlier positions.
        """
        if not active_indices:
            return torch.zeros_like(x)
        x_dtype = x.dtype
        gates = block_gates.to(dtype=x_dtype)
        out = None
        if self.model_type in _LLAMA_STYLE_TYPES:
            for idx in active_indices:
                g = F.linear(x, self.gate_blocks[idx])
                u = F.linear(x, self.up_blocks[idx])
                act = (self.act_fn(g) * u) * gates[..., idx : idx + 1]
                part = F.linear(act, self.down_blocks[idx])
                out = part if out is None else out + part
            return out

        for idx in active_indices:
            h = self.act_fn(F.linear(x, self.in_w_blocks[idx], self.in_b_blocks[idx]))
            h = h * gates[..., idx : idx + 1]
            part = F.linear(h, self.out_w_blocks[idx], None)
            out = part if out is None else out + part
        if self.h_from_4h_b is not None:
            out = out + self.h_from_4h_b
        return out

    def forward_dense_gated(
        self,
        x: torch.Tensor,
        block_gates: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized batched MLP forward multiplying intermediate blocks by gates."""
        chan_gates = _expand_block_gates(block_gates, self.block_size).to(dtype=x.dtype)
        if self.model_type in _LLAMA_STYLE_TYPES:
            act = self.act_fn(F.linear(x, self.gate_w)) * F.linear(x, self.up_w)
            return F.linear(act * chan_gates, self.down_w)
        h = self.act_fn(F.linear(x, self.h_to_4h_w, self.h_to_4h_b))
        return F.linear(h * chan_gates, self.h_from_4h_w, self.h_from_4h_b)


class RoutedCausalLM:
    """Non-destructive intermediary attaching a WeightScaleRouter to a frozen LM.

    Supports four execution modes:
      - ``"dense_soft"``: differentiable masked/soft gating for training.
      - ``"dense_hard"``: hard threshold mask applied via dense multiplication.
      - ``"sparse_eval"``: real structured conditional execution that skips
        inactive sublayers completely and executes only active MLP weight blocks.
      - ``"hybrid_eval"``: dense hard gates for multi-token token routing,
        sparse dispatch for prefix routing and single-token calls.
    """

    def __init__(
        self,
        base_model,
        router: WeightScaleRouter,
        *,
        mode: str = "dense_soft",
        freeze_base: bool = True,
    ):
        self.model_type = getattr(base_model.config, "model_type", None) if hasattr(base_model, "config") else None
        if self.model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(
                f"Unsupported model_type {self.model_type!r}. Expected one of {SUPPORTED_MODEL_TYPES}."
            )
        from .generic import _verify_builtin_structure

        structure_error = _verify_builtin_structure(base_model, self.model_type)
        if structure_error is not None:
            raise ValueError(
                f"Refusing to attach RoutedCausalLM (fail-closed): {structure_error}"
            )
        if any(getattr(p, "quant_state", None) is not None for p in base_model.parameters()):
            raise ValueError("Packed weights cannot be sliced by RoutedCausalLM. Use V4 whole-MLP routing.")
        if base_model.config.hidden_size != router.config.hidden_size:
            raise ValueError("Router hidden_size does not match base model hidden_size.")
        if base_model.config.num_hidden_layers != router.config.num_layers:
            raise ValueError("Router num_layers does not match base model num_hidden_layers.")
        if base_model.config.intermediate_size != router.config.intermediate_size:
            raise ValueError("Router intermediate_size does not match base model intermediate_size.")
        self.base_model = base_model
        self.router = router
        self.set_mode(mode)
        self.attached = False

        # Runtime routing hyperparameters updated by trainer during curriculum.
        self.hard_ratio: float = 1.0
        self.threshold: Optional[float] = None
        self.temperature: Optional[float] = None
        self.noise_std: float = 0.0
        self.scope: Optional[str] = None
        self.prefix_length: Optional[int] = None
        self.collect_stats: bool = True
        self.last_stats: Optional[RoutingStats] = None
        # Persisted per-layer decisions computed at position 0 for cached prefix decode.
        self._prefix_decisions: Dict[int, LayerDecision] = {}
        self._prefix_flags: Dict[int, Tuple[bool, bool, List[int]]] = {}
        self._prefix_start: Optional[bool] = None

        if freeze_base:
            for param in self.base_model.parameters():
                param.requires_grad_(False)

        self._layers = self._get_decoder_layers()
        self._original_forwards = {}
        self._block_views = [
            _BlockViews(
                self.model_type,
                layer.mlp,
                router.config.num_mlp_blocks,
                router.config.block_size,
            )
            for layer in self._layers
        ]
        self._current_stats: Optional[RoutingStats] = None
        self._current_seq_len: int = 1
        self._current_soft_numerator: Optional[torch.Tensor] = None
        self._current_total_flops: float = 0.0
        self._current_logical_active_flops: float = 0.0
        self._current_logical_mlp_flops_active: float = 0.0
        self._current_logical_attn_flops_active: float = 0.0
        self._current_executed_active_flops: float = 0.0
        self._current_executed_mlp_flops_active: float = 0.0
        self._current_executed_attn_flops_active: float = 0.0
        self._current_mlp_flops_total: float = 0.0
        self._current_attn_flops_total: float = 0.0
        self._last_layer_idx = len(self._layers) - 1

    def _get_decoder_layers(self):
        if self.model_type in _LLAMA_STYLE_TYPES:
            return self.base_model.model.layers
        return self.base_model.gpt_neox.layers

    def set_mode(self, mode: str) -> None:
        if mode not in ("dense_soft", "dense_hard", "sparse_eval", "hybrid_eval"):
            raise ValueError(f"Unknown mode {mode!r}.")
        self.mode = mode

    def set_schedule_state(
        self,
        *,
        hard_ratio: Optional[float] = None,
        temperature: Optional[float] = None,
        threshold: Optional[float] = None,
        noise_std: Optional[float] = None,
        scope: Optional[str] = None,
        prefix_length: Optional[int] = None,
    ) -> None:
        if hard_ratio is not None:
            self.hard_ratio = hard_ratio
        if temperature is not None:
            self.temperature = temperature
        if threshold is not None:
            self.threshold = threshold
        if noise_std is not None:
            self.noise_std = noise_std
        if scope is not None:
            if scope not in ("token", "prefix"):
                raise ValueError(f"Unknown scope {scope!r}. Expected 'token' or 'prefix'.")
            self.scope = scope
        if prefix_length is not None:
            if prefix_length != 1:
                raise ValueError(
                    "prefix_length must be 1 for strict autoregressive causality."
                )
            self.prefix_length = prefix_length

    def reset_prefix_cache(self) -> None:
        """Clear persisted position-0 prefix decisions."""
        self._prefix_decisions.clear()
        self._prefix_flags.clear()
        self._prefix_start = None

    def _sparse_flags(self, decision: LayerDecision) -> Tuple[bool, bool, List[int]]:
        # Only reuse host flags for the exact decision persisted by cached prefix routing.
        idx = decision.layer_idx
        if self._prefix_decisions.get(idx) is not decision:
            return _unpack_sparse_flags(decision)
        if idx not in self._prefix_flags:
            self._prefix_flags[idx] = _unpack_sparse_flags(decision)
        attn, mlp, blocks = self._prefix_flags[idx]
        return attn, mlp, blocks.copy() if self.collect_stats else blocks

    def _is_sequence_start(self, past_key_value, cache_position) -> bool:
        if cache_position is not None and cache_position.numel() > 0:
            return int(cache_position[0].item()) == 0
        if past_key_value is None:
            return True
        if hasattr(past_key_value, "get_seq_length"):
            return past_key_value.get_seq_length() == 0
        if isinstance(past_key_value, (tuple, list)) and len(past_key_value) > 0:
            return past_key_value[0].shape[-2] == 0
        return False

    def _get_decision(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        *,
        is_hard: bool,
        use_cache: bool,
        past_key_value,
        cache_position,
    ) -> LayerDecision:
        active_scope = self.scope or self.router.config.routing_scope
        allow_attn_skip = not bool(use_cache)
        if active_scope == "prefix":
            # The cache position is shared by all layers. Read it once per forward,
            # before the first attention layer mutates a dynamic KV cache.
            if use_cache and self._prefix_start is None:
                self._prefix_start = self._is_sequence_start(past_key_value, cache_position)
            at_start = not use_cache or self._prefix_start
            if not at_start and use_cache and layer_idx in self._prefix_decisions:
                return self._prefix_decisions[layer_idx]
            if not at_start and use_cache and layer_idx not in self._prefix_decisions:
                raise ValueError(
                    "Cached prefix-scope decode requires starting from position 0 so "
                    "position-0 routing decisions can be persisted."
                )
            decision = self.router.forward_layer(
                layer_idx,
                hidden_states,
                hard=is_hard,
                hard_ratio=self.hard_ratio,
                threshold=self.threshold,
                temperature=self.temperature,
                noise_std=self.noise_std,
                scope=active_scope,
                prefix_length=1,
                allow_attn_skip=allow_attn_skip,
            )
            if use_cache:
                self._prefix_decisions[layer_idx] = decision
                self._prefix_flags.pop(layer_idx, None)
            return decision

        return self.router.forward_layer(
            layer_idx,
            hidden_states,
            hard=is_hard,
            hard_ratio=self.hard_ratio,
            threshold=self.threshold,
            temperature=self.temperature,
            noise_std=self.noise_std,
            scope=active_scope,
            allow_attn_skip=allow_attn_skip,
        )

    def _reset_stats(self, seq_len: int) -> None:
        # Decide from shape and policy only. Reading the current masks here
        # would reintroduce the device-to-host synchronization we want to avoid.
        self._execution_mode = self.mode
        if self.mode == "hybrid_eval":
            token = (self.scope or self.router.config.routing_scope) == "token"
            self._execution_mode = "dense_hard" if token and seq_len > 1 else "sparse_eval"
        self._prefix_start = None
        self._current_seq_len = seq_len
        self._current_soft_numerator = None
        self._current_total_flops = 0.0
        self._current_logical_active_flops = 0.0
        self._current_logical_mlp_flops_active = 0.0
        self._current_logical_attn_flops_active = 0.0
        self._current_executed_active_flops = 0.0
        self._current_executed_mlp_flops_active = 0.0
        self._current_executed_attn_flops_active = 0.0
        self._current_mlp_flops_total = 0.0
        self._current_attn_flops_total = 0.0
        self._current_stats = RoutingStats(mode=self._execution_mode) if self.collect_stats else None

    def _record_layer(
        self,
        layer_idx: int,
        decision: LayerDecision,
        attn_flops: float,
        mlp_flops: float,
        *,
        mlp_skipped_sparse: bool = False,
        attn_skipped_sparse: bool = False,
        active_blocks_list: Optional[List[int]] = None,
    ) -> None:
        if not self.collect_stats or self._current_stats is None:
            return
        # Straight-through hard compute *surrogate* for training: forward value
        # equals the mean per-position hard active fraction (elementwise product of
        # sublayer and block masks), NOT actual union-block executed FLOPs.
        def _ste(mask_t: torch.Tensor, prob_t: torch.Tensor) -> torch.Tensor:
            return (mask_t.to(prob_t.dtype) - prob_t).detach() + prob_t

        mlp_block_ste = _ste(decision.mlp_block_mask, decision.mlp_block_probs)
        mlp_sub_ste = _ste(decision.mlp_sublayer_mask, decision.mlp_sublayer_prob)
        attn_sub_ste = (
            _ste(decision.attn_sublayer_mask, decision.attn_sublayer_prob).mean()
            if (decision.attn_sublayer_prob is not None and decision.attn_sublayer_mask is not None)
            else torch.ones((), device=decision.mlp_block_probs.device, dtype=decision.mlp_block_probs.dtype)
        )
        soft_layer_cost = (
            attn_flops * attn_sub_ste
            + mlp_flops * (mlp_sub_ste * mlp_block_ste).mean()
        )
        mlp_block_mean_prob = decision.mlp_block_probs.mean()
        mlp_sub_mean_prob = decision.mlp_sublayer_prob.mean()
        attn_sub_mean_prob = (
            decision.attn_sublayer_prob.mean()
            if decision.attn_sublayer_prob is not None
            else torch.ones_like(mlp_sub_mean_prob)
        )
        self._current_soft_numerator = (
            soft_layer_cost
            if self._current_soft_numerator is None
            else self._current_soft_numerator + soft_layer_cost
        )

        # 1. True per-position logical gate sparsity (elementwise product before mean).
        mlp_sub_active = float(decision.mlp_sublayer_mask.mean().item())
        mlp_block_active = float(decision.mlp_block_mask.mean().item())
        attn_sub_active = (
            float(decision.attn_sublayer_mask.mean().item())
            if decision.attn_sublayer_mask is not None
            else 1.0
        )
        logical_mlp_frac = float((decision.mlp_sublayer_mask * decision.mlp_block_mask).mean().item())
        logical_attn_frac = attn_sub_active

        # 2. Exact executed work matching actual control-flow branches taken.
        num_blocks = self.router.config.num_mlp_blocks
        if self._execution_mode == "sparse_eval":
            executed_attn_frac = 0.0 if attn_skipped_sparse else 1.0
            if mlp_skipped_sparse:
                executed_mlp_frac = 0.0
            elif active_blocks_list is not None:
                # Full union-block fraction — never multiplied by mean sublayer mask.
                executed_mlp_frac = len(active_blocks_list) / float(num_blocks)
            else:
                executed_mlp_frac = 1.0
        else:
            # Dense modes mask outputs afterward; full dense sublayers still execute.
            executed_attn_frac = 1.0
            executed_mlp_frac = 1.0

        layer_total = attn_flops + mlp_flops
        layer_logical = attn_flops * logical_attn_frac + mlp_flops * logical_mlp_frac
        layer_executed = attn_flops * executed_attn_frac + mlp_flops * executed_mlp_frac

        self._current_total_flops += layer_total
        self._current_logical_active_flops += layer_logical
        self._current_logical_mlp_flops_active += mlp_flops * logical_mlp_frac
        self._current_logical_attn_flops_active += attn_flops * logical_attn_frac
        self._current_executed_active_flops += layer_executed
        self._current_executed_mlp_flops_active += mlp_flops * executed_mlp_frac
        self._current_executed_attn_flops_active += attn_flops * executed_attn_frac
        self._current_mlp_flops_total += mlp_flops
        self._current_attn_flops_total += attn_flops

        if not decision.forced:
            self._current_stats._prob_samples.append(decision.mlp_block_probs)
            if self._execution_mode == "sparse_eval":
                if attn_skipped_sparse:
                    self._current_stats.attn_sublayers_skipped += 1
                if mlp_skipped_sparse:
                    self._current_stats.mlp_sublayers_skipped += 1
                    skipped_blocks = num_blocks
                elif active_blocks_list is not None:
                    skipped_blocks = num_blocks - len(active_blocks_list)
                else:
                    skipped_blocks = 0
                self._current_stats.mlp_blocks_skipped += skipped_blocks
        self._current_stats.mlp_blocks_total += num_blocks

        self._current_stats.layers.append(
            LayerStats(
                layer_idx=layer_idx,
                forced=decision.forced,
                mlp_sublayer_prob=float(mlp_sub_mean_prob.item()),
                mlp_sublayer_active=mlp_sub_active,
                mlp_block_prob=float(mlp_block_mean_prob.item()),
                mlp_block_active=mlp_block_active,
                attn_sublayer_prob=float(attn_sub_mean_prob.item()) if decision.attn_sublayer_prob is not None else None,
                attn_sublayer_active=attn_sub_active if decision.attn_sublayer_mask is not None else None,
                mlp_skipped_in_sparse=mlp_skipped_sparse,
                attn_skipped_in_sparse=attn_skipped_sparse,
                active_mlp_blocks_list=active_blocks_list,
                logical_mlp_fraction=logical_mlp_frac,
                logical_attn_fraction=logical_attn_frac,
                logical_flops_fraction=layer_logical / layer_total if layer_total > 0 else 1.0,
                executed_mlp_fraction=executed_mlp_frac,
                executed_attn_fraction=executed_attn_frac,
                executed_flops_fraction=layer_executed / layer_total if layer_total > 0 else 1.0,
                active_flops_fraction=layer_executed / layer_total if layer_total > 0 else 1.0,
            )
        )

    def _finalize_stats(self) -> None:
        if not self.collect_stats or self._current_stats is None:
            return
        total = self._current_total_flops
        if total > 0:
            if self._current_soft_numerator is not None:
                self._current_stats.soft_compute_fraction = self._current_soft_numerator / total
            self._current_stats.logical_flops_fraction = self._current_logical_active_flops / total
            self._current_stats.executed_flops_fraction = self._current_executed_active_flops / total
            self._current_stats.hard_compute_fraction = self._current_logical_active_flops / total
            self._current_stats.active_flops_fraction = (
                self._current_stats.executed_flops_fraction
                if self._execution_mode == "sparse_eval"
                else self._current_stats.logical_flops_fraction
            )
        if self._current_mlp_flops_total > 0:
            self._current_stats.logical_mlp_fraction = self._current_logical_mlp_flops_active / self._current_mlp_flops_total
            self._current_stats.executed_mlp_fraction = self._current_executed_mlp_flops_active / self._current_mlp_flops_total
            self._current_stats.active_mlp_fraction = (
                self._current_stats.executed_mlp_fraction
                if self._execution_mode == "sparse_eval"
                else self._current_stats.logical_mlp_fraction
            )
        if self._current_attn_flops_total > 0:
            self._current_stats.logical_attn_fraction = self._current_logical_attn_flops_active / self._current_attn_flops_total
            self._current_stats.executed_attn_fraction = self._current_executed_attn_flops_active / self._current_attn_flops_total
            self._current_stats.active_attn_fraction = (
                self._current_stats.executed_attn_fraction
                if self._execution_mode == "sparse_eval"
                else self._current_stats.logical_attn_fraction
            )
        self.last_stats = self._current_stats

    def _make_llama_forward(self, layer_idx: int, layer):
        block_views = self._block_views[layer_idx]

        def routed_forward(
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value=None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **kwargs,
        ):
            if layer_idx == 0:
                self._reset_stats(hidden_states.size(1))

            # Zero-overhead fast path for forced layers when stats collection is off.
            if not self.collect_stats and self.router.is_forced_layer(layer_idx):
                if layer_idx == 0 and use_cache and (self.scope or self.router.config.routing_scope) == "prefix":
                    self._prefix_start = self._is_sequence_start(past_key_value, cache_position)
                return self._original_forwards[layer_idx](
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    **({} if self.model_type == "mistral" else {"position_embeddings": position_embeddings}),
                    **kwargs,
                )

            attn_flops, mlp_flops = _estimate_layer_flops(self.base_model.config, self._current_seq_len)
            is_sparse = self._execution_mode == "sparse_eval"
            is_hard = self._execution_mode != "dense_soft"
            decision = self._get_decision(
                layer_idx,
                hidden_states,
                is_hard=is_hard,
                use_cache=bool(use_cache),
                past_key_value=past_key_value,
                cache_position=cache_position,
            )

            attn_skipped = False
            mlp_skipped = False
            active_blocks_list: Optional[List[int]] = None
            self_attn_weights = None
            present_key_value = past_key_value

            if is_sparse and not decision.forced:
                attn_keep, mlp_keep, active_blocks_list = self._sparse_flags(decision)
            else:
                attn_keep = True
                mlp_keep = True

            # --- Attention sublayer ---
            residual = hidden_states
            if is_sparse and decision.attn_sublayer_mask is not None and not decision.forced and not attn_keep:
                attn_skipped = True
                hidden_states = residual
            else:
                normed = layer.input_layernorm(hidden_states)
                attn_kwargs = dict(
                    hidden_states=normed,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    **kwargs,
                )
                if self.model_type != "mistral":
                    attn_kwargs["position_embeddings"] = position_embeddings
                attn_out, self_attn_weights, present_key_value = layer.self_attn(**attn_kwargs)
                if decision.attn_sublayer_gate is not None and not decision.forced:
                    gate = decision.attn_sublayer_gate.to(dtype=attn_out.dtype)
                    attn_out = attn_out * gate
                hidden_states = residual + attn_out

            # --- MLP sublayer ---
            residual = hidden_states
            if is_sparse and not decision.forced:
                if not mlp_keep:
                    mlp_skipped = True
                    hidden_states = residual
                elif decision.mlp_block_mask.size(0) == 1 and decision.mlp_block_mask.size(1) == 1:
                    normed = layer.post_attention_layernorm(hidden_states)
                    block_scales = decision.mlp_block_gates[0, 0]
                    if len(active_blocks_list) == self.router.config.num_mlp_blocks:
                        mlp_out = block_views.forward_dense_gated(normed, decision.mlp_block_gates)
                    else:
                        mlp_out = block_views.forward_sparse(normed, active_blocks_list, block_scales)
                    mlp_gate = decision.mlp_sublayer_gate.to(dtype=mlp_out.dtype)
                    hidden_states = residual + mlp_out * mlp_gate
                else:
                    normed = layer.post_attention_layernorm(hidden_states)
                    if len(active_blocks_list) == self.router.config.num_mlp_blocks:
                        mlp_out = block_views.forward_dense_gated(normed, decision.mlp_block_gates)
                    else:
                        mlp_out = block_views.forward_sparse_per_token(
                            normed, active_blocks_list, decision.mlp_block_gates
                        )
                    mlp_gate = decision.mlp_sublayer_gate.to(dtype=mlp_out.dtype)
                    hidden_states = residual + mlp_out * mlp_gate
            else:
                normed = layer.post_attention_layernorm(hidden_states)
                if decision.forced:
                    mlp_out = layer.mlp(normed)
                else:
                    mlp_out = block_views.forward_dense_gated(normed, decision.mlp_block_gates)
                    mlp_out = mlp_out * decision.mlp_sublayer_gate.to(dtype=mlp_out.dtype)
                hidden_states = residual + mlp_out

            self._record_layer(
                layer_idx,
                decision,
                attn_flops,
                mlp_flops,
                mlp_skipped_sparse=mlp_skipped,
                attn_skipped_sparse=attn_skipped,
                active_blocks_list=active_blocks_list,
            )
            if layer_idx == self._last_layer_idx:
                self._finalize_stats()

            outputs = (hidden_states,)
            if output_attentions:
                outputs += (self_attn_weights,)
            if use_cache:
                outputs += (present_key_value,)
            return outputs

        return routed_forward

    def _make_gpt_neox_forward(self, layer_idx: int, layer):
        block_views = self._block_views[layer_idx]

        def routed_forward(
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            head_mask: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = False,
            layer_past=None,
            output_attentions: Optional[bool] = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        ):
            if layer_idx == 0:
                self._reset_stats(hidden_states.size(1))

            attn_flops, mlp_flops = _estimate_layer_flops(self.base_model.config, self._current_seq_len)
            is_sparse = self._execution_mode == "sparse_eval"
            is_hard = self._execution_mode != "dense_soft"
            decision = self._get_decision(
                layer_idx,
                hidden_states,
                is_hard=is_hard,
                use_cache=bool(use_cache),
                past_key_value=layer_past,
                cache_position=cache_position,
            )

            attn_skipped = False
            mlp_skipped = False
            active_blocks_list: Optional[List[int]] = None
            extra_outputs = ()

            if is_sparse and decision.attn_sublayer_mask is not None and not decision.forced and not bool(decision.attn_sublayer_mask.any().item()):
                attn_skipped = True
                attn_output = torch.zeros_like(hidden_states)
                if use_cache:
                    extra_outputs = (layer_past,)
            else:
                attention_layer_outputs = layer.attention(
                    layer.input_layernorm(hidden_states),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    layer_past=layer_past,
                    head_mask=head_mask,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                attn_output = layer.post_attention_dropout(attention_layer_outputs[0])
                extra_outputs = attention_layer_outputs[1:]
                if decision.attn_sublayer_gate is not None and not decision.forced:
                    attn_output = attn_output * decision.attn_sublayer_gate.to(dtype=attn_output.dtype)

            mlp_input_base = hidden_states if layer.use_parallel_residual else (attn_output + hidden_states)

            if is_sparse and not decision.forced and not bool(decision.mlp_sublayer_mask.any().item()):
                mlp_skipped = True
                active_blocks_list = []
                mlp_output = torch.zeros_like(hidden_states)
            elif is_sparse and not decision.forced and decision.mlp_block_mask.size(0) == 1 and decision.mlp_block_mask.size(1) == 1:
                mask_1d = decision.mlp_block_mask[0, 0]
                active_blocks_list = mask_1d.nonzero(as_tuple=False).squeeze(-1).tolist()
                if not active_blocks_list:
                    mlp_skipped = True
                    mlp_output = torch.zeros_like(hidden_states)
                else:
                    normed = layer.post_attention_layernorm(mlp_input_base)
                    if len(active_blocks_list) == self.router.config.num_mlp_blocks:
                        mlp_output = block_views.forward_dense_gated(normed, decision.mlp_block_gates)
                    else:
                        mlp_output = block_views.forward_sparse(normed, active_blocks_list, decision.mlp_block_gates[0, 0])
                    mlp_output = layer.post_mlp_dropout(mlp_output * decision.mlp_sublayer_gate.to(dtype=mlp_output.dtype))
            elif is_sparse and not decision.forced:
                union_mask = decision.mlp_block_mask.any(dim=tuple(range(decision.mlp_block_mask.dim() - 1)))
                active_blocks_list = union_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
                if not active_blocks_list:
                    mlp_skipped = True
                    mlp_output = torch.zeros_like(hidden_states)
                else:
                    normed = layer.post_attention_layernorm(mlp_input_base)
                    if len(active_blocks_list) == self.router.config.num_mlp_blocks:
                        mlp_output = block_views.forward_dense_gated(normed, decision.mlp_block_gates)
                    else:
                        mlp_output = block_views.forward_sparse_per_token(
                            normed, active_blocks_list, decision.mlp_block_gates
                        )
                    mlp_output = layer.post_mlp_dropout(mlp_output * decision.mlp_sublayer_gate.to(dtype=mlp_output.dtype))
            elif decision.forced:
                mlp_output = layer.post_mlp_dropout(layer.mlp(layer.post_attention_layernorm(mlp_input_base)))
            else:
                normed = layer.post_attention_layernorm(mlp_input_base)
                mlp_output = block_views.forward_dense_gated(normed, decision.mlp_block_gates)
                mlp_output = layer.post_mlp_dropout(mlp_output * decision.mlp_sublayer_gate.to(dtype=mlp_output.dtype))

            if layer.use_parallel_residual:
                hidden_states = mlp_output + attn_output + hidden_states
            else:
                hidden_states = mlp_output + mlp_input_base

            self._record_layer(
                layer_idx,
                decision,
                attn_flops,
                mlp_flops,
                mlp_skipped_sparse=mlp_skipped,
                attn_skipped_sparse=attn_skipped,
                active_blocks_list=active_blocks_list,
            )
            if layer_idx == self._last_layer_idx:
                self._finalize_stats()

            if use_cache:
                return (hidden_states,) + extra_outputs
            if output_attentions:
                return (hidden_states,) + extra_outputs[1:]
            return (hidden_states,)

        return routed_forward

    def attach(self) -> "RoutedCausalLM":
        if self.attached:
            return self
        patched: List[int] = []
        try:
            for idx, layer in enumerate(self._layers):
                orig = layer.forward
                self._original_forwards[idx] = orig
                if self.model_type in _LLAMA_STYLE_TYPES:
                    wrapper = self._make_llama_forward(idx, layer)
                else:
                    wrapper = self._make_gpt_neox_forward(idx, layer)
                layer.forward = wrapper
                patched.append(idx)
            self.attached = True
        except BaseException:
            for idx in patched:
                self._layers[idx].forward = self._original_forwards[idx]
            self._original_forwards.clear()
            self.reset_prefix_cache()
            self.attached = False
            raise
        return self

    def detach(self) -> None:
        if not self.attached and not self._original_forwards:
            return
        for idx, orig in self._original_forwards.items():
            self._layers[idx].forward = orig
        self._original_forwards.clear()
        self.reset_prefix_cache()
        self.attached = False

    def __enter__(self) -> "RoutedCausalLM":
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()

    def __call__(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.base_model.generate(*args, **kwargs)


def attach_router(
    base_model,
    router: WeightScaleRouter,
    *,
    mode: str = "sparse_eval",
) -> RoutedCausalLM:
    """Convenience helper to attach a WeightScaleRouter to a frozen causal LM."""
    return RoutedCausalLM(base_model, router, mode=mode).attach()
