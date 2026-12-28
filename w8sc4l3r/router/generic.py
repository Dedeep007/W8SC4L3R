"""Model-agnostic, opt-in residual block adapter and compatibility registry.

This module intentionally refuses to silently guess or monkey-patch unknown
architectures. Callers must either use a verified built-in adapter
(``RoutedCausalLM`` for ``llama``, ``mistral``, ``qwen2``, ``gpt_neox``) or
supply an explicit ``GenericBlockSpec`` describing the residual contract.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapter import SUPPORTED_MODEL_TYPES
from .model import LayerDecision, WeightScaleRouter


@dataclass
class CompatibilityReport:
    """Explicit compatibility status for a model instance."""

    status: str  # "supported_builtin", "opt_in_spec_required", or "unsupported"
    architecture: str
    model_type: Optional[str]
    reason: str
    builtin_adapter: Optional[str] = None
    mlp_block_slicing: bool = False
    cache_skip_safe: bool = False


def _expected_builtin_class(model_type: str):
    """Return the exact verified Hugging Face class for ``model_type``, or None."""
    try:
        if model_type == "llama":
            from transformers.models.llama.modeling_llama import LlamaForCausalLM
            return LlamaForCausalLM
        if model_type == "mistral":
            from transformers.models.mistral.modeling_mistral import MistralForCausalLM
            return MistralForCausalLM
        if model_type == "qwen2":
            from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
            return Qwen2ForCausalLM
        if model_type == "gpt_neox":
            from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXForCausalLM
            return GPTNeoXForCausalLM
    except ImportError:
        return None
    return None


def _verify_builtin_structure(model: nn.Module, model_type: str) -> Optional[str]:
    """Verify exact built-in class and required layer/MLP structure. Returns error or None."""
    expected_cls = _expected_builtin_class(model_type)
    if expected_cls is None or type(model) is not expected_cls:
        return (
            f"Expected exact verified class for model_type={model_type!r} "
            f"({expected_cls.__name__ if expected_cls else 'unavailable'}), got {type(model).__name__}."
        )
    config = getattr(model, "config", None)
    architectures = getattr(config, "architectures", None) if config is not None else None
    if architectures is not None and architectures != [expected_cls.__name__]:
        return f"config.architectures ({architectures!r}) does not match [{expected_cls.__name__!r}]."

    if model_type in ("llama", "mistral", "qwen2"):
        backbone = getattr(model, "model", None)
        layers = getattr(backbone, "layers", None)
        if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
            return "Expected non-empty model.layers ModuleList."
        for idx, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            if (
                not hasattr(layer, "input_layernorm")
                or not hasattr(layer, "self_attn")
                or not hasattr(layer, "post_attention_layernorm")
                or mlp is None
                or not all(hasattr(mlp, attr) for attr in ("gate_proj", "up_proj", "down_proj", "act_fn"))
            ):
                return f"Layer {idx} is missing required {model_type} attention/MLP submodules."
        return None

    if model_type == "gpt_neox":
        backbone = getattr(model, "gpt_neox", None)
        layers = getattr(backbone, "layers", None)
        if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
            return "Expected non-empty gpt_neox.layers ModuleList."
        for idx, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            if (
                not hasattr(layer, "input_layernorm")
                or not hasattr(layer, "attention")
                or not hasattr(layer, "post_attention_layernorm")
                or mlp is None
                or not all(hasattr(mlp, attr) for attr in ("dense_h_to_4h", "dense_4h_to_h", "act"))
            ):
                return f"Layer {idx} is missing required gpt_neox attention/MLP submodules."
        return None

    return f"Unrecognized built-in model_type={model_type!r}."


def inspect_model_compatibility(model: nn.Module) -> CompatibilityReport:
    """Report truthfully whether ``model`` has a verified router adapter (fail-closed)."""
    arch = type(model).__name__
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None) if config is not None else None
    auto_map = getattr(config, "auto_map", None) if config is not None else None

    if auto_map:
        return CompatibilityReport(
            status="unsupported",
            architecture=arch,
            model_type=model_type,
            reason="Custom remote-code models (auto_map) are not automatically supported.",
        )

    if model_type in SUPPORTED_MODEL_TYPES:
        structure_error = _verify_builtin_structure(model, model_type)
        if structure_error is not None:
            return CompatibilityReport(
                status="unsupported",
                architecture=arch,
                model_type=model_type,
                reason=f"Fail-closed rejection for claimed model_type={model_type!r}: {structure_error}",
            )
        return CompatibilityReport(
            status="supported_builtin",
            architecture=arch,
            model_type=model_type,
            reason=f"Verified built-in class and structure for model_type={model_type!r}.",
            builtin_adapter="RoutedCausalLM",
            mlp_block_slicing=True,
            cache_skip_safe=False,  # Attention skip is disabled whenever use_cache=True.
        )

    if model_type is not None:
        return CompatibilityReport(
            status="opt_in_spec_required",
            architecture=arch,
            model_type=model_type,
            reason=(
                f"No built-in verified adapter for model_type={model_type!r}. "
                "Provide an explicit GenericBlockSpec if its layers are additive and shape-preserving."
            ),
            mlp_block_slicing=False,
            cache_skip_safe=False,
        )

    return CompatibilityReport(
        status="opt_in_spec_required",
        architecture=arch,
        model_type=None,
        reason=(
            "Model exposes no recognized Hugging Face config.model_type. "
            "Supply an explicit GenericBlockSpec to route additive residual blocks safely."
        ),
        mlp_block_slicing=False,
        cache_skip_safe=False,
    )


@dataclass
class MlpBlockSpec:
    """Optional specification for structured MLP block slicing inside a residual layer."""

    kind: str  # "linear_two_layer" or "swiglu"
    getter: Callable[[nn.Module], nn.Module]
    in_proj_attr: str = "fc1"
    up_proj_attr: Optional[str] = None
    out_proj_attr: str = "fc2"
    act_attr: str = "act"

    def __post_init__(self):
        if self.kind not in ("linear_two_layer", "swiglu"):
            raise ValueError(f"Unsupported MlpBlockSpec kind {self.kind!r}.")
        if self.kind == "swiglu" and not self.up_proj_attr:
            raise ValueError("MlpBlockSpec(kind='swiglu') requires up_proj_attr.")


@dataclass
class GenericBlockSpec:
    """Explicit opt-in contract for attaching WeightScaleRouter to any residual stack.

    When ``mlp_spec`` is ``None``, the router performs safe whole-block residual
    skipping only (returning input ``x`` untouched when skipped). When ``mlp_spec``
    is provided, the router gates individual contiguous MLP blocks and executes
    only the active subset.
    """

    name: str
    layers: Sequence[nn.Module]
    hidden_size: int
    intermediate_size: int
    residual_mode: str = "additive"
    output_mode: str = "tensor"  # "tensor" or "singleton_tuple" (1-element tuple, no aux outputs)
    # Integrator assertion required to skip whole blocks in BOTH "tensor" and
    # "singleton_tuple" modes (skipped layers are never executed, so misdeclared
    # contracts or side effects cannot be automatically detected on a skipped call).
    certify_skip_no_side_effects: bool = False
    causal: bool = True
    cache_safe: bool = False
    expected_dim: int = 3
    channel_axis: int = -1
    mlp_spec: Optional[MlpBlockSpec] = None

    def __post_init__(self):
        if not self.layers:
            raise ValueError("GenericBlockSpec requires at least one layer.")
        if self.residual_mode != "additive":
            raise ValueError(
                f"Unsupported residual_mode {self.residual_mode!r}. "
                "Only 'additive' shape-preserving residual blocks can be safely skipped."
            )
        if self.output_mode not in ("tensor", "singleton_tuple"):
            raise ValueError(
                f"Unsupported output_mode {self.output_mode!r}. "
                "Expected 'tensor' or 'singleton_tuple' (multi-element tuples cannot be safely skipped)."
            )
        if self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size and intermediate_size must be positive.")
        if self.expected_dim not in (2, 3, 4):
            raise ValueError("expected_dim must be 2, 3, or 4.")
        seen_ids = set()
        for idx, layer in enumerate(self.layers):
            if not isinstance(layer, nn.Module):
                raise ValueError(f"Layer {idx} is not an nn.Module.")
            obj_id = id(layer)
            if obj_id in seen_ids:
                raise ValueError(
                    f"Duplicate/shared layer object detected at index {idx}. "
                    "Shared residual modules cannot be independently patched."
                )
            seen_ids.add(obj_id)


@dataclass
class GenericLayerStats:
    layer_idx: int
    forced: bool
    skipped: bool
    logical_active_fraction: float
    executed_active_fraction: float
    active_mlp_blocks_list: Optional[List[int]] = None


@dataclass
class GenericRoutingStats:
    mode: str
    spec_name: str
    logical_fraction_modeled: float = 1.0
    executed_fraction_modeled: float = 1.0
    layers_skipped: int = 0
    total_layers: int = 0
    layers: List[GenericLayerStats] = field(default_factory=list)

    def summary_dict(self) -> Dict:
        return {
            "mode": self.mode,
            "spec_name": self.spec_name,
            "logical_fraction_modeled": self.logical_fraction_modeled,
            "executed_fraction_modeled": self.executed_fraction_modeled,
            "layers_skipped": self.layers_skipped,
            "total_layers": self.total_layers,
        }


def _contiguous_span(indices: List[int]) -> Optional[Tuple[int, int]]:
    if not indices:
        return None
    if indices[-1] - indices[0] == len(indices) - 1:
        return indices[0], indices[-1] + 1
    return None


class _GenericMlpViews:
    """Zero-copy contiguous weight slices for opt-in generic MLP modules."""

    def __init__(self, mlp_module: nn.Module, spec: MlpBlockSpec, num_blocks: int, block_size: int):
        self.spec = spec
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.act_fn = getattr(mlp_module, spec.act_attr)

        in_mod = getattr(mlp_module, spec.in_proj_attr)
        out_mod = getattr(mlp_module, spec.out_proj_attr)
        if not isinstance(in_mod, nn.Linear) or not isinstance(out_mod, nn.Linear):
            raise ValueError("MlpBlockSpec projections must be nn.Linear modules.")
        self.in_w = in_mod.weight
        self.in_b = in_mod.bias
        self.out_w = out_mod.weight
        self.out_b = out_mod.bias

        if self.in_w.size(0) != num_blocks * block_size or self.out_w.size(1) != num_blocks * block_size:
            raise ValueError(
                "MLP projection weight shapes do not match router intermediate_size."
            )

        self.in_w_blocks = [self.in_w[i * block_size : (i + 1) * block_size] for i in range(num_blocks)]
        self.in_b_blocks = [
            self.in_b[i * block_size : (i + 1) * block_size] if self.in_b is not None else None
            for i in range(num_blocks)
        ]
        self.out_w_blocks = [self.out_w[:, i * block_size : (i + 1) * block_size] for i in range(num_blocks)]

        if spec.kind == "swiglu":
            up_mod = getattr(mlp_module, spec.up_proj_attr)
            if not isinstance(up_mod, nn.Linear):
                raise ValueError("MlpBlockSpec swiglu up_proj must be an nn.Linear module.")
            self.up_w = up_mod.weight
            self.up_b = up_mod.bias
            if self.up_w.size(0) != num_blocks * block_size:
                raise ValueError("SwiGLU up_proj weight shape does not match router intermediate_size.")
            self.up_w_blocks = [self.up_w[i * block_size : (i + 1) * block_size] for i in range(num_blocks)]
            self.up_b_blocks = [
                self.up_b[i * block_size : (i + 1) * block_size] if self.up_b is not None else None
                for i in range(num_blocks)
            ]

    def forward_sparse(self, x: torch.Tensor, active_indices: List[int], gates: torch.Tensor) -> torch.Tensor:
        """Execute only active MLP blocks while preserving per-position gates.

        ``gates`` may be 1D ``(G,)`` (shared mask) or broadcastable ``(..., G)``
        matching ``x.shape[:-1]`` so causal per-token routing never averages
        across sequence positions.
        """
        if not active_indices:
            return torch.zeros_like(x)
        bs = self.block_size
        span = _contiguous_span(active_indices)
        g_t = gates.to(dtype=x.dtype)
        per_token = g_t.dim() > 1

        if self.spec.kind == "swiglu":
            if span is not None:
                a, b = span
                r0, r1 = a * bs, b * bs
                g = F.linear(x, self.in_w[r0:r1], self.in_b[r0:r1] if self.in_b is not None else None)
                u = F.linear(x, self.up_w[r0:r1], self.up_b[r0:r1] if self.up_b is not None else None)
                chan_s = g_t[..., a:b].repeat_interleave(bs, dim=-1)
                return F.linear((self.act_fn(g) * u) * chan_s, self.out_w[:, r0:r1], self.out_b)
            out = None
            for idx in active_indices:
                g = F.linear(x, self.in_w_blocks[idx], self.in_b_blocks[idx])
                u = F.linear(x, self.up_w_blocks[idx], self.up_b_blocks[idx])
                s_idx = g_t[..., idx : idx + 1] if per_token else g_t[idx]
                part = F.linear((self.act_fn(g) * u) * s_idx, self.out_w_blocks[idx], None)
                out = part if out is None else out + part
            return out + self.out_b if self.out_b is not None else out

        # linear_two_layer
        if span is not None:
            a, b = span
            r0, r1 = a * bs, b * bs
            h = self.act_fn(F.linear(x, self.in_w[r0:r1], self.in_b[r0:r1] if self.in_b is not None else None))
            chan_s = g_t[..., a:b].repeat_interleave(bs, dim=-1)
            return F.linear(h * chan_s, self.out_w[:, r0:r1], self.out_b)
        out = None
        for idx in active_indices:
            s_idx = g_t[..., idx : idx + 1] if per_token else g_t[idx]
            h = self.act_fn(F.linear(x, self.in_w_blocks[idx], self.in_b_blocks[idx])) * s_idx
            part = F.linear(h, self.out_w_blocks[idx], None)
            out = part if out is None else out + part
        return out + self.out_b if self.out_b is not None else out


class GenericRoutedModel:
    """Opt-in, model-agnostic residual router wrapper guided by ``GenericBlockSpec``.

    Wraps only the explicitly declared residual layers and restores original
    forward methods on ``detach()`` / context exit. Rejects unsafe requests
    (caching on non-cache-safe specs, mismatched dimensions, non-additive
    residual modes, or causal prefix pooling ``k != 1``) explicitly.
    """

    def __init__(
        self,
        model: nn.Module,
        router: WeightScaleRouter,
        spec: GenericBlockSpec,
        *,
        mode: str = "sparse_eval",
        freeze_base: bool = True,
    ):
        if len(spec.layers) != router.config.num_layers:
            raise ValueError(
                f"Spec layer count ({len(spec.layers)}) != router num_layers ({router.config.num_layers})."
            )
        if spec.hidden_size != router.config.hidden_size:
            raise ValueError(
                f"Spec hidden_size ({spec.hidden_size}) != router hidden_size ({router.config.hidden_size})."
            )
        if spec.intermediate_size != router.config.intermediate_size:
            raise ValueError(
                f"Spec intermediate_size ({spec.intermediate_size}) != router intermediate_size ({router.config.intermediate_size})."
            )
        if mode not in ("dense_hard", "sparse_eval"):
            raise ValueError(f"Unsupported mode {mode!r}. Expected 'dense_hard' or 'sparse_eval'.")
        if spec.causal and router.config.prefix_length != 1:
            raise ValueError("Causal specs require prefix_length=1.")

        self.model = model
        self.router = router
        self.spec = spec
        self.mode = mode
        self.attached = False
        self.threshold: Optional[float] = None
        self.scope: Optional[str] = None
        self.last_stats: Optional[GenericRoutingStats] = None

        self._orig_layer_forwards: Dict[int, Callable] = {}
        self._orig_mlp_forwards: Dict[int, Callable] = {}
        self._mlp_modules: List[Optional[nn.Module]] = []
        self._mlp_views: List[Optional[_GenericMlpViews]] = []
        self._current_stats: Optional[GenericRoutingStats] = None
        self._last_idx = len(spec.layers) - 1

        if spec.mlp_spec is not None:
            for layer in spec.layers:
                mlp = spec.mlp_spec.getter(layer)
                self._mlp_modules.append(mlp)
                self._mlp_views.append(
                    _GenericMlpViews(mlp, spec.mlp_spec, router.config.num_mlp_blocks, router.config.block_size)
                )
        else:
            self._mlp_modules = [None] * len(spec.layers)
            self._mlp_views = [None] * len(spec.layers)

        if freeze_base:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def _pool_for_router(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != self.spec.expected_dim:
            raise ValueError(
                f"Expected {self.spec.expected_dim}D tensor for spec {self.spec.name!r}, got {x.dim()}D."
            )
        ch_axis = self.spec.channel_axis if self.spec.channel_axis >= 0 else x.dim() + self.spec.channel_axis
        if x.size(ch_axis) != self.spec.hidden_size:
            raise ValueError(
                f"Expected hidden_size {self.spec.hidden_size} on axis {ch_axis}, got {x.size(ch_axis)}."
            )
        if x.dim() == 4:
            if self.spec.causal:
                raise ValueError("4D tensors are only supported with causal=False.")
            # Pool spatial dims (H, W) -> (B, 1, C) for whole-block vision routing.
            if ch_axis == 1:
                return x.mean(dim=(2, 3)).unsqueeze(1)
            return x.mean(dim=(1, 2)).unsqueeze(1)
        if x.dim() == 2:
            return x.unsqueeze(1)
        # 3D (B, T, D): respect causal scope strictly.
        if self.spec.causal:
            return x
        active_scope = self.scope or self.router.config.routing_scope
        if active_scope == "prefix":
            return x[:, :1, :]
        return x.mean(dim=1, keepdim=True)

    def _decide(self, layer_idx: int, x: torch.Tensor) -> LayerDecision:
        pooled = self._pool_for_router(x)
        active_scope = self.scope or self.router.config.routing_scope
        return self.router.forward_layer(
            layer_idx,
            pooled,
            hard=True,
            threshold=self.threshold,
            scope=active_scope if self.spec.causal else "token",
            prefix_length=1,
            allow_attn_skip=True,
        )

    def _make_layer_forward(self, layer_idx: int, orig_forward: Callable):
        mlp_mod = self._mlp_modules[layer_idx]
        mlp_view = self._mlp_views[layer_idx]
        orig_mlp_fwd = self._orig_mlp_forwards.get(layer_idx)

        def routed_layer_forward(x, *args, **kwargs):
            # Reject cache-bearing or extra-output calls on non-cache-safe specs.
            if not self.spec.cache_safe:
                if (
                    kwargs.get("use_cache")
                    or kwargs.get("past_key_value") is not None
                    or kwargs.get("layer_past") is not None
                    or kwargs.get("output_attentions")
                ):
                    raise ValueError(
                        f"Cache-bearing or attention-output call disallowed for "
                        f"GenericBlockSpec(name={self.spec.name!r}, cache_safe=False)."
                    )
                if args and self.spec.mlp_spec is None:
                    raise ValueError(
                        f"Positional extra arguments are disallowed for whole-block skip on "
                        f"GenericBlockSpec(name={self.spec.name!r}, cache_safe=False) because "
                        "they may carry KV-cache or stateful arguments."
                    )
            if layer_idx == 0:
                self._current_stats = GenericRoutingStats(
                    mode=self.mode,
                    spec_name=self.spec.name,
                    total_layers=len(self.spec.layers),
                )

            decision = self._decide(layer_idx, x)
            num_blocks = self.router.config.num_mlp_blocks
            skipped = False
            active_blocks: Optional[List[int]] = None
            logical_frac = float((decision.mlp_sublayer_mask * decision.mlp_block_mask).mean().item())
            executed_frac = 1.0

            if self.spec.mlp_spec is None:
                # Whole-block additive residual routing with fail-closed output-contract checking.
                keep = decision.forced or bool(decision.mlp_sublayer_mask.any().item())
                if self.mode == "sparse_eval" and not keep:
                    if not self.spec.certify_skip_no_side_effects:
                        raise ValueError(
                            f"Whole-block skip on layer {layer_idx} (output_mode={self.spec.output_mode!r}) "
                            "requires certify_skip_no_side_effects=True. This is an integrator assertion: "
                            "misdeclared outputs or side effects cannot be detected without running the layer."
                        )
                    skipped = True
                    executed_frac = 0.0
                    out = (x,) if self.spec.output_mode == "singleton_tuple" else x
                else:
                    out = orig_forward(x, *args, **kwargs)
                    is_tuple = isinstance(out, tuple)
                    if is_tuple and self.spec.output_mode != "singleton_tuple":
                        raise ValueError(
                            f"Layer {layer_idx} returned a tuple, but GenericBlockSpec "
                            f"declared output_mode='tensor'. Refusing to silently alter output contract."
                        )
                    if (not is_tuple) and self.spec.output_mode == "singleton_tuple":
                        raise ValueError(
                            f"Layer {layer_idx} returned a tensor, but GenericBlockSpec "
                            f"declared output_mode='singleton_tuple'."
                        )
                    # Unconditional: cache_safe MUST NOT allow discarding auxiliary tuple outputs.
                    if is_tuple and len(out) != 1:
                        raise ValueError(
                            f"Layer {layer_idx} returned {len(out)} tuple elements, violating "
                            "output_mode='singleton_tuple' (auxiliary outputs cannot be discarded)."
                        )
                    out_tensor = out[0] if is_tuple else out
                    if out_tensor.shape != x.shape:
                        if not decision.forced:
                            raise ValueError(
                                f"Layer {layer_idx} changed tensor shape {tuple(x.shape)} -> "
                                f"{tuple(out_tensor.shape)}; cannot safely route as additive skip."
                            )
                    elif not decision.forced:
                        gate = decision.mlp_sublayer_gate.to(dtype=x.dtype)
                        while gate.dim() < x.dim():
                            gate = gate.unsqueeze(-1)
                        delta = out_tensor - x
                        routed_tensor = x + delta * gate
                        out = (routed_tensor,) if is_tuple else routed_tensor
                    executed_frac = 1.0 if not skipped else 0.0
            else:
                # Structured MLP block slicing inside the layer.
                keep_mlp = decision.forced or bool(decision.mlp_sublayer_mask.any().item())
                mask_flat = decision.mlp_block_mask.any(dim=tuple(range(decision.mlp_block_mask.dim() - 1)))
                active_blocks = (
                    list(range(num_blocks))
                    if decision.forced
                    else mask_flat.nonzero(as_tuple=False).squeeze(-1).tolist()
                )
                if self.mode == "sparse_eval" and (not keep_mlp or not active_blocks):
                    skipped = True
                    executed_frac = 0.0
                    mlp_mod.forward = lambda inp: torch.zeros_like(inp)
                elif decision.forced:
                    executed_frac = 1.0
                    mlp_mod.forward = orig_mlp_fwd
                else:
                    # Preserve per-position gates (never average across sequence tokens!).
                    gates = decision.mlp_block_gates
                    sub_gate = decision.mlp_sublayer_gate
                    if x.dim() == 2 and gates.dim() == 3 and gates.size(1) == 1:
                        gates = gates.squeeze(1)
                        sub_gate = sub_gate.squeeze(1)
                    run_idx = (
                        active_blocks
                        if self.mode == "sparse_eval"
                        else list(range(num_blocks))
                    )
                    executed_frac = (
                        len(run_idx) / float(num_blocks)
                        if self.mode == "sparse_eval"
                        else 1.0
                    )
                    mlp_mod.forward = lambda inp: (
                        mlp_view.forward_sparse(inp, run_idx, gates)
                        * sub_gate.to(dtype=inp.dtype)
                    )
                try:
                    out = orig_forward(x, *args, **kwargs)
                finally:
                    mlp_mod.forward = orig_mlp_fwd

            if self._current_stats is not None:
                if skipped:
                    self._current_stats.layers_skipped += 1
                self._current_stats.layers.append(
                    GenericLayerStats(
                        layer_idx=layer_idx,
                        forced=decision.forced,
                        skipped=skipped,
                        logical_active_fraction=1.0 if decision.forced else logical_frac,
                        executed_active_fraction=1.0 if decision.forced else executed_frac,
                        active_mlp_blocks_list=active_blocks,
                    )
                )
                if layer_idx == self._last_idx:
                    n = len(self._current_stats.layers)
                    self._current_stats.logical_fraction_modeled = sum(
                        l.logical_active_fraction for l in self._current_stats.layers
                    ) / max(1, n)
                    self._current_stats.executed_fraction_modeled = sum(
                        l.executed_active_fraction for l in self._current_stats.layers
                    ) / max(1, n)
                    self.last_stats = self._current_stats
            return out

        return routed_layer_forward

    def attach(self) -> "GenericRoutedModel":
        if self.attached:
            return self
        patched: List[int] = []
        try:
            for idx, layer in enumerate(self.spec.layers):
                orig_layer = layer.forward
                self._orig_layer_forwards[idx] = orig_layer
                if self._mlp_modules[idx] is not None:
                    self._orig_mlp_forwards[idx] = self._mlp_modules[idx].forward
                wrapper = self._make_layer_forward(idx, orig_layer)
                layer.forward = wrapper
                patched.append(idx)
            self.attached = True
        except BaseException:
            for idx in patched:
                self.spec.layers[idx].forward = self._orig_layer_forwards[idx]
            for idx, orig in self._orig_mlp_forwards.items():
                if self._mlp_modules[idx] is not None:
                    self._mlp_modules[idx].forward = orig
            self._orig_layer_forwards.clear()
            self._orig_mlp_forwards.clear()
            self.attached = False
            raise
        return self

    def detach(self) -> None:
        if not self.attached and not self._orig_layer_forwards and not self._orig_mlp_forwards:
            return
        for idx, orig in self._orig_layer_forwards.items():
            self.spec.layers[idx].forward = orig
        for idx, orig in self._orig_mlp_forwards.items():
            if self._mlp_modules[idx] is not None:
                self._mlp_modules[idx].forward = orig
        self._orig_layer_forwards.clear()
        self._orig_mlp_forwards.clear()
        self.attached = False

    def __enter__(self) -> "GenericRoutedModel":
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)
