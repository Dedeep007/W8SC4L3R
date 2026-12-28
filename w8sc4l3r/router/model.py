"""Model definition for the lightweight Weight Scaling Router."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from ..audit import read_json


@dataclass
class RouterConfig:
    """Configuration for WeightScaleRouter."""

    hidden_size: int
    num_layers: int
    intermediate_size: int
    num_mlp_blocks: int = 8
    router_dim: int = 64
    num_trunk_layers: int = 1
    enable_mlp_skip: bool = True
    enable_attn_skip: bool = True
    enable_scale: bool = True
    threshold: float = 0.5
    temperature: float = 1.0
    init_gate_bias: float = 0.8
    min_active_mlp_blocks: int = 0
    force_first_layer: bool = True
    force_last_layer: bool = True
    routing_scope: str = "token"  # "token" (causal per-token) or "prefix" (strictly position 0)
    prefix_length: int = 1
    model_type: Optional[str] = None
    base_model_name: Optional[str] = None

    def __post_init__(self):
        if self.hidden_size <= 0 or self.num_layers <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size, num_layers, and intermediate_size must be positive.")
        if self.num_mlp_blocks <= 0 or self.intermediate_size % self.num_mlp_blocks != 0:
            raise ValueError(
                f"intermediate_size ({self.intermediate_size}) must be evenly divisible "
                f"by num_mlp_blocks ({self.num_mlp_blocks})."
            )
        if self.router_dim <= 0:
            raise ValueError("router_dim must be positive.")
        if self.num_trunk_layers not in (1, 2):
            raise ValueError("num_trunk_layers must be 1 or 2.")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1].")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        if not 0 <= self.min_active_mlp_blocks <= self.num_mlp_blocks:
            raise ValueError("min_active_mlp_blocks must be in [0, num_mlp_blocks].")
        if self.routing_scope not in ("token", "prefix"):
            raise ValueError("routing_scope must be 'token' or 'prefix'.")
        if self.prefix_length != 1:
            raise ValueError(
                "prefix_length must be 1 for strict autoregressive causality "
                "(pooling k > 1 tokens leaks later prefix tokens into earlier positions)."
            )

    @property
    def block_size(self) -> int:
        return self.intermediate_size // self.num_mlp_blocks

    @property
    def num_gate_outputs(self) -> int:
        return self.num_mlp_blocks + int(self.enable_mlp_skip) + int(self.enable_attn_skip)

    @property
    def num_scale_outputs(self) -> int:
        return self.num_gate_outputs if self.enable_scale else 0

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "RouterConfig":
        return cls(**data)

    @classmethod
    def from_base_config(cls, base_config, **overrides) -> "RouterConfig":
        def get(key, default=None):
            if isinstance(base_config, dict):
                return base_config.get(key, default)
            return getattr(base_config, key, default)

        params = {
            "hidden_size": int(get("hidden_size")),
            "num_layers": int(get("num_hidden_layers")),
            "intermediate_size": int(get("intermediate_size")),
            "model_type": get("model_type"),
        }
        params.update(overrides)
        return cls(**params)


@dataclass
class LayerDecision:
    """Routing decision for a single transformer layer."""

    layer_idx: int
    forced: bool
    mlp_block_gates: torch.Tensor        # (..., G) effective scaling factor (0 if inactive)
    mlp_block_probs: torch.Tensor        # (..., G) gate probabilities in (0, 1)
    mlp_block_mask: torch.Tensor         # (..., G) binary {0, 1} mask
    mlp_sublayer_gate: torch.Tensor      # (..., 1) effective scaling factor
    mlp_sublayer_prob: torch.Tensor      # (..., 1) probability
    mlp_sublayer_mask: torch.Tensor      # (..., 1) binary mask
    attn_sublayer_gate: Optional[torch.Tensor] = None
    attn_sublayer_prob: Optional[torch.Tensor] = None
    attn_sublayer_mask: Optional[torch.Tensor] = None


def _straight_through_gate(
    probs: torch.Tensor,
    mask: torch.Tensor,
    scale: Optional[torch.Tensor],
    hard_ratio: float,
    hard: bool,
) -> torch.Tensor:
    """Compute differentiable gate values with smooth soft-to-hard STE transition.

    Under ``torch.inference_mode()`` or plain ``torch.no_grad()`` without
    forward-mode AD dual tangents, ``hard=True`` returns ``mask`` directly.
    When reverse-mode gradients are enabled OR a forward-mode AD dual tangent
    is attached to ``probs``, ``hard=True`` preserves the STE graph so both
    reverse-mode gradients and forward-mode tangents propagate.
    """
    if hard:
        use_ste = torch.is_grad_enabled() or (
            not torch.is_inference_mode_enabled()
            and torch.autograd.forward_ad.unpack_dual(probs).tangent is not None
        )
        binary = (mask - probs).detach() + probs if use_ste else mask
    elif hard_ratio >= 1.0:
        binary = (mask - probs).detach() + probs
    elif hard_ratio <= 0.0:
        binary = probs
    else:
        ste_mask = (mask - probs).detach() + probs
        binary = (1.0 - hard_ratio) * probs + hard_ratio * ste_mask
    if scale is not None:
        return binary * scale
    return binary


def _ensure_min_blocks(
    probs: torch.Tensor,
    mask: torch.Tensor,
    min_active: int,
) -> torch.Tensor:
    """Ensure at least min_active MLP blocks stay enabled per position."""
    if min_active <= 0:
        return mask
    active_counts = mask.sum(dim=-1, keepdim=True)
    need_fix = active_counts < min_active
    # A Python branch on need_fix.any() synchronizes CUDA and breaks graph capture.
    top_idx = probs.topk(min_active, dim=-1).indices
    floor_mask = torch.zeros_like(mask).scatter_(-1, top_idx, 1.0)
    return torch.where(need_fix, torch.maximum(mask, floor_mask), mask)


class WeightScaleRouter(nn.Module):
    """Tiny intermediary router predicting structured block & sublayer gates.

    Uses a shared normalized bottleneck trunk plus lightweight layer embeddings
    and small per-layer heads so parameter and FLOP overhead stay well below 1%
    of the base language model.
    """

    def __init__(self, config: RouterConfig):
        super().__init__()
        self.config = config
        self.input_norm = nn.LayerNorm(config.hidden_size)
        trunk_layers: List[nn.Module] = [nn.Linear(config.hidden_size, config.router_dim)]
        if config.num_trunk_layers == 2:
            trunk_layers.extend([nn.SiLU(), nn.Linear(config.router_dim, config.router_dim)])
        self.trunk = nn.Sequential(*trunk_layers)
        self.layer_embeddings = nn.Embedding(config.num_layers, config.router_dim)
        nn.init.normal_(self.layer_embeddings.weight, mean=0.0, std=0.02)

        total_out = config.num_gate_outputs + config.num_scale_outputs
        self.heads = nn.ModuleList([
            nn.Linear(config.router_dim, total_out) for _ in range(config.num_layers)
        ])
        for head in self.heads:
            nn.init.normal_(head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(head.bias)
            with torch.no_grad():
                head.bias[: config.num_gate_outputs].fill_(config.init_gate_bias)
                # Scale heads use 2 * sigmoid(z), so bias=0 starts at exact 1.0x scaling.

    def is_forced_layer(self, layer_idx: int) -> bool:
        return (
            (self.config.force_first_layer and layer_idx == 0)
            or (self.config.force_last_layer and layer_idx == self.config.num_layers - 1)
        )

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def initialize_finetune(self, input_scale: float = 1.0, skip_mlp: Tuple[int, ...] = ()) -> None:
        """Dampen input-dependent variation and seed selected MLP gates before training.

        Only the initial LayerNorm gain and requested sublayer biases change.
        The gate heads and scales remain trainable.
        """
        if not 0.0 < input_scale <= 1.0:
            raise ValueError("input_scale must be in (0, 1]")
        if skip_mlp and not self.config.enable_mlp_skip:
            raise ValueError("This router has no MLP sublayer gates")
        for idx in skip_mlp:
            if not 0 <= idx < self.config.num_layers or self.is_forced_layer(idx):
                raise ValueError(f"Invalid or forced MLP layer {idx}")
        self.input_norm.weight.mul_(input_scale)
        for idx in skip_mlp:
            self.heads[idx].bias[self.config.num_mlp_blocks] = -6.0

    def pool_hidden(
        self,
        hidden_states: torch.Tensor,
        scope: Optional[str] = None,
        prefix_length: Optional[int] = None,
    ) -> torch.Tensor:
        """Select a strictly causal routing representation.

        - ``"token"``: routes each position ``t`` from ``hidden_states[:, t, :]``
          only — never reads future positions ``> t``.
        - ``"prefix"``: routes strictly from position ``0`` (``hidden_states[:, :1, :]``).
          Pooling ``k > 1`` positions is rejected because it leaks later prefix
          tokens into earlier positions.
        """
        active_scope = scope or self.config.routing_scope
        if active_scope not in ("token", "prefix"):
            raise ValueError(f"Unknown routing scope {active_scope!r}. Expected 'token' or 'prefix'.")
        if active_scope == "prefix":
            k = self.config.prefix_length if prefix_length is None else prefix_length
            if k != 1:
                raise ValueError(
                    "prefix scope is restricted to prefix_length=1 for strict autoregressive causality."
                )
            if hidden_states.dim() == 3 and hidden_states.size(1) > 1:
                return hidden_states[:, :1, :]
        return hidden_states

    def forward_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        *,
        hard: bool = False,
        hard_ratio: float = 1.0,
        threshold: Optional[float] = None,
        temperature: Optional[float] = None,
        noise_std: float = 0.0,
        scope: Optional[str] = None,
        prefix_length: Optional[int] = None,
        allow_attn_skip: bool = True,
    ) -> LayerDecision:
        """Predict structured scaling gates for one decoder layer."""
        cfg = self.config
        active_threshold = cfg.threshold if threshold is None else threshold
        active_temp = cfg.temperature if temperature is None else temperature

        pooled = self.pool_hidden(hidden_states, scope=scope, prefix_length=prefix_length)
        batch_prefix = pooled.shape[:-1]
        device = hidden_states.device
        dtype = self.trunk[0].weight.dtype

        if self.is_forced_layer(layer_idx):
            ones_blocks = torch.ones(*batch_prefix, cfg.num_mlp_blocks, device=device, dtype=dtype)
            ones_sub = torch.ones(*batch_prefix, 1, device=device, dtype=dtype)
            attn_ones = ones_sub if cfg.enable_attn_skip else None
            return LayerDecision(
                layer_idx=layer_idx,
                forced=True,
                mlp_block_gates=ones_blocks,
                mlp_block_probs=ones_blocks,
                mlp_block_mask=ones_blocks,
                mlp_sublayer_gate=ones_sub,
                mlp_sublayer_prob=ones_sub,
                mlp_sublayer_mask=ones_sub,
                attn_sublayer_gate=attn_ones,
                attn_sublayer_prob=attn_ones,
                attn_sublayer_mask=attn_ones,
            )

        x = pooled if pooled.dtype == dtype else pooled.to(dtype=dtype)
        features = self.trunk(self.input_norm(x))
        layer_emb = self.layer_embeddings.weight[layer_idx]
        hidden = F.silu(features + layer_emb)
        raw = self.heads[layer_idx](hidden)

        n_gate = cfg.num_gate_outputs
        gate_logits = raw[..., :n_gate]
        if noise_std > 0.0 and self.training:
            gate_logits = gate_logits + torch.randn_like(gate_logits) * noise_std
        probs = torch.sigmoid(gate_logits / active_temp)

        scales = None
        if cfg.enable_scale:
            scale_logits = raw[..., n_gate:]
            # Smooth positive scaling in (0, 2), initialized at exactly 1.0 when logit=0.
            scales = torch.sigmoid(scale_logits) * 2.0

        cursor = 0
        block_probs = probs[..., cursor : cursor + cfg.num_mlp_blocks]
        block_scales = scales[..., cursor : cursor + cfg.num_mlp_blocks] if scales is not None else None
        cursor += cfg.num_mlp_blocks

        block_mask = (block_probs >= active_threshold).to(dtype)
        block_mask = _ensure_min_blocks(block_probs, block_mask, cfg.min_active_mlp_blocks)
        block_gates = _straight_through_gate(block_probs, block_mask, block_scales, hard_ratio, hard)

        if cfg.enable_mlp_skip:
            mlp_probs = probs[..., cursor : cursor + 1]
            mlp_scales = scales[..., cursor : cursor + 1] if scales is not None else None
            cursor += 1
            mlp_mask = (mlp_probs >= active_threshold).to(dtype)
            # If every MLP block is turned off, treat the MLP sublayer as skipped too.
            has_block = (block_mask.sum(dim=-1, keepdim=True) > 0).to(dtype)
            if hard:
                mlp_mask = mlp_mask * has_block
            mlp_gate = _straight_through_gate(mlp_probs, mlp_mask, mlp_scales, hard_ratio, hard)
        else:
            mlp_probs = torch.ones(*batch_prefix, 1, device=device, dtype=dtype)
            mlp_mask = mlp_probs
            mlp_gate = mlp_probs

        attn_gate = attn_probs = attn_mask = None
        if cfg.enable_attn_skip:
            attn_probs = probs[..., cursor : cursor + 1]
            attn_scales = scales[..., cursor : cursor + 1] if scales is not None else None
            if allow_attn_skip:
                attn_mask = (attn_probs >= active_threshold).to(dtype)
                attn_gate = _straight_through_gate(attn_probs, attn_mask, attn_scales, hard_ratio, hard)
            else:
                attn_mask = torch.ones_like(attn_probs)
                attn_gate = attn_mask

        return LayerDecision(
            layer_idx=layer_idx,
            forced=False,
            mlp_block_gates=block_gates,
            mlp_block_probs=block_probs,
            mlp_block_mask=block_mask,
            mlp_sublayer_gate=mlp_gate,
            mlp_sublayer_prob=mlp_probs,
            mlp_sublayer_mask=mlp_mask,
            attn_sublayer_gate=attn_gate,
            attn_sublayer_prob=attn_probs,
            attn_sublayer_mask=attn_mask,
        )

    def save_pretrained(self, directory, filename: str = "best_router.safetensors") -> Tuple[Path, Path]:
        """Save router weights as safetensors alongside its JSON config."""
        import json

        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / filename
        config_path = out_dir / "router_config.json"
        tensors = {name: tensor.detach().cpu().contiguous() for name, tensor in self.state_dict().items()}
        save_file(tensors, str(weights_path), metadata={"format": "w8sc4l3r_router_v1"})
        config_path.write_text(json.dumps(self.config.to_dict(), indent=2) + "\n", encoding="utf-8")
        return weights_path, config_path

    @classmethod
    def from_pretrained(
        cls,
        directory,
        filename: str = "best_router.safetensors",
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "WeightScaleRouter":
        """Load a saved WeightScaleRouter from a local directory."""
        out_dir = Path(directory)
        config = RouterConfig.from_dict(read_json(out_dir / "router_config.json"))
        router = cls(config)
        state = load_file(str(out_dir / filename), device="cpu")
        router.load_state_dict(state, strict=True)
        if device is not None or dtype is not None:
            router = router.to(device=device, dtype=dtype)
        return router
