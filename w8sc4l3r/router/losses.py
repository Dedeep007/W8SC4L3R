"""Training losses for the Weight Scaling Router."""

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .adapter import RoutingStats


@dataclass
class RouterLossConfig:
    """Weights and target budget for router distillation and sparsity control."""

    target_compute_ratio: float = 0.60
    kd_weight: float = 1.0
    kd_temperature: float = 2.0
    lm_weight: float = 0.25
    budget_weight: float = 12.0
    l1_weight: float = 0.0
    diversity_weight: float = 0.10
    budget_warmup_ratio: float = 0.15

    def to_dict(self) -> Dict:
        return asdict(self)


def budget_weight_scale(step: int, total_steps: int, warmup_ratio: float) -> float:
    """Ramp sparsity penalty smoothly so importance is learned before pruning."""
    if total_steps <= 0 or warmup_ratio <= 0.0:
        return 1.0
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step >= warmup_steps:
        return 1.0
    return float(step) / float(warmup_steps)


def compute_router_loss(
    routed_logits: torch.Tensor,
    base_logits: torch.Tensor,
    labels: torch.Tensor,
    stats: RoutingStats,
    config: RouterLossConfig,
    *,
    budget_scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute multi-term router objective: KD + LM CE + FLOPs budget + diversity.

    All loss components are computed in float32 for numerical stability under AMP.
    """
    shift_student = routed_logits[:, :-1, :].float()
    shift_teacher = base_logits[:, :-1, :].float().detach()
    shift_labels = labels[:, 1:].contiguous()

    # Temperature-scaled KL distillation against the frozen dense base model.
    temp = config.kd_temperature
    log_p_student = F.log_softmax(shift_student / temp, dim=-1)
    p_teacher = F.softmax(shift_teacher / temp, dim=-1)
    kd_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (temp * temp)
    # Normalize per token since batchmean divides by batch size only when 3D.
    num_tokens = shift_student.size(1)
    kd_loss = kd_loss / max(1, num_tokens)

    # Next-token language modeling loss.
    lm_loss = F.cross_entropy(
        shift_student.reshape(-1, shift_student.size(-1)),
        shift_labels.reshape(-1),
    )

    # Compute budget loss (FLOPs-weighted soft active fraction).
    soft_compute = stats.soft_compute_fraction
    if soft_compute is None:
        soft_compute = torch.tensor(stats.active_flops_fraction, device=routed_logits.device)
    else:
        soft_compute = soft_compute.float()

    # Asymmetric squared penalty pushes active compute toward target cleanly.
    budget_error = soft_compute - config.target_compute_ratio
    budget_loss = budget_error * budget_error
    l1_loss = soft_compute

    # Encourage input-dependent routing variance across positions/inputs so the
    # router does not collapse to a trivial constant mask.
    diversity_loss: Optional[torch.Tensor] = None
    if stats._prob_samples:
        stacked = torch.stack([p.float().reshape(-1, p.size(-1)) for p in stats._prob_samples], dim=0)
        # Variance across batch*token positions for each (layer, block), averaged.
        pos_var = stacked.var(dim=1, unbiased=False).mean()
        diversity_loss = torch.clamp(0.05 - pos_var, min=0.0)
    else:
        diversity_loss = torch.zeros((), device=routed_logits.device, dtype=torch.float32)

    total = (
        config.kd_weight * kd_loss
        + config.lm_weight * lm_loss
        + budget_scale * config.budget_weight * budget_loss
        + budget_scale * config.l1_weight * l1_loss
        + config.diversity_weight * diversity_loss
    )
    return {
        "total": total,
        "kd": kd_loss,
        "lm": lm_loss,
        "budget": budget_loss,
        "diversity": diversity_loss,
        "soft_compute": soft_compute,
    }
