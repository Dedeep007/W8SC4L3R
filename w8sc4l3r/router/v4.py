"""Memory-aware whole-MLP routing for decoder inference.

The planner operates on byte counts. The inference adapter never slices
packed weights and never changes attention, residuals or KV updates.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn

from .generic import inspect_model_compatibility

MIB = 1 << 20


@dataclass(frozen=True)
class Placement:
    resident: Tuple[int, ...]
    streamed: Tuple[int, ...]
    skipped: Tuple[int, ...]
    weight_bytes: int
    slot_bytes: int
    transfer_bytes: int
    budget_bytes: int


def plan_placement(sizes, fixed_bytes, budget_bytes, *, skip=(), priority=None, spread=True, slots=2):
    """Keep high-priority weights resident, reserving one or two bounded DMA slots.

    fixed_bytes includes non-pageable weights and all quantization metadata.
    The caller sets aside runtime and KV headroom before calling this function.
    """
    if slots not in (1, 2):
        raise ValueError("Expected one or two staging slots")
    sizes = tuple(sizes)
    if not sizes or min(sizes) <= 0 or fixed_bytes < 0 or budget_bytes <= 0:
        raise ValueError("Expected positive layer sizes and budget, nonnegative fixed cost")
    skip = tuple(sorted(set(skip)))
    if any(i < 0 or i >= len(sizes) for i in skip):
        raise ValueError("Unknown layer in route")
    active = [i for i in range(len(sizes)) if i not in skip]
    uniform = priority is None and len(set(sizes)) == 1
    if priority is None:
        priority = [1.0] * len(sizes)
    if len(priority) != len(sizes):
        raise ValueError("One priority per layer is required")
    total = fixed_bytes + sum(sizes[i] for i in active)
    if total <= budget_bytes:
        return Placement(tuple(active), (), skip, total, 0, 0, budget_bytes)
    slot = max((sizes[i] for i in active), default=0)
    used = fixed_bytes + slots * slot
    if used > budget_bytes:
        raise MemoryError("Fixed weights and staging buffers exceed the weight budget")
    resident = []
    for i in sorted(active, key=lambda j: -priority[j]):
        if used + sizes[i] <= budget_bytes:
            resident.append(i)
            used += sizes[i]
    streamed = tuple(i for i in active if i not in resident)
    if spread and uniform:
        # Space copy deadlines evenly instead of paging a consecutive tail.
        # Stage the first MLP at model entry and the next at each paged MLP.
        n = len(streamed)
        streamed = tuple(active[(j + 1) * len(active) // n - 1] for j in range(n))
        resident = [i for i in active if i not in streamed]
    return Placement(tuple(sorted(resident)), streamed, skip, used, slot,
                     sum(sizes[i] for i in streamed), budget_bytes)


def mlp_paths(model):
    """Resolve supported HF decoders. Other integrations supply explicit paths."""
    report = inspect_model_compatibility(model)
    if report.status != "supported_builtin":
        raise ValueError(report.reason)
    root = "gpt_neox.layers" if model.config.model_type == "gpt_neox" else "model.layers"
    return tuple(f"{root}.{i}.mlp" for i in range(len(model.get_submodule(root))))


class ZeroResidual(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


@contextmanager
def route_mlps(model, skip, *, paths=None):
    """Temporarily bypass additive, side-effect-free, shape-preserving MLPs.

    Explicit paths certify this contract for custom modules. Single caller only.
    """
    if model.training:
        raise ValueError("Routing requires eval mode")
    if getattr(model, "_v4_paged", False):
        raise ValueError("Reload the paged model with the desired route")
    names = mlp_paths(model) if paths is None else tuple(paths)
    selected = sorted(set(skip))
    if any(i < 0 or i >= len(names) for i in selected):
        raise ValueError("Unknown layer in route")
    targets = [model.get_submodule(name) for name in names]
    if len({id(m) for m in targets}) != len(targets) or any(
        not name or any(other.startswith(name + ".") for other in names) for name in names
    ):
        raise ValueError("Shared or nested residual targets are unsupported")
    replaced = []
    try:
        for i in selected:
            parent, _, key = names[i].rpartition(".")
            owner = model.get_submodule(parent)
            replaced.append((owner, key, targets[i]))
            setattr(owner, key, ZeroResidual().eval())
        yield model
    finally:
        for owner, key, old in reversed(replaced):
            setattr(owner, key, old)


def kv_bytes(config, tokens, batch=1, element_bytes=2):
    if min(tokens, batch, element_bytes) <= 0:
        raise ValueError("Invalid cache dimensions")
    heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    width = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 2 * config.num_hidden_layers * heads * width * tokens * batch * element_bytes


@torch.inference_mode()
def calibrate(model, batches, *, paths=None, max_skips=3, max_ppl_ratio=1.03,
              max_kl=0.06, cost=None, check=lambda: None):
    """Fit a static route by distilling the full model on calibration blocks.

    Rank single-layer ablations by KL per avoided cost, then validate each
    cumulative proposal. Never infer future decisions from test prompt suffixes.
    """
    import math
    from torch.nn import functional as F

    names = mlp_paths(model) if paths is None else tuple(paths)
    if getattr(model, "_v4_paged", False):
        raise ValueError("Calibrate on a resident model before installing paging")
    cost = [1.] * len(names) if cost is None else list(cost)
    if len(cost) != len(names) or min(cost) <= 0:
        raise ValueError("Expected a positive cost per MLP")
    batches = list(batches)
    if not batches or any(b.ndim != 2 or b.size(1) < 2 for b in batches):
        raise ValueError("Expected nonempty token batches with prediction targets")
    count = sum(b[:, 1:].numel() for b in batches)

    def log_probs(ids):
        scores = model(input_ids=ids, use_cache=False).logits[:, :-1].float()
        return scores.log_softmax(-1)

    teacher = [log_probs(ids).cpu() for ids in batches]

    def nll(p, ids):
        return -p.gather(-1, ids[:, 1:, None]).sum().item()

    baseline = sum(nll(p, ids.cpu()) for p, ids in zip(teacher, batches)) / count

    def score(skip):
        check()
        kl = loss = 0.
        with route_mlps(model, skip, paths=names):
            for ids, reference in zip(batches, teacher):
                p = log_probs(ids)
                kl += F.kl_div(p, reference.to(ids.device), reduction="sum", log_target=True).item()
                loss += nll(p, ids)
        return {"skip": list(skip), "kl": kl / count, "ppl_ratio": math.exp(loss / count - baseline)}

    singles = [score([i]) for i in range(1, len(names) - 1)]
    ranking = sorted(singles, key=lambda r: r["kl"] / cost[r["skip"][0]])
    selected, proposals = [], []
    for row in ranking:
        if len(selected) >= max_skips:
            break
        if row["kl"] > max_kl or row["ppl_ratio"] > max_ppl_ratio:
            continue
        trial = score(selected + row["skip"]) if selected else row
        proposals.append(trial)
        if trial["kl"] <= max_kl and trial["ppl_ratio"] <= max_ppl_ratio:
            selected = trial["skip"]
    return {"skip": selected, "max_ppl_ratio": max_ppl_ratio, "max_kl": max_kl,
            "targets": count, "baseline_ppl": math.exp(baseline), "singles": singles,
            "proposals": proposals, "cost": cost}


class WeightPager:
    """Reusable CUDA buffers. Each packed projection owns its own scales.

    Only the packed bytes alias. Slot reuse waits for the previous MLP to finish.
    The next active MLP is known from the calibrated route, so its transfer can
    run concurrently with the current computation. Operates on one CUDA stream.
    """

    def __init__(self, plan, device, max_pin_bytes, *, stage_pageable=False, slots=2):
        if slots not in (1, 2) or (slots == 1 and stage_pageable):
            raise ValueError("Host staging requires two device slots")
        self.order = plan.streamed
        self.device = device
        self.compute = torch.cuda.current_stream(device)
        self.copy = torch.cuda.Stream(device=device)
        self.slots = [torch.empty(plan.slot_bytes, dtype=torch.uint8, device=device) for _ in range(slots)]
        self.copy.wait_stream(self.compute)
        # Immutable CPU inputs may be backed by read-only file mappings.
        self._sources = [[] for _ in self.order]
        self.ready = [torch.cuda.Event() for _ in range(slots)]
        self.done = [torch.cuda.Event() for _ in range(slots)]
        self.pinned_bytes = 0
        self.max_pin_bytes = max_pin_bytes
        self.staging = []
        if stage_pageable:
            if 2 * plan.slot_bytes > max_pin_bytes:
                raise MemoryError("Two host staging buffers exceed the pinned memory cap")
            self.staging = [torch.empty(plan.slot_bytes, dtype=torch.uint8, pin_memory=True)
                            for _ in range(2)]
            self.pinned_bytes = 2 * plan.slot_bytes
        self.transfers = self.bytes = 0
        self.busy = False
        self.prefetch = False

    def bind(self, layer, data):
        idx = self.order.index(layer)
        if data.dtype != torch.uint8 or data.is_cuda:
            raise ValueError("Expected CPU packed byte storage")
        source = data
        if self.pinned_bytes + data.numel() <= self.max_pin_bytes:
            source = data.pin_memory()
            self.pinned_bytes += data.numel()
        offset = sum(t.numel() for t, _ in self._sources[idx])
        target = self.slots[idx % len(self.slots)].narrow(0, offset, data.numel()).view_as(data)
        self._sources[idx].append((source, target))
        return target

    def _copy(self, idx):
        sources = self._sources[idx]
        slot = idx % len(self.slots)
        if self.staging and not all(source.is_pinned() for source, _ in sources):
            # A CPU write must wait for the previous DMA read of this host
            # slot. The distinct device slot is protected by done below.
            self.ready[slot].synchronize()
            host = self.staging[slot]
            staged = []
            offset = 0
            for source, target in sources:
                view = host.narrow(0, offset, source.numel()).view_as(source)
                view.copy_(source)
                staged.append((view, target))
                offset += source.numel()
            sources = staged
        with torch.cuda.stream(self.copy):
            self.copy.wait_event(self.done[slot])
            for source, target in sources:
                target.copy_(source, non_blocking=True)
                self.bytes += source.numel()
            self.ready[slot].record(self.copy)
            self.transfers += 1

    def _start(self, model, args):
        if self.prefetch and len(self.slots) == 1:
            raise ValueError("Prefetch requires two device slots")
        if self.busy or torch.cuda.current_stream(self.device) != self.compute:
            raise RuntimeError("Use one non-reentrant inference stream per paged model")
        self.busy = True
        self.index = 0
        if self.prefetch:
            self._copy(0)

    def _before(self, idx):
        if not self.busy or idx != self.index:
            raise RuntimeError("Unexpected paged layer execution order")
        if not self.prefetch:
            self._copy(idx)
        self.compute.wait_event(self.ready[idx % len(self.slots)])
        if self.prefetch and idx + 1 < len(self.order):
            self._copy(idx + 1)

    def _after(self, idx):
        self.done[idx % len(self.slots)].record(self.compute)
        self.index += 1

    def _finish(self, model, args, result):
        if self.busy:
            if result is None or self.index != len(self.order):
                self.copy.synchronize()
                self.compute.synchronize()
                self.busy = False
                if result is not None:
                    raise RuntimeError("Incomplete paged forward")
            self.busy = False

    def attach(self, model, names):
        for idx, layer in enumerate(self.order):
            mlp = model.get_submodule(names[layer])
            mlp.register_forward_pre_hook(lambda m, args, i=idx: self._before(i))
            mlp.register_forward_hook(lambda m, args, out, i=idx: self._after(i))
        model.register_forward_pre_hook(self._start)
        model.register_forward_hook(self._finish, always_call=True)
