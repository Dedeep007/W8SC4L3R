"""Quality-constrained whole-MLP routing for paged NF4 models."""

import json
import math
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from .v4 import mlp_paths
from .v5 import plan_projections


def routed_plan(names, sizes, fixed, budget, mlps, skip, inventory):
    """Drop complete MLPs, retain original projection IDs and replan residency."""
    if any(type(i) is not int or not 0 < i < len(mlps) - 1 for i in skip):
        raise ValueError("V6 routes can skip only interior MLPs")
    prefixes = tuple(mlps[i] + "." for i in skip)
    omitted = tuple(i for i, name in enumerate(names) if name.startswith(prefixes))
    if len(omitted) != 3 * len(set(skip)):
        raise ValueError("Expected three projections per skipped MLP")
    live = [i for i in range(len(names)) if i not in omitted]
    # The original fixed total includes scales and biases, but excludes packed weights.
    fixed -= sum(n for k, n in inventory.items() if k.startswith(prefixes)) - sum(sizes[i] for i in omitted)
    plan = plan_projections([names[i] for i in live], [sizes[i] for i in live], fixed, budget)
    return replace(plan, resident=tuple(live[i] for i in plan.resident),
                   streamed=tuple(live[i] for i in plan.streamed), skipped=omitted)


def load_v6(folder, *, skip=(), **kwargs):
    """Compile a static route into a fresh batch-one projection-paged instance."""
    from .nf4 import load_nf4
    return load_nf4(folder, v6=True, skip=tuple(skip), **kwargs)


def read_route(path, checkpoint, int8_head):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if (report.get("version") != 6 or report.get("model") != Path(checkpoint).name
            or report.get("int8_head") is not int8_head or report.get("split") != "validation"):
        raise ValueError("Expected a V6 validation route for this checkpoint and output head")
    fit = report["calibration"]
    skip = fit["skip"]
    if skip and not any(t["skip"] == skip and t["kl"] <= fit["max_kl"]
                        and t["ppl_ratio"] <= fit["max_ppl_ratio"] for t in fit["trials"]):
        raise ValueError("Route lacks a passing cumulative validation trial")
    return tuple(skip)


@contextmanager
def _hooks(layers, factory):
    handles = []
    try:
        for i, layer in layers.items():
            handles.append(layer.register_forward_hook(factory(i)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def fit_route(model, blocks, *, candidates=12, max_skips=5, max_ppl_ratio=1.03, max_kl=0.05):
    """Measure residual contributions, then ablate on disjoint calibration inputs.

    Calibration masks the branch result after execution to preserve pager order.
    Actual inference removes the branch before planning and loading.
    """
    if model.training or blocks.ndim != 2 or blocks.size(0) < 1 or blocks.size(1) < 2:
        raise ValueError("Expected an eval model and calibration blocks")
    if blocks.size(0) > 8 or blocks.size(1) > 64:
        raise ValueError("Use at most eight 64-token blocks to bound CPU teacher storage")
    if not 1 <= candidates or not 0 <= max_skips or max_ppl_ratio <= 0 or max_kl < 0:
        raise ValueError("Invalid route constraints")
    paths = mlp_paths(model)
    layers = {i: model.get_submodule(paths[i]) for i in range(1, len(paths) - 1)}
    energy = {}

    def measure(i):
        def observe(module, args, out):
            score = out.float().square().mean() / args[0].float().square().mean().clamp_min(1e-12)
            energy[i] = energy.get(i, 0.) + score
        return observe

    def log_probs(ids):
        return model(input_ids=ids, use_cache=False).logits[0, :-1].float().log_softmax(-1)

    def nll(p, ids):
        return -p.gather(1, ids[0, 1:, None]).sum().item()

    count = blocks.size(0) * (blocks.size(1) - 1)
    with _hooks(layers, measure):
        teacher = [log_probs(ids).cpu() for ids in blocks.split(1)]
    base = sum(nll(p, ids.cpu()) for p, ids in zip(teacher, blocks.split(1))) / count
    scores = {i: s.item() / len(teacher) for i, s in energy.items()}
    ranked = sorted(scores, key=scores.get)[:candidates]

    def ablate(skip):
        loss = kl = 0.
        with _hooks({i: layers[i] for i in skip}, lambda i: lambda m, args, out: torch.zeros_like(out)):
            for ref, ids in zip(teacher, blocks.split(1)):
                p = log_probs(ids)
                loss += nll(p, ids)
                kl += F.kl_div(p, ref.to(p.device), reduction="sum", log_target=True).item()
                del p
        return dict(skip=sorted(skip), kl=kl / count, ppl_ratio=math.exp(loss / count - base))

    def accept(row):
        return row["ppl_ratio"] <= max_ppl_ratio and row["kl"] <= max_kl

    singles = [ablate([i]) for i in ranked]
    skip, trials = [], []
    for single in sorted(singles, key=lambda r: r["kl"]):
        if len(skip) >= max_skips:
            break
        if not accept(single):
            continue
        row = ablate(skip + single["skip"]) if skip else single
        trials.append(row)
        if accept(row):
            skip = row["skip"]
    return dict(skip=skip, targets=count, baseline_ppl=math.exp(base), max_kl=max_kl,
                max_ppl_ratio=max_ppl_ratio, max_skips=max_skips, energy=scores,
                singles=singles, trials=trials)
