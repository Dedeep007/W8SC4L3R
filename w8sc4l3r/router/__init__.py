"""Lightweight pluggable Weight Scaling Router for causal language models."""

from .adapter import LayerStats, RoutedCausalLM, RoutingStats, SUPPORTED_MODEL_TYPES, attach_router
from .evaluate import benchmark_latency, check_input_sensitivity, evaluate_router, pareto_sweep
from .generic import (
    CompatibilityReport,
    GenericBlockSpec,
    GenericLayerStats,
    GenericRoutedModel,
    GenericRoutingStats,
    MlpBlockSpec,
    inspect_model_compatibility,
)
from .losses import RouterLossConfig, budget_weight_scale, compute_router_loss
from .model import LayerDecision, RouterConfig, WeightScaleRouter
from .prefill import CudaGraphPrefill
from .nf4 import load_nf4
from .v5 import load_v5
from .v6 import load_v6
from .v7 import enable_layer_graphs, load_v7, verify_v7
from .v8 import load_v8, verify_v8
from .decode import GreedyDecoder
from .v4 import Placement, calibrate, kv_bytes, mlp_paths, plan_placement, route_mlps
from .trainer import TrainConfig, train_router

__all__ = [
    "CompatibilityReport",
    "CudaGraphPrefill",
    "GreedyDecoder",
    "Placement",
    "calibrate",
    "kv_bytes",
    "load_nf4",
    "load_v5",
    "load_v6",
    "enable_layer_graphs",
    "load_v7",
    "verify_v7",
    "load_v8",
    "verify_v8",
    "mlp_paths",
    "plan_placement",
    "route_mlps",
    "GenericBlockSpec",
    "GenericLayerStats",
    "GenericRoutedModel",
    "GenericRoutingStats",
    "LayerDecision",
    "LayerStats",
    "MlpBlockSpec",
    "RoutedCausalLM",
    "RouterConfig",
    "RouterLossConfig",
    "RoutingStats",
    "SUPPORTED_MODEL_TYPES",
    "TrainConfig",
    "WeightScaleRouter",
    "attach_router",
    "benchmark_latency",
    "budget_weight_scale",
    "check_input_sensitivity",
    "compute_router_loss",
    "evaluate_router",
    "inspect_model_compatibility",
    "pareto_sweep",
    "train_router",
]
