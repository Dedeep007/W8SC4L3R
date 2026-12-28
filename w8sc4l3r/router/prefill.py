"""Fixed-shape, uncached inference for repeated scoring on CUDA."""

from contextlib import nullcontext
from typing import Optional

import torch

from .adapter import RoutedCausalLM
from .model import WeightScaleRouter


class CudaGraphPrefill:
    """Capture full-prompt logits for a dense base or a token router.

    Requires a dedicated, unwrapped model in eval mode, unpadded input IDs,
    and fixed device, shape, dtype, weights and routing parameters. Rebuild after
    changing any of these. Use one instance per stream and serialize calls.
    Captures dense hard masking, with no sparse dispatch, KV cache or stats.
    Returned inference tensors own their storage across replays.
    """

    @torch.inference_mode()
    def __init__(self, model, example_ids: torch.Tensor, router: Optional[WeightScaleRouter] = None):
        if not example_ids.is_cuda or example_ids.ndim != 2 or not example_ids.numel():
            raise ValueError("Expected a nonempty 2D CUDA input_ids tensor")
        if example_ids.dtype != torch.long:
            raise ValueError("Expected torch.long input_ids")
        if router is not None and router.config.routing_scope != "token":
            raise ValueError("Graph prefill requires a token router")
        device = example_ids.device
        for module in (model, router):
            if module is None:
                continue
            if any(m.training for m in module.modules()):
                raise ValueError("Call eval() before capture")
            if any(t.device != device for t in (*module.parameters(), *module.buffers())):
                raise ValueError("Move all parameters and buffers to the input device before capture")

        # Keep all storage referenced by the graph alive after detaching the adapter.
        self._model = model
        self._router = router
        self._ids = example_ids.contiguous().clone()
        self._stream = torch.cuda.current_stream(device)
        adapter = nullcontext()
        if router is not None:
            adapter = RoutedCausalLM(model, router, mode="dense_hard", freeze_base=False)
            adapter.collect_stats = False
        with torch.cuda.device(device), adapter:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(self._stream)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    model(input_ids=self._ids, use_cache=False)
            self._stream.wait_stream(stream)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._logits = model(input_ids=self._ids, use_cache=False).logits

    @torch.inference_mode()
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        if (input_ids.shape != self._ids.shape or input_ids.device != self._ids.device
                or input_ids.dtype != self._ids.dtype):
            raise ValueError("Input shape, device and dtype must match the captured example")
        if torch.cuda.current_stream(input_ids.device) != self._stream:
            raise ValueError("Replay on the same stream used to construct CudaGraphPrefill")
        with torch.cuda.device(input_ids.device):
            self._ids.copy_(input_ids)
            self._graph.replay()
            return self._logits.clone()
