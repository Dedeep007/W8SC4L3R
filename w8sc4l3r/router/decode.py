"""Batch-one greedy inference with an optional replayable single-token graph."""

import torch


class GreedyDecoder:
    """One stateful decoder per model and CUDA stream. Call start for each prompt."""

    @torch.inference_mode()
    def __init__(self, model, max_tokens=128, *, graph=False):
        from transformers import StaticCache

        if model.training or not 1 <= max_tokens <= getattr(model, "_v4_max_tokens", model.config.max_position_embeddings):
            raise ValueError("Expected an eval model and a valid context limit")
        if graph and (getattr(model, "_v4_paged", False) or hasattr(model, "_v5_device")):
            raise ValueError("CUDA graphs require a resident placement")
        device = getattr(model, "_v5_device", model.get_input_embeddings().weight.device)
        if device.type != "cuda":
            raise ValueError("CUDA required")
        self.model = model
        self.device = device
        self.stream = torch.cuda.current_stream(device)
        self.limit = max_tokens
        self.length = None
        self.cache = StaticCache(config=model.config, batch_size=1, max_cache_len=max_tokens,
                                 device=device, dtype=torch.bfloat16 if hasattr(model, "_v5_device")
                                 else model.get_input_embeddings().weight.dtype)
        self.token = torch.zeros((1, 1), device=device, dtype=torch.long)
        self.pos = torch.zeros(1, device=device, dtype=torch.long)
        self.graph = None
        if graph:
            with torch.cuda.device(device):
                side = torch.cuda.Stream(device=device)
                side.wait_stream(self.stream)
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self._forward(self.token, self.pos)
                self.stream.wait_stream(side)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=side):
                    self.output = self._forward(self.token, self.pos)

    def _forward(self, ids, positions):
        kwargs = {"num_logits_to_keep": 1} if hasattr(self.model, "_v5_device") else {}
        return self.model(input_ids=ids, use_cache=True, past_key_values=self.cache,
                          cache_position=positions, **kwargs).logits[:, -1:, :]

    def _check(self, ids):
        if (ids.device != self.device or ids.dtype != torch.long or ids.ndim != 2 or ids.size(0) != 1
                or torch.cuda.current_stream(self.device) != self.stream):
            raise ValueError("Use one torch.long sequence on the original CUDA device and stream")

    @torch.inference_mode()
    def start(self, ids):
        self._check(ids)
        if not 1 <= ids.size(1) <= self.limit:
            raise ValueError("Prompt exceeds the cache budget or is empty")
        self.length = None
        self.cache.reset()
        result = self._forward(ids, torch.arange(ids.size(1), device=self.device))
        self.length = ids.size(1)
        return result.clone()

    @torch.inference_mode()
    def step(self, ids):
        self._check(ids)
        if self.length is None or self.length >= self.limit or ids.size(1) != 1:
            raise ValueError("Start a prompt and supply one token within the cache budget")
        self.pos.fill_(self.length)
        if self.graph is None:
            result = self._forward(ids, self.pos)
        else:
            self.token.copy_(ids)
            with torch.cuda.device(self.device):
                self.graph.replay()
            result = self.output.clone()
        self.length += 1
        return result

    @torch.inference_mode()
    def generate(self, ids, new_tokens):
        if new_tokens < 1 or ids.size(1) + new_tokens > self.limit:
            raise ValueError("Requested output exceeds the cache budget")
        tokens = [self.start(ids).argmax(-1)]
        for _ in range(new_tokens - 1):
            tokens.append(self.step(tokens[-1]).argmax(-1))
        return torch.cat(tokens, dim=1)
