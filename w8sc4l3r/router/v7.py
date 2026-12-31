"""Share weight transfers across proposals with single-position target kernels."""

from contextvars import ContextVar

import torch
from torch import nn

from .verify import accepted_tokens


_replaying = ContextVar("v7_replaying", default=False)


class _Replay:
    """One single-position capture per layer, bound to one static target cache."""

    def __init__(self, layer, x, kwargs, pool, stream):
        self.graph = torch.cuda.CUDAGraph()
        self.cache = kwargs["past_key_value"]
        self.x = x.clone()
        self.fields = ("attention_mask", "position_ids", "cache_position")
        self.inputs = {key: kwargs[key].clone() for key in self.fields}
        self.rotary = tuple(t.clone() for t in kwargs["position_embeddings"])
        static = dict(kwargs, **self.inputs, position_embeddings=self.rotary)
        current = torch.cuda.current_stream(x.device)
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                # Warm up at the same index. StaticCache uses indexed replacement.
                layer(self.x, **static)
                self.graph.capture_begin(pool=pool)
                try:
                    self.output = layer(self.x, **static)[0]
                finally:
                    self.graph.capture_end()
        finally:
            # Even after failed capture, finish side-stream work before KV rollback.
            current.wait_stream(stream)

    def run(self, x, kwargs):
        if self.cache is not kwargs["past_key_value"]:
            raise ValueError("Graph replay requires the original target cache")
        self.x.copy_(x)
        for key in self.fields:
            self.inputs[key].copy_(kwargs[key])
        for target, source in zip(self.rotary, kwargs["position_embeddings"]):
            target.copy_(source)
        self.graph.replay()
        # The graph pool can be reused as soon as the next position runs.
        return self.output.clone()


def enable_layer_graphs(model):
    """Opt into serialized layer replay on a dedicated inference instance."""
    if not getattr(model, "_v7", False) or model.training:
        raise ValueError("Expected a V7 eval model")
    if any(layer.capture is not None for layer in model.model.layers):
        raise ValueError("Layer graph replay is already enabled")
    pool = torch.cuda.graph_pool_handle()
    stream = torch.cuda.Stream(device=model._v5_device)
    for layer in model.model.layers:
        layer.capture = pool, stream


class _Layer(nn.Module):
    """Pager hooks surround the entire group, never individual positions."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.capture = self.replay = None

    def forward(self, x, **kwargs):
        replay = _replaying.get()
        if not replay or (x.size(1) == 1 and not self.capture):
            return self.layer(x, **kwargs)
        mask = kwargs["attention_mask"]
        if mask is None or mask.ndim != 4 or kwargs["output_attentions"] or not kwargs["use_cache"]:
            raise ValueError("V7 verification requires static, causal, batch-one attention")
        parts = []
        for i in range(x.size(1)):
            s = slice(i, i + 1)
            one = dict(kwargs, attention_mask=mask[:, :, s, :],
                       position_ids=kwargs["position_ids"][:, s],
                       cache_position=kwargs["cache_position"][s],
                       position_embeddings=tuple(t[:, s] for t in kwargs["position_embeddings"]))
            if self.capture:
                if self.replay is None:
                    self.replay = _Replay(self.layer, x[:, s], one, *self.capture)
                parts.append(self.replay.run(x[:, s], one))
            else:
                parts.append(self.layer(x[:, s], **one)[0])
            if replay is not True:
                replay.save(i, self.layer.self_attn.layer_idx)
        return torch.cat(parts, 1), kwargs["past_key_value"]


class _Rows(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x):
        if not _replaying.get() or x.size(1) == 1:
            return self.op(x)
        return torch.cat([self.op(row) for row in x.split(1, dim=1)], dim=1)


def install_replay(model):
    """Install before attaching the layer pager. Ordinary prefill is unchanged."""
    if getattr(model, "_v7", False) or model.config.model_type != "qwen2":
        raise ValueError("Expected an unwrapped Qwen2 target")
    for i, layer in enumerate(model.model.layers):
        model.model.layers[i] = _Layer(layer)
    model.model.norm = _Rows(model.model.norm)
    model.lm_head = _Rows(model.lm_head)
    model._v7 = True


def load_v7(folder, **kwargs):
    from .nf4 import load_nf4
    return load_nf4(folder, v7=True, **kwargs)


def _clear(cache, start, stop):
    if start < stop:
        for group in (cache.key_cache, cache.value_cache):
            for entry in group:
                entry[:, :, start:stop].zero_()


class ProposalRouter:
    """Bound lookahead by recent acceptance and draft confidence."""

    def __init__(self, width, adaptive):
        if not 1 <= width <= 6:
            raise ValueError("Draft width must be between 1 and 6")
        self.width = width
        self.limit = min(width, 3) if adaptive else width
        self.adaptive = adaptive

    def update(self, proposed, accepted):
        if not self.adaptive or not proposed:
            return
        if accepted == 0:
            self.limit = max(1, self.limit - 1)
        elif accepted == proposed:
            self.limit = min(self.width, self.limit + 1)

    def propose(self, draft, cache, prefix, budget):
        if not budget or prefix.max().item() >= draft.config.vocab_size:
            return prefix[:, :0]
        ids = prefix[:, cache.get_seq_length():]
        result = []
        for _ in range(min(self.limit, budget)):
            scores = draft(input_ids=ids, use_cache=True, past_key_values=cache,
                           num_logits_to_keep=1).logits
            if self.adaptive and result:
                best = scores[0, -1].topk(2).values
                if (best[0] - best[1]).item() < 0.75:
                    break
            ids = scores.argmax(-1)
            result.append(ids)
        return torch.cat(result, dim=1)


@torch.inference_mode()
def verify_v7(decoder, draft, prompt, first, steps, *, width=4, adaptive=True, eos=None, observe=None):
    """Continue an eager decoder after start(). Only committed KV rows survive."""
    from transformers import DynamicCache

    decoder._check(prompt)
    decoder._check(first)
    if (not getattr(decoder.model, "_v7", False) or decoder.graph is not None
            or decoder.length != prompt.size(1) or first.shape != (1, 1)
            or steps < 0 or decoder.length + steps > decoder.limit or draft.training
            or draft.config.vocab_size > decoder.model.config.vocab_size):
        raise ValueError("Expected a fresh V7 prompt, compatible draft and bounded length")
    router = ProposalRouter(width, adaptive)
    draft_cache = DynamicCache()
    tokens = [first.item()]
    prefix = torch.cat((prompt, first), 1)
    rounds = []
    while len(tokens) <= steps and tokens[-1] != eos:
        reused = draft_cache.get_seq_length()
        guesses = router.propose(draft, draft_cache, prefix, steps - len(tokens))
        ids = torch.cat((prefix[:, -1:], guesses), dim=1)
        start = decoder.length
        stop = start + ids.size(1)
        flag = _replaying.set(True)
        try:
            logits = decoder.model(input_ids=ids, use_cache=True, past_key_values=decoder.cache,
                                   cache_position=torch.arange(start, stop, device=decoder.device),
                                   num_logits_to_keep=ids.size(1)).logits
            chosen, hits = accepted_tokens(logits.argmax(-1)[0].tolist(), guesses[0].tolist(), eos)
            end = start + len(chosen)
            _clear(decoder.cache, end, stop)
            # A fully accepted round can leave the draft one position behind.
            # Never extend its cache by cropping. Feed the missing suffix next.
            if draft_cache.get_seq_length() > end:
                draft_cache.crop(end)
            if observe is not None:
                observe(logits[:, :len(chosen)])
        except BaseException:
            _clear(decoder.cache, start, stop)
            raise
        finally:
            _replaying.reset(flag)
        decoder.length = end
        router.update(guesses.size(1), hits)
        rounds.append(dict(proposed=guesses.size(1), accepted=hits, emitted=len(chosen),
                           draft_reused=reused))
        tokens.extend(chosen)
        prefix = torch.cat((prefix, prompt.new_tensor([chosen])), dim=1)
    return tokens, rounds
