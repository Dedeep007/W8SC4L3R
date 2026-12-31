"""Branch-aware speculative routing with one weight transfer per layer and round."""

from dataclasses import dataclass

import torch

from .v7 import _clear, _replaying, load_v7


def load_v8(folder, *, single_slot=True, max_pin_mib=0, **options):
    """Load the unmodified NF4 target for V8 replay on a dedicated stream."""
    if options.get("int8_head"):
        raise ValueError("V8 preserves the original output projection")
    return load_v7(folder, single_slot=single_slot, max_pin_mib=max_pin_mib, **options)


@dataclass(frozen=True)
class Branch:
    # Siblings share a position. The final candidate at each depth is the
    # primary token, so the next depth always sees its own causal history.
    tokens: tuple
    depths: tuple

    def choose(self, predictions, eos):
        if len(predictions) != len(self.tokens):
            raise ValueError("Expected one prediction per verification row")
        path, sibling = [0], None
        for row in range(1, len(self.tokens)):
            token = predictions[path[-1]]
            depth = self.depths[row]
            if token == eos or depth > len(path):
                break
            if token != self.tokens[row]:
                continue
            path.append(row)
            if row + 1 < len(self.tokens) and self.depths[row + 1] == depth:
                sibling = row
                break
        return path, sibling


def propose(draft, cache, prefix, budget, width, alternatives):
    """Spend a bounded row budget on a primary path and likely early forks."""
    anchor = prefix[0, -1].item()
    if not budget or prefix.max().item() >= draft.config.vocab_size:
        return Branch((anchor,), (0,))
    ids = prefix[:, cache.get_seq_length():]
    primary, forks = [], []
    # Rank forks by the draft probability of reaching their parent and
    # choosing the alternate. These heuristics affect work, never acceptance.
    reach = 1.0
    for depth in range(1, min(budget, width) + 1):
        scores = draft(input_ids=ids, use_cache=True, past_key_values=cache,
                       num_logits_to_keep=1).logits[0, -1].float()
        probs, indices = scores.softmax(-1).topk(1 + alternatives)
        probs, indices = probs.tolist(), indices.tolist()
        primary.append(indices[0])
        for p, token in zip(probs[1:], indices[1:]):
            if p * reach >= 0.035:
                forks.append((p * reach, depth, token))
        reach *= probs[0]
        if reach < 0.18:
            break
        ids = prefix.new_tensor([[indices[0]]])
    chosen = sorted(forks, reverse=True)[:alternatives]
    tokens, depths = [anchor], [0]
    for depth, token in enumerate(primary, 1):
        for _, d, other in chosen:
            if depth == d:
                tokens.append(other)
                depths.append(depth)
        tokens.append(token)
        depths.append(depth)
    return Branch(tuple(tokens), tuple(depths))


class _Snapshots:
    """Copy only alternative K/V rows, bounded by depth-independent fanout."""

    def __init__(self, cache, count):
        self.groups = (cache.key_cache, cache.value_cache)
        self.saved = [group[0].new_empty((count, len(group), *group[0].shape[:-2], 1, group[0].size(-1)))
                      for group in self.groups]

    def begin(self, start, depths):
        siblings = (i for i in range(len(depths) - 1) if depths[i] == depths[i + 1])
        self.rows = {i: (slot, start + depths[i]) for slot, i in enumerate(siblings)}

    def save(self, row, layer):
        if row in self.rows:
            slot, pos = self.rows[row]
            for saved, group in zip(self.saved, self.groups):
                saved[slot, layer].copy_(group[layer][:, :, pos:pos + 1])

    def restore(self, row):
        slot, pos = self.rows[row]
        for saved, group in zip(self.saved, self.groups):
            for layer, tensor in enumerate(group):
                tensor[:, :, pos:pos + 1].copy_(saved[slot, layer])


@torch.inference_mode()
def verify_v8(decoder, draft, prompt, first, steps, *, width=4, alternatives=3, eos=None, observe=None):
    """Verify alternate tokens at identical absolute positions using V7's per-row replay."""
    from transformers import DynamicCache

    decoder._check(prompt)
    decoder._check(first)
    if (not getattr(decoder.model, "_v7", False) or decoder.graph is not None
            or decoder.length != prompt.size(1) or first.shape != (1, 1)
            or steps < 0 or decoder.length + steps > decoder.limit or draft.training
            or draft.config.vocab_size > decoder.model.config.vocab_size
            or not 1 <= width <= 6 or not 0 <= alternatives <= 4):
        raise ValueError("Expected a fresh V8 prompt, compatible draft and bounded branch sizes")
    draft_cache = DynamicCache()
    snapshots = _Snapshots(decoder.cache, alternatives)
    tokens = [first.item()]
    prefix = torch.cat((prompt, first), 1)
    rounds = []
    while len(tokens) <= steps and tokens[-1] != eos:
        start = decoder.length
        budget = steps - len(tokens)
        # The static-cache guard also bounds the number of query rows.
        extra = min(alternatives, decoder.limit - min(budget, width) - 1)
        branch = propose(draft, draft_cache, prefix, budget, width, extra)
        stop = start + branch.depths[-1] + 1
        snapshots.begin(start, branch.depths)
        flag = _replaying.set(snapshots)
        try:
            logits = decoder.model(input_ids=prefix.new_tensor([branch.tokens]), use_cache=True,
                                   past_key_values=decoder.cache, cache_position=start + prefix.new_tensor(branch.depths),
                                   num_logits_to_keep=len(branch.tokens)).logits
            predictions = logits.argmax(-1)[0].tolist()
            path, sibling = branch.choose(predictions, eos)
            chosen = [predictions[i] for i in path]
            end = start + len(path)
            if sibling is not None:
                snapshots.restore(sibling)
            _clear(decoder.cache, end, stop)
            # The draft cached the primary at the fork, never the sibling.
            valid = end - int(sibling is not None)
            if draft_cache.get_seq_length() > valid:
                draft_cache.crop(valid)
            if observe is not None:
                observe(logits[:, path])
        except BaseException:
            _clear(decoder.cache, start, stop)
            raise
        finally:
            _replaying.reset(flag)
        decoder.length = end
        rounds.append(dict(proposed=len(branch.tokens) - 1, accepted=len(path) - 1, emitted=len(path),
                           alternatives=len(snapshots.rows), alternate_hit=sibling is not None))
        tokens.extend(chosen)
        prefix = torch.cat((prefix, prompt.new_tensor([chosen])), dim=1)
    return tokens, rounds
