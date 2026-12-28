"""Batch-one greedy verification with a local, vocabulary-compatible draft."""

from pathlib import Path

import torch

from .v4 import MIB
from .v5 import check_mapping_budget


def load_draft(folder, tokenizer, cap_bytes, check, *, compact=False):
    """Load a small Qwen draft, optionally packing its projections, then budget the target."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    folder = Path(folder)
    config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    size = (folder / "model.safetensors").stat().st_size
    if (config.model_type != "qwen2" or getattr(config, "auto_map", None)
            or getattr(config, "quantization_config", None) or not config.tie_word_embeddings
            or size > 1024 * MIB or cap_bytes < size + 2048 * MIB):
        raise ValueError("Expected a small local tied Qwen2 BF16 draft and adequate target budget")
    check()
    check_mapping_budget(size + 1024 * MIB)
    draft_tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    vocab = draft_tokenizer.get_vocab()
    if vocab != tokenizer.get_vocab():
        raise ValueError("Incompatible draft token IDs")
    del draft_tokenizer, vocab
    options = {}
    if compact:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        )
    draft = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, **options,
    ).eval()
    if compact:
        torch.cuda.empty_cache()
    check()
    # Account for allocator rounding and leave room for the draft's activations.
    remaining = cap_bytes - torch.cuda.memory_reserved() - 96 * MIB
    if remaining < 2048 * MIB:
        raise MemoryError("Insufficient budget for the verifier")
    return draft, remaining


def _draft(draft, prefix, count):
    """Rebuild from the confirmed prefix each round, never from rejected tokens."""
    from transformers import DynamicCache
    if count == 0 or prefix.max().item() >= draft.config.vocab_size:
        return prefix[:, :0]
    cache = DynamicCache()
    ids = prefix
    result = []
    for _ in range(count):
        out = draft(input_ids=ids, use_cache=True, past_key_values=cache, num_logits_to_keep=1)
        ids = out.logits.argmax(-1)
        result.append(ids)
    return torch.cat(result, dim=1)


def accepted_tokens(predictions, guesses, eos=None):
    """Accept the common prefix and the verifier's first correction or bonus."""
    if len(predictions) != len(guesses) + 1:
        raise ValueError("Expected one extra target prediction")
    for i, actual in enumerate(predictions):
        if actual == eos or i == len(guesses) or actual != guesses[i]:
            return predictions[:i + 1], i + int(actual == eos and i < len(guesses) and guesses[i] == eos)


@torch.inference_mode()
def verify(decoder, draft, prompt, first, steps, *, width=3, eos=None):
    """Continue after decoder.start(prompt). The first prediction is already known.

    Return all generated IDs, including the first. The static target cache only
    contains the prompt and confirmed tokens before the final prediction.
    """
    decoder._check(prompt)
    if (decoder.graph is not None or decoder.length != prompt.size(1)
            or not 1 <= width <= 6 or steps < 0 or decoder.length + steps > decoder.limit
            or first.shape != (1, 1) or draft.training):
        raise ValueError("Expected a fresh eager prompt and bounded verification width and length")
    decoder._check(first)
    if draft.config.vocab_size > decoder.model.config.vocab_size:
        raise ValueError("Draft may propose IDs outside the target embedding table")
    tokens = [first.item()]
    rounds = []
    prefix = torch.cat((prompt, first), dim=1)
    while len(tokens) <= steps and tokens[-1] != eos:
        count = min(width, steps - len(tokens))
        guesses = _draft(draft, prefix, count)
        ids = torch.cat((prefix[:, -1:], guesses), dim=1)
        start = decoder.length
        stop = start + ids.size(1)
        positions = torch.arange(start, stop, device=decoder.device)
        out = decoder.model(input_ids=ids, use_cache=True, past_key_values=decoder.cache,
                            cache_position=positions, num_logits_to_keep=ids.size(1))
        predictions = out.logits.argmax(-1)[0].tolist()
        chosen, hits = accepted_tokens(predictions, guesses[0].tolist(), eos)
        decoder.length += len(chosen)
        if decoder.length < stop:
            # Clear rejected entries in every layer. The next call overwrites
            # the correction position, using the same absolute RoPE indices.
            for cache in (decoder.cache.key_cache, decoder.cache.value_cache):
                for tensor in cache:
                    tensor[:, :, decoder.length:stop].zero_()
        rounds.append(dict(proposed=guesses.size(1), accepted=hits, emitted=len(chosen)))
        tokens.extend(chosen)
        prefix = torch.cat((prefix, prompt.new_tensor([chosen])), dim=1)
    return tokens, rounds
