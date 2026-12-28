"""Rank individual SmolLM2 MLPs by their effect on validation perplexity."""

import os

os.environ.setdefault("USE_TF", "0")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from w8sc4l3r.__main__ import write_json
from w8sc4l3r.router.data import load_wikitext_splits


@torch.inference_mode()
def score(model, blocks, skips):
    # Zeroing the residual contribution measures quality only. It saves no time.
    handles = []
    try:
        for i in skips:
            handles.append(model.model.layers[i].mlp.register_forward_hook(
                lambda module, inputs, output: torch.zeros_like(output)
            ))
        losses = []
        for ids in blocks.split(4):
            ids = ids.cuda()
            logits = model(input_ids=ids, use_cache=False).logits
            losses.append(F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), ids[:, 1:].flatten()))
        return torch.stack(losses).mean().exp().item()
    finally:
        for handle in handles:
            handle.remove()


def main():
    torch.set_num_threads(2)
    checkpoint = "checkpoints/SmolLM2-135M"
    base = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16
    ).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    _, val, _, _ = load_wikitext_splits(
        tokenizer, seq_len=128, max_train_tokens=2000, max_val_tokens=80000, max_test_tokens=2000
    )
    blocks = val.blocks[:32]
    baseline = score(base, blocks, [])
    scores = {i: score(base, blocks, [i]) for i in range(1, base.config.num_hidden_layers - 1)}
    order = sorted(scores, key=scores.get)
    combined = [score(base, blocks, order[:n]) for n in range(2, 8)]
    print("Lowest-impact MLP pair", order[:2], "PPL", combined[0], "base", baseline)
    write_json("lfs_v3/ablation.json", dict(base=baseline, scores=scores, order=order, combined=combined))


if __name__ == "__main__":
    main()
