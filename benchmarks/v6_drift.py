"""Reproduce the first disputed token from clean KV caches, without a rejection."""

import argparse
import json
from pathlib import Path

from .router_v6 import (GreedyDecoder, MIB, ResourceGuard, available_budget, load_draft,
                        load_v6, load_wikitext_splits, torch, transformers)
from w8sc4l3r.router.verify import _draft, verify


def describe(logits, disputed):
    top = logits.float().topk(2).values
    return dict(prediction=logits.argmax().item(), margin=(top[0] - top[1]).item(),
                disputed_logits=logits[disputed].float().tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    check = ResourceGuard()
    check()
    cap = available_budget(4480, "cuda:0")
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    path = Path("checkpoints/Qwen2.5-14B-Instruct-bnb-4bit")
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    _, _, test, _ = load_wikitext_splits(tokenizer, seq_len=64, max_train_tokens=128,
                                         max_val_tokens=128, max_test_tokens=2048)
    draft, remaining = load_draft("checkpoints/Qwen2.5-0.5B-Instruct", tokenizer, cap, check)
    model, _, _ = load_v6(path, limit_mib=remaining / MIB, max_tokens=128, int8_head=True, check=check)
    decoder = GreedyDecoder(model, 128)
    samples = {key: json.loads((args.folder / f"long-{key}.json").read_text())["greedy"]["samples"]
               for key in ("dense", "3", "5")}
    rows = []
    for width in ("3", "5"):
        for control, trial in zip(samples["dense"], samples[width]):
            a, b = control["greedy_ids"], trial["greedy_ids"]
            if a == b:
                continue
            i = next(j for j in range(len(a)) if a[j] != b[j])
            if not i or control["block"] != trial["block"]:
                raise ValueError("Different prefill or mismatched prompt")
            prompt = test[control["block"]].unsqueeze(0).cuda()
            history = prompt.new_tensor([a[:i]])
            # Rebuild all confirmed positions one at a time.
            decoder.start(prompt)
            for token in history.split(1, dim=1):
                single = decoder.step(token)[0, 0]
            start = 0
            for step in trial["rounds"]:
                if start + step["emitted"] >= i:
                    break
                start += step["emitted"]
            # Replay the last verification block, with no stale draft slots.
            decoder.start(prompt)
            for token in history[:, :start].split(1, dim=1):
                if token.numel():
                    decoder.step(token)
            prefix = torch.cat((prompt, history[:, :start + 1]), dim=1)
            guesses = _draft(draft, prefix, step["proposed"])
            ids = torch.cat((prefix[:, -1:], guesses), dim=1)
            if not torch.equal(ids[:, :i - start], history[:, start:]):
                raise ValueError("Disputed target prefixes differ")
            pos = torch.arange(decoder.length, decoder.length + ids.size(1), device=prompt.device)
            batch = model(input_ids=ids, use_cache=True, past_key_values=decoder.cache,
                          cache_position=pos).logits[0, i - start - 1]
            pair = [a[i], b[i]]
            row = dict(block=control["block"], width=int(width), token_index=i, original_pair=pair,
                       fresh_single=describe(single, pair), fresh_batched=describe(batch, pair))
            # Repeat the original round history up to the disputed block.
            # Capture logits before the decoder accepts/rejects any positions.
            first = decoder.start(prompt).argmax(-1)
            dirty = []

            def inspect_cache(module, args, kwargs):
                tail = decoder.length
                dirty.append(torch.stack([
                    torch.count_nonzero(tensor[:, :, tail:])
                    for group in (decoder.cache.key_cache, decoder.cache.value_cache)
                    for tensor in group
                ]).sum())

            def observe(module, args, out):
                if decoder.length == prompt.size(1) + start:
                    row["original_history"] = describe(out.logits[0, i - start - 1], pair)

            before = model.register_forward_pre_hook(inspect_cache, with_kwargs=True)
            after = model.register_forward_hook(observe)
            try:
                actual, _ = verify(decoder, draft, prompt, first, len(b) - 1, width=int(width))
            finally:
                before.remove()
                after.remove()
            row["nonzero_future_cache_entries_per_round"] = [n.item() for n in dirty]
            row["reproduced"] = actual == b
            print(row)
            rows.append(row)
    check()
    report = dict(disagreements=rows, peak_reserved=torch.cuda.max_memory_reserved(),
                  min_sampled_free_vram=check.min_vram, peak_sampled_gpu_c=check.peak)
    (args.folder / "drift.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
