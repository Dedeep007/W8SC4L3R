# W8SC4L3R

<img src="assets/balance.svg" alt="Weight Scaler balance" width="56" height="56">

**Weight Scaler** audits which input-embedding weights a language-model transcript could have exercised. Give it a supported model configuration and the exact token IDs fed to the model. It identifies unused rows and, for an untied input table, computes how many individual weights can vary freely on those contexts.

In the included Pythia-70M experiment, changing 50,250 unused rows left all 3,470,976 recorded next-token scores identical. On SmolLM2-135M, the input table also supplies the output weights, and the same intervention changed 3,387,762 scores. [Experiment report](RESULTS.md)

## Run the audit

From this checkout, run the following with Python 3.9 or newer. The included traces and configs are enough for this part.

~~~
python -m w8sc4l3r audit examples/pythia-70m/config.json examples/pythia-70m/trace.json
python -m w8sc4l3r audit examples/SmolLM2-135M/config.json examples/SmolLM2-135M/trace.json
python -m unittest discover -s tests -v
~~~

Add `--out audit.json` to save the counts, input fingerprints and unused row ranges. A range `[a, b]` includes row `a` and excludes row `b`. Configuration support covers the standard Hugging Face `GPTNeoXForCausalLM` and `LlamaForCausalLM` implementations.

## Supply your own trace

Each record is one independent, unpadded token sequence. Include every input consumed for the predictions under study, including special tokens, prompt templates, conversation history and generated tokens fed back into the model. For cached generation, include the prefix represented by the cache. A final sampled token counts as an input only if a later step consumed it.

~~~json
{
  "schema_version": 1,
  "provenance": "recorded_ids",
  "records": [
    {"input_ids": [12, 47, 12]},
    {"input_ids": [9, 47]}
  ]
}
~~~

`recorded_ids` means the caller observed those inputs at runtime. For rendered text, use `retokenized_text` and interpret the result as conditional on the assumed encoding. The optional `prompt_length` field enables a comparison of prompt-only coverage with coverage after feeding replies back in. The included captures also store the selected output IDs in `generated_ids`.

## Reproduce the checkpoint experiment

The replay uses CPU PyTorch, the standard Transformers implementations, a fast tokenizer and a local single-file safetensors checkpoint. Both CLI runs load checkpoints locally. The following download commands fetch the revisions used for the published result. Python 3.9, PyTorch 2.7.1 and Transformers 4.46.1 were used for these runs.

~~~
python -m pip install -r requirements-replay.txt
huggingface-cli download EleutherAI/pythia-70m --revision a39f36b100fe8a5377810d56c3f4789b9c53ac42 --include "*.json" "model.safetensors" --local-dir checkpoints/pythia-70m
huggingface-cli download HuggingFaceTB/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --include "*.json" "model.safetensors" --local-dir checkpoints/SmolLM2-135M
python -m w8sc4l3r replay checkpoints/pythia-70m examples/pythia-70m/trace.json --out pythia-replay.json
python -m w8sc4l3r replay checkpoints/SmolLM2-135M examples/SmolLM2-135M/trace.json --out smollm-replay.json
~~~

To freeze a new trace, supply a JSON array of prompt strings. Capture makes up to three greedy predictions per prompt by default and stops early on the tokenizer's end-of-sequence ID. It records the IDs as supplied to each forward pass, consolidating a growing prefix into its final consumed sequence. For rendered text, `--text-only` skips inference and records the tokenization assumption.

~~~
python -m w8sc4l3r capture checkpoints/pythia-70m examples/prompts.json --steps 3 --out my-trace.json
python -m w8sc4l3r audit checkpoints/pythia-70m/config.json my-trace.json
python -m w8sc4l3r capture checkpoints/pythia-70m examples/prompts.json --text-only --out assumed-trace.json
~~~

## Interpret the result

- **Untied table.** Let `V` be the number of embedding rows, `D` the width and `U` the set of distinct input IDs. The lookup reads only rows in `U`. Holding the rest of the model fixed, the `(V − |U|) × D` remaining entries can vary independently while preserving the next-token scores at every recorded position. Some table rows may be padding beyond the tokenizer vocabulary. Replay reports these separately.
- **Tied table.** An input ID can be absent from every context while its weight row still scores a possible next token. The audit reports the unused input rows and returns `null` for this bound. It also returns `null` when the configuration omits the tying setting.
- **New contexts.** A previously unused token can make a changed row observable. The positive control tests this directly. The bound applies to the supplied contexts and leaves the values of the visited rows unresolved.

Each example contains the pinned configuration, frozen trace, predeclared prediction and measured replay. Per-context scores, the checkpoint hash, software versions and the effect of introducing a new token are in the replay JSON. [Pythia-70M run](examples/pythia-70m/replay.json) · [SmolLM2-135M run](examples/SmolLM2-135M/replay.json)

## Weight Scaling Router

See the [router guide](w8sc4l3r/router/README.md) for training, fine-tuning, sparse inference and measured CUDA benchmarks on SmolLM2-135M. Install the optional dependencies with `python -m pip install -r requirements-router.txt`. Weights and resumable checkpoints remain local under `lfs/`, `lfs_v2/` and `lfs_v3/`.
