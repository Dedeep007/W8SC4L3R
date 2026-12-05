# W8SC4L3R experiment results

6 December 2026

**On Pythia-70M, 25,728,000 input-embedding parameters could vary freely over the four recorded sequences.** The replay changed every unused input row in memory. All 3,470,976 next-token scores on those sequences remained numerically identical. SmolLM2-135M provided a counterexample for shared input and output weights.

| Measurement | Pythia-70M | SmolLM2-135M |
|---|---:|---:|
| Runtime input and output weights | Separate | Shared |
| Input positions across four sequences | 69 | 69 |
| Distinct prompt token IDs | 50 | 50 |
| Additional distinct IDs from replies fed back in | 4 | 4 |
| Input table shape, rows × width | 50,304 × 512 | 49,152 × 576 |
| Unused input rows changed | 50,250 | 49,098 |
| Changed rows that have tokenizer entries | 50,223 | 49,098 |
| Logits compared at recorded positions | 3,470,976 | 3,391,488 |
| Logits that changed | 0 | 3,387,762 |
| Maximum absolute logit change | 0 | 11.247451 |
| Maximum change on output IDs that appeared as inputs | 0 | 0 |
| Maximum change on a fresh one-token context, `B` | 16.851318 | 16.316139 |

A logit is the raw score for one possible next token. Each comparison covered the entire output vocabulary at every position. Printed maxima are rounded to six decimal places.

## Why the models behaved differently

Pythia's input lookup touched 54 rows. The other 50,250 rows had no path into the predictions on those contexts, so each of their 512 entries could vary independently. This is an architectural lower bound. The numerical experiment tested one specific change to those rows. Of the 50,250, 27 were configured rows without a corresponding tokenizer entry. [Pythia checkpoint and configuration](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42)

On SmolLM2 the same table is also used to score every possible next token. For every one of the 69 positions, all 49,098 modified output columns changed. The 54 untouched columns retained their original scores. This directly identifies the output table as the path by which the intervention affected those predictions. [SmolLM2 checkpoint and configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)

Feeding generated tokens back into Pythia added four distinct IDs to the 50 already in the prompts. This reduced the lower bound by 2,048 entries. That counts newly exercised weights. Their numerical values remain unknown from this count.

## How to reproduce the measurement

1. Tokenize the four prompts in `examples/prompts.json` with each pinned checkpoint's tokenizer. Make up to three greedy forward passes per prompt. Freeze the consumed IDs. An emitted token that never enters a subsequent step stays outside input coverage.
2. Compute the unused row ranges from the configuration and frozen IDs. This prediction uses zero weight values.
3. Load the local safetensors checkpoint in CPU float32 evaluation mode. Verify the input and output parameters' sharing relationship. Add the same seeded random vector to every predicted unused row in a private tensor copy. Check that the set of rows actually changed equals the predicted set.
4. Run the original and modified weights on each full frozen sequence, keeping its tokens fixed. Compare every logit at every position. Feed `B` separately as an unused ordinary token. It round-trips to ID 35 for Pythia and ID 50 for SmolLM2.

The replay used PyTorch 2.7.1, Transformers 4.46.1, eager attention, two CPU threads and no generation cache. The perturbation used seed 42 and scale 0.125. Each model's example directory contains its config, trace, prediction and replay. The replay JSON includes full-precision differences and the SHA-256 digest of the loaded weights.

The experiment establishes a property of input embeddings on these fixed contexts. Claims about original values elsewhere in a checkpoint, new inputs or a service's hidden prompt formatting require additional evidence.
