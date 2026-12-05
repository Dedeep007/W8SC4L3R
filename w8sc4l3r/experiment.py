"""Capture fixed local contexts and challenge the audit on a public checkpoint."""

import hashlib
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .audit import audit, json_digest, positive_integer, read_json, validate_config


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_tokenizer(directory):
    return AutoTokenizer.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False, use_fast=True
    )


def local_model(directory):
    model = AutoModelForCausalLM.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.float32, attn_implementation="eager",
    )
    return model.cpu().eval()


@torch.inference_mode()
def capture(directory, prompts, steps, text_only=False):
    directory = Path(directory)
    config = read_json(directory / "config.json")
    validate_config(config)
    if not isinstance(prompts, list) or not prompts or not all(
        isinstance(text, str) and text.strip() for text in prompts
    ):
        raise ValueError("Expected a nonempty JSON array of nonblank prompt strings.")
    if not positive_integer(steps):
        raise ValueError("Greedy steps must be positive.")
    tokenizer = local_tokenizer(directory)
    model = None if text_only else local_model(directory)
    records = []
    for text in prompts:
        ids = tokenizer.encode(text, add_special_tokens=True)
        if not ids:
            raise ValueError("A prompt produced zero input IDs.")
        record = {"input_ids": ids, "prompt_length": len(ids)}
        if model is not None:
            generated = []
            for step in range(steps):
                if len(ids) > config["max_position_embeddings"]:
                    raise ValueError("Capture exceeds this model's configured context length.")
                output = model(input_ids=torch.tensor([ids]), use_cache=False)
                next_id = int(output.logits[0, -1].argmax())
                generated.append(next_id)
                if step + 1 == steps or next_id == tokenizer.eos_token_id:
                    break
                # Only include generated tokens actually fed into another forward pass.
                ids.append(next_id)
            record["generated_ids"] = generated
        records.append(record)
    trace = {
        "schema_version": 1,
        "provenance": "retokenized_text" if text_only else "recorded_ids",
        "config_sha256": json_digest(config),
        "tokenizer_json_sha256": file_digest(directory / "tokenizer.json"),
        "records": records,
    }
    audit(config, trace)
    return trace


def positive_control_id(tokenizer, used, row_count):
    """Choose an unused, nonspecial token a real text string encodes to alone."""
    special = set(tokenizer.all_special_ids)
    for token_id in sorted(set(tokenizer.get_vocab().values()) - special - used):
        if 0 <= token_id < row_count:
            text = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
            if text.isprintable() and text.strip().isalpha():
                if tokenizer.encode(text, add_special_tokens=False) == [token_id]:
                    return token_id
    raise ValueError("No unused round-trippable text token for the positive control.")


@torch.inference_mode()
def replay(directory, trace):
    directory = Path(directory)
    config = read_json(directory / "config.json")
    prediction = audit(config, trace)  # Freeze the prediction before loading weights.
    if prediction["tie_word_embeddings"] is None:
        raise ValueError("Replay needs explicit tie_word_embeddings in the supplied config.")
    if not prediction["unused_input_rows"]:
        raise ValueError("Every input row was used. There is no unused-row intervention to replay.")
    weights_file = directory / "model.safetensors"
    if not weights_file.is_file():
        raise ValueError("Replay expects a local, single-file model.safetensors checkpoint.")
    if ("tokenizer_json_sha256" in trace
            and trace["tokenizer_json_sha256"] != file_digest(directory / "tokenizer.json")):
        raise ValueError("Trace tokenizer_json_sha256 does not match this checkpoint.")

    tokenizer = local_tokenizer(directory)
    model = local_model(directory)
    original = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    # The two supported standard implementations tie weights by sharing a Parameter.
    tied = head is original
    if tied != prediction["tie_word_embeddings"] or (original.data_ptr() == head.data_ptr()) != tied:
        raise ValueError("Runtime weight sharing differs from the expected configuration.")
    if tuple(original.shape) != (prediction["embedding_rows"], prediction["embedding_width"]):
        raise ValueError("Runtime input embedding shape differs from the expected configuration.")

    sequences = [record["input_ids"] for record in trace["records"]]
    if max(map(len, sequences)) > config["max_position_embeddings"]:
        raise ValueError("Trace exceeds this model's configured context length.")
    used = {token_id for seq in sequences for token_id in seq}
    used_index = torch.tensor(sorted(used))
    row_count, width = original.shape
    control_id = positive_control_id(tokenizer, used, row_count)
    # Replace just the input Parameter in memory. functional_call also replaces every
    # tied reference, so a tied output head experiences exactly the same intervention.
    replacement = original.detach().clone()
    vector = torch.randn(width, generator=torch.Generator().manual_seed(42)) * 0.125
    for start, stop in prediction["unused_row_ranges_half_open"]:
        replacement[start:stop].add_(vector)
    different_rows = torch.any(replacement != original, dim=1)
    changed_rows = int(torch.count_nonzero(different_rows))
    if changed_rows != prediction["unused_input_rows"] or different_rows[used_index].any():
        raise ValueError("The changed rows differ from the predeclared unused rows.")
    name = next(name for name, param in model.named_parameters() if param is original)

    def compare(ids):
        kwargs = {"input_ids": torch.tensor([ids]), "use_cache": False}
        before = model(**kwargs).logits
        after = torch.func.functional_call(
            model, {name: replacement}, (), kwargs, tie_weights=True
        ).logits
        difference = (after - before).abs()
        if not torch.isfinite(difference).all():
            raise ValueError("A non-finite logit difference invalidates this comparison.")
        return {
            "positions": len(ids),
            "logits_compared": difference.numel(),
            "unequal_logits": int(torch.count_nonzero(difference)),
            "max_abs_logit_delta": float(difference.max()),
            "max_delta_on_used_output_ids": float(difference.index_select(-1, used_index).max()),
        }

    contexts = [compare(ids) for ids in sequences]
    control = compare([control_id])
    peak = max(row["max_abs_logit_delta"] for row in contexts)
    same_used_columns = all(row["max_delta_on_used_output_ids"] == 0 for row in contexts)
    checks = {
        "recorded_logits_follow_tying_prediction": (peak > 0) if tied else (peak == 0),
        "used_output_columns_unchanged_on_recorded_contexts": same_used_columns,
        "new_token_context_changes_logits": control["max_abs_logit_delta"] > 0,
    }
    tokenizer_ids = set(tokenizer.get_vocab().values()) & set(range(row_count))
    return {
        "prediction": prediction,
        "checkpoint_safetensors_sha256": file_digest(weights_file),
        "runtime": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                    "device": "cpu", "dtype": "float32", "threads": torch.get_num_threads()},
        "intervention": {"rows_changed": changed_rows, "seed": 42, "scale": 0.125,
                         "shared_input_output_parameter": tied},
        "rows_without_tokenizer_entries": row_count - len(tokenizer_ids),
        "unused_rows_with_tokenizer_entries": len(tokenizer_ids - used),
        "recorded_contexts": contexts,
        "all_recorded_logits": sum(row["logits_compared"] for row in contexts),
        "unequal_recorded_logits": sum(row["unequal_logits"] for row in contexts),
        "max_recorded_abs_logit_delta": peak,
        "positive_control": dict(control, input_id=control_id, text=tokenizer.decode([control_id])),
        "checks": checks,
        "passed": all(checks.values()),
    }
