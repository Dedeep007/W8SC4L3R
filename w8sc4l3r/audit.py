"""Predict input-embedding coverage from configuration and token IDs alone."""

import hashlib
import json
from pathlib import Path


ARCHITECTURES = {
    "gpt_neox": "GPTNeoXForCausalLM",
    "llama": "LlamaForCausalLM",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def json_digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def positive_integer(value):
    return type(value) is int and value > 0


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Expected a model config object.")
    family = config.get("model_type")
    if (not isinstance(family, str) or family not in ARCHITECTURES
            or config.get("architectures") != [ARCHITECTURES[family]] or config.get("auto_map")):
        raise ValueError("Supported standard implementations: GPTNeoXForCausalLM and LlamaForCausalLM.")
    for field in ("vocab_size", "hidden_size"):
        if not positive_integer(config.get(field)):
            raise ValueError(f"{field} must be a positive integer.")
    if "tie_word_embeddings" in config and type(config["tie_word_embeddings"]) is not bool:
        raise ValueError("tie_word_embeddings must be a boolean when supplied.")


def missing_ranges(seen, row_count):
    """Complement of the used rows as sorted [start, stop) pairs."""
    ranges = []
    start = 0
    for index in sorted(seen):
        if start < index:
            ranges.append([start, index])
        start = index + 1
    if start < row_count:
        ranges.append([start, row_count])
    return ranges


def audit(config, trace):
    validate_config(config)
    if (not isinstance(trace, dict) or type(trace.get("schema_version")) is not int
            or trace["schema_version"] != 1):
        raise ValueError("Expected trace schema_version 1.")
    source = trace.get("provenance")
    if source not in ("recorded_ids", "retokenized_text"):
        raise ValueError("Specify trace provenance as recorded_ids or retokenized_text.")
    config_hash = json_digest(config)
    if "config_sha256" in trace and trace["config_sha256"] != config_hash:
        raise ValueError("Trace config_sha256 does not match the supplied config.")
    records = trace.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("The trace must have at least one record.")

    seen = set()
    prompt_ids = set()
    all_prompt_lengths_known = True
    positions = 0
    rows, width = config["vocab_size"], config["hidden_size"]
    for index, record in enumerate(records):
        ids = record.get("input_ids") if isinstance(record, dict) else None
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Record {index} needs a nonempty input_ids array.")
        for token_id in ids:
            if type(token_id) is not int or not 0 <= token_id < rows:
                raise ValueError(f"Record {index} has an invalid token ID {token_id!r}.")
        if "prompt_length" in record:
            prompt_length = record["prompt_length"]
            if not positive_integer(prompt_length) or prompt_length > len(ids):
                raise ValueError(f"Record {index} has an invalid prompt_length.")
            prompt_ids.update(ids[:prompt_length])
            if "generated_ids" in record:
                generated = record["generated_ids"]
                if (not isinstance(generated, list) or not generated
                        or any(type(i) is not int or not 0 <= i < rows for i in generated)
                        or generated[:-1] != ids[prompt_length:]):
                    raise ValueError(f"Record {index} has inconsistent generated_ids.")
        else:
            all_prompt_lengths_known = False
            if "generated_ids" in record:
                raise ValueError(f"Record {index} needs prompt_length to interpret generated_ids.")
        seen.update(ids)
        positions += len(ids)

    unused = rows - len(seen)
    tied = config.get("tie_word_embeddings")
    if tied is None:
        claim = "unknown_tying"
    elif tied:
        claim = "inapplicable_shared_output"
    elif source == "retokenized_text":
        claim = "conditional_on_assumed_ids"
    else:
        claim = "unused_input_rows_are_free_on_recorded_contexts"
    return {
        "schema_version": 1,
        "architecture": config["architectures"][0],
        "config_sha256": config_hash,
        "trace_sha256": json_digest(trace),
        "provenance": source,
        "records": len(records),
        "input_positions": positions,
        "embedding_rows": rows,
        "embedding_width": width,
        "distinct_input_ids": len(seen),
        "distinct_prompt_ids": len(prompt_ids) if all_prompt_lengths_known else None,
        "additional_ids_from_fed_back_replies": len(seen - prompt_ids) if all_prompt_lengths_known else None,
        "unused_input_rows": unused,
        "unused_row_ranges_half_open": missing_ranges(seen, rows),
        "tie_word_embeddings": tied,
        "claim": claim,
        "free_input_parameters_lower_bound": unused * width if tied is False else None,
    }
