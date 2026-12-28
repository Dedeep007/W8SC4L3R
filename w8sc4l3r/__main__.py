"""Command line interface for Weight Scaler."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .audit import audit, read_json


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def describe(prediction):
    count = prediction["free_input_parameters_lower_bound"]
    scope = prediction["claim"]
    print(f"{prediction['records']} records, {prediction['input_positions']} input positions, "
          f"{prediction['distinct_input_ids']:,} distinct input IDs.")
    if prediction["provenance"] == "retokenized_text":
        print("Token IDs were reconstructed from text. Coverage depends on this encoding.")
    print(f"Unused embedding rows: {prediction['unused_input_rows']:,} of "
          f"{prediction['embedding_rows']:,}.")
    if count is None:
        if scope == "unknown_tying":
            print("Weight tying is unspecified. The unused-row bound is undetermined.")
        else:
            print("The shared output head also uses the embedding table. The unused-row bound does not apply.")
    else:
        qualifier = "Assuming these re-tokenized IDs" if scope == "conditional_on_assumed_ids" else "On these recorded IDs"
        print(f"{qualifier}, at least {count:,} input-embedding parameters can vary freely.")
    if prediction["distinct_prompt_ids"] is not None:
        print(f"Prompt IDs: {prediction['distinct_prompt_ids']:,} distinct. "
              f"Additional IDs from replies fed back in: {prediction['additional_ids_from_fed_back_replies']:,}.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="w8sc4l3r", description="Weight Scaler | transcript embedding audit")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("audit", help="predict coverage from JSON, without loading weights")
    inspect.add_argument("config", type=Path, help="Hugging Face config.json")
    inspect.add_argument("trace", type=Path, help="frozen token-ID trace")
    inspect.add_argument("--out", type=Path, help="save the prediction and exact unused row ranges")
    capture = commands.add_parser("capture", help="freeze local prompt and generated input IDs")
    capture.add_argument("checkpoint", type=Path, help="local checkpoint directory")
    capture.add_argument("prompts", type=Path, help="JSON array of prompt strings")
    capture.add_argument("--steps", type=int, default=3, help="maximum greedy forward passes per prompt")
    capture.add_argument("--text-only", action="store_true", help="encode given text as assumed IDs without running inference")
    capture.add_argument("--out", type=Path, required=True, help="write frozen trace JSON")
    replay = commands.add_parser("replay", help="challenge the prediction on local safetensors weights")
    replay.add_argument("checkpoint", type=Path)
    replay.add_argument("trace", type=Path)
    replay.add_argument("--out", type=Path, help="save per-context measurements and controls")
    from . import router_cli
    router_cli.add_commands(commands)
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            result = audit(read_json(args.config), read_json(args.trace))
            describe(result)
        elif args.command in ("router-train", "router-eval"):
            os.environ.setdefault("USE_TF", "0")
            result = router_cli.run(args, parser)
        else:
            os.environ.setdefault("USE_TF", "0")
            from . import experiment
            experiment.torch.set_num_threads(2)
            if args.command == "capture":
                result = experiment.capture(args.checkpoint, read_json(args.prompts), args.steps, args.text_only)
                print(f"Captured {len(result['records'])} sequences ({result['provenance']}).")
            else:
                result = experiment.replay(args.checkpoint, read_json(args.trace))
                describe(result["prediction"])
                print(f"Changed logits on recorded contexts: {result['unequal_recorded_logits']:,} "
                      f"of {result['all_recorded_logits']:,}.")
                print(f"Maximum absolute logit difference: {result['max_recorded_abs_logit_delta']:.9g}.")
                print(f"Positive-control difference: {result['positive_control']['max_abs_logit_delta']:.9g}.")
                print("Replay " + ("passed." if result["passed"] else "failed."))
        if args.out:
            write_json(args.out, result)
        return 1 if result.get("passed") is False else 0
    except ImportError as error:
        parser.exit(2, f"ML dependency unavailable: {error}. See requirements-replay.txt.\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"w8sc4l3r: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
