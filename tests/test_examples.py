import unittest
from pathlib import Path

from w8sc4l3r.audit import audit, read_json


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PublishedExperiments(unittest.TestCase):
    def test_frozen_predictions_and_measured_controls(self):
        for name, tied in (("pythia-70m", False), ("SmolLM2-135M", True)):
            with self.subTest(name=name):
                folder = EXAMPLES / name
                config = read_json(folder / "config.json")
                trace = read_json(folder / "trace.json")
                saved = read_json(folder / "prediction.json")
                replay = read_json(folder / "replay.json")
                self.assertEqual(saved, audit(config, trace))
                self.assertEqual(saved, replay["prediction"])
                self.assertIs(replay["passed"], True)
                self.assertTrue(all(replay["checks"].values()))
                self.assertIs(replay["intervention"]["shared_input_output_parameter"], tied)
                seen = {i for record in trace["records"] for i in record["input_ids"]}
                predicted_unused = {i for a, b in saved["unused_row_ranges_half_open"] for i in range(a, b)}
                self.assertEqual(predicted_unused, set(range(config["vocab_size"])) - seen)
                self.assertEqual(len(predicted_unused), replay["intervention"]["rows_changed"])
                self.assertEqual(replay["all_recorded_logits"], saved["input_positions"] * config["vocab_size"])
                self.assertEqual(replay["unequal_recorded_logits"], sum(
                    context["unequal_logits"] for context in replay["recorded_contexts"]
                ))
                self.assertEqual(replay["unequal_recorded_logits"] > 0, tied)
                self.assertEqual(replay["max_recorded_abs_logit_delta"] > 0, tied)
                control = replay["positive_control"]
                self.assertIn(control["input_id"], predicted_unused)
                self.assertTrue(control["text"].strip().isalpha())
                self.assertGreater(control["max_abs_logit_delta"], 0)
