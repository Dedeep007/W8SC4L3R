import unittest

from w8sc4l3r.audit import audit, json_digest


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model_type": "gpt_neox", "architectures": ["GPTNeoXForCausalLM"],
            "vocab_size": 8, "hidden_size": 3, "tie_word_embeddings": False,
        }
        self.trace = {
            "schema_version": 1, "provenance": "recorded_ids",
            "records": [{"input_ids": [0, 2, 2]}, {"input_ids": [5, 0]}],
        }

    def test_prediction_counts_unique_ids_across_records(self):
        report = audit(self.config, self.trace)
        self.assertEqual(report["free_input_parameters_lower_bound"], 15)
        self.assertEqual(report["input_positions"], 5)
        self.assertEqual(report["unused_row_ranges_half_open"], [[1, 2], [3, 5], [6, 8]])
        self.assertIsNone(report["distinct_prompt_ids"])

    def test_full_coverage_and_terminal_output_only(self):
        self.trace["records"] = [{"input_ids": list(range(8))}]
        self.assertEqual(audit(self.config, self.trace)["free_input_parameters_lower_bound"], 0)
        self.trace["records"] = [{"input_ids": [0, 1], "prompt_length": 1, "generated_ids": [1, 6]}]
        report = audit(self.config, self.trace)
        self.assertEqual(report["distinct_input_ids"], 2)
        self.assertEqual(report["additional_ids_from_fed_back_replies"], 1)
        self.assertEqual(report["distinct_prompt_ids"], 1)

    def test_inconsistent_capture_metadata_is_rejected(self):
        for record in ({"input_ids": [1], "prompt_length": 2},
                       {"input_ids": [1], "generated_ids": [2]},
                       {"input_ids": [1, 2], "prompt_length": 1, "generated_ids": [4, 3]}):
            with self.subTest(record=record), self.assertRaises(ValueError):
                audit(self.config, dict(self.trace, records=[record]))

    def test_shared_or_unknown_tying_never_certifies_a_bound(self):
        self.config["tie_word_embeddings"] = True
        self.assertEqual(audit(self.config, self.trace)["claim"], "inapplicable_shared_output")
        self.assertIsNone(audit(self.config, self.trace)["free_input_parameters_lower_bound"])
        del self.config["tie_word_embeddings"]
        self.assertIsNone(audit(self.config, self.trace)["free_input_parameters_lower_bound"])

    def test_retokenized_text_is_always_conditional(self):
        self.trace["provenance"] = "retokenized_text"
        self.assertEqual(audit(self.config, self.trace)["claim"], "conditional_on_assumed_ids")

    def test_wrong_config_is_rejected(self):
        self.trace["config_sha256"] = json_digest(self.config)
        self.config["hidden_size"] = 4
        with self.assertRaisesRegex(ValueError, "does not match"):
            audit(self.config, self.trace)

    def test_bad_ids_and_empty_trace_are_rejected(self):
        for ids in ([True], [-1], [8], [1.0], [], "1"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                audit(self.config, dict(self.trace, records=[{"input_ids": ids}]))
        with self.assertRaises(ValueError):
            audit(self.config, dict(self.trace, records=[]))

    def test_unreviewed_implementation_and_ambiguous_config_are_rejected(self):
        for change in ({"architectures": ["Other"]}, {"auto_map": {"AutoModel": "custom.Foo"}},
                       {"tie_word_embeddings": "false"}, {"hidden_size": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit(dict(self.config, **change), self.trace)


if __name__ == "__main__":
    unittest.main()
