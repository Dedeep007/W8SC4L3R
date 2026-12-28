import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from w8sc4l3r.router import GreedyDecoder
    from w8sc4l3r.router.v5 import projection_paths
    from w8sc4l3r.router.v6 import fit_route, read_route, routed_plan
    from w8sc4l3r.router.verify import accepted_tokens, verify
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "ML dependencies required")
class V6Tests(unittest.TestCase):
    def test_placement_reclaims_metadata_and_reuses_capacity(self):
        mlps = [f"model.layers.{i}.mlp" for i in range(5)]
        names = projection_paths("qwen2", mlps)
        sizes = [1, 1, 1, 1, 10, 10, 10] * 5
        inventory = {k + ".weight": size for k, size in zip(names, sizes)}
        inventory["model.layers.2.mlp.up_proj.weight.absmax"] = 3
        args = names, sizes, 8, 85, mlps
        base = routed_plan(*args, [], inventory)
        routed = routed_plan(*args, [2], inventory)
        self.assertEqual(routed.skipped, (18, 19, 20))
        self.assertEqual(base.transfer_bytes - routed.transfer_bytes, 40)
        self.assertEqual(routed.weight_bytes, 85)
        self.assertEqual(sorted(routed.resident + routed.streamed + routed.skipped), list(range(35)))
        for invalid in ([0], [4], [-1], [True], [1.5]):
            with self.assertRaises(ValueError):
                routed_plan(*args, invalid, inventory)

    def test_route_requires_matching_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            route = Path(tmp) / "fit.json"
            trial = dict(skip=[1], kl=0.01, ppl_ratio=1.02)
            fit = dict(skip=[1], trials=[trial], max_kl=0.05, max_ppl_ratio=1.03)
            report = dict(version=6, model="model", split="validation", int8_head=True, calibration=fit)
            route.write_text(json.dumps(report))
            self.assertEqual(read_route(route, "model", True), (1,))
            for model, head in (("model", False), ("other", True)):
                with self.assertRaises(ValueError):
                    read_route(route, model, head)
            trial["kl"] = 0.2
            route.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                read_route(route, "model", True)

    def test_correction_bonus_and_eos(self):
        self.assertEqual(accepted_tokens([1, 2, 3], [1, 2]), ([1, 2, 3], 2))
        self.assertEqual(accepted_tokens([1, 2, 3], [7, 2]), ([1], 0))
        self.assertEqual(accepted_tokens([1, 2, 3], [1, 8]), ([1, 2], 1))
        self.assertEqual(accepted_tokens([1, 2, 3], [1, 2], 2), ([1, 2], 2))
        self.assertEqual(accepted_tokens([4], []), ([4], 0))

    @staticmethod
    def tiny():
        torch.manual_seed(933)
        return Qwen2ForCausalLM(Qwen2Config(
            hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=4, max_position_embeddings=48, vocab_size=96)).eval()

    def test_fit_removes_all_hooks_and_obeys_budget(self):
        model = self.tiny()
        ids = torch.tensor([[1, 7, 8, 3]])
        original = model(ids, use_cache=False).logits
        fit = fit_route(model, ids, max_skips=1, max_ppl_ratio=100, max_kl=100)
        self.assertEqual(len(fit["skip"]), 1)
        self.assertEqual(fit_route(model, ids, max_kl=0)["skip"], [])
        torch.testing.assert_close(model(ids, use_cache=False).logits, original)
        self.assertFalse(any(layer.mlp._forward_hooks for layer in model.model.layers))

    @torch.inference_mode()
    def test_rejection_clears_kv_and_matches_greedy(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        model = self.tiny().cuda()
        ids = torch.tensor([[2, 4, 6]], device="cuda")
        reference = GreedyDecoder(model, 32)
        expected = reference.generate(ids, 9)
        decoder = GreedyDecoder(model, 32)
        for fail in (False, True):
            first = decoder.start(ids).argmax(-1)
            def proposal(draft, prefix, count):
                i = prefix.size(1) - ids.size(1)
                result = expected[:, i:i + count].clone()
                if fail and count > 0:
                    result[:, 0] = (result[:, 0] + 1) % 96
                return result
            with patch("w8sc4l3r.router.verify._draft", side_effect=proposal):
                generated, rounds = verify(decoder, model, ids, first, 8)
            self.assertEqual(generated, expected[0].tolist())
            self.assertEqual(len(rounds), 8 if fail else 2)
            self.assertEqual(decoder.length, reference.length)
            for name in ("key_cache", "value_cache"):
                for a, b in zip(getattr(decoder.cache, name), getattr(reference.cache, name)):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
