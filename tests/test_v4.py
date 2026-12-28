import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from torch import nn
    from transformers import MistralConfig, MistralForCausalLM
    from w8sc4l3r.router.v4 import MIB, calibrate, kv_bytes, mlp_paths, plan_placement, route_mlps
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "ML dependencies required")
class V4Tests(unittest.TestCase):
    def test_evenly_spaced_deadlines_and_impossible_budget(self):
        plan = plan_placement([84] * 32, 0, 28 * 84)
        self.assertEqual(plan.streamed, (4, 9, 15, 20, 25, 31))
        self.assertEqual(plan.transfer_bytes, 504)
        self.assertEqual(plan.weight_bytes, plan.budget_bytes)
        # Arithmetic only. A 30B dense model packed into 15 GB cannot reside
        # in a 4 GiB weight budget, even with optimistic metadata assumptions.
        large = plan_placement([250_000_000] * 48, 3_000_000_000, 4096 * MIB)
        self.assertGreater(large.transfer_bytes, 10_000_000_000)
        self.assertLessEqual(large.weight_bytes, large.budget_bytes)
        with self.assertRaises(MemoryError):
            plan_placement([250_000_000] * 44, 4_000_000_000, 4096 * MIB)

    def test_priority_skip_and_reserves(self):
        plan = plan_placement([20] * 6, 10, 90, skip=[1], priority=[1, 0, 3, 2, 6, 4])
        self.assertEqual(plan.resident, (4, 5))
        self.assertEqual(plan.streamed, (0, 2, 3))
        self.assertEqual(plan.transfer_bytes, 60)
        self.assertEqual(plan.weight_bytes, 90)
        self.assertEqual(plan_placement([20] * 6, 10, 110, skip=[1]).streamed, ())
        with self.assertRaises(MemoryError):
            plan_placement([20] * 6, 10, 45)
        with self.assertRaises(ValueError):
            plan_placement([5], 0, 10, skip=[1])

    def test_custom_path_and_rollback(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.Identity()).eval()
        orig = model[0]
        with self.assertRaises(ValueError):
            mlp_paths(model)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with route_mlps(model, [0], paths=["0"]):
                self.assertEqual(model(torch.ones(2, 4)).abs().sum().item(), 0)
                raise RuntimeError("abort")
        self.assertIs(model[0], orig)

    @staticmethod
    def tiny():
        torch.manual_seed(19)
        return MistralForCausalLM(MistralConfig(
            hidden_size=128, intermediate_size=256, vocab_size=256, num_hidden_layers=6,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        )).eval()

    def test_residual_routing_preserves_cache(self):
        base = self.tiny()
        self.assertEqual(kv_bytes(base.config, 8), 2 * 6 * 2 * 32 * 8 * 2)
        ids = torch.tensor([[4, 6, 12, 13]])
        with torch.inference_mode(), route_mlps(base, [1, 3]):
            full = base(ids, use_cache=True)
            initial = base(ids[:, :-1], use_cache=True)
            last = base(ids[:, -1:], past_key_values=initial.past_key_values, use_cache=True)
            torch.testing.assert_close(last.logits, full.logits[:, -1:])

    def test_calibration_preserves_model_and_respects_threshold(self):
        base = self.tiny()
        ids = [torch.tensor([[1, 5, 9, 2]])]
        orig = [m.mlp for m in base.model.layers]
        rejected = calibrate(base, ids, max_kl=0.0)
        self.assertEqual(rejected["skip"], [])
        fit = calibrate(base, ids, max_skips=1, max_kl=1, max_ppl_ratio=5)
        self.assertEqual(len(fit["skip"]), 1)
        self.assertIn(fit["skip"][0], range(1, 5))
        self.assertEqual(orig, [m.mlp for m in base.model.layers])

    def test_nf4_paging_matches_resident(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        try:
            import bitsandbytes as bnb
        except ImportError:
            self.skipTest("bitsandbytes required")
        from safetensors.torch import save_file
        from w8sc4l3r.router.nf4 import load_nf4
        from unittest.mock import patch

        base = self.tiny().bfloat16()
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            state = {}
            for key, tensor in base.state_dict().items():
                if ".mlp." in key:
                    data, stats = bnb.functional.quantize_4bit(
                        tensor.cuda(), quant_type="nf4", compress_statistics=True
                    )
                    state[key] = data.cpu()
                    state.update({key + "." + k: t.cpu() for k, t in stats.as_dict(packed=True).items()})
                else:
                    state[key] = tensor
            base.config.quantization_config = dict(
                quant_method="bitsandbytes", load_in_4bit=True, bnb_4bit_quant_type="nf4"
            )
            base.config.save_pretrained(directory)
            save_file(state, str(Path(directory) / "model.safetensors"))
            dense, plan, _ = load_nf4(directory, max_tokens=32)
            self.assertEqual(load_nf4(directory, max_tokens=32, plan_only=True), plan)
            # Leave room for exactly two slots and two resident MLPs.
            cap = plan.weight_bytes + 448 * MIB + kv_bytes(base.config, 32) - 2 * 49152
            with patch("w8sc4l3r.router.nf4.available_budget", return_value=cap):
                paged, placement, pager = load_nf4(directory, max_tokens=32)
            self.assertEqual(len(placement.streamed), 4)
            ids = torch.tensor([[1, 12, 14]], device="cuda")
            for i in range(3):
                pager.prefetch = i != 1
                out = paged(ids + i, use_cache=False).logits
                torch.testing.assert_close(out, dense(ids + i, use_cache=False).logits, atol=0, rtol=0)
            self.assertEqual(pager.bytes, 3 * placement.transfer_bytes)
            with self.assertRaises(ValueError):
                paged(ids.repeat(1, 12))
            from w8sc4l3r.router import GreedyDecoder
            with self.assertRaisesRegex(ValueError, "resident"):
                GreedyDecoder(paged, 32, graph=True)
            with self.assertRaisesRegex(ValueError, "paged"):
                with route_mlps(paged, [1]):
                    pass
            graph = GreedyDecoder(dense, 32, graph=True)
            eager = GreedyDecoder(paged, 32)
            for p in (ids, ids + 2):
                a, b = graph.start(p), eager.start(p)
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                for _ in range(3):
                    nxt = a.argmax(-1)
                    a, b = graph.step(nxt), eager.step(nxt)
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                graph.generate(ids, 32)
