import gc
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from w8sc4l3r.router import GreedyDecoder, load_nf4, load_v5
    from w8sc4l3r.router.v4 import MIB, kv_bytes
    from w8sc4l3r.router.v5 import Int8Head, MappedEmbedding, check_host_budget, plan_projections, projection_paths
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "ML dependencies required")
class V5Tests(unittest.TestCase):
    def test_int8_head_is_tiled_and_handles_zero_rows(self):
        table = torch.randn(4100, 32)
        table[0].zero_()
        original = table.clone()
        head = Int8Head(table, "cpu")
        self.assertTrue(torch.equal(original, table))
        self.assertEqual(head.storage_bytes(*table.shape), sum(t.nbytes for t in head.buffers()))
        x = torch.randn(1, 3, 32)
        scores = head(x)
        self.assertTrue(torch.equal(scores[:, :, 0], torch.zeros(1, 3)))
        expected = torch.nn.functional.linear(x, head.packed.float() * head.scale[:, None])
        torch.testing.assert_close(scores, expected, atol=1e-5, rtol=1e-5)

    def test_mapped_lookup_preserves_rows_and_does_not_copy_table(self):
        table = torch.randn(112, 32).bfloat16()
        lookup = MappedEmbedding(table, "cpu")
        ids = torch.tensor([[111, 0, 17, 17, 1]])
        self.assertEqual(table.data_ptr(), lookup.weight.data_ptr())
        self.assertTrue(torch.equal(lookup(ids), table[ids]))
        with self.assertRaises(IndexError):
            lookup(torch.tensor([[-1]]))

    def test_mixed_attention_paging_and_limits(self):
        names = projection_paths("qwen2", [f"model.layers.{i}.mlp" for i in range(48)])
        sizes = [12, 3, 3, 12, 34, 34, 34] * 48
        for cap in (79, 300, 1500, 3000, 10000):
            plan = plan_projections(names, sizes, 11, cap)
            self.assertLessEqual(plan.weight_bytes, cap)
            self.assertEqual(plan.transfer_bytes, sum(sizes[i] for i in plan.streamed))
            self.assertEqual(sorted(plan.resident + plan.streamed), list(range(len(names))))
            self.assertEqual(plan.skipped, ())
            self.assertEqual(plan.weight_bytes, 11 + 2 * plan.slot_bytes + sum(sizes[i] for i in plan.resident))
        with self.assertRaises(MemoryError):
            plan_projections(names, sizes, 11, 78)
        with self.assertRaises(ValueError):
            projection_paths("unknown", [])
        with self.assertRaises(MemoryError):
            check_host_budget(12_000 * MIB, 512 * MIB, 14000 * MIB)
        check_host_budget(4500 * MIB, 512 * MIB, 9000 * MIB)

    def test_qwen_projection_reuse_matches_resident(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        try:
            import bitsandbytes as bnb
        except ImportError:
            self.skipTest("bitsandbytes required")
        from safetensors.torch import save_file

        torch.manual_seed(42)
        config = Qwen2Config(vocab_size=256, hidden_size=128, intermediate_size=256,
                             num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=128, tie_word_embeddings=False)
        base = Qwen2ForCausalLM(config).bfloat16().eval()
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            state = {}
            for key, tensor in base.state_dict().items():
                if key.endswith("_proj.weight"):
                    data, stats = bnb.functional.quantize_4bit(
                        tensor.cuda(), quant_type="nf4", compress_statistics=True
                    )
                    state[key] = data.cpu()
                    state.update({key + "." + k: t.cpu() for k, t in stats.as_dict(packed=True).items()})
                else:
                    state[key] = tensor
            config.quantization_config = dict(
                quant_method="bitsandbytes", load_in_4bit=True, bnb_4bit_quant_type="nf4"
            )
            config.save_pretrained(directory)
            save_file(state, str(Path(directory) / "model.safetensors"))
            reference, _, _ = load_nf4(directory, max_tokens=32)
            full = load_v5(directory, max_tokens=32, plan_only=True)
            packed = sum(t.numel() for k, t in state.items() if k.endswith("_proj.weight"))
            cap = full.weight_bytes - packed + 2 * 16384 + 640 * MIB + kv_bytes(config, 32)
            with patch("w8sc4l3r.router.nf4.available_budget", return_value=cap):
                model, plan, pager = load_v5(directory, max_tokens=32, max_pin_mib=0)
                staged, _, buffers = load_v5(directory, max_tokens=32, max_pin_mib=32768 / MIB,
                                             stage_pageable=True)
                with self.assertRaisesRegex(MemoryError, "staging buffers"):
                    load_v5(directory, max_tokens=32, max_pin_mib=0, stage_pageable=True)
            self.assertEqual(len(plan.streamed), 28)
            self.assertEqual(pager.pinned_bytes, 0)
            self.assertEqual(buffers.pinned_bytes, 2 * plan.slot_bytes)
            self.assertEqual(model.get_input_embeddings().weight.device.type, "cpu")
            ids = torch.tensor([[0, 4, 4, 255]], device="cuda")
            for mode in (True, False, True):
                pager.prefetch = buffers.prefetch = mode
                expected = reference(ids).logits
                torch.testing.assert_close(model(ids).logits, expected, atol=0, rtol=0)
                torch.testing.assert_close(staged(ids).logits, expected, atol=0, rtol=0)
            self.assertEqual(pager.bytes, 3 * packed)
            from w8sc4l3r.router import load_v6, mlp_paths, route_mlps
            with patch("w8sc4l3r.router.nf4.available_budget", return_value=cap):
                routed, smaller, routed_pager = load_v6(directory, skip=[1], max_tokens=32)
            self.assertEqual(smaller.skipped, (11, 12, 13))
            # Reclaimed scales can fit additional resident projections.
            names = projection_paths(config.model_type, mlp_paths(reference))
            resident = sum(state[names[i] + ".weight"].numel() for i in smaller.resident)
            self.assertEqual(smaller.transfer_bytes + resident, packed - 3 * 16384)
            with route_mlps(reference, [1]):
                torch.testing.assert_close(routed(ids).logits, reference(ids).logits, rtol=0, atol=0)
            self.assertEqual(routed_pager.bytes, smaller.transfer_bytes)
            del routed, routed_pager
            a, b = GreedyDecoder(reference, 32), GreedyDecoder(model, 32)
            self.assertTrue(torch.equal(a.generate(ids, 5), b.generate(ids, 5)))
            compressed, compact, _ = load_v5(directory, int8_head=True, max_tokens=32)
            self.assertLess(compact.weight_bytes, full.weight_bytes)
            self.assertTrue(torch.isfinite(compressed(ids).logits).all())
            with self.assertRaises(ValueError):
                model(ids.repeat(1, 9))
            with self.assertRaises(ValueError):
                load_v5(directory, skip=[0], plan_only=True)
            # Windows holds the backing file open while a mapped view is live.
            del a, b, model, pager, compressed, reference, staged, buffers
            gc.collect()
