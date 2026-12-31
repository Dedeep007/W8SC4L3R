import copy
import unittest
from unittest.mock import patch

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from w8sc4l3r.router.decode import GreedyDecoder
    from w8sc4l3r.router.v4 import WeightPager, plan_placement
    from w8sc4l3r.router.v7 import enable_layer_graphs, install_replay
    from w8sc4l3r.router.v8 import Branch, load_v8, verify_v8
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "ML dependencies required")
class BranchTests(unittest.TestCase):
    def test_only_follow_confirmed_history(self):
        b = Branch((1, 2, 3, 4, 5, 6), (0, 1, 1, 1, 2, 2))
        self.assertEqual(b.choose([7] * 6, None), ([0], None))
        self.assertEqual(b.choose([3, 5, 6, 5, 6, 0], None), ([0, 2], 2))
        self.assertEqual(b.choose([4, 0, 0, 5, 7, 0], None), ([0, 3, 4], 4))
        self.assertEqual(b.choose([4, 0, 0, 6, 7, 0], None), ([0, 3, 5], None))
        self.assertEqual(b.choose([4, 0, 0, 6, 7, 0], 6), ([0, 3], None))
        with self.assertRaises(ValueError):
            b.choose([], None)

    def test_slot_budget(self):
        one = plan_placement([10] * 5, 2, 32, slots=1)
        two = plan_placement([10] * 5, 2, 32)
        self.assertEqual((one.transfer_bytes, two.transfer_bytes), (30, 40))
        self.assertEqual(one.weight_bytes, two.weight_bytes)
        with self.assertRaises(ValueError):
            plan_placement([10], 2, 32, slots=0)
        with self.assertRaisesRegex(ValueError, "original output"):
            load_v8("unused", int8_head=True)

    @unittest.skipUnless(torch and torch.cuda.is_available(), "CUDA required")
    def test_serial_slot_reuse(self):
        device = torch.device("cuda:0")
        plan = plan_placement([1024] * 5, 0, 1024, slots=1)
        pager = WeightPager(plan, device, 0, slots=1)
        views = [pager.bind(i, torch.full((1024,), i, dtype=torch.uint8)) for i in plan.streamed]
        self.assertEqual(len({v.data_ptr() for v in views}), 1)
        for _ in range(2):
            pager._start(None, ())
            copies = []
            for i, view in enumerate(views):
                pager._before(i)
                copies.append(view.clone())
                pager._after(i)
            pager._finish(None, (), copies)
            for i, actual in enumerate(copies):
                self.assertTrue((actual == i).all().item())
        self.assertEqual(pager.bytes, 2 * plan.transfer_bytes)
        pager.prefetch = True
        with self.assertRaises(ValueError):
            pager._start(None, ())

    @unittest.skipUnless(torch and torch.cuda.is_available(), "CUDA required")
    def test_fork_replay_and_rollback(self):
        torch.manual_seed(101)
        model = Qwen2ForCausalLM(Qwen2Config(
            hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=3, max_position_embeddings=32, vocab_size=96,
        )).eval().bfloat16().cuda()
        target = copy.deepcopy(model)
        install_replay(target)
        target.eval()
        target._v5_device = torch.device("cuda:0")
        reference = GreedyDecoder(model, 16)
        decoder = GreedyDecoder(target, 16)
        prompt = torch.tensor([[2, 3, 4, 5]], device="cuda")
        ref = [reference.start(prompt)]
        for _ in range(12):
            ref.append(reference.step(ref[-1].argmax(-1)))
        scores = torch.cat(ref, 1)
        expected = scores.argmax(-1)[0].tolist()

        for graphs in (False, True):
            if graphs:
                enable_layer_graphs(target)
            for fork in (0, 1, 2, 3, None):
                def propose(draft, cache, prefix, budget, width, alternatives):
                    start = prefix.size(1) - prompt.size(1)
                    ids, depths = [expected[start - 1]], [0]
                    for depth in range(1, min(3, budget) + 1):
                        right = expected[start + depth - 1]
                        wrong = (right + 1) % 96
                        ids.extend([right if fork == depth else wrong,
                                    wrong if fork in (0, depth) else right])
                        depths.extend([depth, depth])
                    return Branch(tuple(ids), tuple(depths))

                actual = [decoder.start(prompt)]
                with patch("w8sc4l3r.router.v8.propose", propose):
                    ids, rounds = verify_v8(decoder, model, prompt, actual[0].argmax(-1),
                                            12, observe=actual.append)
                self.assertEqual(ids, expected)
                self.assertEqual(rounds[0]["alternate_hit"], fork in (1, 2, 3))
                self.assertTrue(torch.equal(torch.cat(actual, 1), scores))
                for name in ("key_cache", "value_cache"):
                    for a, b in zip(getattr(reference.cache, name), getattr(decoder.cache, name)):
                        self.assertTrue(torch.equal(a, b))

            first = decoder.start(prompt).argmax(-1)
            self.assertEqual(verify_v8(decoder, model, prompt, first, 0), ([expected[0]], []))
            ids, _ = verify_v8(decoder, model, prompt, first, 12, alternatives=0, eos=expected[4])
            self.assertEqual(ids, expected[:expected.index(expected[4]) + 1])
            first = decoder.start(prompt).argmax(-1)

            def abort(logits):
                raise RuntimeError("abort")

            with self.assertRaisesRegex(RuntimeError, "abort"):
                verify_v8(decoder, model, prompt, first, 12, observe=abort)
            self.assertEqual(decoder.length, prompt.size(1))
            for tensor in decoder.cache.key_cache + decoder.cache.value_cache:
                self.assertEqual(tensor[:, :, decoder.length:].count_nonzero().item(), 0)
            self.assertTrue(torch.equal(decoder.step(first), ref[1]))
