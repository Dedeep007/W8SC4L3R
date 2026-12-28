import copy
import unittest
from unittest.mock import patch

try:
    import torch
    from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM
    from w8sc4l3r.router.decode import GreedyDecoder
    from w8sc4l3r.router.v7 import ProposalRouter, enable_layer_graphs, install_replay, verify_v7
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "ML dependencies required")
class V7Tests(unittest.TestCase):
    @staticmethod
    def tiny(seed):
        torch.manual_seed(seed)
        return Qwen2ForCausalLM(Qwen2Config(
            hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=4, max_position_embeddings=48, vocab_size=96,
        )).eval()

    def test_bounded_lookahead(self):
        adaptive = ProposalRouter(4, True)
        self.assertEqual(adaptive.limit, 3)
        for _ in range(6):
            adaptive.update(2, 0)
        self.assertEqual(adaptive.limit, 1)
        for _ in range(6):
            adaptive.update(1, 1)
        self.assertEqual(adaptive.limit, 4)
        fixed = ProposalRouter(5, False)
        fixed.update(5, 0)
        self.assertEqual(fixed.limit, 5)
        with self.assertRaises(ValueError):
            ProposalRouter(7, True)

    @torch.inference_mode()
    def test_draft_prefix_reuse_and_truncation(self):
        draft = self.tiny(18)
        prefix = torch.tensor([[1, 8, 3, 2]])
        cache = DynamicCache()
        router = ProposalRouter(3, False)
        guesses = router.propose(draft, cache, prefix, 3)
        self.assertEqual(cache.get_seq_length(), 6)
        cache.crop(4)
        prefix = torch.cat((prefix, (guesses[:, :1] + 1) % 96), 1)
        resumed = router.propose(draft, cache, prefix, 2)
        fresh = router.propose(draft, DynamicCache(), prefix, 2)
        self.assertTrue(torch.equal(resumed, fresh))
        self.assertEqual(router.propose(draft, cache, prefix, 0).numel(), 0)

    @torch.inference_mode()
    def test_replay_cache_rollback_eos_and_failure(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        model = self.tiny(100).bfloat16().cuda()
        target = copy.deepcopy(model)
        install_replay(target)
        target.eval()
        target._v5_device = torch.device("cuda:0")
        draft = self.tiny(101).bfloat16().cuda()
        reference = GreedyDecoder(model, 32)
        decoder = GreedyDecoder(target, 32)
        prompt = torch.tensor([[2, 3, 4, 5]], device="cuda")
        ref = [reference.start(prompt)]
        for _ in range(10):
            ref.append(reference.step(ref[-1].argmax(-1)))
        scores = torch.cat(ref, 1)
        expected = scores.argmax(-1)
        for graphs in (False, True):
            if graphs:
                enable_layer_graphs(target)
            for failure in (None, 0, 1):
                def propose(router, draft, cache, prefix, budget):
                    i = prefix.size(1) - prompt.size(1)
                    guess = expected[:, i:i + min(3, budget)].clone()
                    if failure is not None and failure < guess.size(1):
                        guess[:, failure] = (guess[:, failure] + 1) % 96
                    return guess

                with patch.object(ProposalRouter, "propose", propose):
                    actual = [decoder.start(prompt)]
                    ids, rounds = verify_v7(decoder, draft, prompt, actual[0].argmax(-1), 10,
                                            observe=actual.append)
                self.assertEqual(ids, expected[0].tolist())
                self.assertEqual(sum(r["emitted"] for r in rounds), 10)
                self.assertTrue(torch.equal(torch.cat(actual, 1), scores))
                for name in ("key_cache", "value_cache"):
                    for a, b in zip(getattr(reference.cache, name), getattr(decoder.cache, name)):
                        self.assertTrue(torch.equal(a, b))
            first = decoder.start(prompt).argmax(-1)
            ids, rounds = verify_v7(decoder, draft, prompt, first, 10, eos=first.item())
            self.assertEqual((ids, rounds), ([first.item()], []))
            first = decoder.start(prompt).argmax(-1)
            ids, _ = verify_v7(decoder, draft, prompt, first, 10, eos=expected[0, 2].item())
            end = expected[0].tolist().index(expected[0, 2].item())
            self.assertEqual(ids, expected[0, :end+1].tolist())

            def fail(logits):
                raise RuntimeError("test abort")

            first = decoder.start(prompt).argmax(-1)
            with self.assertRaisesRegex(RuntimeError, "test abort"):
                verify_v7(decoder, draft, prompt, first, 10, observe=fail)
            self.assertEqual(decoder.length, prompt.size(1))
            for entry in decoder.cache.key_cache + decoder.cache.value_cache:
                self.assertEqual(entry[:, :, decoder.length:].count_nonzero().item(), 0)
            self.assertTrue(torch.equal(decoder.step(first), ref[1]))
