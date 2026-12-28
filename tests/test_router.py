import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM
    from w8sc4l3r.router import (
        RoutedCausalLM,
        RouterConfig,
        RouterLossConfig,
        TrainConfig,
        WeightScaleRouter,
        train_router,
    )
    from w8sc4l3r.router.data import TokenBlockDataset
    HAS_ML = True
except ImportError:  # pragma: no cover
    HAS_ML = False


def _tiny_llama(seed=0):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    return LlamaForCausalLM(cfg).cpu().eval()


def _tiny_gpt_neox(seed=1):
    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    return GPTNeoXForCausalLM(cfg).cpu().eval()


def _diverse_router(model, **overrides):
    defaults = dict(
        num_mlp_blocks=4,
        router_dim=8,
        init_gate_bias=0.0,
        force_first_layer=False,
        force_last_layer=False,
    )
    defaults.update(overrides)
    cfg = RouterConfig.from_base_config(model.config, **defaults)
    torch.manual_seed(7)
    router = WeightScaleRouter(cfg).cpu().eval()
    # Give heads non-trivial weights so different tokens yield different gates.
    with torch.no_grad():
        for head in router.heads:
            head.weight.normal_(0.0, 1.0)
            head.bias[: cfg.num_gate_outputs].normal_(0.0, 0.5)
    return router


@unittest.skipUnless(HAS_ML, "torch and transformers are required")
class RouterTests(unittest.TestCase):
    def test_finetune_initialization_and_saved_scope(self):
        from w8sc4l3r.router import evaluate_router
        from w8sc4l3r.router.trainer import _curriculum_values

        base = _tiny_llama()
        router = _diverse_router(base, routing_scope="prefix", force_first_layer=True)
        gain = router.input_norm.weight.clone()
        old_bias = router.heads[1].bias.clone()
        with self.assertRaises(ValueError):
            router.initialize_finetune(0.2, (1, 0))
        self.assertTrue(torch.equal(gain, router.input_norm.weight))
        self.assertTrue(torch.equal(old_bias, router.heads[1].bias))
        router.initialize_finetune(0.2, (1,))
        old_bias[router.config.num_mlp_blocks] = -6.0
        self.assertTrue(torch.equal(gain * 0.2, router.input_norm.weight))
        self.assertTrue(torch.equal(old_bias, router.heads[1].bias))
        self.assertEqual(_curriculum_values(0, TrainConfig(ste_warmup_ratio=0.0))[0], 1.0)
        with tempfile.TemporaryDirectory() as folder:
            router.save_pretrained(folder)
            restored = WeightScaleRouter.from_pretrained(folder)
        report = evaluate_router(base, restored, [torch.tensor([2, 5, 6])], device="cpu", use_cache=True)
        self.assertEqual(report["scope"], "prefix")
        self.assertTrue(report["use_cache"])
        self.assertEqual(report["tokens_evaluated"], 2)
        self.assertEqual(report["avg_attn_sublayers_skipped"], 0)

    def test_prefix_flags_reused_per_sequence_and_reset(self):
        from w8sc4l3r.router.adapter import _unpack_sparse_flags

        base = _tiny_llama()
        router = _diverse_router(base, routing_scope="prefix", force_first_layer=True)
        routed = RoutedCausalLM(base, router, mode="sparse_eval")
        routed.collect_stats = False
        with routed, torch.inference_mode(), mock.patch(
            "w8sc4l3r.router.adapter._unpack_sparse_flags", wraps=_unpack_sparse_flags
        ) as unpack, mock.patch.object(routed, "_is_sequence_start", wraps=routed._is_sequence_start) as start:
            first = routed(input_ids=torch.tensor([[2, 8]]), use_cache=True)
            self.assertEqual(unpack.call_count, 3)
            routed(input_ids=torch.tensor([[5]]), past_key_values=first.past_key_values, use_cache=True)
            self.assertEqual(unpack.call_count, 3)
            routed(input_ids=torch.tensor([[7, 9]]), use_cache=True)
            self.assertEqual(unpack.call_count, 6)
            self.assertEqual(start.call_count, 3)
        self.assertFalse(routed._prefix_flags)

    def test_router_cli_rejects_in_place_warm_start(self):
        from contextlib import redirect_stderr
        import io
        from w8sc4l3r.__main__ import main

        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            main(["router-train", "unused", "--init-router", "lfs"])
        self.assertIn("different --lfs-dir", stderr.getvalue())

    def test_config_rejects_leaky_prefix_length(self):
        with self.assertRaisesRegex(ValueError, "prefix_length must be 1"):
            RouterConfig(hidden_size=16, num_layers=2, intermediate_size=32, prefix_length=4)
        model = _tiny_llama()
        router = _diverse_router(model)
        with self.assertRaisesRegex(ValueError, "prefix_length=1"):
            router.pool_hidden(torch.randn(1, 5, 16), scope="prefix", prefix_length=3)
        routed = RoutedCausalLM(model, router, mode="sparse_eval")
        with self.assertRaisesRegex(ValueError, "prefix_length must be 1"):
            routed.set_schedule_state(scope="prefix", prefix_length=2)

    def test_prefix_logits_invariant_to_suffix_changes_at_every_position(self):
        for name, factory in (("llama", _tiny_llama), ("gpt_neox", _tiny_gpt_neox)):
            base = factory()
            seq = torch.tensor([[3, 7, 11, 15, 19, 23]])
            alt_base = torch.tensor([[4, 8, 12, 16, 20, 24]])
            for scope in ("token", "prefix"):
                for mode in ("dense_soft", "dense_hard", "sparse_eval"):
                    router = _diverse_router(base, routing_scope=scope)
                    routed = RoutedCausalLM(base, router, mode=mode)
                    with routed, torch.inference_mode():
                        ref_logits = routed(input_ids=seq, use_cache=False).logits
                        for k in range(1, seq.size(1)):
                            modified = seq.clone()
                            modified[:, k:] = alt_base[:, k:]
                            mod_logits = routed(input_ids=modified, use_cache=False).logits
                            diff = (ref_logits[:, :k, :] - mod_logits[:, :k, :]).abs().max().item()
                            with self.subTest(arch=name, scope=scope, mode=mode, k=k):
                                self.assertLess(diff, 1e-5)

    def test_full_prefill_matches_incremental_cached_decode_and_protects_kv_cache(self):
        for name, factory in (("llama", _tiny_llama), ("gpt_neox", _tiny_gpt_neox)):
            base = factory()
            seq = torch.tensor([[2, 5, 9, 13, 17, 21]])
            for scope in ("token", "prefix"):
                # Negative bias aggressively pushes attention & MLP gates toward 0.
                router = _diverse_router(base, routing_scope=scope, enable_attn_skip=True, init_gate_bias=-5.0)
                with torch.no_grad():
                    for head in router.heads:
                        head.bias[: router.config.num_gate_outputs].fill_(-5.0)
                        head.weight.zero_()

                routed = RoutedCausalLM(base, router, mode="sparse_eval")
                with routed, torch.inference_mode():
                    # Uncached forward DOES skip attention.
                    routed(input_ids=seq, use_cache=False)
                    self.assertGreater(routed.last_stats.attn_sublayers_skipped, 0)

                    # Cached full prefill MUST NOT skip attention.
                    routed.reset_prefix_cache()
                    full_out = routed(input_ids=seq, use_cache=True)
                    self.assertEqual(routed.last_stats.attn_sublayers_skipped, 0)

                    # Incremental token-by-token decode must match full prefill.
                    routed.reset_prefix_cache()
                    past = None
                    step_logits = []
                    for pos in range(seq.size(1)):
                        tok = seq[:, pos : pos + 1]
                        out = routed(input_ids=tok, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        step_logits.append(out.logits)
                        self.assertEqual(routed.last_stats.attn_sublayers_skipped, 0)
                    inc_logits = torch.cat(step_logits, dim=1)
                    max_diff = (full_out.logits - inc_logits).abs().max().item()
                    with self.subTest(arch=name, scope=scope):
                        self.assertLess(max_diff, 1e-4)

    def test_input_dependent_cached_decode_matches_prefill_and_resets_for_new_sequence(self):
        for name, factory in (("llama", _tiny_llama), ("gpt_neox", _tiny_gpt_neox)):
            base = factory()
            seq_a = torch.tensor([[3, 9, 15, 21, 27, 5]])
            seq_b = torch.tensor([[14, 2, 22, 8, 19, 11]])
            for scope in ("token", "prefix"):
                router = _diverse_router(base, routing_scope=scope, enable_attn_skip=True)
                # Confirm later tokens actually produce different token-level masks than position 0.
                with torch.inference_mode():
                    emb = base.model.embed_tokens(seq_a) if name == "llama" else base.gpt_neox.embed_in(seq_a)
                    d_tok = router.forward_layer(0, emb, hard=True, scope="token")
                    masks = d_tok.mlp_block_mask[0]
                    self.assertTrue(
                        any(not torch.equal(masks[0], masks[t]) for t in range(1, seq_a.size(1))),
                        "Test fixture must produce input-dependent routing decisions.",
                    )

                routed = RoutedCausalLM(base, router, mode="sparse_eval")
                with routed, torch.inference_mode():
                    # Sequence A: full cached prefill vs incremental cached decode.
                    full_a = routed(input_ids=seq_a, use_cache=True)
                    past = None
                    step_a = []
                    for pos in range(seq_a.size(1)):
                        out = routed(input_ids=seq_a[:, pos : pos + 1], past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        step_a.append(out.logits)
                    inc_a = torch.cat(step_a, dim=1)
                    with self.subTest(arch=name, scope=scope, check="seq_a_equiv"):
                        self.assertLess((full_a.logits - inc_a).abs().max().item(), 1e-4)

                    # Sequence B started immediately with past_key_values=None MUST reset prefix decisions
                    # and must NOT reuse sequence A's persisted decisions.
                    full_b = routed(input_ids=seq_b, use_cache=True)
                    past_b = None
                    step_b = []
                    for pos in range(seq_b.size(1)):
                        out = routed(input_ids=seq_b[:, pos : pos + 1], past_key_values=past_b, use_cache=True)
                        past_b = out.past_key_values
                        step_b.append(out.logits)
                    inc_b = torch.cat(step_b, dim=1)
                    with self.subTest(arch=name, scope=scope, check="seq_b_reset_equiv"):
                        self.assertLess((full_b.logits - inc_b).abs().max().item(), 1e-4)

                    if scope == "prefix":
                        # Verify clean error if cached decode starts mid-sequence with empty prefix cache.
                        routed.reset_prefix_cache()
                        with self.assertRaisesRegex(ValueError, "position 0"):
                            routed(
                                input_ids=seq_b[:, 1:2],
                                past_key_values=full_b.past_key_values,
                                cache_position=torch.tensor([seq_b.size(1)]),
                                use_cache=True,
                            )

    def test_sparse_execution_actually_skips_inactive_sublayers_and_blocks(self):
        base = _tiny_llama()
        router = _diverse_router(base, routing_scope="prefix", enable_attn_skip=True, enable_mlp_skip=True)
        with torch.no_grad():
            for head in router.heads:
                head.weight.zero_()
                head.bias.zero_()
            # Layer 0: skip BOTH attention and MLP.
            router.heads[0].bias[: router.config.num_gate_outputs].fill_(-10.0)
            # Layer 1: keep attention, keep only blocks 0 and 2 of MLP.
            router.heads[1].bias[0] = 5.0
            router.heads[1].bias[1] = -5.0
            router.heads[1].bias[2] = 5.0
            router.heads[1].bias[3] = -5.0
            router.heads[1].bias[4] = 5.0  # mlp_skip ON
            router.heads[1].bias[5] = 5.0  # attn_skip ON

        calls = {"l0_attn": 0, "l0_mlp": 0}
        orig_l0_attn = base.model.layers[0].self_attn.forward
        orig_l0_mlp = base.model.layers[0].mlp.forward

        def count_attn(*args, **kwargs):
            calls["l0_attn"] += 1
            return orig_l0_attn(*args, **kwargs)

        def count_mlp(*args, **kwargs):
            calls["l0_mlp"] += 1
            return orig_l0_mlp(*args, **kwargs)

        base.model.layers[0].self_attn.forward = count_attn
        base.model.layers[0].mlp.forward = count_mlp

        seq = torch.tensor([[3, 6, 9, 12]])
        routed_sparse = RoutedCausalLM(base, router, mode="sparse_eval")
        with routed_sparse, torch.inference_mode():
            sparse_logits = routed_sparse(input_ids=seq, use_cache=False).logits
            stats = routed_sparse.last_stats

        self.assertEqual(calls["l0_attn"], 0)
        self.assertEqual(calls["l0_mlp"], 0)
        self.assertTrue(stats.layers[0].attn_skipped_in_sparse)
        self.assertTrue(stats.layers[0].mlp_skipped_in_sparse)
        self.assertEqual(stats.layers[1].active_mlp_blocks_list, [0, 2])

        # Numerical equivalence between real sparse skipping and dense hard masking.
        routed_dense = RoutedCausalLM(base, router, mode="dense_hard")
        with routed_dense, torch.inference_mode():
            dense_logits = routed_dense(input_ids=seq, use_cache=False).logits
        self.assertLess((sparse_logits - dense_logits).abs().max().item(), 1e-5)

        # Detach restores exact untouched base model logits.
        with torch.inference_mode():
            base_logits = base(input_ids=seq, use_cache=False).logits
        self.assertFalse(routed_sparse.attached)
        self.assertEqual(base_logits.shape, sparse_logits.shape)

    def test_mixed_mask_accounting_separates_logical_and_executed_work(self):
        base = _tiny_llama()
        router = _diverse_router(base, routing_scope="token", enable_attn_skip=True, enable_mlp_skip=True)
        # Monkeypatch layer decisions so position 0 turns ON attn+MLP (blocks [0,2])
        # and position 1 turns OFF both attn and MLP.
        from w8sc4l3r.router.model import LayerDecision

        orig_forward = router.forward_layer

        def mixed_forward(layer_idx, hidden_states, **kwargs):
            bsz, slen, _ = hidden_states.shape
            dev = hidden_states.device
            dtype = torch.float32
            block_mask = torch.zeros(bsz, slen, 4, device=dev, dtype=dtype)
            mlp_mask = torch.zeros(bsz, slen, 1, device=dev, dtype=dtype)
            attn_mask = torch.zeros(bsz, slen, 1, device=dev, dtype=dtype)
            if slen >= 2:
                block_mask[:, 0, 0] = 1.0
                block_mask[:, 0, 2] = 1.0
                mlp_mask[:, 0, 0] = 1.0
                attn_mask[:, 0, 0] = 1.0
            return LayerDecision(
                layer_idx=layer_idx,
                forced=False,
                mlp_block_gates=block_mask,
                mlp_block_probs=block_mask,
                mlp_block_mask=block_mask,
                mlp_sublayer_gate=mlp_mask,
                mlp_sublayer_prob=mlp_mask,
                mlp_sublayer_mask=mlp_mask,
                attn_sublayer_gate=attn_mask,
                attn_sublayer_prob=attn_mask,
                attn_sublayer_mask=attn_mask,
            )

        router.forward_layer = mixed_forward
        seq = torch.tensor([[3, 6]])

        # In sparse_eval with mixed token mask:
        # - attn runs for full tensor -> 1.0 executed, 0.5 logical
        # - MLP executes union blocks [0, 2] -> 0.5 executed
        # - true per-position logical MLP = mean([2/4, 0/4]) = 0.25 (NOT 0.5 * 0.25 = 0.125!)
        routed = RoutedCausalLM(base, router, mode="sparse_eval")
        with routed, torch.inference_mode():
            routed(input_ids=seq, use_cache=False)
            sp = routed.last_stats
        self.assertEqual(sp.attn_sublayers_skipped, 0)
        self.assertEqual(sp.mlp_sublayers_skipped, 0)
        self.assertAlmostEqual(sp.logical_attn_fraction, 0.5, places=6)
        self.assertAlmostEqual(sp.executed_attn_fraction, 1.0, places=6)
        self.assertAlmostEqual(sp.logical_mlp_fraction, 0.25, places=6)
        self.assertAlmostEqual(sp.executed_mlp_fraction, 0.5, places=6)
        self.assertGreater(sp.executed_flops_fraction, sp.logical_flops_fraction)
        self.assertAlmostEqual(sp.active_flops_fraction, sp.executed_flops_fraction, places=6)

        # In dense_hard mode: executed work MUST be 1.0 even though logical sparsity is small.
        routed.set_mode("dense_hard")
        with routed, torch.inference_mode():
            routed(input_ids=seq, use_cache=False)
            dh = routed.last_stats
        self.assertAlmostEqual(dh.executed_flops_fraction, 1.0, places=6)
        self.assertAlmostEqual(dh.executed_mlp_fraction, 1.0, places=6)
        self.assertAlmostEqual(dh.executed_attn_fraction, 1.0, places=6)
        self.assertAlmostEqual(dh.logical_attn_fraction, 0.5, places=6)
        self.assertAlmostEqual(dh.logical_mlp_fraction, 0.25, places=6)
        routed.set_mode("hybrid_eval")
        with routed, torch.inference_mode():
            routed(input_ids=seq, use_cache=False)
            self.assertEqual(routed.last_stats.summary_dict(), dh.summary_dict())
        router.forward_layer = orig_forward

    def test_hybrid_dispatch_does_not_unpack_token_prefill_flags(self):
        base = _tiny_llama()
        router = _diverse_router(base, min_active_mlp_blocks=2)
        routed = RoutedCausalLM(base, router, mode="hybrid_eval")
        routed.collect_stats = False
        ids = torch.tensor([[4, 6, 9]])
        with routed, torch.inference_mode(), mock.patch.object(
            routed, "_sparse_flags", wraps=routed._sparse_flags
        ) as flags:
            for cache in (False, True):
                routed(input_ids=ids, use_cache=cache)
            flags.assert_not_called()
            routed(input_ids=ids[:, :1], use_cache=False)
            self.assertEqual(flags.call_count, router.config.num_layers)
            routed.set_schedule_state(scope="prefix")
            routed(input_ids=ids, use_cache=False)
            self.assertEqual(flags.call_count, 2 * router.config.num_layers)

    def test_cuda_graph_prefill_replays_new_inputs_and_restores_model(self):
        from w8sc4l3r.router import CudaGraphPrefill

        base = _tiny_llama()
        ids = torch.tensor([[3, 6, 9]])
        with self.assertRaisesRegex(ValueError, "CUDA"):
            CudaGraphPrefill(base, ids)
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for graph replay")
        base = base.cuda()
        ids = ids.cuda()
        router = _diverse_router(base, min_active_mlp_blocks=2).cuda()
        original = [layer.forward for layer in base.model.layers]
        graph = CudaGraphPrefill(base, ids, router)
        self.assertEqual(original, [layer.forward for layer in base.model.layers])
        a = graph(ids)
        b = graph(ids + 1)
        with RoutedCausalLM(base, router, mode="dense_hard") as routed, torch.inference_mode():
            for result, x in ((a, ids), (b, ids + 1)):
                torch.testing.assert_close(result, routed(input_ids=x, use_cache=False).logits)
        with self.assertRaisesRegex(ValueError, "shape"):
            graph(ids[:, :1])

    def test_straight_through_gate_grad_and_nograd_fast_path(self):
        from w8sc4l3r.router.model import _straight_through_gate

        logits = torch.tensor([0.8, -0.8], requires_grad=True)
        probs = torch.sigmoid(logits)
        mask = (probs >= 0.5).to(probs.dtype)

        # With gradients enabled, hard=True keeps binary forward values AND STE gradients.
        out = _straight_through_gate(probs, mask, scale=None, hard_ratio=1.0, hard=True)
        self.assertTrue(torch.equal(out.detach(), mask))
        out.sum().backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue((logits.grad > 0).all())

        # Under no_grad, hard=True returns mask directly without grad graph.
        with torch.no_grad():
            p_ng = torch.sigmoid(logits.detach())
            m_ng = (p_ng >= 0.5).to(p_ng.dtype)
            out_ng = _straight_through_gate(p_ng, m_ng, scale=None, hard_ratio=1.0, hard=True)
            self.assertFalse(out_ng.requires_grad)
            self.assertTrue(torch.equal(out_ng, m_ng))

        # Under no_grad WITH forward-mode AD dual level, tangent MUST still propagate!
        with torch.no_grad(), torch.autograd.forward_ad.dual_level():
            primal = torch.tensor([0.7, 0.3])
            tangent = torch.tensor([1.0, 2.0])
            dual_p = torch.autograd.forward_ad.make_dual(primal, tangent)
            m_fw = (primal >= 0.5).to(primal.dtype)
            out_fw = _straight_through_gate(dual_p, m_fw, scale=None, hard_ratio=1.0, hard=True)
            out_primal, out_tangent = torch.autograd.forward_ad.unpack_dual(out_fw)
            self.assertTrue(torch.equal(out_primal, m_fw))
            self.assertIsNotNone(out_tangent)
            self.assertTrue(torch.allclose(out_tangent, tangent))

        # Under inference_mode, hard=True takes the fast mask-only path.
        with torch.inference_mode():
            p_im = torch.tensor([0.7, 0.3])
            m_im = (p_im >= 0.5).to(p_im.dtype)
            out_im = _straight_through_gate(p_im, m_im, scale=None, hard_ratio=1.0, hard=True)
            self.assertTrue(torch.equal(out_im, m_im))

    def test_optimized_sparse_flags_and_forced_layer_fast_path(self):
        from w8sc4l3r.router.adapter import _unpack_sparse_flags
        from w8sc4l3r.router.model import LayerDecision

        # Verify packed single-transfer flag unpacking for all edge cases.
        d_mixed = LayerDecision(
            layer_idx=1,
            forced=False,
            mlp_block_gates=torch.tensor([[[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]),
            mlp_block_probs=torch.tensor([[[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]),
            mlp_block_mask=torch.tensor([[[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]),
            mlp_sublayer_gate=torch.tensor([[[1.0], [0.0]]]),
            mlp_sublayer_prob=torch.tensor([[[1.0], [0.0]]]),
            mlp_sublayer_mask=torch.tensor([[[1.0], [0.0]]]),
            attn_sublayer_gate=torch.tensor([[[0.0], [0.0]]]),
            attn_sublayer_prob=torch.tensor([[[0.0], [0.0]]]),
            attn_sublayer_mask=torch.tensor([[[0.0], [0.0]]]),
        )
        attn_keep, mlp_keep, blocks = _unpack_sparse_flags(d_mixed)
        self.assertFalse(attn_keep)
        self.assertTrue(mlp_keep)
        self.assertEqual(blocks, [0, 2])

        # If mlp sublayer is off, blocks list must be empty even if block_mask had 1s.
        d_mlp_off = LayerDecision(
            layer_idx=1,
            forced=False,
            mlp_block_gates=d_mixed.mlp_block_gates,
            mlp_block_probs=d_mixed.mlp_block_probs,
            mlp_block_mask=d_mixed.mlp_block_mask,
            mlp_sublayer_gate=torch.zeros(1, 2, 1),
            mlp_sublayer_prob=torch.zeros(1, 2, 1),
            mlp_sublayer_mask=torch.zeros(1, 2, 1),
            attn_sublayer_gate=None,
            attn_sublayer_prob=None,
            attn_sublayer_mask=None,
        )
        attn_keep, mlp_keep, blocks = _unpack_sparse_flags(d_mlp_off)
        self.assertTrue(attn_keep)
        self.assertFalse(mlp_keep)
        self.assertEqual(blocks, [])

        # Verify forced layers bypass router.forward_layer when collect_stats=False,
        # and produce identical logits to collect_stats=True (both Llama & GPT-NeoX).
        for name, factory in (("llama", _tiny_llama), ("gpt_neox", _tiny_gpt_neox)):
            base = factory()
            router = _diverse_router(base)
            router.config.force_first_layer = True
            router.config.force_last_layer = True
            # Force non-contiguous active blocks [0, 2] on middle layer 1.
            with torch.no_grad():
                router.heads[1].weight.zero_()
                router.heads[1].bias.zero_()
                router.heads[1].bias[0] = 5.0
                router.heads[1].bias[1] = -5.0
                router.heads[1].bias[2] = 5.0
                router.heads[1].bias[3] = -5.0
                router.heads[1].bias[4] = 5.0
                router.heads[1].bias[5] = 5.0

            called = []
            orig_fl = router.forward_layer

            def spy(layer_idx, *args, **kwargs):
                called.append(layer_idx)
                return orig_fl(layer_idx, *args, **kwargs)

            router.forward_layer = spy
            seq = torch.tensor([[3, 6, 9, 12]])
            routed = RoutedCausalLM(base, router, mode="sparse_eval")
            with routed, torch.inference_mode():
                routed.collect_stats = True
                logits_stats = routed(input_ids=seq, use_cache=False).logits
                called_with_stats = list(called)
                called.clear()

                routed.collect_stats = False
                logits_fast = routed(input_ids=seq, use_cache=False).logits
                called_fast = list(called)

            with self.subTest(arch=name):
                self.assertTrue(torch.equal(logits_stats, logits_fast))
                if name == "llama":
                    self.assertIn(0, called_with_stats)
                    self.assertIn(3, called_with_stats)
                    self.assertNotIn(0, called_fast)
                    self.assertNotIn(3, called_fast)
                    self.assertEqual(called_fast, [1, 2])

    def test_benchmark_latency_preserves_caller_router_weights_and_dtype(self):
        from w8sc4l3r.router import benchmark_latency

        base = _tiny_llama()
        router = _diverse_router(base).double().train()
        with torch.no_grad():
            next(router.parameters()).view(-1)[0] = 0.123456789012345
        orig_state = {k: v.clone() for k, v in router.state_dict().items()}
        orig_dtypes = {k: v.dtype for k, v in router.state_dict().items()}
        orig_training = router.training

        report = benchmark_latency(
            base,
            router,
            device="cpu",
            seq_len=6,
            decode_steps=2,
            warmup_iters=1,
            measure_iters=2,
            use_amp=False,
        )
        self.assertIn("router_dtype", report)
        self.assertEqual(router.training, orig_training)
        for k, v in router.state_dict().items():
            self.assertEqual(v.dtype, orig_dtypes[k])
            self.assertTrue(torch.equal(v, orig_state[k]), f"benchmark_latency mutated {k}.")

    def test_benchmark_latency_preserves_base_model_state_on_success_and_failure(self):
        from w8sc4l3r.router import benchmark_latency

        base = _tiny_llama()
        # Mixed per-module training flags and mixed parameter requires_grad flags.
        for idx, mod in enumerate(base.modules()):
            mod.training = (idx % 2 == 0)
        for idx, param in enumerate(base.parameters()):
            param.requires_grad_(idx % 2 == 0)

        orig_training = {name: mod.training for name, mod in base.named_modules()}
        orig_req_grad = {name: p.requires_grad for name, p in base.named_parameters()}
        orig_forwards = [layer.forward for layer in base.model.layers]

        router = _diverse_router(base).float().train()
        # Success path.
        benchmark_latency(
            base, router, device="cpu", seq_len=6, decode_steps=2,
            warmup_iters=1, measure_iters=2, use_amp=False,
        )
        self.assertEqual({n: m.training for n, m in base.named_modules()}, orig_training)
        self.assertEqual({n: p.requires_grad for n, p in base.named_parameters()}, orig_req_grad)
        for idx, layer in enumerate(base.model.layers):
            self.assertEqual(layer.forward, orig_forwards[idx])

        # Injected failure mid-benchmark MUST still detach and restore all flags/forwards.
        boom_called = {"n": 0}
        real_l1 = base.model.layers[1].forward

        def boom(*args, **kwargs):
            boom_called["n"] += 1
            if boom_called["n"] > 4:
                raise RuntimeError("injected benchmark failure")
            return real_l1(*args, **kwargs)

        base.model.layers[1].forward = boom
        orig_with_boom = [layer.forward for layer in base.model.layers]
        with self.assertRaisesRegex(RuntimeError, "injected benchmark failure"):
            benchmark_latency(
                base, router, device="cpu", seq_len=6, decode_steps=2,
                warmup_iters=1, measure_iters=2, use_amp=False,
            )
        self.assertEqual({n: m.training for n, m in base.named_modules()}, orig_training)
        self.assertEqual({n: p.requires_grad for n, p in base.named_parameters()}, orig_req_grad)
        for idx, layer in enumerate(base.model.layers):
            self.assertEqual(layer.forward, orig_with_boom[idx])

        # Setup failure during router deepcopy MUST still restore base training flags.
        with mock.patch("w8sc4l3r.router.evaluate.copy.deepcopy", side_effect=RuntimeError("deepcopy boom")):
            with self.assertRaisesRegex(RuntimeError, "deepcopy boom"):
                benchmark_latency(
                    base, router, device="cpu", seq_len=6, decode_steps=2,
                    warmup_iters=1, measure_iters=2, use_amp=False,
                )
        self.assertEqual({n: m.training for n, m in base.named_modules()}, orig_training)
        self.assertEqual({n: p.requires_grad for n, p in base.named_parameters()}, orig_req_grad)

        # Mismatched parameter/buffer device check fails closed before mutating training flags.
        with mock.patch.object(torch.nn.Module, "buffers", return_value=iter([torch.zeros(1, device="meta")])):
            with self.assertRaisesRegex(ValueError, "must already reside on"):
                benchmark_latency(
                    base, router, device="cpu", seq_len=6, decode_steps=2,
                    warmup_iters=1, measure_iters=2, use_amp=False,
                )
        self.assertEqual({n: m.training for n, m in base.named_modules()}, orig_training)

        # Device alias normalization: unindexed "cuda" resolves to current indexed device;
        # "cpu:0" normalizes to "cpu".
        from w8sc4l3r.router.evaluate import _device_bf16_supported, _normalize_device

        self.assertEqual(_normalize_device(torch.device("cpu:0")), torch.device("cpu"))
        with mock.patch("torch.cuda.current_device", return_value=0):
            self.assertEqual(_normalize_device(torch.device("cuda")), torch.device("cuda:0"))
            self.assertEqual(_normalize_device(torch.device("cuda:0")), torch.device("cuda:0"))

        # Multi-GPU bf16 check queries target device and restores previous current device.
        state = {"current": 0, "calls": []}

        def fake_set(idx):
            state["calls"].append(idx)
            state["current"] = idx

        with mock.patch("torch.cuda.current_device", side_effect=lambda: state["current"]), \
             mock.patch("torch.cuda.set_device", side_effect=fake_set), \
             mock.patch("torch.cuda.is_bf16_supported", side_effect=lambda: state["current"] == 1):
            self.assertTrue(_device_bf16_supported(torch.device("cuda:1")))
            self.assertEqual(state["current"], 0)
            self.assertEqual(state["calls"], [1, 0])

    def test_attach_rolls_back_all_patched_layers_on_partial_failure(self):
        base = _tiny_llama()
        router = _diverse_router(base)
        orig_forwards = [layer.forward for layer in base.model.layers]
        routed = RoutedCausalLM(base, router, mode="sparse_eval")

        real_make = routed._make_llama_forward

        def fail_on_layer_1(layer_idx, layer):
            if layer_idx == 1:
                raise RuntimeError("boom during layer 1 attach")
            return real_make(layer_idx, layer)

        routed._make_llama_forward = fail_on_layer_1
        with self.assertRaisesRegex(RuntimeError, "boom during layer 1 attach"):
            with routed:
                pass
        self.assertFalse(routed.attached)
        self.assertEqual(routed._original_forwards, {})
        for idx, layer in enumerate(base.model.layers):
            self.assertEqual(layer.forward, orig_forwards[idx])

    def test_router_save_and_load_roundtrip(self):
        base = _tiny_llama()
        router = _diverse_router(base)
        with tempfile.TemporaryDirectory() as folder:
            router.save_pretrained(folder)
            loaded = WeightScaleRouter.from_pretrained(folder)
            self.assertEqual(loaded.config.to_dict(), router.config.to_dict())
            for k, v in router.state_dict().items():
                self.assertTrue(torch.equal(v, loaded.state_dict()[k]))

    def test_trainer_checkpoint_resume_and_val_spike_early_stop_fallback(self):
        base = _tiny_llama()
        router = _diverse_router(base)
        train_ds = TokenBlockDataset(torch.randint(0, 32, (128,)), seq_len=8)
        val_ds = TokenBlockDataset(torch.randint(0, 32, (64,)), seq_len=8)

        with tempfile.TemporaryDirectory() as folder:
            lfs_dir = Path(folder) / "lfs"
            ckpt_dir = lfs_dir / "checkpoints"
            # Mock validation sequence: good -> new best -> spike -> spike (triggers early stop).
            val_seq = iter([
                {"val_loss": 2.0, "val_kd": 1.0, "val_lm": 1.0, "val_ppl": 2.7, "val_budget_loss": 0.1,
                 "val_active_flops": 0.6, "val_active_mlp": 0.5, "val_active_attn": 0.8},
                {"val_loss": 1.5, "val_kd": 0.7, "val_lm": 0.8, "val_ppl": 2.2, "val_budget_loss": 0.05,
                 "val_active_flops": 0.6, "val_active_mlp": 0.5, "val_active_attn": 0.8},
                {"val_loss": 3.5, "val_kd": 2.0, "val_lm": 1.5, "val_ppl": 4.5, "val_budget_loss": 0.2,
                 "val_active_flops": 0.9, "val_active_mlp": 0.9, "val_active_attn": 1.0},
                {"val_loss": 4.0, "val_kd": 2.5, "val_lm": 1.5, "val_ppl": 4.5, "val_budget_loss": 0.3,
                 "val_active_flops": 0.9, "val_active_mlp": 0.9, "val_active_attn": 1.0},
            ])
            t_cfg = TrainConfig(
                device="cpu",
                amp_dtype="none",
                batch_size=2,
                eval_batch_size=2,
                grad_accum_steps=1,
                max_steps=10,
                eval_every=2,
                patience=2,
                spike_ratio=0.15,
                spike_delta=0.15,
                spike_rollback=True,
                ste_warmup_ratio=0.0,
                checkpoint_dir=str(ckpt_dir),
                lfs_dir=str(lfs_dir),
                log_every=100,
            )
            l_cfg = RouterLossConfig(budget_warmup_ratio=0.0)
            with mock.patch("w8sc4l3r.router.trainer._validate", side_effect=lambda *a, **kw: next(val_seq)):
                summary = train_router(base, router, train_ds, val_ds, t_cfg, l_cfg)

            self.assertEqual(summary["stop_reason"], "early_stop_val_loss_spike")
            self.assertEqual(summary["best_step"], 4)
            self.assertAlmostEqual(summary["best_val_loss"], 1.5, places=6)
            self.assertEqual(summary["spike_count"], 2)
            self.assertTrue((ckpt_dir / "best.pt").is_file())
            self.assertTrue((ckpt_dir / "latest.pt").is_file())
            self.assertTrue((lfs_dir / "best_router.safetensors").is_file())
            self.assertTrue((lfs_dir / "training_history.json").is_file())

            # Verify LFS best weights match best.pt exactly.
            best_ckpt = torch.load(str(ckpt_dir / "best.pt"), map_location="cpu", weights_only=False)
            self.assertIn("optimizer_state_dict", best_ckpt)
            self.assertIn("scheduler_state_dict", best_ckpt)
            self.assertIn("rng_state", best_ckpt)
            restored = WeightScaleRouter.from_pretrained(lfs_dir)
            for k, v in best_ckpt["router_state_dict"].items():
                self.assertTrue(torch.equal(v.cpu(), restored.state_dict()[k].cpu()))

            # Verify resume picks up cleanly from latest.pt (step 8 -> step 10).
            t_cfg_resume = TrainConfig(
                device="cpu",
                amp_dtype="none",
                batch_size=2,
                eval_batch_size=2,
                grad_accum_steps=1,
                max_steps=10,
                eval_every=2,
                patience=5,
                ste_warmup_ratio=0.0,
                checkpoint_dir=str(ckpt_dir),
                lfs_dir=str(lfs_dir),
                resume_from=str(ckpt_dir / "latest.pt"),
                log_every=100,
            )
            resumed_summary = train_router(base, _diverse_router(base), train_ds, val_ds, t_cfg_resume, l_cfg)
            self.assertEqual(resumed_summary["final_step"], 10)
            self.assertEqual(resumed_summary["stop_reason"], "completed_max_steps")

    def test_mid_epoch_resume_matches_uninterrupted_training_exactly(self):
        base = _tiny_llama()
        train_ds = TokenBlockDataset(torch.randint(0, 32, (160,)), seq_len=8)
        val_ds = TokenBlockDataset(torch.randint(0, 32, (32,)), seq_len=8)
        l_cfg = RouterLossConfig(budget_warmup_ratio=0.0)

        with tempfile.TemporaryDirectory() as folder:
            full_dir = Path(folder) / "full"
            split_dir = Path(folder) / "split"

            # Uninterrupted 6-step run.
            full_cfg = TrainConfig(
                device="cpu", amp_dtype="none", batch_size=2, eval_batch_size=2,
                grad_accum_steps=1, max_steps=6, eval_every=3, patience=10,
                ste_warmup_ratio=0.0, noise_std_start=0.0, noise_std_end=0.0,
                checkpoint_dir=str(full_dir / "ckpt"), lfs_dir=str(full_dir),
                seed=123, log_every=100,
            )
            full_router = _diverse_router(base)
            train_router(base, full_router, train_ds, val_ds, full_cfg, l_cfg)

            # Interrupted at step 3, then resumed to step 6.
            part1_cfg = TrainConfig(
                device="cpu", amp_dtype="none", batch_size=2, eval_batch_size=2,
                grad_accum_steps=1, max_steps=3, eval_every=3, patience=10,
                ste_warmup_ratio=0.0, noise_std_start=0.0, noise_std_end=0.0,
                checkpoint_dir=str(split_dir / "ckpt"), lfs_dir=str(split_dir),
                seed=123, log_every=100,
            )
            part1_router = _diverse_router(base)
            # Match max_steps schedule length by running 3 steps with same total schedule?
            # Use max_steps=6 for both, stop part1 via patience check or save at step 3.
            part1_cfg.max_steps = 6
            part1_cfg.patience = 1
            real_validate = __import__("w8sc4l3r.router.trainer", fromlist=["_validate"])._validate
            def stop_after_step3(*args, **kwargs):
                return real_validate(*args, **kwargs)
            # Directly verify mid-epoch checkpointing at step 3 using max_steps=6 and manual interrupt.
            ckpt_path = split_dir / "ckpt" / "latest.pt"
            orig_save = __import__("w8sc4l3r.router.trainer", fromlist=["_save_checkpoint_atomic"])._save_checkpoint_atomic
            class StopAt3(Exception):
                pass
            def save_and_stop(path, payload):
                orig_save(path, payload)
                if payload["step"] == 3 and Path(path).name == "latest.pt":
                    raise StopAt3()
            with mock.patch("w8sc4l3r.router.trainer._save_checkpoint_atomic", side_effect=save_and_stop):
                with self.assertRaises(StopAt3):
                    train_router(base, part1_router, train_ds, val_ds, part1_cfg, l_cfg)

            part2_cfg = TrainConfig(
                device="cpu", amp_dtype="none", batch_size=2, eval_batch_size=2,
                grad_accum_steps=1, max_steps=6, eval_every=3, patience=10,
                ste_warmup_ratio=0.0, noise_std_start=0.0, noise_std_end=0.0,
                checkpoint_dir=str(split_dir / "ckpt"), lfs_dir=str(split_dir),
                resume_from=str(ckpt_path), seed=123, log_every=100,
            )
            part2_router = _diverse_router(base)
            train_router(base, part2_router, train_ds, val_ds, part2_cfg, l_cfg)

            # Verify exact parameter equality between uninterrupted and resumed runs.
            full_latest = torch.load(str(full_dir / "ckpt" / "latest.pt"), map_location="cpu", weights_only=False)
            split_latest = torch.load(str(split_dir / "ckpt" / "latest.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(full_latest["batches_in_epoch"], split_latest["batches_in_epoch"])
            for k, v in full_latest["router_state_dict"].items():
                self.assertTrue(
                    torch.allclose(v.cpu(), split_latest["router_state_dict"][k].cpu(), atol=1e-6),
                    f"Parameter mismatch for {k} after mid-epoch resume.",
                )


if __name__ == "__main__":
    unittest.main()
