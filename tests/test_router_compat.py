import unittest

try:
    import torch
    import torch.nn as nn
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        GPTNeoXConfig,
        GPTNeoXForCausalLM,
        LlamaConfig,
        LlamaForCausalLM,
        MistralConfig,
        MistralForCausalLM,
        Qwen2Config,
        Qwen2ForCausalLM,
    )
    from w8sc4l3r.router import (
        GenericBlockSpec,
        GenericRoutedModel,
        MlpBlockSpec,
        RoutedCausalLM,
        RouterConfig,
        WeightScaleRouter,
        inspect_model_compatibility,
    )
    HAS_ML = True
except ImportError:  # pragma: no cover
    HAS_ML = False


def _make_noop_router(hidden_size, num_layers, intermediate_size, num_blocks=4, enable_attn_skip=True, scope="token"):
    cfg = RouterConfig(
        hidden_size=hidden_size,
        num_layers=num_layers,
        intermediate_size=intermediate_size,
        num_mlp_blocks=num_blocks,
        router_dim=8,
        enable_scale=False,
        enable_attn_skip=enable_attn_skip,
        threshold=0.0,
        init_gate_bias=5.0,
        force_first_layer=False,
        force_last_layer=False,
        routing_scope=scope,
    )
    return WeightScaleRouter(cfg).cpu().eval()


def _make_diverse_router(hidden_size, num_layers, intermediate_size, num_blocks=4, enable_attn_skip=True, scope="token"):
    cfg = RouterConfig(
        hidden_size=hidden_size,
        num_layers=num_layers,
        intermediate_size=intermediate_size,
        num_mlp_blocks=num_blocks,
        router_dim=8,
        enable_scale=True,
        enable_attn_skip=enable_attn_skip,
        threshold=0.5,
        init_gate_bias=0.0,
        force_first_layer=False,
        force_last_layer=False,
        routing_scope=scope,
    )
    torch.manual_seed(11)
    r = WeightScaleRouter(cfg).cpu().eval()
    with torch.no_grad():
        for h in r.heads:
            h.weight.normal_(0.0, 1.0)
            h.bias[: cfg.num_gate_outputs].normal_(0.0, 0.5)
    return r


class _ResidualMlpBlock(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = _TwoLayerMlp(hidden_size, intermediate_size)

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class _TwoLayerMlp(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _ResidualConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.conv(x)


class _ShapeChangingBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.proj(x)


@unittest.skipUnless(HAS_ML, "torch and transformers are required")
class RouterCompatibilityTests(unittest.TestCase):
    def test_builtin_architectures_noop_causality_and_cache(self):
        # Distinct architectures AND distinct sizes (GQA, parallel/sequential, small/medium).
        builders = [
            ("llama_small", lambda: LlamaForCausalLM(LlamaConfig(
                vocab_size=32, hidden_size=16, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, intermediate_size=32, max_position_embeddings=32,
            ))),
            ("llama_gqa_deeper", lambda: LlamaForCausalLM(LlamaConfig(
                vocab_size=48, hidden_size=32, num_hidden_layers=6,
                num_attention_heads=4, num_key_value_heads=2, intermediate_size=64, max_position_embeddings=32,
            ))),
            ("mistral_gqa", lambda: MistralForCausalLM(MistralConfig(
                vocab_size=40, hidden_size=32, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=2, intermediate_size=64, max_position_embeddings=32,
            ))),
            ("qwen2_gqa", lambda: Qwen2ForCausalLM(Qwen2Config(
                vocab_size=40, hidden_size=32, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=2, intermediate_size=64, max_position_embeddings=32,
            ))),
            ("gpt_neox_parallel", lambda: GPTNeoXForCausalLM(GPTNeoXConfig(
                vocab_size=32, hidden_size=16, num_hidden_layers=3,
                num_attention_heads=2, intermediate_size=32, max_position_embeddings=32, use_parallel_residual=True,
            ))),
            ("gpt_neox_sequential", lambda: GPTNeoXForCausalLM(GPTNeoXConfig(
                vocab_size=32, hidden_size=16, num_hidden_layers=3,
                num_attention_heads=2, intermediate_size=32, max_position_embeddings=32, use_parallel_residual=False,
            ))),
        ]
        for label, build in builders:
            with self.subTest(arch=label):
                torch.manual_seed(0)
                model = build().cpu().eval()
                compat = inspect_model_compatibility(model)
                self.assertEqual(compat.status, "supported_builtin")
                self.assertEqual(compat.builtin_adapter, "RoutedCausalLM")

                seq = torch.tensor([[2, 5, 9, 13, 17]])
                alt = torch.tensor([[3, 6, 10, 14, 18]])
                with torch.inference_mode():
                    base_logits = model(input_ids=seq, use_cache=False).logits

                # 1. No-op router (all gates ON, unscaled) matches untouched base model.
                noop = _make_noop_router(
                    model.config.hidden_size, model.config.num_hidden_layers, model.config.intermediate_size
                )
                routed_noop = RoutedCausalLM(model, noop, mode="sparse_eval")
                with routed_noop, torch.inference_mode():
                    noop_logits = routed_noop(input_ids=seq, use_cache=False).logits
                self.assertLess((base_logits - noop_logits).abs().max().item(), 1e-5)

                # 2. Detach restores exact bit-for-bit base output.
                with torch.inference_mode():
                    after_detach = model(input_ids=seq, use_cache=False).logits
                self.assertTrue(torch.equal(base_logits, after_detach))

                # 3. Diverse router preserves causality at every split & KV-cache equivalence.
                div = _make_diverse_router(
                    model.config.hidden_size, model.config.num_hidden_layers, model.config.intermediate_size
                )
                routed_div = RoutedCausalLM(model, div, mode="sparse_eval")
                with routed_div, torch.inference_mode():
                    ref = routed_div(input_ids=seq, use_cache=False).logits
                    for k in range(1, seq.size(1)):
                        mod = seq.clone()
                        mod[:, k:] = alt[:, k:]
                        got = routed_div(input_ids=mod, use_cache=False).logits
                        self.assertLess((ref[:, :k, :] - got[:, :k, :]).abs().max().item(), 1e-5)

                    full_kv = routed_div(input_ids=seq, use_cache=True).logits
                    past = None
                    steps = []
                    for pos in range(seq.size(1)):
                        out = routed_div(input_ids=seq[:, pos : pos + 1], past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        steps.append(out.logits)
                    self.assertLess((full_kv - torch.cat(steps, dim=1)).abs().max().item(), 1e-4)

                    routed_div.set_mode("hybrid_eval")
                    hybrid = routed_div(input_ids=seq, use_cache=False).logits
                    torch.testing.assert_close(hybrid, ref, atol=1e-5, rtol=0)
                    prefill = routed_div(input_ids=seq[:, :-1], use_cache=True)
                    self.assertEqual(routed_div.last_stats.mode, "dense_hard")
                    step = routed_div(input_ids=seq[:, -1:], past_key_values=prefill.past_key_values, use_cache=True)
                    self.assertEqual(routed_div.last_stats.mode, "sparse_eval")
                    joined = torch.cat([prefill.logits, step.logits], dim=1)
                    torch.testing.assert_close(joined, full_kv, atol=1e-4, rtol=0)

    def test_compatibility_registry_reports_unsupported_and_opt_in_honestly(self):
        # GPT-2 is NOT claimed as built-in supported without an explicit opt-in spec.
        gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2, n_positions=32))
        rep_gpt2 = inspect_model_compatibility(gpt2)
        self.assertEqual(rep_gpt2.status, "opt_in_spec_required")
        with self.assertRaises(ValueError):
            RoutedCausalLM(gpt2, _make_noop_router(16, 2, 64))

        # Custom remote-code (auto_map) model is marked unsupported.
        class _FakeConfig:
            model_type = "llama"
            auto_map = {"AutoModel": "custom.Evil"}

        class _FakeModel(nn.Module):
            config = _FakeConfig()

        rep_custom = inspect_model_compatibility(_FakeModel())
        self.assertEqual(rep_custom.status, "unsupported")

        # Spoofed model_type="llama" WITHOUT auto_map must fail closed!
        class _SpoofConfig:
            model_type = "llama"
            hidden_size = 16
            num_hidden_layers = 2
            intermediate_size = 32

        class _SpoofModel(nn.Module):
            config = _SpoofConfig()

        spoof = _SpoofModel()
        rep_spoof = inspect_model_compatibility(spoof)
        self.assertEqual(rep_spoof.status, "unsupported")
        self.assertIn("Fail-closed", rep_spoof.reason)
        with self.assertRaisesRegex(ValueError, "fail-closed"):
            RoutedCausalLM(spoof, _make_noop_router(16, 2, 32))

        # Plain nn.Module without HF config requires explicit opt-in spec.
        plain = nn.Sequential(_ResidualMlpBlock(16, 32))
        self.assertEqual(inspect_model_compatibility(plain).status, "opt_in_spec_required")

    def test_generic_adapter_mlp_block_slicing_noop_and_causality(self):
        torch.manual_seed(0)
        blocks = nn.ModuleList([_ResidualMlpBlock(16, 32) for _ in range(4)])

        class _Stack(nn.Module):
            def __init__(self, layers):
                super().__init__()
                self.layers = layers

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        model = _Stack(blocks).cpu().eval()
        spec = GenericBlockSpec(
            name="residual_mlp_3d",
            layers=model.layers,
            hidden_size=16,
            intermediate_size=32,
            residual_mode="additive",
            causal=True,
            expected_dim=3,
            mlp_spec=MlpBlockSpec(
                kind="linear_two_layer",
                getter=lambda l: l.mlp,
                in_proj_attr="fc1",
                out_proj_attr="fc2",
                act_attr="act",
            ),
        )
        x = torch.randn(1, 5, 16)
        alt = torch.randn(1, 5, 16)
        with torch.inference_mode():
            base_out = model(x)

        # No-op matches untouched model closely.
        noop = _make_noop_router(16, 4, 32, num_blocks=4, enable_attn_skip=False)
        routed_noop = GenericRoutedModel(model, noop, spec, mode="sparse_eval")
        with routed_noop, torch.inference_mode():
            noop_out = routed_noop(x)
        self.assertLess((base_out - noop_out).abs().max().item(), 1e-5)

        # Causal per-token invariance at every split k with diverse router.
        div = _make_diverse_router(16, 4, 32, num_blocks=4, enable_attn_skip=False)
        routed_div = GenericRoutedModel(model, div, spec, mode="sparse_eval")
        with routed_div, torch.inference_mode():
            ref = routed_div(x)
            for k in range(1, x.size(1)):
                mod = x.clone()
                mod[:, k:, :] = alt[:, k:, :]
                got = routed_div(mod)
                self.assertLess((ref[:, :k, :] - got[:, :k, :]).abs().max().item(), 1e-5)
        self.assertFalse(routed_div.attached)

    def test_generic_adapter_4d_vision_whole_block_skip(self):
        torch.manual_seed(0)
        blocks = nn.ModuleList([_ResidualConvBlock(8) for _ in range(3)])

        class _VisionStack(nn.Module):
            def __init__(self, layers):
                super().__init__()
                self.layers = layers

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        model = _VisionStack(blocks).cpu().eval()
        spec = GenericBlockSpec(
            name="vision_conv_4d",
            layers=model.layers,
            hidden_size=8,
            intermediate_size=16,
            residual_mode="additive",
            output_mode="tensor",
            certify_skip_no_side_effects=True,
            causal=False,
            expected_dim=4,
            channel_axis=1,
            mlp_spec=None,
        )
        router = _make_noop_router(8, 3, 16, num_blocks=4, enable_attn_skip=False)
        # Force layer 1 to skip completely.
        with torch.no_grad():
            router.heads[1].weight.zero_()
            router.heads[1].bias.fill_(-10.0)
        router.config.threshold = 0.5

        calls = {"l1": 0}
        orig_l1 = model.layers[1].forward
        model.layers[1].forward = lambda x: (calls.__setitem__("l1", calls["l1"] + 1) or orig_l1(x))

        x = torch.randn(2, 8, 6, 6)
        routed = GenericRoutedModel(model, router, spec, mode="sparse_eval")
        with routed, torch.inference_mode():
            out = routed(x)
            stats = routed.last_stats
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(calls["l1"], 0)
        self.assertEqual(stats.layers_skipped, 1)
        self.assertTrue(stats.layers[1].skipped)
        self.assertAlmostEqual(stats.executed_fraction_modeled, 2.0 / 3.0, places=6)

    def test_generic_adapter_rejects_unsafe_contracts(self):
        b = _ResidualMlpBlock(16, 32)
        with self.assertRaisesRegex(ValueError, "Duplicate/shared"):
            GenericBlockSpec(name="dup", layers=[b, b], hidden_size=16, intermediate_size=32)
        with self.assertRaisesRegex(ValueError, "additive"):
            GenericBlockSpec(name="bad_res", layers=[b], hidden_size=16, intermediate_size=32, residual_mode="concat")

        # Reject use_cache=True, past_key_value, output_attentions, and positional extras when cache_safe=False.
        class _CacheLayer(nn.Module):
            def forward(self, x, *args, **kwargs):
                return x

        cm = _CacheLayer()
        spec = GenericBlockSpec(name="no_cache", layers=[cm], hidden_size=16, intermediate_size=32, cache_safe=False)
        routed = GenericRoutedModel(cm, _make_noop_router(16, 1, 32, enable_attn_skip=False), spec)
        with routed:
            with self.assertRaisesRegex(ValueError, "Cache-bearing"):
                routed(torch.randn(1, 4, 16), use_cache=True)
            with self.assertRaisesRegex(ValueError, "Cache-bearing"):
                routed(torch.randn(1, 4, 16), past_key_value=("k", "v"))
            with self.assertRaisesRegex(ValueError, "Cache-bearing"):
                routed(torch.randn(1, 4, 16), layer_past=("k", "v"))
            with self.assertRaisesRegex(ValueError, "Cache-bearing"):
                routed(torch.randn(1, 4, 16), output_attentions=True)
            with self.assertRaisesRegex(ValueError, "Positional extra arguments"):
                routed(torch.randn(1, 4, 16), ("hidden_state_or_cache",))

        # Tuple-returning layer declared as output_mode="tensor" MUST be rejected.
        class _TupleLayer(nn.Module):
            def forward(self, x):
                return (x,)

        tl = _TupleLayer()
        bad_spec = GenericBlockSpec(name="bad_tuple", layers=[tl], hidden_size=16, intermediate_size=32, output_mode="tensor")
        bad_routed = GenericRoutedModel(tl, _make_noop_router(16, 1, 32, enable_attn_skip=False), bad_spec)
        with bad_routed, self.assertRaisesRegex(ValueError, "returned a tuple"):
            bad_routed(torch.randn(1, 4, 16))

        # Ambiguous output_mode="tuple" is rejected outright.
        with self.assertRaisesRegex(ValueError, "singleton_tuple"):
            GenericBlockSpec(name="ambig_tuple", layers=[tl], hidden_size=16, intermediate_size=32, output_mode="tuple")

        # Multi-element tuple (e.g. hidden + cache) MUST be rejected even when cache_safe=True!
        class _MultiTupleLayer(nn.Module):
            def forward(self, x):
                return (x, "aux_state")

        mt = _MultiTupleLayer()
        for cs in (False, True):
            mt_spec = GenericBlockSpec(
                name=f"multi_tuple_cs_{cs}",
                layers=[mt],
                hidden_size=16,
                intermediate_size=32,
                output_mode="singleton_tuple",
                cache_safe=cs,
            )
            mt_routed = GenericRoutedModel(mt, _make_noop_router(16, 1, 32, enable_attn_skip=False), mt_spec)
            with self.subTest(cache_safe=cs), mt_routed, self.assertRaisesRegex(ValueError, "auxiliary outputs"):
                mt_routed(torch.randn(1, 4, 16))

        # First-call all-off skip in default output_mode="tensor" MUST fail closed
        # against a multi-output or side-effecting block without integrator assertion!
        side_effect_log = []

        class _SideEffectMultiOutputLayer(nn.Module):
            def forward(self, x):
                side_effect_log.append("ran")
                return (x, "aux_state")

        se_layer = _SideEffectMultiOutputLayer()
        skip_router = _make_noop_router(16, 1, 32, enable_attn_skip=False)
        with torch.no_grad():
            skip_router.heads[0].weight.zero_()
            skip_router.heads[0].bias.fill_(-10.0)
        skip_router.config.threshold = 0.5
        default_tensor_spec = GenericBlockSpec(
            name="default_tensor_unverified",
            layers=[se_layer],
            hidden_size=16,
            intermediate_size=32,
        )
        default_routed = GenericRoutedModel(se_layer, skip_router, default_tensor_spec, mode="sparse_eval")
        with default_routed, self.assertRaisesRegex(ValueError, "certify_skip_no_side_effects"):
            default_routed(torch.randn(1, 4, 16))
        self.assertEqual(side_effect_log, [])

        # First-call all-off skip on singleton_tuple MUST also fail closed unless explicitly certified!
        for cs in (False, True):
            uncert_spec = GenericBlockSpec(
                name=f"uncert_skip_cs_{cs}",
                layers=[mt],
                hidden_size=16,
                intermediate_size=32,
                output_mode="singleton_tuple",
                cache_safe=cs,
                certify_skip_no_side_effects=False,
            )
            uncert_routed = GenericRoutedModel(mt, skip_router, uncert_spec, mode="sparse_eval")
            with self.subTest(first_call_cache_safe=cs), uncert_routed, self.assertRaisesRegex(ValueError, "certify_skip_no_side_effects"):
                uncert_routed(torch.randn(1, 4, 16))

        # Explicitly certified singleton_tuple all-off skip preserves (x,) and skips forward call.
        skip_calls = {"n": 0}
        class _CountedTupleLayer(nn.Module):
            def forward(self, x):
                skip_calls["n"] += 1
                return (x + 1.0,)

        ctl = _CountedTupleLayer()
        ok_spec = GenericBlockSpec(
            name="singleton_tuple_skip",
            layers=[ctl],
            hidden_size=16,
            intermediate_size=32,
            output_mode="singleton_tuple",
            certify_skip_no_side_effects=True,
        )
        ok_routed = GenericRoutedModel(ctl, skip_router, ok_spec, mode="sparse_eval")
        x_in = torch.randn(1, 4, 16)
        with ok_routed, torch.inference_mode():
            out = ok_routed(x_in)
            stats = ok_routed.last_stats
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 1)
        self.assertTrue(torch.equal(out[0], x_in))
        self.assertEqual(skip_calls["n"], 0)
        self.assertEqual(stats.layers_skipped, 1)

        # Reject shape-changing block when active (cannot safely skip as identity).
        sc = _ShapeChangingBlock(16, 24)
        sc_spec = GenericBlockSpec(name="shape_change", layers=[sc], hidden_size=16, intermediate_size=32)
        sc_routed = GenericRoutedModel(sc, _make_noop_router(16, 1, 32, enable_attn_skip=False), sc_spec)
        with sc_routed, self.assertRaisesRegex(ValueError, "changed tensor shape"):
            sc_routed(torch.randn(1, 4, 16))


if __name__ == "__main__":
    unittest.main()
