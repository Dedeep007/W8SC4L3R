"""Router commands. Delay ML imports so the audit CLI stays dependency-free."""

from pathlib import Path


def add_commands(commands):
    r_train = commands.add_parser("router-train", help="train a lightweight weight scaling router for a local LM")
    r_train.add_argument("checkpoint", type=Path, help="local base model checkpoint directory")
    r_train.add_argument("--dataset", default="Salesforce/wikitext", help="HF dataset name (default: Salesforce/wikitext)")
    r_train.add_argument("--dataset-config", default="wikitext-2-raw-v1", help="HF dataset config")
    r_train.add_argument("--text-file", type=Path, help="optional local UTF-8 text file instead of HF dataset")
    r_train.add_argument("--seq-len", type=int, default=128)
    r_train.add_argument("--max-train-tokens", type=int, default=400000)
    r_train.add_argument("--max-val-tokens", type=int, default=60000)
    r_train.add_argument("--max-test-tokens", type=int, default=60000)
    r_train.add_argument("--num-mlp-blocks", type=int, default=8)
    r_train.add_argument("--router-dim", type=int, default=64)
    r_train.add_argument("--target-compute", type=float, default=0.60, help="target active FLOPs fraction")
    r_train.add_argument("--max-steps", type=int, default=600)
    r_train.add_argument("--batch-size", type=int, default=8)
    r_train.add_argument("--grad-accum", type=int, default=2)
    r_train.add_argument("--lr", type=float, default=2e-3)
    r_train.add_argument("--patience", type=int, default=4)
    r_train.add_argument("--eval-every", type=int, default=40)
    r_train.add_argument("--lfs-dir", type=Path, default=Path("lfs"))
    r_train.add_argument("--checkpoint-dir", type=Path, help="defaults to <lfs-dir>/checkpoints")
    start = r_train.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path, help="resume from a trusted .pt checkpoint")
    start.add_argument("--init-router", type=Path, help="fine-tune saved router weights with a new optimizer")
    r_train.add_argument("--init-input-scale", type=float, default=1.0,
                         help="multiply the loaded router's input LayerNorm weight once before fine-tuning")
    r_train.add_argument("--init-skip-mlp", type=int, nargs="+", default=[],
                         help="initialize selected MLP gates toward skipping (zero-based layers)")
    r_train.add_argument("--scope", choices=("token", "prefix"), help="default is saved scope or token")
    r_train.add_argument("--device", default="cuda")
    r_train.add_argument("--seed", type=int, default=42)
    r_train.add_argument("--no-attn-skip", action="store_true")
    r_train.add_argument("--out", type=Path, help="optional path to save training summary JSON")
    r_eval = commands.add_parser("router-eval", help="evaluate a trained router on held-out test split and benchmark latency")
    r_eval.add_argument("checkpoint", type=Path, help="local base model checkpoint directory")
    r_eval.add_argument("--router-dir", type=Path, default=Path("lfs"), help="directory containing best_router.safetensors")
    r_eval.add_argument("--seq-len", type=int, default=128)
    r_eval.add_argument("--max-test-tokens", type=int, default=60000)
    r_eval.add_argument("--scope", choices=("token", "prefix"), help="defaults to saved scope")
    r_eval.add_argument("--decode-steps", type=int, default=32)
    r_eval.add_argument("--use-cache", action="store_true", help="enable KV caching during teacher-forced evaluation")
    r_eval.add_argument("--device", default="cuda")
    r_eval.add_argument("--out", type=Path, help="save evaluation and benchmark report JSON")


def run(args, parser):
    if args.command == "router-train":
        if (args.init_input_scale != 1.0 or args.init_skip_mlp) and not args.init_router:
            parser.error("--init-input-scale and --init-skip-mlp require --init-router")
        if not 0.0 < args.init_input_scale <= 1.0:
            parser.error("--init-input-scale must be in (0, 1]")
        if args.init_router and args.init_router.resolve() == args.lfs_dir.resolve():
            parser.error("choose a different --lfs-dir to preserve --init-router")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .router import WeightScaleRouter
    from .router.data import load_wikitext_splits
    from .router.evaluate import _device_bf16_supported

    torch.set_num_threads(2)
    dev = torch.device("cpu" if args.device == "cuda" and not torch.cuda.is_available() else args.device)
    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True, use_fast=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(args.checkpoint), local_files_only=True, use_safetensors=True,
        torch_dtype=torch.bfloat16 if _device_bf16_supported(dev) else torch.float32,
    )
    if args.command == "router-train":
        from .router import RouterConfig, RouterLossConfig, TrainConfig, train_router
        from .router.data import load_local_text_splits

        if args.text_file:
            train_ds, val_ds, _, ds_meta = load_local_text_splits(tokenizer, args.text_file, seq_len=args.seq_len)
        else:
            train_ds, val_ds, _, ds_meta = load_wikitext_splits(
                tokenizer, seq_len=args.seq_len, dataset_name=args.dataset,
                dataset_config=args.dataset_config, max_train_tokens=args.max_train_tokens,
                max_val_tokens=args.max_val_tokens, max_test_tokens=args.max_test_tokens,
            )
        torch.manual_seed(args.seed)
        if args.init_router:
            router = WeightScaleRouter.from_pretrained(args.init_router)
            if args.no_attn_skip and router.config.enable_attn_skip:
                parser.error("--no-attn-skip conflicts with the saved router architecture")
            router.config.routing_scope = args.scope or router.config.routing_scope
            router.initialize_finetune(args.init_input_scale, tuple(args.init_skip_mlp))
        elif args.resume:
            saved = torch.load(args.resume, map_location="cpu", weights_only=False)
            router = WeightScaleRouter(RouterConfig.from_dict(saved["router_config"]))
            if args.scope and args.scope != router.config.routing_scope:
                parser.error("use --init-router to change scope instead of --resume")
        else:
            router = WeightScaleRouter(RouterConfig.from_base_config(
                base_model.config, num_mlp_blocks=args.num_mlp_blocks, router_dim=args.router_dim,
                enable_attn_skip=not args.no_attn_skip, base_model_name=str(args.checkpoint),
                routing_scope=args.scope or "token",
            ))
        t_cfg = TrainConfig(
            device=args.device, batch_size=args.batch_size, eval_batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum, lr=args.lr, max_steps=args.max_steps,
            eval_every=args.eval_every, patience=args.patience,
            checkpoint_dir=str(args.checkpoint_dir or args.lfs_dir / "checkpoints"), lfs_dir=str(args.lfs_dir),
            resume_from=str(args.resume) if args.resume else None, seed=args.seed,
        )
        l_cfg = RouterLossConfig(target_compute_ratio=args.target_compute)
        if args.resume:
            # Preserve the fine-tuning schedule and objective on continuation.
            for key in ("ste_warmup_ratio", "noise_std_start", "noise_std_end", "temp_start", "temp_end"):
                if key in saved["train_config"]:
                    setattr(t_cfg, key, saved["train_config"][key])
            l_cfg = RouterLossConfig(**saved["loss_config"])
        if args.init_router:
            t_cfg.ste_warmup_ratio = 0.0
            t_cfg.noise_std_start = 0.04
            t_cfg.temp_start = t_cfg.temp_end = router.config.temperature
            ds_meta["init_router"] = str(args.init_router)
            ds_meta["init_input_scale"] = args.init_input_scale
            ds_meta["init_skip_mlp"] = args.init_skip_mlp
        result = train_router(base_model, router, train_ds, val_ds, t_cfg, l_cfg, dataset_meta=ds_meta)
        print(f"Finished ({result['stop_reason']}) | best_step={result['best_step']} | "
              f"best_val_loss={result['best_val_loss']:.4f} | weights={result['lfs_weights']}")
    elif args.command == "router-eval":
        from .router import benchmark_latency, evaluate_router, pareto_sweep

        base_model = base_model.to(dev).eval()
        router = WeightScaleRouter.from_pretrained(args.router_dir, device=dev)
        args.scope = args.scope or router.config.routing_scope
        _, _, test_ds, ds_meta = load_wikitext_splits(
            tokenizer, seq_len=args.seq_len, max_train_tokens=2000,
            max_val_tokens=2000, max_test_tokens=args.max_test_tokens,
        )
        eval_sparse = evaluate_router(
            base_model, router, test_ds, device=args.device, batch_size=1,
            mode="sparse_eval", scope=args.scope, use_cache=args.use_cache,
        )
        sample_indices = [int(i * (len(test_ds) - 1) / max(1, min(8, len(test_ds)) - 1)) for i in range(min(8, len(test_ds)))]
        bench_prompts = [test_ds[idx].unsqueeze(0) for idx in sample_indices]
        bench = benchmark_latency(
            base_model, router, prompts=bench_prompts, prompt_source="wikitext-2-raw-v1:test",
            device=args.device, seq_len=args.seq_len, decode_steps=args.decode_steps, scope=args.scope,
        )
        pareto = pareto_sweep(
            base_model, router, test_ds, [0.2, 0.35, 0.5, 0.65, 0.8],
            device=args.device, batch_size=1, max_batches=40, scope=args.scope, use_cache=args.use_cache,
        )
        result = {"dataset": ds_meta, "test_sparse": eval_sparse, "benchmark": bench, "pareto": pareto}
        print(f"Base PPL={eval_sparse['base_ppl']:.2f} | Routed PPL={eval_sparse['routed_ppl']:.2f} | "
              f"KL={eval_sparse['mean_kl_vs_base']:.4f} | top1={eval_sparse['top1_agreement']:.3f} | "
              f"FLOPs saved={eval_sparse['flops_saved_fraction']*100:.1f}%")
        print(f"Prefill-only speedup={bench['prefill_only']['sparse_speedup_vs_base']:.2f}x | "
              f"Incremental decode-only speedup={bench['incremental_decode_only']['sparse_speedup_vs_base']:.2f}x | "
              f"Combined prefill+decode speedup={bench['combined_prefill_plus_decode']['sparse_speedup_vs_base']:.2f}x")
    return result
