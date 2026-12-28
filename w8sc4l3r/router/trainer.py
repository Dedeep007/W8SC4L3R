"""Training loop with checkpointing, LR scheduling, and spike-aware early stopping."""

import json
import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from .adapter import RoutedCausalLM
from .losses import RouterLossConfig, budget_weight_scale, compute_router_loss
from .model import RouterConfig, WeightScaleRouter


@dataclass
class TrainConfig:
    """Hyperparameters and operational settings for router training."""

    device: str = "cuda"
    amp_dtype: str = "bfloat16"  # "bfloat16", "float16", or "none"
    batch_size: int = 8
    eval_batch_size: int = 8
    grad_accum_steps: int = 2
    lr: float = 2e-3
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.08
    min_lr_ratio: float = 0.05
    max_steps: int = 600
    eval_every: int = 40
    max_eval_batches: int = 40
    grad_clip: float = 1.0
    # Curriculum schedules
    ste_warmup_ratio: float = 0.15
    temp_start: float = 1.5
    temp_end: float = 0.7
    noise_std_start: float = 0.25
    noise_std_end: float = 0.0
    # Early stopping & validation loss spike fallback
    patience: int = 4
    min_delta: float = 1e-3
    spike_ratio: float = 0.15
    spike_delta: float = 0.15
    spike_rollback: bool = True
    spike_lr_factor: float = 0.5
    # Output paths & reproducibility
    checkpoint_dir: str = "lfs/checkpoints"
    lfs_dir: str = "lfs"
    resume_from: Optional[str] = None
    seed: int = 42
    log_every: int = 20

    def to_dict(self) -> Dict:
        return asdict(self)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json_atomic(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_checkpoint_atomic(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".pt") as stream:
        tmp = Path(stream.name)
    try:
        torch.save(payload, str(tmp))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _capture_rng_state() -> Dict:
    state = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Optional[Dict]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _build_scheduler(optimizer, total_steps: int, warmup_ratio: float, min_lr_ratio: float):
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _resolve_amp(device: torch.device, amp_dtype: str) -> Tuple[bool, Optional[torch.dtype], bool]:
    if device.type != "cuda" or amp_dtype == "none":
        return False, None, False
    if amp_dtype == "bfloat16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        return True, torch.float16, True
    if amp_dtype == "float16":
        return True, torch.float16, True
    raise ValueError(f"Unsupported amp_dtype {amp_dtype!r}. Expected 'bfloat16', 'float16', or 'none'.")


def _curriculum_values(step: int, train_cfg: TrainConfig) -> Tuple[float, float, float]:
    total = max(1, train_cfg.max_steps)
    progress = min(1.0, float(step) / float(total))
    ste_warmup = max(1, int(total * train_cfg.ste_warmup_ratio))
    hard_ratio = 1.0 if train_cfg.ste_warmup_ratio == 0 else min(1.0, float(step) / float(ste_warmup))
    temp = train_cfg.temp_start + (train_cfg.temp_end - train_cfg.temp_start) * progress
    noise = train_cfg.noise_std_start + (train_cfg.noise_std_end - train_cfg.noise_std_start) * progress
    return hard_ratio, temp, max(0.0, noise)


@torch.inference_mode()
def _validate(
    routed: RoutedCausalLM,
    val_loader: DataLoader,
    loss_cfg: RouterLossConfig,
    device: torch.device,
    use_amp: bool,
    autocast_dtype: Optional[torch.dtype],
    max_batches: int,
) -> Dict[str, float]:
    """Evaluate router on validation split using hard gates matching sparse inference."""
    prev_mode = routed.mode
    prev_noise = routed.noise_std
    routed.router.eval()
    routed.set_schedule_state(noise_std=0.0)

    total_loss = 0.0
    total_kd = 0.0
    total_lm = 0.0
    total_budget = 0.0
    total_active_flops = 0.0
    total_active_mlp = 0.0
    total_active_attn = 0.0
    count = 0

    for batch_idx, input_ids in enumerate(val_loader):
        if batch_idx >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            routed.detach()
            base_logits = routed.base_model(input_ids=input_ids, use_cache=False).logits
            routed.attach()
            routed.set_mode("dense_hard")
            routed_logits = routed(input_ids=input_ids, use_cache=False).logits
        stats = routed.last_stats
        losses = compute_router_loss(
            routed_logits, base_logits, input_ids, stats, loss_cfg, budget_scale=1.0
        )
        total_loss += float(losses["total"].item())
        total_kd += float(losses["kd"].item())
        total_lm += float(losses["lm"].item())
        total_budget += float(losses["budget"].item())
        total_active_flops += float(stats.active_flops_fraction)
        total_active_mlp += float(stats.active_mlp_fraction)
        total_active_attn += float(stats.active_attn_fraction)
        count += 1

    routed.set_mode(prev_mode)
    routed.set_schedule_state(noise_std=prev_noise)
    routed.router.train()

    if count == 0:
        raise ValueError("Validation loader yielded zero batches.")
    return {
        "val_loss": total_loss / count,
        "val_kd": total_kd / count,
        "val_lm": total_lm / count,
        "val_ppl": math.exp(min(20.0, total_lm / count)),
        "val_budget_loss": total_budget / count,
        "val_active_flops": total_active_flops / count,
        "val_active_mlp": total_active_mlp / count,
        "val_active_attn": total_active_attn / count,
    }


def train_router(
    base_model,
    router: WeightScaleRouter,
    train_dataset,
    val_dataset,
    train_cfg: TrainConfig,
    loss_cfg: RouterLossConfig,
    *,
    dataset_meta: Optional[Dict] = None,
) -> Dict:
    """Train WeightScaleRouter with checkpointing, LR scheduling, and spike early stopping."""
    _seed_everything(train_cfg.seed)
    device = torch.device(train_cfg.device if (train_cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_amp, autocast_dtype, use_scaler = _resolve_amp(device, train_cfg.amp_dtype)

    base_model = base_model.to(device).eval()
    for param in base_model.parameters():
        param.requires_grad_(False)
    router = router.to(device).float()

    routed = RoutedCausalLM(base_model, router, mode="dense_soft", freeze_base=True)
    routed.attach()

    optimizer = torch.optim.AdamW(
        router.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = _build_scheduler(
        optimizer, train_cfg.max_steps, train_cfg.warmup_ratio, train_cfg.min_lr_ratio
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt_dir = Path(train_cfg.checkpoint_dir)
    lfs_dir = Path(train_cfg.lfs_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    lfs_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "latest.pt"
    best_ckpt = ckpt_dir / "best.pt"

    gen = torch.Generator().manual_seed(train_cfg.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        drop_last=True,
        generator=gen,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.eval_batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    if len(train_loader) == 0:
        raise ValueError("Training dataset is smaller than batch_size.")

    step = 0
    epoch = 0
    batches_in_epoch = 0
    epoch_gen_state = gen.get_state().clone()
    best_val_loss = float("inf")
    best_step = -1
    best_metrics: Dict[str, float] = {}
    bad_evals = 0
    spike_count = 0
    stop_reason = "completed_max_steps"
    history: List[Dict] = []

    if train_cfg.resume_from:
        resume_path = Path(train_cfg.resume_from)
        # Keep RNG state as CPU ByteTensors, including on CUDA resumes.
        # load_state_dict moves the parameter and optimizer tensors as needed.
        payload = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        router.load_state_dict(payload["router_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler.load_state_dict(payload["scheduler_state_dict"])
        if payload.get("scaler_state_dict") is not None and use_scaler:
            scaler.load_state_dict(payload["scaler_state_dict"])
        step = int(payload["step"])
        epoch = int(payload["epoch"])
        batches_in_epoch = int(payload.get("batches_in_epoch", 0))
        if "dataloader_epoch_gen_state" in payload and payload["dataloader_epoch_gen_state"] is not None:
            epoch_gen_state = payload["dataloader_epoch_gen_state"].cpu()
            gen.set_state(epoch_gen_state.clone())
        best_val_loss = float(payload["best_val_loss"])
        best_step = int(payload["best_step"])
        best_metrics = dict(payload.get("best_metrics", {}))
        bad_evals = int(payload.get("bad_evals", 0))
        spike_count = int(payload.get("spike_count", 0))
        history = list(payload.get("history", []))
        _restore_rng_state(payload.get("rng_state"))
        print(f"Resumed from {resume_path} at step {step} (best_val_loss={best_val_loss:.4f} @ step {best_step}).")

    def build_checkpoint(current_step: int, current_epoch: int) -> Dict:
        return {
            "step": current_step,
            "epoch": current_epoch,
            "batches_in_epoch": batches_in_epoch,
            "dataloader_epoch_gen_state": epoch_gen_state.cpu().clone(),
            "router_state_dict": router.state_dict(),
            "router_config": router.config.to_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "best_val_loss": best_val_loss,
            "best_step": best_step,
            "best_metrics": best_metrics,
            "bad_evals": bad_evals,
            "spike_count": spike_count,
            "history": history,
            "train_config": train_cfg.to_dict(),
            "loss_config": loss_cfg.to_dict(),
            "rng_state": _capture_rng_state(),
        }

    # Arm early stopping only after budget curriculum warmup finishes so we
    # never mistake an unpruned warmup checkpoint for the best sparse router.
    arm_step = int(train_cfg.max_steps * max(loss_cfg.budget_warmup_ratio, train_cfg.ste_warmup_ratio))
    train_iter = iter(train_loader)
    if batches_in_epoch > 0:
        for _ in range(batches_in_epoch):
            try:
                next(train_iter)
            except StopIteration:
                epoch += 1
                batches_in_epoch = 0
                epoch_gen_state = gen.get_state().clone()
                train_iter = iter(train_loader)
                break
    start_time = time.perf_counter()
    running_loss = running_kd = running_lm = running_compute = 0.0
    running_count = 0

    try:
        router.train()
        while step < train_cfg.max_steps:
            optimizer.zero_grad(set_to_none=True)
            b_scale = budget_weight_scale(step, train_cfg.max_steps, loss_cfg.budget_warmup_ratio)
            hard_ratio, temp, noise_std = _curriculum_values(step, train_cfg)
            routed.set_mode("dense_soft")
            routed.set_schedule_state(hard_ratio=hard_ratio, temperature=temp, noise_std=noise_std)

            step_loss = step_kd = step_lm = step_compute = 0.0
            for _ in range(train_cfg.grad_accum_steps):
                try:
                    input_ids = next(train_iter)
                    batches_in_epoch += 1
                except StopIteration:
                    epoch += 1
                    batches_in_epoch = 0
                    epoch_gen_state = gen.get_state().clone()
                    train_iter = iter(train_loader)
                    input_ids = next(train_iter)
                    batches_in_epoch += 1
                input_ids = input_ids.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                    with torch.no_grad():
                        routed.detach()
                        base_logits = base_model(input_ids=input_ids, use_cache=False).logits
                        routed.attach()
                    routed_logits = routed(input_ids=input_ids, use_cache=False).logits

                losses = compute_router_loss(
                    routed_logits, base_logits, input_ids, routed.last_stats, loss_cfg, budget_scale=b_scale
                )
                scaled = losses["total"] / float(train_cfg.grad_accum_steps)
                scaler.scale(scaled).backward()

                step_loss += float(losses["total"].item()) / float(train_cfg.grad_accum_steps)
                step_kd += float(losses["kd"].item()) / float(train_cfg.grad_accum_steps)
                step_lm += float(losses["lm"].item()) / float(train_cfg.grad_accum_steps)
                step_compute += float(losses["soft_compute"].item()) / float(train_cfg.grad_accum_steps)

            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(router.parameters(), train_cfg.grad_clip))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1

            running_loss += step_loss
            running_kd += step_kd
            running_lm += step_lm
            running_compute += step_compute
            running_count += 1

            if step % train_cfg.log_every == 0 or step == 1:
                lr_now = optimizer.param_groups[0]["lr"]
                elapsed = time.perf_counter() - start_time
                print(
                    f"step {step:4d}/{train_cfg.max_steps} | ep {epoch} | "
                    f"loss {running_loss/running_count:.4f} (kd {running_kd/running_count:.4f}, "
                    f"lm {running_lm/running_count:.4f}) | compute {running_compute/running_count:.3f} | "
                    f"b_scale {b_scale:.2f} | temp {temp:.2f} | lr {lr_now:.2e} | "
                    f"gnorm {grad_norm:.2f} | {elapsed:.1f}s"
                )
                running_loss = running_kd = running_lm = running_compute = 0.0
                running_count = 0

            if step % train_cfg.eval_every == 0 or step == train_cfg.max_steps:
                val_metrics = _validate(
                    routed, val_loader, loss_cfg, device, use_amp, autocast_dtype, train_cfg.max_eval_batches
                )
                val_loss = val_metrics["val_loss"]
                is_armed = step >= arm_step
                event = "warmup_eval"
                spiked = False

                if is_armed:
                    if val_loss < best_val_loss - train_cfg.min_delta:
                        best_val_loss = val_loss
                        best_step = step
                        best_metrics = dict(val_metrics)
                        bad_evals = 0
                        event = "new_best"
                        _save_checkpoint_atomic(best_ckpt, build_checkpoint(step, epoch))
                        router.save_pretrained(lfs_dir)
                    else:
                        bad_evals += 1
                        spike_threshold = min(
                            best_val_loss * (1.0 + train_cfg.spike_ratio),
                            best_val_loss + train_cfg.spike_delta,
                        ) if math.isfinite(best_val_loss) else float("inf")
                        if val_loss > spike_threshold:
                            spiked = True
                            spike_count += 1
                            event = "val_loss_spike"
                        else:
                            event = "plateau"
                elif not math.isfinite(best_val_loss) or val_loss < best_val_loss:
                    # Save a valid fallback checkpoint even if stopped early during warmup.
                    if not best_ckpt.is_file():
                        _save_checkpoint_atomic(best_ckpt, build_checkpoint(step, epoch))
                        router.save_pretrained(lfs_dir)

                record = {
                    "step": step,
                    "epoch": epoch,
                    "lr": optimizer.param_groups[0]["lr"],
                    "budget_scale": b_scale,
                    "temperature": temp,
                    "hard_ratio": hard_ratio,
                    "armed": is_armed,
                    "event": event,
                    "bad_evals": bad_evals,
                    "spike_count": spike_count,
                    **val_metrics,
                }
                history.append(record)
                _save_checkpoint_atomic(latest_ckpt, build_checkpoint(step, epoch))

                print(
                    f"  [EVAL step {step}] val_loss={val_loss:.4f} (best={best_val_loss:.4f} @ {best_step}) | "
                    f"val_ppl={val_metrics['val_ppl']:.2f} | kd={val_metrics['val_kd']:.4f} | "
                    f"active_flops={val_metrics['val_active_flops']:.3f} "
                    f"(mlp={val_metrics['val_active_mlp']:.3f}, attn={val_metrics['val_active_attn']:.3f}) | "
                    f"event={event} | bad_evals={bad_evals}/{train_cfg.patience}"
                )

                if is_armed and bad_evals >= train_cfg.patience:
                    stop_reason = "early_stop_val_loss_spike" if spiked else "early_stop_patience"
                    print(
                        f"Early stopping triggered at step {step} ({stop_reason}). "
                        f"Restoring best checkpoint from step {best_step} (val_loss={best_val_loss:.4f})."
                    )
                    break

                if is_armed and spiked and train_cfg.spike_rollback and best_ckpt.is_file():
                    best_payload = torch.load(str(best_ckpt), map_location=device, weights_only=False)
                    router.load_state_dict(best_payload["router_state_dict"])
                    for group in optimizer.param_groups:
                        group["lr"] = max(train_cfg.lr * train_cfg.min_lr_ratio, group["lr"] * train_cfg.spike_lr_factor)
                    print(
                        f"  [SPIKE ROLLBACK] Restored best weights (step {best_step}) and reduced LR "
                        f"to {optimizer.param_groups[0]['lr']:.2e}."
                    )

    finally:
        routed.detach()

    # Always restore best validation checkpoint before finalizing saved LFS weights.
    if best_ckpt.is_file():
        best_payload = torch.load(str(best_ckpt), map_location=device, weights_only=False)
        router.load_state_dict(best_payload["router_state_dict"])
        best_step = int(best_payload["best_step"])
        best_val_loss = float(best_payload["best_val_loss"])
        best_metrics = dict(best_payload.get("best_metrics", best_metrics))
    weights_path, config_path = router.save_pretrained(lfs_dir)

    summary = {
        "stop_reason": stop_reason,
        "final_step": step,
        "best_step": best_step,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "best_metrics": best_metrics,
        "bad_evals": bad_evals,
        "spike_count": spike_count,
        "router_parameters": router.parameter_count(),
        "base_parameters": sum(p.numel() for p in base_model.parameters()),
        "router_to_base_ratio": router.parameter_count() / max(1, sum(p.numel() for p in base_model.parameters())),
        "device": str(device),
        "amp_dtype": train_cfg.amp_dtype if use_amp else "none",
        "elapsed_seconds": time.perf_counter() - start_time,
        "lfs_weights": str(weights_path),
        "lfs_config": str(config_path),
        "latest_checkpoint": str(latest_ckpt),
        "best_checkpoint": str(best_ckpt),
        "dataset": dataset_meta,
        "train_config": train_cfg.to_dict(),
        "loss_config": loss_cfg.to_dict(),
    }
    _write_json_atomic(lfs_dir / "training_history.json", {"history": history})
    _write_json_atomic(lfs_dir / "training_summary.json", summary)
    return summary
