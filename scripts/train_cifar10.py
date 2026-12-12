"""Experiment 2 (Training): Controlled CIFAR-10 U-Net training for FM-OT & FM-Dif.

Guarantees an apples-to-apples comparison between FM-OT and FM-Dif:
  - Identical U-Net architecture (ResBlocks + 16x16 self-attention)
  - Identical initial weights (via shared seed or `--init_weights`)
  - Identical CIFAR-10 data ordering, flips, and initial noise/time draw stream
  - Identical Adam configuration, warmup schedule, gradient clipping, and EMA
  - Supports gradient accumulation (`effective_batch_size` / `micro_batch_size`) and `--resume`
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from typing import Dict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import jittor as jt
from jittor import nn

from src.data.cifar10 import DeterministicCIFAR10Stream
from src.models.unet import TimeConditionedUNet, count_parameters
from src.paths import build_path
from src.solvers import solve_ode_fixed
from src.utils import (
    ExponentialMovingAverage,
    Timer,
    samples_to_uint8,
    save_image_grid,
    save_json,
    set_seed,
    setup_device,
)


def build_unet_from_cfg(cfg: dict) -> TimeConditionedUNet:
    return TimeConditionedUNet(
        in_channels=3,
        out_channels=3,
        base_channels=int(cfg["base_channels"]),
        channel_mults=tuple(cfg["channel_mults"]),
        num_res_blocks=int(cfg["num_res_blocks"]),
        attn_resolutions=tuple(cfg["attn_resolutions"]),
        num_heads=int(cfg["num_heads"]),
        dropout=float(cfg["dropout"]),
        image_size=32,
    )


def save_checkpoint(
    save_path: str,
    step: int,
    model: nn.Module,
    ema: ExponentialMovingAverage,
    cfg: dict,
    path_type: str,
    loss_history: list,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    payload = {
        "step": int(step),
        "path_type": path_type,
        "config": cfg,
        "model": {k: v.numpy() for k, v in model.named_parameters()},
        "ema": ema.state_dict(),
        "loss_history": loss_history,
    }
    with open(save_path, "wb") as f:
        pickle.dump(payload, f)


def load_checkpoint(ckpt_path: str) -> dict:
    with open(ckpt_path, "rb") as f:
        return pickle.load(f)


def apply_weights(model: nn.Module, weight_dict: Dict[str, np.ndarray]) -> None:
    for name, param in model.named_parameters():
        if name not in weight_dict:
            raise KeyError(f"Missing parameter '{name}' in checkpoint.")
        param.assign(jt.array(weight_dict[name]))


def sample_preview_grid(
    model: nn.Module,
    ema: ExponentialMovingAverage,
    path,
    preview_noise: np.ndarray,
    save_path: str,
) -> None:
    """Generate a quick 64-image preview grid using EMA weights and Midpoint (32 NFE)."""
    # Temporarily swap in EMA weights
    raw_backup = {k: v.numpy().copy() for k, v in model.named_parameters()}
    ema.copy_to(model)
    model.eval()
    try:
        def vel_fn(x: jt.Var, t: jt.Var) -> jt.Var:
            return path.velocity_from_model(model, x, t)

        res = solve_ode_fixed(
            vel_fn,
            jt.array(preview_noise),
            method="midpoint",
            n_steps=16,  # 32 NFE quick preview
            t0=0.0,
            t1=path.t_max,
        )
        imgs_u8 = samples_to_uint8(res.y_final.numpy())
        save_image_grid(imgs_u8, save_path, nrow=8, padding=2)
    finally:
        apply_weights(model, raw_backup)
        model.train()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 Flow Matching U-Net in Jittor")
    parser.add_argument("--path", type=str, required=True, choices=["fm_ot", "fm_dif"])
    parser.add_argument("--config", type=str, default=os.path.join(ROOT, "configs", "cifar10.json"))
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--total_steps", type=int, default=None)
    parser.add_argument("--effective_batch_size", type=int, default=None)
    parser.add_argument("--micro_batch_size", type=int, default=None)
    parser.add_argument("--base_channels", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--sample_every", type=int, default=None)
    parser.add_argument("--init_weights", type=str, default=None, help="Shared initial weights .pkl")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint .pkl")
    parser.add_argument("--use_cuda", type=str, default="auto")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Apply CLI overrides
    for field in [
        "data_dir",
        "total_steps",
        "effective_batch_size",
        "micro_batch_size",
        "base_channels",
        "lr",
        "save_every",
        "sample_every",
    ]:
        val = getattr(args, field)
        if val is not None:
            cfg[field] = val

    eff_bs = int(cfg["effective_batch_size"])
    micro_bs = int(cfg["micro_batch_size"])
    assert eff_bs % micro_bs == 0, f"effective_batch_size ({eff_bs}) must be divisible by micro_batch_size ({micro_bs})."
    accum_steps = eff_bs // micro_bs

    out_dir = args.out_dir or os.path.join(ROOT, "outputs", "cifar10", args.path)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    sample_dir = os.path.join(out_dir, "samples")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    cuda_on = setup_device(args.use_cuda)
    set_seed(int(cfg["seed"]))

    path = build_path(
        args.path,
        sigma_min=cfg["sigma_min"],
        beta_min=cfg["beta_min"],
        beta_max=cfg["beta_max"],
        eps=cfg["vp_eps"],
    )
    model = build_unet_from_cfg(cfg)
    n_params = count_parameters(model)

    if args.init_weights is not None:
        if os.path.isfile(args.init_weights):
            with open(args.init_weights, "rb") as f:
                apply_weights(model, pickle.load(f))
            print(f"Loaded shared initial weights from {args.init_weights}")
        else:
            os.makedirs(os.path.dirname(os.path.abspath(args.init_weights)), exist_ok=True)
            with open(args.init_weights, "wb") as f:
                pickle.dump({k: v.numpy() for k, v in model.named_parameters()}, f)
            print(f"Saved shared initial weights to {args.init_weights}")

    ema = ExponentialMovingAverage(model, decay=float(cfg["ema_decay"]), warmup=True)
    optimizer = nn.Adam(model.parameters(), lr=float(cfg["lr"]), betas=(0.9, 0.999), eps=1e-8)

    start_step = 0
    loss_history = []
    if args.resume is not None:
        ckpt = load_checkpoint(args.resume)
        apply_weights(model, ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        start_step = int(ckpt["step"])
        loss_history = list(ckpt.get("loss_history", []))
        print(f"Resumed {args.path} from {args.resume} at step {start_step}")

    stream = DeterministicCIFAR10Stream(
        data_dir=cfg["data_dir"],
        batch_size=micro_bs,
        seed=int(cfg["seed"]),
        random_flip=bool(cfg["random_flip"]),
    )
    noise_rng = np.random.default_rng(int(cfg["seed"]) + 1000)

    # Fast-forward deterministic streams when resuming so data & noise stay aligned
    if start_step > 0:
        for _ in range(start_step * accum_steps):
            _ = stream.next_batch()
            _ = noise_rng.standard_normal((micro_bs, 3, 32, 32))
            _ = noise_rng.uniform(0.0, 1.0, size=(micro_bs,))

    preview_rng = np.random.default_rng(int(cfg["seed"]) + 7777)
    preview_noise = preview_rng.standard_normal((64, 3, 32, 32)).astype(np.float32)

    total_steps = int(cfg["total_steps"])
    warmup_steps = int(cfg["warmup_steps"])
    base_lr = float(cfg["lr"])
    grad_clip = float(cfg["grad_clip"])
    log_every = int(cfg["log_every"])
    save_every = int(cfg["save_every"])
    sample_every = int(cfg["sample_every"])

    print(
        f"=== Train CIFAR-10 ({args.path}) | CUDA={cuda_on} | params={n_params/1e6:.2f}M | "
        f"steps={start_step}->{total_steps} | eff_bs={eff_bs} (micro={micro_bs} x accum={accum_steps}) ==="
    )
    save_json({"path_type": args.path, "params": n_params, "config": cfg}, os.path.join(out_dir, "train_config.json"))

    model.train()
    t_log = time.perf_counter()
    running_losses = []

    for step in range(start_step + 1, total_steps + 1):
        # Linear LR warmup
        cur_lr = base_lr * min(1.0, step / max(warmup_steps, 1))
        optimizer.lr = cur_lr

        optimizer.zero_grad()
        step_loss = 0.0
        for _ in range(accum_steps):
            x1_np = stream.next_batch()
            z_np = noise_rng.standard_normal(x1_np.shape).astype(np.float32)
            u_np = noise_rng.uniform(0.0, 1.0, size=(micro_bs,)).astype(np.float32)
            t_np = u_np * (path.t_max - path.t_min) + path.t_min

            loss, info = path.compute_loss(
                model,
                jt.array(x1_np),
                z=jt.array(z_np),
                t=jt.array(t_np),
            )
            scaled_loss = loss / float(accum_steps)
            optimizer.backward(scaled_loss)
            step_loss += info["loss"] / float(accum_steps)

        if grad_clip > 0:
            optimizer.clip_grad_norm(grad_clip, 2)
        optimizer.step()
        jt.sync_all()
        ema.update(model)

        running_losses.append(step_loss)
        loss_history.append((step, step_loss))

        if step == start_step + 1 or step % log_every == 0 or step == total_steps:
            now = time.perf_counter()
            dt = now - t_log
            steps_done = max(1, len(running_losses))
            sec_per_step = dt / steps_done
            avg_loss = float(np.mean(running_losses))
            eta_min = (total_steps - step) * sec_per_step / 60.0
            print(
                f"[{args.path}] step {step:6d}/{total_steps} | loss={avg_loss:.5f} | "
                f"lr={cur_lr:.2e} | {sec_per_step:.3f}s/step | ETA={eta_min:.1f}min",
                flush=True,
            )
            running_losses = []
            t_log = now

        if sample_every > 0 and (step % sample_every == 0 or step == total_steps):
            grid_path = os.path.join(sample_dir, f"step_{step:06d}.png")
            sample_preview_grid(model, ema, path, preview_noise, grid_path)
            print(f"  -> saved sample preview {grid_path}", flush=True)

        if save_every > 0 and (step % save_every == 0 or step == total_steps):
            ckpt_path = os.path.join(ckpt_dir, f"ckpt_step_{step:06d}.pkl")
            save_checkpoint(ckpt_path, step, model, ema, cfg, args.path, loss_history)
            latest_path = os.path.join(ckpt_dir, "ckpt_latest.pkl")
            save_checkpoint(latest_path, step, model, ema, cfg, args.path, loss_history)
            print(f"  -> saved checkpoint {ckpt_path}", flush=True)

    print(f"Training complete for {args.path}! Final checkpoint in {ckpt_dir}")


if __name__ == "__main__":
    main()
