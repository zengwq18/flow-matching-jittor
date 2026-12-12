"""Experiment 2 (Evaluation): Reproduce Table 1 CIFAR-10 FID & DOPRI5 NFE.

Loads a trained CIFAR-10 checkpoint (EMA weights by default), generates `num_samples`
images (default 50,000 for formal FID) using DOPRI5 (atol=1e-5, rtol=1e-5), records:
  - Sample-weighted average NFE (including all rejected steps)
  - Accepted / rejected step statistics
  - Synchronized per-image sampling latency (after GPU warmup)
  - Formal FID against CIFAR-10 training set real statistics
  - 64-image sample grid PNG
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import jittor as jt

from scripts.train_cifar10 import apply_weights, build_unet_from_cfg, load_checkpoint
from src.data.cifar10 import load_cifar10_uint8
from src.eval.fid import InceptionFeatureExtractor
from src.paths import build_path
from src.solvers import solve_ode_dopri5
from src.utils import (
    ExponentialMovingAverage,
    Timer,
    samples_to_uint8,
    save_image_grid,
    save_json,
    set_seed,
    setup_device,
)


def load_model_from_checkpoint(ckpt_path: str, use_ema: bool = True):
    ckpt = load_checkpoint(ckpt_path)
    cfg = ckpt["config"]
    path_type = ckpt["path_type"]
    step = int(ckpt["step"])

    model = build_unet_from_cfg(cfg)
    if use_ema and "ema" in ckpt:
        ema = ExponentialMovingAverage(model)
        ema.load_state_dict(ckpt["ema"])
        ema.copy_to(model)
    else:
        apply_weights(model, ckpt["model"])
    model.eval()

    path = build_path(
        path_type,
        sigma_min=cfg["sigma_min"],
        beta_min=cfg["beta_min"],
        beta_max=cfg["beta_max"],
        eps=cfg["vp_eps"],
    )
    return model, path, cfg, path_type, step


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CIFAR-10 checkpoint with DOPRI5 (Table 1)")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint .pkl")
    parser.add_argument("--data_dir", type=str, default=os.path.join(ROOT, "data", "cifar10"))
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--fid_backend", type=str, default="auto", choices=["auto", "jittor", "pytorch_fid"])
    parser.add_argument("--skip_fid", action="store_true", help="Only measure NFE/latency & save grid")
    parser.add_argument("--use_cuda", type=str, default="auto")
    args = parser.parse_args()

    cuda_on = setup_device(args.use_cuda)
    set_seed(args.seed)

    model, path, cfg, path_type, train_step = load_model_from_checkpoint(args.ckpt, use_ema=not args.no_ema)
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.dirname(args.ckpt)), "eval_dopri5")
    os.makedirs(out_dir, exist_ok=True)

    def vel_fn(x: jt.Var, t: jt.Var) -> jt.Var:
        return path.velocity_from_model(model, x, t)

    print(
        f"=== DOPRI5 Eval ({path_type}, step={train_step}) | CUDA={cuda_on} | "
        f"N={args.num_samples}, bs={args.batch_size}, atol={args.atol}, rtol={args.rtol} ==="
    )

    # Warmup pass (excluded from timing & NFE stats)
    warmup_z = jt.array(np.random.default_rng(0).standard_normal((min(8, args.batch_size), 3, 32, 32)).astype(np.float32))
    _ = solve_ode_dopri5(vel_fn, warmup_z, t0=0.0, t1=path.t_max, atol=args.atol, rtol=args.rtol)

    rng = np.random.default_rng(args.seed)
    all_imgs_u8 = np.empty((args.num_samples, 32, 32, 3), dtype=np.uint8)
    weighted_nfe_sum = 0.0
    weighted_acc_sum = 0.0
    weighted_rej_sum = 0.0
    total_time = 0.0

    cursor = 0
    pbar = tqdm(total=args.num_samples, desc=f"DOPRI5 ({path_type})")
    while cursor < args.num_samples:
        bs = min(args.batch_size, args.num_samples - cursor)
        z_np = rng.standard_normal((bs, 3, 32, 32)).astype(np.float32)
        with Timer(sync=True) as timer:
            res = solve_ode_dopri5(
                vel_fn,
                jt.array(z_np),
                t0=0.0,
                t1=path.t_max,
                atol=args.atol,
                rtol=args.rtol,
            )
        total_time += timer.elapsed
        weighted_nfe_sum += bs * res.nfe
        weighted_acc_sum += bs * res.accepted_steps
        weighted_rej_sum += bs * res.rejected_steps

        imgs_u8 = samples_to_uint8(res.y_final.numpy())
        all_imgs_u8[cursor : cursor + bs] = imgs_u8
        cursor += bs
        pbar.update(bs)
    pbar.close()

    avg_nfe = weighted_nfe_sum / args.num_samples
    avg_acc = weighted_acc_sum / args.num_samples
    avg_rej = weighted_rej_sum / args.num_samples
    ms_per_img = (total_time / args.num_samples) * 1000.0

    grid_path = os.path.join(out_dir, f"samples_{path_type}_dopri5.png")
    save_image_grid(all_imgs_u8[: min(64, args.num_samples)], grid_path, nrow=8, padding=2)

    fid_value = None
    backend_used = None
    if not args.skip_fid:
        extractor = InceptionFeatureExtractor(backend=args.fid_backend, batch_size=128)
        backend_used = extractor.backend
        real_imgs = load_cifar10_uint8(args.data_dir, split="train")
        cache_path = os.path.join(args.data_dir, f"real_stats_cifar10_train_{backend_used}.npz")
        real_mu, real_sigma = extractor.get_or_compute_real_stats(real_imgs, cache_path)
        fid_value = extractor.compute_fid_from_stats(all_imgs_u8, real_mu, real_sigma)

    summary = {
        "path_type": path_type,
        "train_step": train_step,
        "ckpt": os.path.abspath(args.ckpt),
        "use_ema": not args.no_ema,
        "solver": "dopri5",
        "atol": args.atol,
        "rtol": args.rtol,
        "num_samples": args.num_samples,
        "batch_size": args.batch_size,
        "avg_nfe": avg_nfe,
        "avg_accepted_steps": avg_acc,
        "avg_rejected_steps": avg_rej,
        "total_sampling_sec": total_time,
        "ms_per_image": ms_per_img,
        "fid": fid_value,
        "fid_backend": backend_used,
        "sample_grid": grid_path,
    }
    save_json(summary, os.path.join(out_dir, f"dopri5_eval_{path_type}.json"))
    print("\n--- Table 1 Evaluation Summary ---")
    print(f"  Path       : {path_type} (step {train_step})")
    print(f"  Avg NFE    : {avg_nfe:.2f} (accepted={avg_acc:.2f}, rejected={avg_rej:.2f})")
    print(f"  Latency    : {ms_per_img:.2f} ms/image (total {total_time:.1f}s)")
    print(f"  FID        : {fid_value:.4f} ({backend_used})" if fid_value is not None else "  FID        : skipped")
    print(f"  Grid saved : {grid_path}")


if __name__ == "__main__":
    main()
