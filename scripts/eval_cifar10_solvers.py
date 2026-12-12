"""Experiment 3 (Extra Task): Fixed-step ODE Solver Efficiency Analysis on CIFAR-10.

Reuses FM-OT and FM-Dif checkpoints trained for the exact same number of steps, and
evaluates Euler (1 NFE/step), Midpoint (2 NFE/step), and RK4 (4 NFE/step) across
identical NFE budgets (8, 16, 32, 64) using the exact same 10,000 initial noise samples.

Outputs:
  - solver_benchmark.json         (FID, NFE, ms/image for every path x solver x NFE)
  - fig_fid_vs_nfe.png            (FID-NFE curves comparing FM-OT vs FM-Dif across solvers)
  - fig_latency_vs_nfe.png        (per-image sampling latency comparison)
  - grids/{path}_{solver}_nfe{k}.png
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import jittor as jt

from scripts.eval_cifar10_dopri5 import load_model_from_checkpoint
from src.data.cifar10 import load_cifar10_uint8
from src.eval.fid import InceptionFeatureExtractor
from src.solvers import NFE_PER_STEP, solve_ode_fixed
from src.utils import Timer, samples_to_uint8, save_image_grid, save_json, set_seed, setup_device


SOLVERS = ["euler", "midpoint", "rk4"]


def plot_solver_results(results: dict, nfe_budgets: List[int], out_dir: str) -> None:
    # 1. FID vs NFE curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=180)
    styles = {
        ("fm_ot", "euler"): ("#1b9e77", "-", "o"),
        ("fm_ot", "midpoint"): ("#1b9e77", "--", "s"),
        ("fm_ot", "rk4"): ("#1b9e77", ":", "^"),
        ("fm_dif", "euler"): ("#7570b3", "-", "o"),
        ("fm_dif", "midpoint"): ("#7570b3", "--", "s"),
        ("fm_dif", "rk4"): ("#7570b3", ":", "^"),
    }

    ax_fid, ax_lat = axes
    for path_key in results:
        for solver in SOLVERS:
            if solver not in results[path_key]:
                continue
            entries = results[path_key][solver]
            nfes = [e["nfe"] for e in entries]
            fids = [e["fid"] for e in entries]
            lats = [e["ms_per_image"] for e in entries]
            color, ls, marker = styles.get((path_key, solver), ("#333333", "-", "o"))
            label = f"{path_key.upper()} - {solver.upper()}"
            if all(v is not None for v in fids):
                ax_fid.plot(nfes, fids, color=color, linestyle=ls, marker=marker, linewidth=1.8, label=label)
            ax_lat.plot(nfes, lats, color=color, linestyle=ls, marker=marker, linewidth=1.8, label=label)

    ax_fid.set_title("FID vs. NFE Budget (CIFAR-10, 10k Shared Noise)", fontsize=11, fontweight="bold")
    ax_fid.set_xlabel("NFE (Number of Function Evaluations)")
    ax_fid.set_ylabel("FID (lower is better)")
    ax_fid.set_xticks(nfe_budgets)
    ax_fid.grid(True, alpha=0.3)
    ax_fid.legend(fontsize=8.5)

    ax_lat.set_title("Per-Image Sampling Latency vs. NFE", fontsize=11, fontweight="bold")
    ax_lat.set_xlabel("NFE")
    ax_lat.set_ylabel("Latency (ms / image)")
    ax_lat.set_xticks(nfe_budgets)
    ax_lat.grid(True, alpha=0.3)
    ax_lat.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_solver_efficiency.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Euler/Midpoint/RK4 across NFE budgets")
    parser.add_argument("--fm_ot_ckpt", type=str, required=True)
    parser.add_argument("--fm_dif_ckpt", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=os.path.join(ROOT, "data", "cifar10"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(ROOT, "outputs", "cifar10", "solver_benchmark"))
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--nfe_budgets", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--fid_backend", type=str, default="auto", choices=["auto", "jittor", "pytorch_fid"])
    parser.add_argument("--skip_fid", action="store_true")
    parser.add_argument("--use_cuda", type=str, default="auto")
    args = parser.parse_args()

    cuda_on = setup_device(args.use_cuda)
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    grid_dir = os.path.join(args.out_dir, "grids")
    os.makedirs(grid_dir, exist_ok=True)

    # Pre-generate ONE shared noise bank [N, 3, 32, 32] (~120 MB for 10,000 samples)
    print(f"Generating shared noise bank: N={args.num_samples}, seed={args.seed}, CUDA={cuda_on}")
    shared_noise = np.random.default_rng(args.seed).standard_normal(
        (args.num_samples, 3, 32, 32)
    ).astype(np.float32)

    extractor = None
    real_mu = real_sigma = None
    if not args.skip_fid:
        extractor = InceptionFeatureExtractor(backend=args.fid_backend, batch_size=128)
        real_imgs = load_cifar10_uint8(args.data_dir, split="train")
        cache_path = os.path.join(args.data_dir, f"real_stats_cifar10_train_{extractor.backend}.npz")
        real_mu, real_sigma = extractor.get_or_compute_real_stats(real_imgs, cache_path)

    ckpts = [("fm_ot", args.fm_ot_ckpt), ("fm_dif", args.fm_dif_ckpt)]
    all_results: Dict[str, Dict[str, List[dict]]] = {}

    for label_key, ckpt_path in ckpts:
        model, path, cfg, path_type, train_step = load_model_from_checkpoint(ckpt_path, use_ema=not args.no_ema)
        print(f"\n=== Benchmarking {label_key} (ckpt={ckpt_path}, step={train_step}) ===")

        def vel_fn(x: jt.Var, t: jt.Var) -> jt.Var:
            return path.velocity_from_model(model, x, t)

        # GPU/CPU warmup before timing
        warm_z = jt.array(shared_noise[: min(8, args.batch_size)])
        _ = solve_ode_fixed(vel_fn, warm_z, method="euler", n_steps=2, t0=0.0, t1=path.t_max)

        all_results[label_key] = {}
        for solver in SOLVERS:
            nfe_mult = NFE_PER_STEP[solver]
            all_results[label_key][solver] = []
            for nfe in args.nfe_budgets:
                assert nfe % nfe_mult == 0, f"NFE={nfe} not divisible by {solver} cost ({nfe_mult})"
                n_steps = nfe // nfe_mult

                gen_u8 = np.empty((args.num_samples, 32, 32, 3), dtype=np.uint8)
                total_sec = 0.0
                for start in tqdm(
                    range(0, args.num_samples, args.batch_size),
                    desc=f"{label_key}/{solver}/NFE={nfe}",
                    leave=False,
                ):
                    z_batch = jt.array(shared_noise[start : start + args.batch_size])
                    with Timer(sync=True) as timer:
                        res = solve_ode_fixed(
                            vel_fn,
                            z_batch,
                            method=solver,
                            n_steps=n_steps,
                            t0=0.0,
                            t1=path.t_max,
                        )
                    total_sec += timer.elapsed
                    gen_u8[start : start + z_batch.shape[0]] = samples_to_uint8(res.y_final.numpy())

                ms_per_img = (total_sec / args.num_samples) * 1000.0
                fid_val = (
                    extractor.compute_fid_from_stats(gen_u8, real_mu, real_sigma)
                    if extractor is not None
                    else None
                )
                grid_path = os.path.join(grid_dir, f"{label_key}_{solver}_nfe{nfe}.png")
                save_image_grid(gen_u8[: min(64, args.num_samples)], grid_path, nrow=8, padding=2)

                entry = {
                    "path_type": label_key,
                    "train_step": train_step,
                    "solver": solver,
                    "nfe": nfe,
                    "n_steps": n_steps,
                    "fid": fid_val,
                    "total_sec": total_sec,
                    "ms_per_image": ms_per_img,
                    "grid": grid_path,
                }
                all_results[label_key][solver].append(entry)
                fid_str = f"{fid_val:.3f}" if fid_val is not None else "N/A"
                print(
                    f"  [{label_key:6s}] {solver:8s} | NFE={nfe:2d} (steps={n_steps:2d}) | "
                    f"FID={fid_str:>7s} | {ms_per_img:.2f} ms/img"
                )

    plot_solver_results(all_results, args.nfe_budgets, args.out_dir)
    save_json(
        {
            "num_samples": args.num_samples,
            "batch_size": args.batch_size,
            "nfe_budgets": args.nfe_budgets,
            "seed": args.seed,
            "fid_backend": extractor.backend if extractor is not None else None,
            "results": all_results,
        },
        os.path.join(args.out_dir, "solver_benchmark.json"),
    )
    print(f"\nBenchmark complete! Results & plots saved to {args.out_dir}")


if __name__ == "__main__":
    main()
