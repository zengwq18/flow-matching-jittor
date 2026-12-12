"""Experiment 1: Reproduce Figure 4 (2D Checkerboard) in Jittor.

Compares three objectives using the exact same 5-layer width-512 MLP, optimizer,
training steps, batch order, initial weights, and initial noise samples:
  - SM-Dif : Score Matching on VP diffusion path -> PF-ODE sampling
  - FM-Dif : Flow Matching on VP diffusion path
  - FM-OT  : Flow Matching on Optimal Transport (CondOT) path

Outputs saved to `--out_dir`:
  - checkpoints/{sm_dif,fm_dif,fm_ot}.pkl
  - figures/fig4_time_slices.png     (density evolution across time slices t in [0, 1])
  - figures/fig4_trajectories.png    (sample trajectories from t=0 to t=1)
  - figures/fig4_low_nfe.png         (Midpoint sampling at NFE = 4, 8, 10, 20)
  - figures/fig4_training_loss.png   (training loss curves)
  - metrics.json                     (hit rate, in-bounds rate, per-cell occupancy, TV distance)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import jittor as jt
from jittor import nn

from src.data.checkerboard import TARGET_CELLS, evaluate_checkerboard_samples, sample_checkerboard
from src.models.mlp2d import MLP2D
from src.paths import build_path
from src.solvers import solve_ode_fixed
from src.utils import Timer, save_json, set_seed, setup_device


METHODS = [
    ("sm_dif", "SM-Dif (VP Score Matching)"),
    ("fm_dif", "FM-Dif (VP Flow Matching)"),
    ("fm_ot", "FM-OT (OT Flow Matching)"),
]


def _draw_checkerboard_grid(ax, bound: float) -> None:
    cell = (2.0 * bound) / 4.0
    for r, c in TARGET_CELLS:
        x0 = -bound + c * cell
        y0 = -bound + r * cell
        rect = patches.Rectangle(
            (x0, y0),
            cell,
            cell,
            linewidth=0.6,
            edgecolor="#444444",
            facecolor="#e8eef5",
            alpha=0.35,
            zorder=0,
        )
        ax.add_patch(rect)
    ax.set_xlim(-bound * 1.15, bound * 1.15)
    ax.set_ylim(-bound * 1.15, bound * 1.15)
    ax.set_aspect("equal", "box")
    ax.set_xticks([])
    ax.set_yticks([])


def train_single_method(
    method_key: str,
    init_state: Dict[str, np.ndarray],
    cfg: dict,
    out_dir: str,
) -> tuple[MLP2D, List[float]]:
    """Train one 2D objective with identical initial weights and data/noise stream."""
    path = build_path(
        method_key,
        sigma_min=cfg["sigma_min"],
        beta_min=cfg["beta_min"],
        beta_max=cfg["beta_max"],
        eps=cfg["vp_eps"],
    )

    model = MLP2D(
        in_dim=2,
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        time_emb_dim=cfg["time_emb_dim"],
    )
    # Load identical initial weights across all 3 methods
    for name, param in model.named_parameters():
        param.assign(jt.array(init_state[name]))

    optimizer = nn.Adam(model.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng(cfg["seed"])

    losses: List[float] = []
    train_steps = int(cfg["train_steps"])
    batch_size = int(cfg["batch_size"])
    log_every = int(cfg["log_every"])
    bound = float(cfg["bound"])
    grad_clip = float(cfg["grad_clip"])

    model.train()
    with Timer() as timer:
        for step in range(1, train_steps + 1):
            x1_np = sample_checkerboard(batch_size, bound=bound, rng=rng)
            z_np = rng.standard_normal((batch_size, 2)).astype(np.float32)
            # Sample u in [0, 1] identically across methods, then map to [t_min, t_max]
            u_np = rng.uniform(0.0, 1.0, size=(batch_size,)).astype(np.float32)
            t_np = u_np * (path.t_max - path.t_min) + path.t_min

            x1 = jt.array(x1_np)
            z = jt.array(z_np)
            t = jt.array(t_np)

            loss, info = path.compute_loss(model, x1, z=z, t=t)
            optimizer.zero_grad()
            optimizer.backward(loss)
            if grad_clip > 0:
                optimizer.clip_grad_norm(grad_clip, 2)
            optimizer.step()

            losses.append(info["loss"])
            if step == 1 or step % log_every == 0 or step == train_steps:
                recent = float(np.mean(losses[-min(len(losses), 200):]))
                print(f"  [{method_key:6s}] step {step:5d}/{train_steps} | loss={recent:.5f}")

    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{method_key}.pkl")
    model.save(ckpt_path)
    print(f"  [{method_key:6s}] finished in {timer.elapsed:.1f}s -> saved {ckpt_path}")
    return model, losses


def plot_time_slices(
    snapshots: Dict[str, List[np.ndarray]],
    time_slices: List[float],
    bound: float,
    save_path: str,
) -> None:
    n_rows = len(METHODS)
    n_cols = len(time_slices)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.7 * n_rows), dpi=180)
    colors = {"sm_dif": "#d95f02", "fm_dif": "#7570b3", "fm_ot": "#1b9e77"}

    for r, (mkey, mlabel) in enumerate(METHODS):
        for c, t_val in enumerate(time_slices):
            ax = axes[r, c]
            _draw_checkerboard_grid(ax, bound)
            pts = snapshots[mkey][c]
            ax.scatter(pts[:, 0], pts[:, 1], s=0.7, alpha=0.35, color=colors[mkey], rasterized=True)
            if r == 0:
                ax.set_title(f"t = {t_val:.1f}", fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(mlabel, fontsize=10, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(
    traj_dense: Dict[str, np.ndarray],
    bound: float,
    save_path: str,
) -> None:
    fig, axes = plt.subplots(1, len(METHODS), figsize=(4.5 * len(METHODS), 4.5), dpi=180)
    colors = {"sm_dif": "#d95f02", "fm_dif": "#7570b3", "fm_ot": "#1b9e77"}

    for idx, (mkey, mlabel) in enumerate(METHODS):
        ax = axes[idx]
        _draw_checkerboard_grid(ax, bound)
        traj = traj_dense[mkey]  # [T, N, 2]
        for i in range(traj.shape[1]):
            ax.plot(traj[:, i, 0], traj[:, i, 1], color=colors[mkey], alpha=0.22, linewidth=0.7)
        ax.scatter(traj[0, :, 0], traj[0, :, 1], s=4, color="#222222", alpha=0.5, label="t=0 (noise)")
        ax.scatter(traj[-1, :, 0], traj[-1, :, 1], s=7, color=colors[mkey], alpha=0.9, label="t=1 (gen)")
        ax.set_title(mlabel, fontsize=11, fontweight="bold")
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_low_nfe(
    low_nfe_samples: Dict[str, Dict[int, np.ndarray]],
    metrics: Dict[str, Dict[str, dict]],
    nfe_budgets: List[int],
    bound: float,
    save_path: str,
) -> None:
    n_rows = len(METHODS)
    n_cols = len(nfe_budgets)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 3.1 * n_rows), dpi=180)
    colors = {"sm_dif": "#d95f02", "fm_dif": "#7570b3", "fm_ot": "#1b9e77"}

    for r, (mkey, mlabel) in enumerate(METHODS):
        for c, nfe in enumerate(nfe_budgets):
            ax = axes[r, c]
            _draw_checkerboard_grid(ax, bound)
            pts = low_nfe_samples[mkey][nfe]
            # Plot subset for visual clarity while metrics use all n_eval_samples
            vis = pts[:6000]
            ax.scatter(vis[:, 0], vis[:, 1], s=0.7, alpha=0.35, color=colors[mkey], rasterized=True)
            hit = metrics[mkey][f"nfe_{nfe}"]["hit_rate"] * 100.0
            tv = metrics[mkey][f"nfe_{nfe}"]["tv_distance_to_uniform"]
            ax.set_title(f"NFE={nfe} | Hit={hit:.1f}% | TV={tv:.3f}", fontsize=9.5)
            if c == 0:
                ax.set_ylabel(mlabel, fontsize=10, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(all_losses: Dict[str, List[float]], save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    colors = {"sm_dif": "#d95f02", "fm_dif": "#7570b3", "fm_ot": "#1b9e77"}
    win = max(1, min(100, len(next(iter(all_losses.values()))) // 20))
    kernel = np.ones(win) / win
    for mkey, mlabel in METHODS:
        arr = np.asarray(all_losses[mkey], dtype=np.float64)
        smooth = np.convolve(arr, kernel, mode="valid")
        ax.plot(np.arange(len(smooth)) + win, smooth, label=mlabel, color=colors[mkey], linewidth=1.6)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Smoothed MSE Loss (log scale)")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title("2D Checkerboard Training Loss Comparison")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Figure 4 (2D Checkerboard) in Jittor")
    parser.add_argument("--config", type=str, default=os.path.join(ROOT, "configs", "toy2d.json"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(ROOT, "outputs", "toy2d"))
    parser.add_argument("--train_steps", type=int, default=None, help="Override config train_steps")
    parser.add_argument("--use_cuda", type=str, default="auto", help="auto|true|false")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if args.train_steps is not None:
        cfg["train_steps"] = args.train_steps

    cuda_on = setup_device(args.use_cuda)
    set_seed(cfg["seed"])
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== 2D Checkerboard Experiment (Figure 4) | CUDA={cuda_on} | steps={cfg['train_steps']} ===")

    # Build one prototype MLP to capture identical initial weights for all 3 objectives
    proto = MLP2D(
        in_dim=2,
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        time_emb_dim=cfg["time_emb_dim"],
    )
    init_state = {name: p.numpy().copy() for name, p in proto.named_parameters()}

    models: Dict[str, MLP2D] = {}
    all_losses: Dict[str, List[float]] = {}
    for mkey, mlabel in METHODS:
        print(f"\n--- Training {mlabel} ---")
        model, losses = train_single_method(mkey, init_state, cfg, args.out_dir)
        model.eval()
        models[mkey] = model
        all_losses[mkey] = losses

    # Fixed identical initial noise across all 3 methods
    eval_rng = np.random.default_rng(cfg["seed"] + 999)
    n_eval = int(cfg["n_eval_samples"])
    n_traj = int(cfg["n_traj_points"])
    z_eval_np = eval_rng.standard_normal((n_eval, 2)).astype(np.float32)
    z_traj_np = z_eval_np[:n_traj]
    bound = float(cfg["bound"])
    time_slices = [float(t) for t in cfg["time_slices"]]
    nfe_budgets = [int(n) for n in cfg["low_nfe_budgets"]]

    snapshots: Dict[str, List[np.ndarray]] = {}
    traj_dense: Dict[str, np.ndarray] = {}
    low_nfe_samples: Dict[str, Dict[int, np.ndarray]] = {}
    all_metrics: Dict[str, Dict[str, dict]] = {}

    print("\n--- Evaluating trajectories & low-NFE sampling (Midpoint solver) ---")
    for mkey, mlabel in METHODS:
        path = build_path(
            mkey,
            sigma_min=cfg["sigma_min"],
            beta_min=cfg["beta_min"],
            beta_max=cfg["beta_max"],
            eps=cfg["vp_eps"],
        )
        model = models[mkey]
        t_end = path.t_max

        def vel_fn(x: jt.Var, t: jt.Var) -> jt.Var:
            return path.velocity_from_model(model, x, t)

        # 1. Dense midpoint trajectory (100 steps = 200 NFE) for time slices & trajectory plot
        eval_t_mapped = [min(tv, t_end) for tv in time_slices]
        res_slices = solve_ode_fixed(
            vel_fn,
            jt.array(z_eval_np[:6000]),
            method="midpoint",
            n_steps=100,
            t0=0.0,
            t1=t_end,
            t_eval=eval_t_mapped,
        )
        snapshots[mkey] = [snap.numpy() for snap in res_slices.trajectory]

        dense_t = list(np.linspace(0.0, t_end, 41))
        res_traj = solve_ode_fixed(
            vel_fn,
            jt.array(z_traj_np),
            method="midpoint",
            n_steps=80,
            t0=0.0,
            t1=t_end,
            t_eval=dense_t,
        )
        traj_dense[mkey] = np.stack([snap.numpy() for snap in res_traj.trajectory], axis=0)

        # 2. Low-NFE Midpoint benchmark: NFE = 4, 8, 10, 20 (steps = NFE // 2)
        low_nfe_samples[mkey] = {}
        all_metrics[mkey] = {}
        for nfe in nfe_budgets:
            assert nfe % 2 == 0, f"Midpoint requires even NFE, got {nfe}"
            n_steps = nfe // 2
            res = solve_ode_fixed(
                vel_fn,
                jt.array(z_eval_np),
                method="midpoint",
                n_steps=n_steps,
                t0=0.0,
                t1=t_end,
            )
            pts_np = res.y_final.numpy()
            low_nfe_samples[mkey][nfe] = pts_np
            m = evaluate_checkerboard_samples(pts_np, bound=bound)
            m["nfe"] = res.nfe
            m["n_steps"] = n_steps
            all_metrics[mkey][f"nfe_{nfe}"] = m
            print(
                f"  [{mkey:6s}] Midpoint NFE={res.nfe:2d} | "
                f"Hit={m['hit_rate']*100:5.2f}% | InBounds={m['in_bounds_rate']*100:5.2f}% | "
                f"TV={m['tv_distance_to_uniform']:.4f}"
            )

        # Also record high-NFE reference (NFE=200)
        res_ref = solve_ode_fixed(
            vel_fn,
            jt.array(z_eval_np),
            method="midpoint",
            n_steps=100,
            t0=0.0,
            t1=t_end,
        )
        m_ref = evaluate_checkerboard_samples(res_ref.y_final.numpy(), bound=bound)
        m_ref["nfe"] = res_ref.nfe
        m_ref["n_steps"] = 100
        all_metrics[mkey]["nfe_200"] = m_ref
        print(
            f"  [{mkey:6s}] Midpoint NFE=200 | "
            f"Hit={m_ref['hit_rate']*100:5.2f}% | InBounds={m_ref['in_bounds_rate']*100:5.2f}% | "
            f"TV={m_ref['tv_distance_to_uniform']:.4f}"
        )

    fig_dir = os.path.join(args.out_dir, "figures")
    plot_time_slices(snapshots, time_slices, bound, os.path.join(fig_dir, "fig4_time_slices.png"))
    plot_trajectories(traj_dense, bound, os.path.join(fig_dir, "fig4_trajectories.png"))
    plot_low_nfe(low_nfe_samples, all_metrics, nfe_budgets, bound, os.path.join(fig_dir, "fig4_low_nfe.png"))
    plot_loss_curves(all_losses, os.path.join(fig_dir, "fig4_training_loss.png"))

    save_json({"config": cfg, "metrics": all_metrics}, os.path.join(args.out_dir, "metrics.json"))
    print(f"\nDone! Figures and metrics saved to {args.out_dir}")


if __name__ == "__main__":
    main()
