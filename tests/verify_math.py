"""Numerical verification tests for probability paths, PF-ODE identity, and ODE solvers.

Checks required by the project proposal:
  1. Finite-difference verification of VP diffusion path analytic velocity (da_dt * x1 + db_dt * z).
  2. Finite-difference verification of OT path analytic velocity.
  3. Exact identity check between SM-Dif Probability Flow ODE velocity and FM-Dif conditional velocity.
  4. Pure-Jittor DOPRI5 accuracy vs SciPy RK45 (atol=rtol=1e-5) + NFE accounting check.
  5. Fixed-step solvers (Euler, Midpoint, RK4) exact NFE per step and convergence order check.
"""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import jittor as jt
from src.paths import OTPath, ScoreMatchingVPPath, VPDiffusionPath
from src.solvers import solve_ode_dopri5, solve_ode_fixed


def test_finite_difference_paths() -> None:
    print("[1/4] Verifying OT & VP path velocities against central finite differences...")
    rng = np.random.default_rng(123)
    x1 = jt.array(rng.standard_normal((64, 4)).astype(np.float32))
    z = jt.array(rng.standard_normal((64, 4)).astype(np.float32))

    # Avoid boundary points so central difference [t-dt, t+dt] stays inside [0, t_max]
    dt = 1e-4

    # 1a. OT path
    ot = OTPath(sigma_min=1e-4)
    t_ot = jt.array(np.linspace(0.01, 0.99, 64, dtype=np.float32))
    v_analytic_ot = ot.conditional_velocity(x1, z, t_ot).numpy()
    v_fd_ot = (
        (ot.sample_xt(x1, z, t_ot + dt) - ot.sample_xt(x1, z, t_ot - dt)) / (2.0 * dt)
    ).numpy()
    max_err_ot = float(np.max(np.abs(v_analytic_ot - v_fd_ot)))
    print(f"    OT path max finite-diff error: {max_err_ot:.3e}")
    assert max_err_ot < 5e-3, f"OT finite-diff mismatch: {max_err_ot}"

    # 1b. VP Diffusion path: check both float32 Jittor (dt=2e-3) and float64 high-precision FD (dt=1e-6)
    vp = VPDiffusionPath(beta_min=0.1, beta_max=20.0, eps=1e-5)
    t_vp_np = np.linspace(0.02, 0.98, 64, dtype=np.float32)
    t_vp = jt.array(t_vp_np)
    v_analytic_vp = vp.conditional_velocity(x1, z, t_vp).numpy()
    dt_vp = 2e-3
    v_fd_vp = (
        (vp.sample_xt(x1, z, t_vp + dt_vp) - vp.sample_xt(x1, z, t_vp - dt_vp)) / (2.0 * dt_vp)
    ).numpy()
    rel_err_vp32 = float(
        np.max(np.abs(v_analytic_vp - v_fd_vp) / (np.abs(v_analytic_vp) + 1e-2))
    )

    # Exact float64 central difference check across [0.001, 0.9999]
    def vp_xt_f64(t_f64: np.ndarray, x1_f64: np.ndarray, z_f64: np.ndarray) -> np.ndarray:
        s = 1.0 - t_f64
        T_s = 0.1 * s + 0.5 * 19.9 * s * s
        a = np.exp(-0.5 * T_s)
        b = np.sqrt(-np.expm1(-T_s))
        return a[:, None] * x1_f64 + b[:, None] * z_f64

    t_f64 = np.linspace(0.001, 0.9999, 64, dtype=np.float64)
    x1_f64 = x1.numpy().astype(np.float64)
    z_f64 = z.numpy().astype(np.float64)
    dt64 = 1e-6
    v_fd_f64 = (vp_xt_f64(t_f64 + dt64, x1_f64, z_f64) - vp_xt_f64(t_f64 - dt64, x1_f64, z_f64)) / (2.0 * dt64)
    v_jt_on_grid = vp.conditional_velocity(x1, z, jt.array(t_f64.astype(np.float32))).numpy()
    rel_err_vp64 = float(np.max(np.abs(v_jt_on_grid - v_fd_f64) / (np.abs(v_fd_f64) + 1e-3)))
    print(f"    VP path max relative FD error (float32 dt=2e-3): {rel_err_vp32:.3e}")
    print(f"    VP path max relative FD error vs float64 exact : {rel_err_vp64:.3e}")
    assert rel_err_vp32 < 5e-3, f"VP float32 finite-diff mismatch: {rel_err_vp32}"
    assert rel_err_vp64 < 5e-4, f"VP float64 finite-diff mismatch: {rel_err_vp64}"


def test_sm_dif_pf_ode_identity() -> None:
    print("[2/4] Verifying SM-Dif PF-ODE velocity == FM-Dif conditional velocity...")
    rng = np.random.default_rng(456)
    x1 = jt.array(rng.standard_normal((64, 2)).astype(np.float32))
    z = jt.array(rng.standard_normal((64, 2)).astype(np.float32))
    t = jt.array(np.linspace(0.01, 0.999, 64, dtype=np.float32))

    vp = VPDiffusionPath(beta_min=0.1, beta_max=20.0, eps=1e-5)
    sm = ScoreMatchingVPPath(beta_min=0.1, beta_max=20.0, eps=1e-5)

    x_t = vp.sample_xt(x1, z, t)
    v_fm = vp.conditional_velocity(x1, z, t).numpy()

    # Oracle scaled score model: returns exact target -z
    class OracleScaledScoreModel:
        def __call__(self, x, t_in):
            return -z

    v_pf = sm.velocity_from_model(OracleScaledScoreModel(), x_t, t).numpy()
    max_rel = float(np.max(np.abs(v_pf - v_fm) / (np.abs(v_fm) + 1e-4)))
    print(f"    SM-Dif PF-ODE vs FM-Dif max relative error: {max_rel:.3e}")
    assert max_rel < 5e-4, f"PF-ODE identity failed: {max_rel}"


def test_dopri5_vs_scipy() -> None:
    print("[3/4] Verifying pure-Jittor DOPRI5 against SciPy RK45 (atol=rtol=1e-5)...")
    # Nonlinear stiff-ish test ODE:
    #   dx0/dt = -2*x0 + sin(3*t) + 0.3*x1^2
    #   dx1/dt = -x1 + cos(2*t) - 0.2*x0*x1
    x0_np = np.array([[1.2, -0.7], [-0.5, 1.5], [0.0, 0.3]], dtype=np.float32)

    def vel_jt(x: jt.Var, t: jt.Var) -> jt.Var:
        t_val = t[0]
        dx0 = -2.0 * x[:, 0] + jt.sin(3.0 * t_val) + 0.3 * (x[:, 1] ** 2)
        dx1 = -x[:, 1] + jt.cos(2.0 * t_val) - 0.2 * x[:, 0] * x[:, 1]
        return jt.stack([dx0, dx1], dim=-1)

    def vel_np(t_val: float, y_flat: np.ndarray) -> np.ndarray:
        y = y_flat.reshape(-1, 2)
        dx0 = -2.0 * y[:, 0] + np.sin(3.0 * t_val) + 0.3 * (y[:, 1] ** 2)
        dx1 = -y[:, 1] + np.cos(2.0 * t_val) - 0.2 * y[:, 0] * y[:, 1]
        return np.stack([dx0, dx1], axis=-1).reshape(-1)

    t_eval = [0.0, 0.25, 0.5, 0.75, 1.0]
    res_jt = solve_ode_dopri5(
        vel_jt,
        jt.array(x0_np),
        t0=0.0,
        t1=1.0,
        atol=1e-5,
        rtol=1e-5,
        t_eval=t_eval,
    )
    res_sp = solve_ivp(
        vel_np,
        (0.0, 1.0),
        x0_np.astype(np.float64).reshape(-1),
        method="RK45",
        t_eval=t_eval,
        atol=1e-8,
        rtol=1e-8,
    )

    y_final_err = float(np.max(np.abs(res_jt.y_final.numpy() - res_sp.y[:, -1].reshape(-1, 2))))
    traj_jt = np.stack([snap.numpy() for snap in res_jt.trajectory], axis=0)
    traj_sp = res_sp.y.T.reshape(len(t_eval), -1, 2)
    traj_err = float(np.max(np.abs(traj_jt - traj_sp)))
    expected_nfe = 2 + 6 * (res_jt.accepted_steps + res_jt.rejected_steps)
    print(
        f"    DOPRI5 final err={y_final_err:.3e}, dense-output traj err={traj_err:.3e}, "
        f"NFE={res_jt.nfe} (acc={res_jt.accepted_steps}, rej={res_jt.rejected_steps})"
    )
    assert y_final_err < 2e-5, f"DOPRI5 final accuracy too low: {y_final_err}"
    assert traj_err < 5e-5, f"DOPRI5 dense-output interpolation error too high: {traj_err}"
    assert res_jt.nfe == expected_nfe, f"NFE accounting mismatch: {res_jt.nfe} != {expected_nfe}"


def test_fixed_step_solvers() -> None:
    print("[4/4] Verifying fixed-step solvers (Euler, Midpoint, RK4) NFE & accuracy...")
    # Analytic ODE: dx/dt = -x, x(0) = 1 => x(1) = exp(-1)
    x0 = jt.ones((4, 2), dtype=jt.float32)
    exact = np.exp(-1.0)

    def vel(x: jt.Var, t: jt.Var) -> jt.Var:
        return -x

    errs = {}
    for method, mult in [("euler", 1), ("midpoint", 2), ("rk4", 4)]:
        n_steps = 8
        res = solve_ode_fixed(vel, x0, method=method, n_steps=n_steps, t0=0.0, t1=1.0)
        assert res.nfe == n_steps * mult, f"{method} NFE mismatch: {res.nfe}"
        err = float(np.max(np.abs(res.y_final.numpy() - exact)))
        errs[method] = err
        print(f"    {method:8s} (steps={n_steps}, NFE={res.nfe:2d}): max err = {err:.3e}")

    assert errs["rk4"] < errs["midpoint"] < errs["euler"], f"Unexpected error ordering: {errs}"
    print("All math & ODE solver verification tests PASSED!")


if __name__ == "__main__":
    jt.flags.use_cuda = 0
    test_finite_difference_paths()
    test_sm_dif_pf_ode_identity()
    test_dopri5_vs_scipy()
    test_fixed_step_solvers()
