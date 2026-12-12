"""ODE solvers in Jittor with exact NFE tracking (including rejected steps for DOPRI5).

Supported solvers:
  - Fixed-step:
      * euler    : 1 NFE / step
      * midpoint : 2 NFE / step
      * rk4      : 4 NFE / step
  - Adaptive-step:
      * dopri5   : Dormand-Prince 5(4) with FSAL property, Hairer initial step-size
                   selection, RMS error norm, and strict accounting of all velocity
                   evaluations (including rejected steps).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import jittor as jt


# ---------------------------------------------------------------------------
# Dormand-Prince 5(4) Butcher Tableau (Hairer, Norsett & Wanner)
# ---------------------------------------------------------------------------
_DP5_C = (0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0)
_DP5_A = (
    (),
    (1.0 / 5.0,),
    (3.0 / 40.0, 9.0 / 40.0),
    (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
    (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0),
    (9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0),
    (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0),
)
# 5th-order solution weights (identical to last row of A -> FSAL)
_DP5_B5 = (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0)
# Error weights e_i = b5_i - b4_i
_DP5_E = (
    71.0 / 57600.0,
    0.0,
    -71.0 / 16695.0,
    71.0 / 1920.0,
    -17253.0 / 339200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
)

# Quartic dense-output interpolation coefficients (Dormand-Prince / Shampine 1986)
# Used when intermediate time slices are requested from dopri5.
_DP5_D = (
    -12715105075.0 / 11282082432.0,
    0.0,
    87487479700.0 / 32700410799.0,
    -10690763975.0 / 1880347072.0,
    701980252875.0 / 199316789632.0,
    -1453857185.0 / 822651844.0,
    69997945.0 / 29380423.0,
)


NFE_PER_STEP = {
    "euler": 1,
    "midpoint": 2,
    "rk4": 4,
}


@dataclass
class ODESolveResult:
    """Result container for ODE integration."""

    y_final: jt.Var
    nfe: int
    accepted_steps: int
    rejected_steps: int
    trajectory: Optional[List[jt.Var]] = None
    t_eval: Optional[List[float]] = None


def _make_time_var(t_scalar: float, batch_size: int) -> jt.Var:
    return jt.full((batch_size,), float(t_scalar), dtype=jt.float32)


def _rms_norm(tensor: jt.Var) -> float:
    return float(jt.sqrt(jt.mean(tensor * tensor)).item())


def _dp5_interpolate(
    y0: jt.Var,
    y1: jt.Var,
    h: float,
    ks: Sequence[jt.Var],
    theta: float,
) -> jt.Var:
    """4th-order Hermite/Shampine dense output on [t0, t0 + h] at theta = (t - t0)/h."""
    k1, _, k3, k4, k5, k6, k7 = ks
    f_mid = (
        _DP5_D[0] * k1
        + _DP5_D[2] * k3
        + _DP5_D[3] * k4
        + _DP5_D[4] * k5
        + _DP5_D[5] * k6
        + _DP5_D[6] * k7
    )
    # Standard Hairer-Norsett-Wanner cubic/quartic polynomial for DOPRI5
    # r1 = y0, r2 = y1 - y0, r3 = y0 + h*k1 - y1, r4 = 2*(y1 - y0) - h*(k1 + k7), r5 = h * f_mid
    # Wait: let's use the exact 4th-order Shampine/Hairer form:
    # u(theta) = (1 - theta)*y0 + theta*y1 + theta*(theta - 1)*((1 - 2*theta)*(y1 - y0) + (theta - 1)*h*k1 + theta*h*k7)
    #            + ... wait: scipy RK45 / Hairer formula:
    # Let's use the exact cubic Hermite + quartic DOPRI5 formula from Hairer II.6 (eq 6.9):
    #   b_0 = y0
    #   b_1 = y1 - y0
    #   b_2 = h * k1 - (y1 - y0)
    #   b_3 = 2*(y1 - y0) - h*(k1 + k7)
    #   b_4 = h * f_mid  (where D matches Hairer's d_i for theta^2 * (theta-1)^2)
    # Verify: at theta=0 -> y0; at theta=1 -> y1; du/dtheta(0) = h*k1; du/dtheta(1) = h*k7.
    # Exact Hairer-Norsett-Wanner (Vol. I, II.6 Eq. 6.9) 4th-order DOPRI5 dense output:
    #   r1 = y0, r2 = y1 - y0, r3 = h*k1 - r2, r4 = r2 - h*k7 - r3, r5 = h*f_mid
    #   u(theta) = r1 + theta * (r2 + (1 - theta) * (r3 + theta * (r4 + (1 - theta) * r5)))
    r2 = y1 - y0
    r3 = h * k1 - r2
    r4 = r2 - h * k7 - r3
    r5 = h * f_mid
    return y0 + theta * (r2 + (1.0 - theta) * (r3 + theta * (r4 + (1.0 - theta) * r5)))


def solve_ode_fixed(
    vel_fn: Callable[[jt.Var, jt.Var], jt.Var],
    x0: jt.Var,
    method: str = "midpoint",
    n_steps: int = 10,
    t0: float = 0.0,
    t1: float = 1.0,
    t_eval: Optional[Sequence[float]] = None,
) -> ODESolveResult:
    """Integrate dx/dt = vel_fn(x, t) from t0 to t1 using a fixed-step RK solver.

    Args:
        vel_fn: Callable taking (x [B, ...], t [B]) -> dx/dt [B, ...].
        x0: Initial state [B, ...].
        method: One of 'euler', 'midpoint', 'rk4'.
        n_steps: Number of integration steps (must be >= 1).
        t0: Start time.
        t1: End time.
        t_eval: Optional sorted list of times in [t0, t1] at which to record snapshots.
                Linear interpolation between step endpoints is used if a requested time
                does not coincide with a grid point.
    """
    method = method.lower().strip()
    if method not in NFE_PER_STEP:
        raise ValueError(f"Unknown fixed-step method '{method}'. Choose from {list(NFE_PER_STEP)}.")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}.")

    batch_size = x0.shape[0]
    h = (float(t1) - float(t0)) / float(n_steps)
    x = x0.clone()
    nfe = 0

    eval_times = [float(tv) for tv in t_eval] if t_eval is not None else None
    trajectory: Optional[List[jt.Var]] = [] if eval_times is not None else None
    eval_idx = 0

    if eval_times is not None:
        while eval_idx < len(eval_times) and eval_times[eval_idx] <= t0 + 1e-12:
            trajectory.append(x.clone())
            eval_idx += 1

    with jt.no_grad():
        for step in range(n_steps):
            t_curr = t0 + step * h
            t_next = t1 if step == n_steps - 1 else t0 + (step + 1) * h
            dt = t_next - t_curr
            x_prev = x

            if method == "euler":
                k1 = vel_fn(x, _make_time_var(t_curr, batch_size))
                nfe += 1
                x = x + dt * k1
            elif method == "midpoint":
                k1 = vel_fn(x, _make_time_var(t_curr, batch_size))
                k2 = vel_fn(x + 0.5 * dt * k1, _make_time_var(t_curr + 0.5 * dt, batch_size))
                nfe += 2
                x = x + dt * k2
            elif method == "rk4":
                k1 = vel_fn(x, _make_time_var(t_curr, batch_size))
                k2 = vel_fn(x + 0.5 * dt * k1, _make_time_var(t_curr + 0.5 * dt, batch_size))
                k3 = vel_fn(x + 0.5 * dt * k2, _make_time_var(t_curr + 0.5 * dt, batch_size))
                k4 = vel_fn(x + dt * k3, _make_time_var(t_curr + dt, batch_size))
                nfe += 4
                x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            # Force lazy Jittor graph evaluation each step so memory does not grow across steps
            x.sync()

            if eval_times is not None:
                while eval_idx < len(eval_times) and eval_times[eval_idx] <= t_next + 1e-12:
                    tv = eval_times[eval_idx]
                    alpha = (tv - t_curr) / dt if abs(dt) > 0 else 1.0
                    alpha = max(0.0, min(1.0, alpha))
                    if alpha >= 1.0 - 1e-12:
                        trajectory.append(x.clone())
                    elif alpha <= 1e-12:
                        trajectory.append(x_prev.clone())
                    else:
                        trajectory.append(((1.0 - alpha) * x_prev + alpha * x).clone())
                    eval_idx += 1

    return ODESolveResult(
        y_final=x,
        nfe=nfe,
        accepted_steps=n_steps,
        rejected_steps=0,
        trajectory=trajectory,
        t_eval=eval_times,
    )


def solve_ode_dopri5(
    vel_fn: Callable[[jt.Var, jt.Var], jt.Var],
    x0: jt.Var,
    t0: float = 0.0,
    t1: float = 1.0,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    max_steps: int = 1000,
    safety: float = 0.9,
    min_factor: float = 0.2,
    max_factor: float = 10.0,
    t_eval: Optional[Sequence[float]] = None,
) -> ODESolveResult:
    """Adaptive Dormand-Prince 5(4) solver in Jittor with exact NFE counting.

    Counts every call to `vel_fn`, including initial step-size selection and all
    rejected steps, matching torchdiffeq / scipy RK45 conventions.
    """
    t0 = float(t0)
    t1 = float(t1)
    if t1 <= t0:
        raise ValueError(f"Expected t1 > t0, got t0={t0}, t1={t1}.")

    batch_size = x0.shape[0]
    y = x0.clone()
    nfe = 0
    accepted = 0
    rejected = 0

    eval_times = [float(tv) for tv in t_eval] if t_eval is not None else None
    trajectory: Optional[List[jt.Var]] = [] if eval_times is not None else None
    eval_idx = 0

    if eval_times is not None:
        while eval_idx < len(eval_times) and eval_times[eval_idx] <= t0 + 1e-12:
            trajectory.append(y.clone())
            eval_idx += 1

    with jt.no_grad():
        f0 = vel_fn(y, _make_time_var(t0, batch_size))
        f0.sync()
        nfe += 1

        # Hairer, Norsett & Wanner initial step size selection (Algorithm II.4)
        scale0 = atol + rtol * jt.abs(y)
        d0 = _rms_norm(y / scale0)
        d1 = _rms_norm(f0 / scale0)
        if d0 < 1e-5 or d1 < 1e-5:
            h0 = 1e-6
        else:
            h0 = 0.01 * (d0 / d1)
        h0 = min(h0, t1 - t0)

        y1_est = y + h0 * f0
        f1_est = vel_fn(y1_est, _make_time_var(t0 + h0, batch_size))
        f1_est.sync()
        nfe += 1
        d2 = _rms_norm((f1_est - f0) / scale0) / max(h0, 1e-12)
        if max(d1, d2) <= 1e-15:
            h1 = max(1e-6, h0 * 1e-3)
        else:
            h1 = (0.01 / max(d1, d2)) ** (1.0 / 5.0)
        h = min(100.0 * h0, h1, t1 - t0)

        t = t0
        k1 = f0
        total_attempts = 0

        while t < t1 - 1e-12:
            if total_attempts >= max_steps:
                raise RuntimeError(
                    f"DOPRI5 exceeded max_steps={max_steps} at t={t:.6f}/{t1:.6f} "
                    f"(accepted={accepted}, rejected={rejected}, nfe={nfe})."
                )
            total_attempts += 1

            if t + h > t1:
                h = t1 - t
            if h <= 1e-14:
                break

            k2 = vel_fn(y + h * (_DP5_A[1][0] * k1), _make_time_var(t + _DP5_C[1] * h, batch_size))
            k3 = vel_fn(
                y + h * (_DP5_A[2][0] * k1 + _DP5_A[2][1] * k2),
                _make_time_var(t + _DP5_C[2] * h, batch_size),
            )
            k4 = vel_fn(
                y + h * (_DP5_A[3][0] * k1 + _DP5_A[3][1] * k2 + _DP5_A[3][2] * k3),
                _make_time_var(t + _DP5_C[3] * h, batch_size),
            )
            k5 = vel_fn(
                y
                + h
                * (
                    _DP5_A[4][0] * k1
                    + _DP5_A[4][1] * k2
                    + _DP5_A[4][2] * k3
                    + _DP5_A[4][3] * k4
                ),
                _make_time_var(t + _DP5_C[4] * h, batch_size),
            )
            k6 = vel_fn(
                y
                + h
                * (
                    _DP5_A[5][0] * k1
                    + _DP5_A[5][1] * k2
                    + _DP5_A[5][2] * k3
                    + _DP5_A[5][3] * k4
                    + _DP5_A[5][4] * k5
                ),
                _make_time_var(t + _DP5_C[5] * h, batch_size),
            )
            y_new = y + h * (
                _DP5_B5[0] * k1
                + _DP5_B5[2] * k3
                + _DP5_B5[3] * k4
                + _DP5_B5[4] * k5
                + _DP5_B5[5] * k6
            )
            k7 = vel_fn(y_new, _make_time_var(t + h, batch_size))
            nfe += 6

            y_err = h * (
                _DP5_E[0] * k1
                + _DP5_E[2] * k3
                + _DP5_E[3] * k4
                + _DP5_E[4] * k5
                + _DP5_E[5] * k6
                + _DP5_E[6] * k7
            )
            scale = atol + rtol * jt.maximum(jt.abs(y), jt.abs(y_new))
            err_norm = _rms_norm(y_err / scale)

            if err_norm <= 1.0:
                t_next = t + h
                if eval_times is not None:
                    while eval_idx < len(eval_times) and eval_times[eval_idx] <= t_next + 1e-12:
                        tv = eval_times[eval_idx]
                        theta = max(0.0, min(1.0, (tv - t) / h))
                        if theta >= 1.0 - 1e-12:
                            trajectory.append(y_new.clone())
                        else:
                            y_interp = _dp5_interpolate(y, y_new, h, (k1, k2, k3, k4, k5, k6, k7), theta)
                            y_interp.sync()
                            trajectory.append(y_interp)
                        eval_idx += 1

                y = y_new
                k1 = k7
                y.sync()
                k1.sync()
                t = t_next
                accepted += 1

                if err_norm == 0.0:
                    factor = max_factor
                else:
                    factor = min(max_factor, max(min_factor, safety * (err_norm ** (-0.2))))
                h = h * factor
            else:
                rejected += 1
                factor = max(min_factor, min(1.0, safety * (err_norm ** (-0.2))))
                h = h * factor

    return ODESolveResult(
        y_final=y,
        nfe=nfe,
        accepted_steps=accepted,
        rejected_steps=rejected,
        trajectory=trajectory,
        t_eval=eval_times,
    )


def solve_ode(
    vel_fn: Callable[[jt.Var, jt.Var], jt.Var],
    x0: jt.Var,
    method: str = "midpoint",
    n_steps: int = 10,
    t0: float = 0.0,
    t1: float = 1.0,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    max_steps: int = 1000,
    t_eval: Optional[Sequence[float]] = None,
) -> ODESolveResult:
    """Unified ODE solver entry point."""
    m = method.lower().strip()
    if m == "dopri5":
        return solve_ode_dopri5(
            vel_fn=vel_fn,
            x0=x0,
            t0=t0,
            t1=t1,
            atol=atol,
            rtol=rtol,
            max_steps=max_steps,
            t_eval=t_eval,
        )
    return solve_ode_fixed(
        vel_fn=vel_fn,
        x0=x0,
        method=m,
        n_steps=n_steps,
        t0=t0,
        t1=t1,
        t_eval=t_eval,
    )
