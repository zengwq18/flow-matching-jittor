"""Probability paths and training objectives for Flow Matching and Score Matching.

Implements the exact formulations from Lipman et al. (ICLR 2023) "Flow Matching for
Generative Modeling" and our project proposal:
  1. FM-OT  : Optimal Transport (CondOT) linear path
  2. FM-Dif : Variance-Preserving (VP) diffusion path with Flow Matching velocity regression
  3. SM-Dif : VP diffusion path with b_t^2-weighted conditional score matching, converted to
              the probability flow ODE velocity during sampling.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import jittor as jt


def _broadcast_t(t: jt.Var, x: jt.Var) -> jt.Var:
    """Reshape 1D time tensor [B] to broadcast against x [B, ...]."""
    if t.ndim == 0:
        t = t.broadcast([x.shape[0]])
    shape = [t.shape[0]] + [1] * (x.ndim - 1)
    return t.reshape(shape)


class BasePath:
    """Base interface for conditional probability paths x_t = a_t * x_1 + b_t * z."""

    name: str = "base"
    t_min: float = 0.0
    t_max: float = 1.0

    def sample_t(self, batch_size: int) -> jt.Var:
        """Uniformly sample t in [t_min, t_max]."""
        return jt.rand((batch_size,), dtype=jt.float32) * (self.t_max - self.t_min) + self.t_min

    def coefficients(self, t: jt.Var) -> Tuple[jt.Var, jt.Var, jt.Var, jt.Var]:
        """Return (a_t, b_t, da_dt, db_dt) for time tensor t."""
        raise NotImplementedError

    def sample_xt(self, x1: jt.Var, z: jt.Var, t: jt.Var) -> jt.Var:
        a_t, b_t, _, _ = self.coefficients(_broadcast_t(t, x1))
        return a_t * x1 + b_t * z

    def conditional_velocity(self, x1: jt.Var, z: jt.Var, t: jt.Var) -> jt.Var:
        _, _, da_dt, db_dt = self.coefficients(_broadcast_t(t, x1))
        return da_dt * x1 + db_dt * z

    def compute_loss(
        self,
        model,
        x1: jt.Var,
        z: jt.Var | None = None,
        t: jt.Var | None = None,
    ) -> Tuple[jt.Var, Dict[str, float]]:
        """Compute training loss given data batch x1 (and optional noise z, time t)."""
        if z is None:
            z = jt.randn_like(x1)
        if t is None:
            t = self.sample_t(x1.shape[0])

        t_b = _broadcast_t(t, x1)
        a_t, b_t, da_dt, db_dt = self.coefficients(t_b)
        x_t = a_t * x1 + b_t * z
        target = da_dt * x1 + db_dt * z
        pred = model(x_t, t)
        # Sum over feature dimensions, mean over batch (equivalent up to constant factor to mean over all dims;
        # we report mean squared error per dimension for scale-invariance across 2D and CIFAR-10).
        loss = jt.mean((pred - target) ** 2)
        return loss, {"loss": float(loss.item())}

    def velocity_from_model(self, model, x: jt.Var, t: jt.Var) -> jt.Var:
        """Evaluate the ODE velocity field dx/dt = v(t, x) during sampling."""
        return model(x, t)


class OTPath(BasePath):
    """Optimal Transport (CondOT) path:
        a_t = t,  b_t = 1 - (1 - sigma_min) * t,  sigma_min = 1e-4.
    """

    name: str = "fm_ot"

    def __init__(self, sigma_min: float = 1e-4):
        self.sigma_min = float(sigma_min)
        self.t_min = 0.0
        self.t_max = 1.0

    def coefficients(self, t: jt.Var) -> Tuple[jt.Var, jt.Var, jt.Var, jt.Var]:
        a_t = t
        b_t = 1.0 - (1.0 - self.sigma_min) * t
        da_dt = jt.ones_like(t)
        db_dt = jt.full_like(t, -(1.0 - self.sigma_min))
        return a_t, b_t, da_dt, db_dt


class VPDiffusionPath(BasePath):
    """Variance-Preserving (VP) diffusion path (time-reversed so t=0 is noise, t=1 is data):
        beta(s) = beta_min + (beta_max - beta_min) * s,  s = 1 - t
        T(s)    = int_0^s beta(u) du = beta_min * s + 0.5 * (beta_max - beta_min) * s^2
        a_t     = exp(-0.5 * T(1 - t))
        b_t     = sqrt(1 - a_t^2)
        da_dt   = 0.5 * beta(1 - t) * a_t
        db_dt   = -0.5 * beta(1 - t) * a_t^2 / b_t
    Truncated at t_max = 1 - eps (default eps = 1e-5) to avoid endpoint singularity.
    """

    name: str = "fm_dif"

    def __init__(
        self,
        beta_min: float = 0.1,
        beta_max: float = 20.0,
        eps: float = 1e-5,
    ):
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.eps = float(eps)
        self.t_min = 0.0
        self.t_max = 1.0 - self.eps

    def beta(self, s: jt.Var) -> jt.Var:
        return self.beta_min + (self.beta_max - self.beta_min) * s

    def integral_beta(self, s: jt.Var) -> jt.Var:
        return self.beta_min * s + 0.5 * (self.beta_max - self.beta_min) * (s ** 2)

    def coefficients(self, t: jt.Var) -> Tuple[jt.Var, jt.Var, jt.Var, jt.Var]:
        # Clamp t safely inside [0, 1 - eps] to avoid numerical division by zero in b_t.
        t_safe = jt.clamp(t, 0.0, self.t_max)
        s = 1.0 - t_safe
        T_s = self.integral_beta(s)
        beta_s = self.beta(s)
        a_t = jt.exp(-0.5 * T_s)
        # Exact cancellation-free identity: 1 - exp(-T_s) = 2 * exp(-T_s/2) * sinh(T_s/2)
        one_minus_a2 = jt.clamp(2.0 * a_t * jt.sinh(0.5 * T_s), min_v=1e-12)
        b_t = jt.sqrt(one_minus_a2)
        da_dt = 0.5 * beta_s * a_t
        db_dt = -0.5 * beta_s * (a_t ** 2) / b_t
        return a_t, b_t, da_dt, db_dt


class ScoreMatchingVPPath(VPDiffusionPath):
    """Score Matching on the VP Diffusion path (SM-Dif).

    Uses the exact same VP path x_t = a_t x_1 + b_t z, t in [0, 1 - eps].
    Conditional score is:
        nabla_{x_t} log p_t(x_t | x_1) = -z / b_t.
    With standard b_t^2 weighting:
        L(theta) = E[ b_t^2 * || s_theta(t, x_t) - (-z / b_t) ||^2 ]
                 = E[ || b_t * s_theta(t, x_t) + z ||^2 ].
    We parameterize the network output as the scaled score y_theta(t, x_t) = b_t * s_theta(t, x_t)
    (equivalently s_theta(t, x_t) = y_theta(t, x_t) / b_t), which is mathematically identical
    to b_t^2-weighted score matching while preventing 1/b_t target explosion during training.

    During sampling, the score is converted into the Probability Flow ODE velocity:
        dx/dt = 0.5 * beta(1 - t) * (x + s_theta(t, x))
              = 0.5 * beta(1 - t) * (x + y_theta(t, x) / b_t).
    """

    name: str = "sm_dif"

    def compute_loss(
        self,
        model,
        x1: jt.Var,
        z: jt.Var | None = None,
        t: jt.Var | None = None,
    ) -> Tuple[jt.Var, Dict[str, float]]:
        if z is None:
            z = jt.randn_like(x1)
        if t is None:
            t = self.sample_t(x1.shape[0])

        t_b = _broadcast_t(t, x1)
        a_t, b_t, _, _ = self.coefficients(t_b)
        x_t = a_t * x1 + b_t * z
        # Scaled score target: b_t * (-z / b_t) = -z
        pred_scaled_score = model(x_t, t)
        target_scaled_score = -z
        loss = jt.mean((pred_scaled_score - target_scaled_score) ** 2)
        return loss, {"loss": float(loss.item())}

    def score_from_model(self, model, x: jt.Var, t: jt.Var) -> jt.Var:
        t_b = _broadcast_t(t, x)
        _, b_t, _, _ = self.coefficients(t_b)
        return model(x, t) / b_t

    def velocity_from_model(self, model, x: jt.Var, t: jt.Var) -> jt.Var:
        t_b = _broadcast_t(t, x)
        t_safe = jt.clamp(t_b, 0.0, self.t_max)
        beta_s = self.beta(1.0 - t_safe)
        score = self.score_from_model(model, x, t)
        return 0.5 * beta_s * (x + score)


def build_path(
    path_type: str,
    sigma_min: float = 1e-4,
    beta_min: float = 0.1,
    beta_max: float = 20.0,
    eps: float = 1e-5,
) -> BasePath:
    """Factory function for constructing probability paths by name."""
    key = path_type.lower().strip()
    if key in ("fm_ot", "ot"):
        return OTPath(sigma_min=sigma_min)
    if key in ("fm_dif", "fm_vp", "vp", "dif"):
        return VPDiffusionPath(beta_min=beta_min, beta_max=beta_max, eps=eps)
    if key in ("sm_dif", "sm_vp", "sm"):
        return ScoreMatchingVPPath(beta_min=beta_min, beta_max=beta_max, eps=eps)
    raise ValueError(f"Unknown path_type '{path_type}'. Expected one of: fm_ot, fm_dif, sm_dif.")
