"""Utility helpers: deterministic seeding, EMA, GPU/CPU synchronization & timing, image grids."""

from __future__ import annotations

import copy
import json
import os
import random
import time
from typing import Any, Dict, Optional

import jittor as jt
import numpy as np
from PIL import Image


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and Jittor random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    jt.set_global_seed(seed)


def setup_device(use_cuda: str = "auto") -> bool:
    """Configure Jittor CUDA flag.

    Args:
        use_cuda: 'auto', 'true'/'1', or 'false'/'0'.
    Returns:
        True if CUDA is enabled, False otherwise.
    """
    flag = str(use_cuda).lower().strip()
    if flag in ("false", "0", "cpu", "no"):
        jt.flags.use_cuda = 0
        return False
    if flag in ("true", "1", "cuda", "yes"):
        jt.flags.use_cuda = 1
        return True
    # auto
    has_cuda = bool(getattr(jt, "has_cuda", False))
    jt.flags.use_cuda = 1 if has_cuda else 0
    return bool(jt.flags.use_cuda)


def sync_device() -> None:
    """Synchronize all pending Jittor ops (CPU & GPU) before measuring elapsed time."""
    jt.sync_all(True)


class Timer:
    """Context manager for accurate wall-clock timing with Jittor device synchronization."""

    def __init__(self, sync: bool = True):
        self.sync = sync
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        if self.sync:
            sync_device()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        if self.sync:
            sync_device()
        self.elapsed = time.perf_counter() - self._start


class ExponentialMovingAverage:
    """Exponential Moving Average (EMA) of model parameters in Jittor."""

    def __init__(self, model: jt.Module, decay: float = 0.9999, warmup: bool = True):
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.shadow: Dict[str, np.ndarray] = {}
        for name, param in model.named_parameters():
            self.shadow[name] = param.numpy().copy()

    def _current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    def update(self, model: jt.Module) -> None:
        self.num_updates += 1
        d = self._current_decay()
        one_minus_d = 1.0 - d
        for name, param in model.named_parameters():
            p_np = param.numpy()
            if name not in self.shadow:
                self.shadow[name] = p_np.copy()
            else:
                self.shadow[name] = d * self.shadow[name] + one_minus_d * p_np

    def copy_to(self, model: jt.Module) -> None:
        """Load EMA weights into `model` in place."""
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.assign(jt.array(self.shadow[name]))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.warmup = bool(state.get("warmup", True))
        self.num_updates = int(state["num_updates"])
        self.shadow = {k: np.array(v, copy=True) for k, v in state["shadow"].items()}


def samples_to_uint8(images: np.ndarray) -> np.ndarray:
    """Convert float images in [-1, 1] with shape [N, C, H, W] to uint8 [N, H, W, C].

    Uses deterministic scaling and rounding shared identically across FM-OT and FM-Dif.
    """
    arr = np.clip(images, -1.0, 1.0)
    arr = (arr + 1.0) * 127.5
    arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    if arr.ndim == 4 and arr.shape[1] in (1, 3):
        arr = np.transpose(arr, (0, 2, 3, 1))
    return arr


def save_image_grid(
    images_uint8: np.ndarray,
    save_path: str,
    nrow: int = 8,
    padding: int = 2,
) -> None:
    """Save a batch of uint8 images [N, H, W, C] as a single PNG grid."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    n, h, w, c = images_uint8.shape
    ncol = min(nrow, n)
    nrows = (n + ncol - 1) // ncol
    grid_h = nrows * h + (nrows + 1) * padding
    grid_w = ncol * w + (ncol + 1) * padding
    canvas = np.full((grid_h, grid_w, c), 255, dtype=np.uint8)
    for idx in range(n):
        r = idx // ncol
        col = idx % ncol
        y0 = padding + r * (h + padding)
        x0 = padding + col * (w + padding)
        canvas[y0 : y0 + h, x0 : x0 + w] = images_uint8[idx]
    if c == 1:
        canvas = canvas[:, :, 0]
    Image.fromarray(canvas).save(save_path)


def save_json(data: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
