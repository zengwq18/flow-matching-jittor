"""2D 4x4 Checkerboard dataset and quantitative evaluation metrics (Figure 4)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


# 8 target cells (row, col) in a 4x4 grid where (row + col) % 2 == 1
# Grid covers [-bound, bound] x [-bound, bound], split into 4x4 cells of size (bound / 2).
TARGET_CELLS: List[Tuple[int, int]] = [
    (r, c) for r in range(4) for c in range(4) if (r + c) % 2 == 1
]


def sample_checkerboard(
    n_samples: int,
    bound: float = 4.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample `n_samples` points uniformly from the 8 target cells of a 4x4 checkerboard.

    Args:
        n_samples: Number of 2D points to sample.
        bound: Half-width of the square domain [-bound, bound]^2 (default 4.0, cell width 2.0).
        rng: Optional NumPy random Generator for reproducibility.
    Returns:
        Array of shape [n_samples, 2], dtype float32.
    """
    if rng is None:
        rng = np.random.default_rng()

    cell_size = (2.0 * bound) / 4.0
    cell_indices = rng.integers(0, len(TARGET_CELLS), size=n_samples)
    cells = np.array(TARGET_CELLS, dtype=np.float32)[cell_indices]  # [N, 2] -> (row, col)

    # Local uniform offsets inside each cell
    u = rng.uniform(0.0, 1.0, size=(n_samples, 2)).astype(np.float32)

    # col -> x coordinate, row -> y coordinate
    x = -bound + (cells[:, 1] + u[:, 0]) * cell_size
    y = -bound + (cells[:, 0] + u[:, 1]) * cell_size
    return np.stack([x, y], axis=-1).astype(np.float32)


def evaluate_checkerboard_samples(
    samples: np.ndarray,
    bound: float = 4.0,
) -> Dict[str, object]:
    """Compute target-cell hit rate and per-cell occupancy for generated 2D samples.

    Args:
        samples: Generated 2D points of shape [N, 2].
        bound: Half-width of the checkerboard domain [-bound, bound]^2.
    Returns:
        Dictionary containing:
          - total_samples: int
          - hit_rate: float in [0, 1] (fraction landing inside the 8 target cells)
          - in_bounds_rate: float in [0, 1] (fraction landing inside [-bound, bound]^2)
          - cell_proportions: dict mapping "(r,c)" -> proportion of all samples in that target cell
          - conditional_cell_proportions: dict mapping "(r,c)" -> proportion among hit samples
          - tv_distance_to_uniform: total variation distance between conditional cell distribution
            and ideal uniform (1/8 each).
    """
    pts = np.asarray(samples, dtype=np.float64)
    n = pts.shape[0]
    cell_size = (2.0 * bound) / 4.0

    in_x = (pts[:, 0] >= -bound) & (pts[:, 0] < bound)
    in_y = (pts[:, 1] >= -bound) & (pts[:, 1] < bound)
    in_bounds = in_x & in_y

    col = np.floor((pts[:, 0] + bound) / cell_size).astype(np.int64)
    row = np.floor((pts[:, 1] + bound) / cell_size).astype(np.int64)

    target_mask = in_bounds & (((row + col) % 2) == 1)
    hit_count = int(np.sum(target_mask))
    hit_rate = float(hit_count / max(n, 1))
    in_bounds_rate = float(np.sum(in_bounds) / max(n, 1))

    cell_props: Dict[str, float] = {}
    cond_props: Dict[str, float] = {}
    cond_vec = []
    for r, c in TARGET_CELLS:
        cnt = int(np.sum(target_mask & (row == r) & (col == c)))
        key = f"({r},{c})"
        cell_props[key] = float(cnt / max(n, 1))
        cp = float(cnt / max(hit_count, 1))
        cond_props[key] = cp
        cond_vec.append(cp)

    cond_arr = np.array(cond_vec, dtype=np.float64)
    uniform = np.full(len(TARGET_CELLS), 1.0 / len(TARGET_CELLS), dtype=np.float64)
    tv_dist = float(0.5 * np.sum(np.abs(cond_arr - uniform))) if hit_count > 0 else 1.0

    return {
        "total_samples": int(n),
        "hit_rate": hit_rate,
        "in_bounds_rate": in_bounds_rate,
        "cell_proportions": cell_props,
        "conditional_cell_proportions": cond_props,
        "tv_distance_to_uniform": tv_dist,
        "cell_prop_std": float(np.std(cond_arr)) if hit_count > 0 else 0.0,
    }
