"""5-layer width-512 Time-Conditioned MLP for 2D Checkerboard experiments (Figure 4)."""

from __future__ import annotations

import math

import jittor as jt
from jittor import nn


def sinusoidal_time_embedding(t: jt.Var, dim: int) -> jt.Var:
    """Standard sinusoidal positional/time embedding for t in [0, 1]."""
    half = dim // 2
    freqs = jt.exp(
        -math.log(10000.0) * jt.arange(0, half, dtype=jt.float32) / max(half - 1, 1)
    )
    # Scale t by 1000 to match diffusion/FM standard frequency range
    args = (t.reshape(-1, 1) * 1000.0) * freqs.reshape(1, -1)
    emb = jt.concat([jt.sin(args), jt.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = jt.concat([emb, jt.zeros((t.shape[0], 1), dtype=jt.float32)], dim=-1)
    return emb


class MLP2D(nn.Module):
    """5-layer, width-512 MLP with SiLU activations (Lipman et al., 2023 Fig. 4).

    Architecture:
      Input: concat(x [2], t [1], sinusoidal_emb(t) [time_emb_dim])
      Layers: 4 hidden Linear(width) + SiLU blocks + 1 output Linear(2) = 5 Linear layers.
    """

    def __init__(
        self,
        in_dim: int = 2,
        hidden_dim: int = 512,
        num_layers: int = 5,
        time_emb_dim: int = 32,
    ):
        super().__init__()
        assert num_layers >= 2, "num_layers must be >= 2"
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.time_emb_dim = time_emb_dim

        input_total = in_dim + 1 + (time_emb_dim if time_emb_dim > 0 else 0)
        layers = [nn.Linear(input_total, hidden_dim)]
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
        layers.append(nn.Linear(hidden_dim, in_dim))
        self.layers = nn.ModuleList(layers)

    def execute(self, x: jt.Var, t: jt.Var) -> jt.Var:
        if t.ndim == 0:
            t = t.broadcast([x.shape[0]])
        t_col = t.reshape(-1, 1)
        if self.time_emb_dim > 0:
            t_emb = sinusoidal_time_embedding(t, self.time_emb_dim)
            h = jt.concat([x, t_col, t_emb], dim=-1)
        else:
            h = jt.concat([x, t_col], dim=-1)

        for layer in self.layers[:-1]:
            h = nn.silu(layer(h))
        return self.layers[-1](h)
