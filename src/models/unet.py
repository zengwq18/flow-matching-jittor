"""Time-Conditioned U-Net in Jittor for unconditional CIFAR-10 Flow Matching (Table 1).

Follows the ADM / Lipman et al. (2023) U-Net architecture:
  - Sinusoidal time embedding + 2-layer SiLU MLP
  - Residual blocks with Adaptive GroupNorm (scale & shift) and zero-init output conv
  - Multi-head self-attention at 16x16 resolution (and 4x4 bottleneck)
  - Configurable base_channels (default 64 for single-GPU budget; 128/256 for full scale)
"""

from __future__ import annotations

import math
from typing import Sequence

import jittor as jt
from jittor import nn

from src.models.mlp2d import sinusoidal_time_embedding


def _gn(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6)


def _zero_module(module: nn.Module) -> nn.Module:
    """Zero-initialize parameters of a module (standard ADM / Flow Matching init)."""
    for p in module.parameters():
        jt.init.zero_(p)
    return module


class Upsample2x(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def execute(self, x: jt.Var) -> jt.Var:
        b, c, h, w = x.shape
        x = nn.interpolate(x, size=(h * 2, w * 2), mode="nearest")
        return self.conv(x)


class Downsample2x(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def execute(self, x: jt.Var) -> jt.Var:
        return self.conv(x)


class ResBlock(nn.Module):
    """Residual block with Adaptive GroupNorm (scale-shift) time conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = _gn(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.time_proj = nn.Linear(time_emb_dim, out_channels * 2)

        self.norm2 = _gn(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = _zero_module(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))

        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def execute(self, x: jt.Var, t_emb: jt.Var) -> jt.Var:
        h = self.conv1(nn.silu(self.norm1(x)))
        scale_shift = self.time_proj(nn.silu(t_emb)).unsqueeze(-1).unsqueeze(-1)
        scale, shift = jt.chunk(scale_shift, 2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(self.dropout(nn.silu(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Multi-head 2D spatial self-attention with GroupNorm and residual connection."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, f"channels {channels} must be divisible by num_heads {num_heads}"
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm = _gn(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = _zero_module(nn.Conv2d(channels, channels, kernel_size=1))

    def execute(self, x: jt.Var) -> jt.Var:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, self.head_dim, n)
        q = qkv[:, 0]  # [B, H, D, N]
        k = qkv[:, 1]  # [B, H, D, N]
        v = qkv[:, 2]  # [B, H, D, N]

        # [B, H, N, D] @ [B, H, D, N] -> [B, H, N, N]
        attn = jt.matmul(q.transpose(0, 1, 3, 2), k) * self.scale
        attn = nn.softmax(attn, dim=-1)

        # [B, H, N, N] @ [B, H, N, D] -> [B, H, N, D] -> [B, C, H, W]
        out = jt.matmul(attn, v.transpose(0, 1, 3, 2))
        out = out.transpose(0, 1, 3, 2).reshape(b, c, h, w)
        return x + self.proj(out)


class TimeConditionedUNet(nn.Module):
    """Unconditional time-conditioned U-Net for 32x32 RGB image generation."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 2, 2),
        num_res_blocks: int = 2,
        attn_resolutions: Sequence[int] = (16,),
        num_heads: int = 4,
        dropout: float = 0.1,
        image_size: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.channel_mults = tuple(channel_mults)
        self.num_res_blocks = num_res_blocks
        self.attn_resolutions = set(attn_resolutions)
        self.image_size = image_size

        time_emb_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.input_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_attns = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_channels = [base_channels]

        ch = base_channels
        curr_res = image_size
        for level, mult in enumerate(self.channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResBlock(ch, out_ch, time_emb_dim, dropout=dropout))
                self.down_attns.append(
                    AttentionBlock(out_ch, num_heads=num_heads)
                    if curr_res in self.attn_resolutions
                    else nn.Identity()
                )
                ch = out_ch
                skip_channels.append(ch)
            if level != len(self.channel_mults) - 1:
                self.downsamples.append(Downsample2x(ch))
                skip_channels.append(ch)
                curr_res //= 2

        # Bottleneck
        self.mid_block1 = ResBlock(ch, ch, time_emb_dim, dropout=dropout)
        self.mid_attn = AttentionBlock(ch, num_heads=num_heads)
        self.mid_block2 = ResBlock(ch, ch, time_emb_dim, dropout=dropout)

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.up_attns = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        for level, mult in reversed(list(enumerate(self.channel_mults))):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                self.up_blocks.append(ResBlock(ch + skip_ch, out_ch, time_emb_dim, dropout=dropout))
                self.up_attns.append(
                    AttentionBlock(out_ch, num_heads=num_heads)
                    if curr_res in self.attn_resolutions
                    else nn.Identity()
                )
                ch = out_ch
            if level != 0:
                self.upsamples.append(Upsample2x(ch))
                curr_res *= 2

        assert len(skip_channels) == 0, f"Unconsumed skip connections: {skip_channels}"

        self.out_norm = _gn(ch)
        self.out_conv = _zero_module(nn.Conv2d(ch, out_channels, kernel_size=3, padding=1))

    def execute(self, x: jt.Var, t: jt.Var) -> jt.Var:
        if t.ndim == 0:
            t = t.broadcast([x.shape[0]])
        t_emb = self.time_mlp(sinusoidal_time_embedding(t, self.base_channels))

        h = self.input_conv(x)
        skips = [h]

        block_idx = 0
        for level in range(len(self.channel_mults)):
            for _ in range(self.num_res_blocks):
                h = self.down_blocks[block_idx](h, t_emb)
                h = self.down_attns[block_idx](h)
                skips.append(h)
                block_idx += 1
            if level < len(self.downsamples):
                h = self.downsamples[level](h)
                skips.append(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        up_idx = 0
        for level_rev in range(len(self.channel_mults)):
            for _ in range(self.num_res_blocks + 1):
                skip = skips.pop()
                h = jt.concat([h, skip], dim=1)
                h = self.up_blocks[up_idx](h, t_emb)
                h = self.up_attns[up_idx](h)
                up_idx += 1
            if level_rev < len(self.upsamples):
                h = self.upsamples[level_rev](h)

        return self.out_conv(nn.silu(self.out_norm(h)))


def count_parameters(model: nn.Module) -> int:
    return int(sum(int(p.numel()) for p in model.parameters()))
