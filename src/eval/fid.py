"""Frechet Inception Distance (FID) computation with a unified Inception-v3 pipeline.

Ensures real CIFAR-10 training images and generated images pass through the exact same
resizing, normalization, and Inception-v3 2048-d feature extraction pipeline.

Supports two backends:
  - 'jittor'      : Pure-Jittor Inception-v3 (`jittor.models.inception_v3(pretrained=True)`),
                    requiring zero PyTorch dependency.
  - 'pytorch_fid' : Standard `pytorch-fid` Inception-v3 (`pt_inception-2015-12-05-6726825d.pth`),
                    matching Lipman et al. (2023) Table 1 when `torch` + `pytorch-fid` are available.
  - 'auto'        : Uses 'pytorch_fid' if installed, otherwise falls back to 'jittor'.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
from scipy import linalg
from tqdm import tqdm


def calculate_frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Frechet distance between two multivariate Gaussians N(mu1, sigma1) and N(mu2, sigma2)."""
    mu1 = np.atleast_1d(np.asarray(mu1, dtype=np.float64))
    mu2 = np.atleast_1d(np.asarray(mu2, dtype=np.float64))
    sigma1 = np.atleast_2d(np.asarray(sigma1, dtype=np.float64))
    sigma2 = np.atleast_2d(np.asarray(sigma2, dtype=np.float64))

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component too large in FID covmean: {m}")
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    fid = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)
    return max(0.0, fid)


def compute_activation_statistics(acts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean [D] and covariance [D, D] of Inception features [N, D]."""
    acts = np.asarray(acts, dtype=np.float64)
    mu = np.mean(acts, axis=0)
    sigma = np.cov(acts, rowvar=False)
    return mu, sigma


def resolve_fid_backend(backend: str = "auto") -> str:
    b = backend.lower().strip()
    if b == "auto":
        try:
            import torch  # noqa: F401
            import pytorch_fid.inception  # noqa: F401
            return "pytorch_fid"
        except Exception:
            return "jittor"
    if b in ("jittor", "pytorch_fid"):
        return b
    raise ValueError(f"Unknown FID backend '{backend}'. Choose from auto|jittor|pytorch_fid.")


class InceptionFeatureExtractor:
    """Unified 2048-d Inception-v3 feature extractor for uint8 RGB images [N, H, W, 3]."""

    def __init__(self, backend: str = "auto", batch_size: int = 128):
        self.backend = resolve_fid_backend(backend)
        self.batch_size = int(batch_size)
        self._model = None
        self._device = None
        self._init_model()

    def _init_model(self) -> None:
        if self.backend == "pytorch_fid":
            import torch
            from pytorch_fid.inception import InceptionV3

            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
            self._model = InceptionV3([block_idx]).to(self._device)
            self._model.eval()
        else:
            import jittor as jt
            from jittor.models import inception_v3

            model = inception_v3(pretrained=True)
            model.eval()
            self._model = model
            self._jt = jt

    def _extract_batch_jittor(self, imgs_uint8: np.ndarray) -> np.ndarray:
        jt = self._jt
        from jittor import nn

        # Convert [B, H, W, 3] uint8 -> [B, 3, H, W] float32 in [0, 1]
        x = jt.array(imgs_uint8.transpose(0, 3, 1, 2).astype(np.float32) / 255.0)
        # Resize to 299x299 with bilinear interpolation
        x = nn.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        # Standard ImageNet normalization used by Jittor's pretrained inception_v3
        mean = jt.array([0.485, 0.456, 0.406], dtype=jt.float32).reshape(1, 3, 1, 1)
        std = jt.array([0.229, 0.224, 0.225], dtype=jt.float32).reshape(1, 3, 1, 1)
        x = (x - mean) / std

        m = self._model
        with jt.no_grad():
            x = m.Conv2d_1a_3x3(x)
            x = m.Conv2d_2a_3x3(x)
            x = m.Conv2d_2b_3x3(x)
            x = nn.pool(x, 3, "maximum", stride=2)
            x = m.Conv2d_3b_1x1(x)
            x = m.Conv2d_4a_3x3(x)
            x = nn.pool(x, 3, "maximum", stride=2)
            x = m.Mixed_5b(x)
            x = m.Mixed_5c(x)
            x = m.Mixed_5d(x)
            x = m.Mixed_6a(x)
            x = m.Mixed_6b(x)
            x = m.Mixed_6c(x)
            x = m.Mixed_6d(x)
            x = m.Mixed_6e(x)
            x = m.Mixed_7a(x)
            x = m.Mixed_7b(x)
            x = m.Mixed_7c(x)
            x = nn.AdaptiveAvgPool2d(1)(x)
            feat = jt.reshape(x, (x.shape[0], -1))
            return feat.numpy()

    def _extract_batch_pytorch_fid(self, imgs_uint8: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(imgs_uint8.transpose(0, 3, 1, 2)).float().to(self._device) / 255.0
        with torch.no_grad():
            pred = self._model(x)[0]
            if pred.size(2) != 1 or pred.size(3) != 1:
                pred = torch.nn.functional.adaptive_avg_pool2d(pred, output_size=(1, 1))
            return pred.squeeze(3).squeeze(2).cpu().numpy()

    def extract_features(self, imgs_uint8: np.ndarray, desc: str = "Inception") -> np.ndarray:
        """Extract [N, 2048] features from uint8 RGB images [N, H, W, 3]."""
        n = imgs_uint8.shape[0]
        feats = []
        for start in tqdm(range(0, n, self.batch_size), desc=f"{desc} ({self.backend})", leave=False):
            batch = imgs_uint8[start : start + self.batch_size]
            if self.backend == "pytorch_fid":
                f = self._extract_batch_pytorch_fid(batch)
            else:
                f = self._extract_batch_jittor(batch)
            feats.append(f)
        return np.concatenate(feats, axis=0)

    def get_or_compute_real_stats(
        self,
        real_imgs_uint8: np.ndarray,
        cache_path: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Load cached real dataset (mu, sigma) for this backend, or compute & save it."""
        if os.path.isfile(cache_path):
            data = np.load(cache_path)
            if str(data["backend"]) == self.backend and int(data["num_samples"]) == len(real_imgs_uint8):
                return data["mu"], data["sigma"]

        feats = self.extract_features(real_imgs_uint8, desc="Real CIFAR-10 stats")
        mu, sigma = compute_activation_statistics(feats)
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        np.savez(
            cache_path,
            mu=mu,
            sigma=sigma,
            backend=self.backend,
            num_samples=len(real_imgs_uint8),
        )
        return mu, sigma

    def compute_fid_from_stats(
        self,
        gen_imgs_uint8: np.ndarray,
        real_mu: np.ndarray,
        real_sigma: np.ndarray,
    ) -> float:
        gen_feats = self.extract_features(gen_imgs_uint8, desc="Generated FID")
        gen_mu, gen_sigma = compute_activation_statistics(gen_feats)
        return calculate_frechet_distance(real_mu, real_sigma, gen_mu, gen_sigma)
