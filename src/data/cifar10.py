"""CIFAR-10 dataset download, loading, and deterministic batch iterator.

Downloads the official CIFAR-10 Python tarball once (if not present), loads all
50,000 training RGB images (32x32), scales pixels to [-1, 1], and provides a
strictly reproducible batch stream (identical sample order & flips for FM-OT and FM-Dif).
"""

from __future__ import annotations

import os
import pickle
import tarfile
import urllib.request
from typing import Iterator, Optional

import numpy as np


CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_DIRNAME = "cifar-10-batches-py"


def download_cifar10(data_dir: str) -> str:
    """Ensure CIFAR-10 python batches exist under `data_dir` and return extracted dir."""
    os.makedirs(data_dir, exist_ok=True)
    extracted = os.path.join(data_dir, CIFAR10_DIRNAME)
    if os.path.isdir(extracted) and os.path.isfile(os.path.join(extracted, "data_batch_1")):
        return extracted

    tar_path = os.path.join(data_dir, "cifar-10-python.tar.gz")
    if not os.path.isfile(tar_path):
        print(f"Downloading CIFAR-10 from {CIFAR10_URL} -> {tar_path} ...")
        urllib.request.urlretrieve(CIFAR10_URL, tar_path)

    print(f"Extracting {tar_path} -> {data_dir} ...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=data_dir)
    return extracted


def load_cifar10_uint8(data_dir: str, split: str = "train") -> np.ndarray:
    """Load CIFAR-10 images as uint8 numpy array of shape [N, 32, 32, 3]."""
    extracted = download_cifar10(data_dir)
    if split == "train":
        batch_files = [os.path.join(extracted, f"data_batch_{i}") for i in range(1, 6)]
    elif split == "test":
        batch_files = [os.path.join(extracted, "test_batch")]
    else:
        raise ValueError(f"Unknown split '{split}'. Use 'train' or 'test'.")

    imgs = []
    for bf in batch_files:
        with open(bf, "rb") as f:
            entry = pickle.load(f, encoding="bytes")
        data = entry[b"data"]  # [10000, 3072] in CHW order
        data = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # -> NHWC
        imgs.append(data)
    return np.concatenate(imgs, axis=0).astype(np.uint8)


class DeterministicCIFAR10Stream:
    """Infinite deterministic batch stream over CIFAR-10 training set scaled to [-1, 1].

    Produces float32 arrays of shape [B, 3, 32, 32] in [-1, 1].
    Using the same `seed` guarantees identical image ordering and horizontal flips across
    FM-OT and FM-Dif runs.
    """

    def __init__(
        self,
        data_dir: str,
        batch_size: int,
        seed: int = 42,
        random_flip: bool = True,
        max_samples: Optional[int] = None,
    ):
        imgs_nhwc = load_cifar10_uint8(data_dir, split="train")
        if max_samples is not None:
            imgs_nhwc = imgs_nhwc[:max_samples]
        # Store as NCHW uint8 in RAM (~150 MB for 50k images -> zero disk I/O overhead!)
        self.images_nchw = np.ascontiguousarray(imgs_nhwc.transpose(0, 3, 1, 2))
        self.n = self.images_nchw.shape[0]
        self.batch_size = int(batch_size)
        self.random_flip = bool(random_flip)
        self.rng = np.random.default_rng(seed)
        self._order = self.rng.permutation(self.n)
        self._pos = 0

    def next_batch(self) -> np.ndarray:
        """Return next batch [B, 3, 32, 32] float32 in [-1, 1]."""
        if self._pos + self.batch_size > self.n:
            # Wrap smoothly into a new shuffled epoch
            rem = self._order[self._pos :]
            self._order = self.rng.permutation(self.n)
            need = self.batch_size - len(rem)
            idx = np.concatenate([rem, self._order[:need]], axis=0)
            self._pos = need
        else:
            idx = self._order[self._pos : self._pos + self.batch_size]
            self._pos += self.batch_size

        batch = self.images_nchw[idx].astype(np.float32) / 127.5 - 1.0
        if self.random_flip:
            flip_mask = self.rng.random(self.batch_size) < 0.5
            if np.any(flip_mask):
                batch[flip_mask] = batch[flip_mask, :, :, ::-1]
        return np.ascontiguousarray(batch)
