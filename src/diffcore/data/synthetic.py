"""Deterministic small datasets for examples, CI and offline tests (D23)."""

from __future__ import annotations

import numpy as np

__all__ = ["make_regression", "make_blobs", "make_xor", "make_spirals", "make_fake_digits"]


def make_regression(
    n_samples: int = 200,
    weights: tuple[float, ...] = (3.0, -2.0),
    bias: float = 0.5,
    noise: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """``y = x @ weights + bias + noise * N(0, 1)`` with ``x ~ N(0, 1)``; float32 ``x`` of shape
    ``(n, len(weights))`` and ``y`` of shape ``(n, 1)``."""
    raise NotImplementedError("make_regression: implemented in step 2/3")


def make_blobs(
    n_samples: int = 200, centers: int = 2, std: float = 1.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian blobs in 2-D around ``centers`` fixed centres; float32 points, int64 labels."""
    raise NotImplementedError("make_blobs: implemented in step 2/3")


def make_xor() -> tuple[np.ndarray, np.ndarray]:
    """The 4 XOR points ``(0,0),(0,1),(1,0),(1,1)`` as float32 and labels ``0,1,1,0`` as int64."""
    raise NotImplementedError("make_xor: implemented in step 2/3")


def make_spirals(
    n_samples: int = 300, n_classes: int = 3, noise: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Interleaved 2-D spirals, one arm per class; float32 points, int64 labels."""
    raise NotImplementedError("make_spirals: implemented in step 2/3")


def make_fake_digits(n_samples: int = 1000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """MNIST-shaped stand-in: float32 ``(n, 784)`` images with learnable class structure and
    int64 labels in ``0..9``, for CI without downloads."""
    raise NotImplementedError("make_fake_digits: implemented in step 2/3")
