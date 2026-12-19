"""Deterministic small datasets for examples, CI and offline tests (D23)."""

from __future__ import annotations

import numpy as np

__all__ = ["make_regression", "make_blobs", "make_xor", "make_spirals", "make_fake_digits"]

# Fixed seed of the fake-digit class prototypes: independent of ``seed`` so that train and test
# sets drawn with different seeds share the same classes.
_PROTOTYPE_SEED = 20261219


def make_regression(
    n_samples: int = 200,
    weights: tuple[float, ...] = (3.0, -2.0),
    bias: float = 0.5,
    noise: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """``y = x @ weights + bias + noise * N(0, 1)`` with ``x ~ N(0, 1)``; float32 ``x`` of shape
    ``(n, len(weights))`` and ``y`` of shape ``(n, 1)``."""
    rng = np.random.default_rng(seed)
    w = np.asarray(weights, dtype=np.float64)
    x = rng.standard_normal((n_samples, w.size))
    y = x @ w + bias + noise * rng.standard_normal(n_samples)
    return x.astype(np.float32), y.reshape(-1, 1).astype(np.float32)


def make_blobs(
    n_samples: int = 200, centers: int = 2, std: float = 1.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian blobs in 2-D around ``centers`` fixed centres; float32 points, int64 labels.

    Centre ``k`` sits at angle ``2*pi*k/centers + pi/4`` on a circle of radius 2.5 (two centres
    are 5 apart). Labels are balanced (``i % centers``) and the samples are shuffled."""
    if centers < 1:
        raise ValueError(f"centers must be positive, got {centers}")
    rng = np.random.default_rng(seed)
    angles = 2 * np.pi * np.arange(centers) / centers + np.pi / 4
    means = 2.5 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    labels = rng.permutation(np.arange(n_samples) % centers)
    points = means[labels] + std * rng.standard_normal((n_samples, 2))
    return points.astype(np.float32), labels.astype(np.int64)


def make_xor() -> tuple[np.ndarray, np.ndarray]:
    """The 4 XOR points ``(0,0),(0,1),(1,0),(1,1)`` as float32 and labels ``0,1,1,0`` as int64."""
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    return x, np.array([0, 1, 1, 0], dtype=np.int64)


def make_spirals(
    n_samples: int = 300, n_classes: int = 3, noise: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Interleaved 2-D spirals, one arm per class; float32 points, int64 labels.

    Arm ``k`` has radius ``r`` in ``[0, 1]`` and angle ``4*k + 4*r`` plus ``noise * N(0, 1)``;
    ``n_samples`` is split as evenly as possible between the classes, then shuffled."""
    if n_classes < 1:
        raise ValueError(f"n_classes must be positive, got {n_classes}")
    rng = np.random.default_rng(seed)
    labels = np.arange(n_samples) % n_classes
    radius = np.empty(n_samples)
    for k in range(n_classes):
        members = labels == k
        radius[members] = np.linspace(0.0, 1.0, int(members.sum()))
    theta = 4.0 * labels + 4.0 * radius + noise * rng.standard_normal(n_samples)
    points = np.stack([radius * np.sin(theta), radius * np.cos(theta)], axis=1)
    order = rng.permutation(n_samples)
    return points[order].astype(np.float32), labels[order].astype(np.int64)


def make_fake_digits(n_samples: int = 1000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """MNIST-shaped stand-in: float32 ``(n, 784)`` images with learnable class structure and
    int64 labels in ``0..9``, for CI without downloads.

    Each class has a fixed prototype (about 20% of pixels on, drawn from a fixed seed that does
    not depend on ``seed``). A sample is its prototype scaled by ``U(0.6, 1)`` plus
    ``N(0, 0.3**2)`` pixel noise, clipped to [0, 1] like scaled MNIST pixels."""
    prototypes = (np.random.default_rng(_PROTOTYPE_SEED).random((10, 784)) < 0.2).astype(float)
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 10, n_samples)
    scale = rng.uniform(0.6, 1.0, (n_samples, 1))
    images = prototypes[labels] * scale + 0.3 * rng.standard_normal((n_samples, 784))
    return np.clip(images, 0.0, 1.0).astype(np.float32), labels.astype(np.int64)
