"""Reduce a broadcast gradient back to an operand's shape (D10)."""

from __future__ import annotations

import numpy as np

__all__ = ["unbroadcast"]


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` down to ``shape``, undoing NumPy broadcasting (D10).

    First sums over the leading axes that broadcasting prepended, then sums with
    ``keepdims=True`` over every axis where ``shape`` has size 1 but ``grad`` does not. Raises
    ``ValueError`` if the result does not have exactly ``shape``: callers never rely on NumPy
    happening to produce the right shape. Every op whose forward broadcasts routes each input
    gradient through this function.
    """
    shape = tuple(shape)
    grad = np.asarray(grad)
    original = grad.shape
    extra = grad.ndim - len(shape)
    if extra < 0:
        raise ValueError(f"unbroadcast: gradient shape {original} has fewer dims than {shape}")
    if extra:
        grad = grad.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, size in enumerate(shape) if size == 1 and grad.shape[i] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    if grad.shape != shape:
        raise ValueError(f"unbroadcast: cannot reduce gradient of shape {original} to {shape}")
    return grad
