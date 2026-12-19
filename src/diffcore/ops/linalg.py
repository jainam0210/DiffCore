"""Matrix products: matmul and dot (D12)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from diffcore._broadcast import unbroadcast
from diffcore.autograd import Context, Function

if TYPE_CHECKING:
    from diffcore.tensor import Operand, Tensor

__all__ = ["matmul", "dot"]


class MatMul(Function):
    """NumPy ``matmul``: 1-D operands are promoted (``(n,)`` to ``(1, n)`` on the left, ``(n, 1)``
    on the right) and the added axis is squeezed from the result; batch dims broadcast. Backward
    works in the promoted shapes, unbroadcasts the batch dims (D10) and reshapes back."""

    @staticmethod
    def forward(ctx: Context, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ctx.save_for_backward(a, b)
        return np.matmul(a, b)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        a, b = ctx.saved_tensors
        a, b = np.asarray(a), np.asarray(b)
        a2 = a[np.newaxis, :] if a.ndim == 1 else a
        b2 = b[:, np.newaxis] if b.ndim == 1 else b
        g2 = g
        if b.ndim == 1:
            g2 = g2[..., np.newaxis]
        if a.ndim == 1:
            g2 = g2[..., np.newaxis, :]
        na, nb = ctx.needs_input_grad
        ga = gb = None
        if na:
            ga = unbroadcast(np.matmul(g2, np.swapaxes(b2, -1, -2)), a2.shape).reshape(a.shape)
        if nb:
            gb = unbroadcast(np.matmul(np.swapaxes(a2, -1, -2), g2), b2.shape).reshape(b.shape)
        return ga, gb


class Dot(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if np.ndim(a) != 1 or np.ndim(b) != 1:
            raise ValueError(
                f"dot: expected two 1-D tensors, got shapes {np.shape(a)} and {np.shape(b)}"
            )
        if np.shape(a) != np.shape(b):
            raise ValueError(f"dot: inconsistent sizes, got shapes {np.shape(a)} and {np.shape(b)}")
        ctx.save_for_backward(a, b)
        return np.dot(a, b)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        a, b = ctx.saved_tensors
        na, nb = ctx.needs_input_grad
        return (g * b if na else None, g * a if nb else None)


def matmul(a: Operand, b: Operand) -> Tensor:
    """Matrix product with NumPy/torch ``matmul`` semantics: 1-D x 1-D is a dot product, 1-D
    operands are promoted and squeezed, and batch dimensions broadcast (torch ``matmul``).
    Gradients: ``g @ b^T`` and ``a^T @ g``, reduced over broadcast batch dims."""
    return MatMul.apply(a, b)


def dot(a: Operand, b: Operand) -> Tensor:
    """Inner product of two 1-D tensors of equal length, returning a 0-d tensor (torch
    ``dot``). Other shapes raise ``ValueError``. Gradients ``g * b`` and ``g * a``. Mixed float
    dtypes follow NumPy promotion (torch raises)."""
    return Dot.apply(a, b)
