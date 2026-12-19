"""Indexing: basic slicing, integer arrays and boolean masks (D12)."""

from __future__ import annotations

from typing import Any

import numpy as np

from diffcore.autograd import Context, Function
from diffcore.tensor import Tensor

__all__ = ["getitem"]

_BASIC = (int, np.integer, slice, type(None), type(Ellipsis))


def _plain(part: Any) -> Any:
    """Replace Tensor index parts by their ndarrays; NumPy then validates the index."""
    if isinstance(part, Tensor):
        if part.dtype.kind not in "biu":
            raise IndexError(f"tensors used as indices must be integer or bool, got {part.dtype}")
        return part.data
    return part


def _normalize(index: Any) -> Any:
    if isinstance(index, tuple):
        return tuple(_plain(p) for p in index)
    return _plain(index)


def _is_basic(index: Any) -> bool:
    parts = index if isinstance(index, tuple) else (index,)
    return all(isinstance(p, _BASIC) and not isinstance(p, bool | np.bool_) for p in parts)


class Index(Function):
    """``a[index]``. Backward scatters ``g`` into zeros of the input's shape: plain assignment
    for basic indexes (no element can repeat) and ``np.add.at`` for advanced ones, so repeated
    integer indices accumulate their gradients."""

    @staticmethod
    def forward(ctx: Context, a: np.ndarray, index: Any) -> np.ndarray:
        a = np.asarray(a)
        ctx.shape, ctx.dtype, ctx.basic = a.shape, a.dtype, _is_basic(index)
        ctx.save_for_backward(index)  # index arrays can be large (masks): freed after backward
        return a[index]

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        (index,) = ctx.saved_tensors
        grad = np.zeros(ctx.shape, dtype=ctx.dtype)
        if ctx.basic:
            grad[index] = g
        else:
            np.add.at(grad, index, g)
        return (grad,)


def getitem(x: Tensor, index: Any) -> Tensor:
    """``x[index]`` with NumPy basic and advanced indexing (torch indexing). Backward scatters
    the gradient with ``np.add.at`` so repeated indices accumulate (D12). Integer and bool
    Tensors may appear in the index. Basic indexing returns data that is a view of ``x.data``,
    as in torch; there are no in-place ops, so the view is never written through."""
    return Index.apply(x, index=_normalize(index))
