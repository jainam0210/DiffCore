"""Indexing: basic slicing, integer arrays and boolean masks (D12)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from diffcore.autograd import Context, Function, is_grad_enabled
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


def _snapshot(part: Any) -> Any:
    """Copy a mutable index part (ndarray or list), so that writing to it after forward cannot
    redirect the gradient (D82)."""
    if isinstance(part, np.ndarray):
        return part.copy()
    return copy.deepcopy(part) if isinstance(part, list) else part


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
    Tensors may appear in the index. Index arrays, masks and lists are copied when a graph is
    recorded (D82). Basic indexing returns data that is a view of ``x.data``, as in torch, except
    when integers select a single element (``x[0]`` on a vector): NumPy then returns a scalar, so
    the 0-d result is a copy. A view shares the version of ``x`` (D81)."""
    index = _normalize(index)
    if isinstance(x, Tensor) and x._requires_grad and is_grad_enabled():
        index = tuple(map(_snapshot, index)) if isinstance(index, tuple) else _snapshot(index)
    return Index.apply(x, index=index)
