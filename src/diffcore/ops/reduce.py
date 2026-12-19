"""Reductions over axes: sum, mean, max, min, var, std, logsumexp, argmax, argmin (D12, D14)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.array_utils import normalize_axis_tuple

from diffcore.autograd import Context, Function

if TYPE_CHECKING:
    from diffcore.tensor import Axis, Operand, Tensor

__all__ = ["sum", "mean", "max", "min", "var", "std", "logsumexp", "argmax", "argmin"]

Grads = tuple[np.ndarray | None, ...]


def _axes(axis: Axis, ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim))
    return normalize_axis_tuple(axis, ndim)


def _expand(g: np.ndarray, axes: tuple[int, ...], keepdims: bool, shape: tuple[int, ...]):
    """Broadcast a reduced gradient back over the reduced axes."""
    if not keepdims:
        g = np.expand_dims(g, axes)
    return np.broadcast_to(g, shape)


class Sum(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, axis: Axis = None, keepdims: bool = False):
        a = np.asarray(a)
        ctx.shape, ctx.axes, ctx.keepdims = a.shape, _axes(axis, a.ndim), keepdims
        return np.sum(a, axis=ctx.axes, keepdims=keepdims)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        return (_expand(g, ctx.axes, ctx.keepdims, ctx.shape),)


class Mean(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, axis: Axis = None, keepdims: bool = False):
        a = np.asarray(a)
        ctx.shape, ctx.axes, ctx.keepdims = a.shape, _axes(axis, a.ndim), keepdims
        ctx.count = math.prod(a.shape[i] for i in ctx.axes)
        return np.mean(a, axis=ctx.axes, keepdims=keepdims)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        return (_expand(g, ctx.axes, ctx.keepdims, ctx.shape) / ctx.count,)


def sum(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Sum over ``axis`` (an int, a tuple of ints, or None for all axes), keeping reduced axes
    as size 1 when ``keepdims`` (torch ``sum(dim, keepdim)``). The gradient broadcasts the upstream
    gradient back over the reduced axes. Bool and int inputs follow NumPy (sum of bool is int64)."""
    return Sum.apply(x, axis=axis, keepdims=keepdims)


def mean(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Arithmetic mean over ``axis`` (torch ``mean(dim, keepdim)``). The gradient is the
    upstream gradient broadcast back and divided by the number of reduced elements. Integer
    inputs give float64 (NumPy; torch raises)."""
    return Mean.apply(x, axis=axis, keepdims=keepdims)


def max(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Maximum over ``axis`` (torch ``amax``). Tied maxima share the gradient evenly (D12)."""
    raise NotImplementedError("max: implemented in step 2/3")


def min(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Minimum over ``axis`` (torch ``amin``). Tied minima share the gradient evenly (D12)."""
    raise NotImplementedError("min: implemented in step 2/3")


def var(x: Operand, axis: Axis = None, correction: int = 1, keepdims: bool = False) -> Tensor:
    """Variance ``sum((x - mean)**2) / (N - correction)`` over ``axis`` using the two-pass
    formula (torch ``var``, default ``correction=1``; D12, D14)."""
    raise NotImplementedError("var: implemented in step 2/3")


def std(x: Operand, axis: Axis = None, correction: int = 1, keepdims: bool = False) -> Tensor:
    """Standard deviation, ``sqrt(var(x, axis, correction))`` (torch ``std``)."""
    raise NotImplementedError("std: implemented in step 2/3")


def logsumexp(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Stable ``log(sum(exp(x)))`` over ``axis`` by subtracting the per-slice max; slices that
    are all -inf give -inf, not nan (torch ``logsumexp``; D14). Gradient ``g * softmax(x)``."""
    raise NotImplementedError("logsumexp: implemented in step 2/3")


def argmax(x: Operand, axis: int | None = None, keepdims: bool = False) -> Tensor:
    """Index of the maximum along ``axis`` (flattened when None) as an int64 tensor with no graph
    (torch ``argmax``; D34). First occurrence wins on ties."""
    raise NotImplementedError("argmax: implemented in step 2/3")


def argmin(x: Operand, axis: int | None = None, keepdims: bool = False) -> Tensor:
    """Index of the minimum along ``axis`` (flattened when None) as an int64 tensor with no graph
    (torch ``argmin``; D34). First occurrence wins on ties."""
    raise NotImplementedError("argmin: implemented in step 2/3")
