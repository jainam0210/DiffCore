"""Reductions over axes: sum, mean, max, min, var, std, logsumexp, argmax, argmin (D12, D14)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.array_utils import normalize_axis_tuple

from diffcore.autograd import Context, Function
from diffcore.tensor import Tensor, _axis_not_dim

if TYPE_CHECKING:
    from diffcore.tensor import Axis, Operand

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


class _Extremum(Function):
    """Shared max/min rule (torch ``amax``/``amin``): the gradient is split evenly among the
    elements equal to the result, ``mask * (g / count)``. A nan in a slice makes the result nan,
    no element equals it, and ``0 * (g / 0)`` gives nan for the whole slice, as in torch."""

    reduce = staticmethod(np.max)

    @classmethod
    def _forward(cls, ctx: Context, a: np.ndarray, axis: Axis, keepdims: bool) -> np.ndarray:
        a = np.asarray(a)
        ctx.axes, ctx.keepdims = _axes(axis, a.ndim), keepdims
        out = cls.reduce(a, axis=ctx.axes, keepdims=True)
        ctx.save_for_backward(a, out)
        return out if keepdims else np.squeeze(out, ctx.axes)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        a, out = ctx.saved_tensors
        mask = (a == out).astype(g.dtype)
        count = mask.sum(axis=ctx.axes, keepdims=True)
        gk = g if ctx.keepdims else np.expand_dims(g, ctx.axes)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (mask * (gk / count),)


class Max(_Extremum):
    reduce = staticmethod(np.max)

    @staticmethod
    def forward(ctx: Context, a: np.ndarray, axis: Axis = None, keepdims: bool = False):
        return Max._forward(ctx, a, axis, keepdims)


class Min(_Extremum):
    reduce = staticmethod(np.min)

    @staticmethod
    def forward(ctx: Context, a: np.ndarray, axis: Axis = None, keepdims: bool = False):
        return Min._forward(ctx, a, axis, keepdims)


def _centered(ctx: Context, a: np.ndarray, axis: Axis, correction: int) -> tuple[np.ndarray, ...]:
    """Two-pass variance (D14): subtract the mean first, then average the squares. Returns
    ``(x - mean, var)`` with reduced axes kept; ``N - correction <= 0`` gives inf or nan, as in
    torch and NumPy."""
    a = np.asarray(a)
    ctx.axes = _axes(axis, a.ndim)
    n = math.prod(a.shape[i] for i in ctx.axes)
    ctx.denom = float(n - correction) if n > correction else 0.0
    with np.errstate(divide="ignore"):  # Python float division would raise at denom == 0
        ctx.scale = float(np.float64(2.0) / ctx.denom)  # weak Python float (NEP 50)
    d = a - np.mean(a, axis=ctx.axes, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.sum(d * d, axis=ctx.axes, keepdims=True) / ctx.denom
    return d, v


class Var(Function):
    @staticmethod
    def forward(
        ctx: Context, a: np.ndarray, axis: Axis = None, correction: int = 1, keepdims: bool = False
    ) -> np.ndarray:
        d, v = _centered(ctx, a, axis, correction)
        ctx.keepdims = keepdims
        ctx.save_for_backward(d)
        return v if keepdims else np.squeeze(v, ctx.axes)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        (d,) = ctx.saved_tensors
        gk = g if ctx.keepdims else np.expand_dims(g, ctx.axes)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (ctx.scale * gk * d,)


class Std(Function):
    @staticmethod
    def forward(
        ctx: Context, a: np.ndarray, axis: Axis = None, correction: int = 1, keepdims: bool = False
    ) -> np.ndarray:
        d, v = _centered(ctx, a, axis, correction)
        out = np.sqrt(v)
        ctx.keepdims = keepdims
        ctx.save_for_backward(d, out)
        return out if keepdims else np.squeeze(out, ctx.axes)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        d, out = ctx.saved_tensors
        gk = g if ctx.keepdims else np.expand_dims(g, ctx.axes)
        with np.errstate(divide="ignore", invalid="ignore"):
            # torch std_backward: the gradient is 0 where std == 0 (constant slices)
            gv = np.where(out == 0, np.zeros((), gk.dtype), gk / (out * 2))
            return (ctx.scale * gv * d,)


class LogSumExp(Function):
    """``m + log(sum(exp(x - m)))`` with ``m`` the per-slice max, replaced by 0 where it is not
    finite: an all -inf (or empty) slice gives -inf, a +inf entry gives +inf. Backward
    ``g * exp((x - m) - log(sum(exp(x - m))))``: softmax, normalised before ``m`` is added back, so
    a large common offset cannot round the normalisation away (torch's ``exp(x - out)`` loses it,
    D85). Where ``m`` is 0 the two are the same: nan for an all -inf slice, as in torch."""

    @staticmethod
    def forward(ctx: Context, a: np.ndarray, axis: Axis = None, keepdims: bool = False):
        a = np.asarray(a)
        ctx.axes, ctx.keepdims = _axes(axis, a.ndim), keepdims
        m = np.max(a, axis=ctx.axes, keepdims=True, initial=-np.inf)
        m = np.where(np.isfinite(m), m, np.zeros((), m.dtype))
        with np.errstate(divide="ignore"):
            log_sum = np.log(np.sum(np.exp(a - m), axis=ctx.axes, keepdims=True))
        ctx.save_for_backward(a, m, log_sum)
        out = log_sum + m
        return out if keepdims else np.squeeze(out, ctx.axes)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        a, m, log_sum = ctx.saved_tensors
        gk = g if ctx.keepdims else np.expand_dims(g, ctx.axes)
        with np.errstate(invalid="ignore"):
            return (gk * np.exp((a - m) - log_sum),)


def _array(x: Operand) -> np.ndarray:
    return x.data if isinstance(x, Tensor) else np.asarray(x)


@_axis_not_dim
def sum(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Sum over ``axis`` (an int, a tuple of ints, or None for all axes), keeping reduced axes
    as size 1 when ``keepdims`` (torch ``sum(dim, keepdim)``). The gradient broadcasts the upstream
    gradient back over the reduced axes. Bool and int inputs follow NumPy (sum of bool is int64)."""
    return Sum.apply(x, axis=axis, keepdims=keepdims)


@_axis_not_dim
def mean(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Arithmetic mean over ``axis`` (torch ``mean(dim, keepdim)``). The gradient is the
    upstream gradient broadcast back and divided by the number of reduced elements. Integer
    inputs give float64 (NumPy; torch raises)."""
    return Mean.apply(x, axis=axis, keepdims=keepdims)


@_axis_not_dim
def max(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Maximum over ``axis`` (torch ``amax``). Tied maxima share the gradient evenly (D12); a
    nan in a slice gives nan for the value and for every gradient entry of that slice."""
    return Max.apply(x, axis=axis, keepdims=keepdims)


@_axis_not_dim
def min(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Minimum over ``axis`` (torch ``amin``). Tied minima share the gradient evenly (D12); a
    nan in a slice gives nan for the value and for every gradient entry of that slice."""
    return Min.apply(x, axis=axis, keepdims=keepdims)


@_axis_not_dim
def var(x: Operand, axis: Axis = None, correction: int = 1, keepdims: bool = False) -> Tensor:
    """Variance ``sum((x - mean)**2) / (N - correction)`` over ``axis`` using the two-pass
    formula (torch ``var``, default ``correction=1``; D12, D14). Gradient
    ``2 * (x - mean) * g / (N - correction)``. ``N - correction <= 0`` gives inf or nan, as in
    torch."""
    return Var.apply(x, axis=axis, correction=correction, keepdims=keepdims)


@_axis_not_dim
def std(x: Operand, axis: Axis = None, correction: int = 1, keepdims: bool = False) -> Tensor:
    """Standard deviation, ``sqrt(var(x, axis, correction))`` (torch ``std``), as one fused
    node. Gradient ``(x - mean) * g / ((N - correction) * std)``, set to 0 where ``std == 0``
    (torch's convention for constant slices)."""
    return Std.apply(x, axis=axis, correction=correction, keepdims=keepdims)


@_axis_not_dim
def logsumexp(x: Operand, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Stable ``log(sum(exp(x)))`` over ``axis`` by subtracting the per-slice max; slices that
    are all -inf give -inf, not nan (torch ``logsumexp``; D14). Gradient ``g * softmax(x)``,
    computed so that it sums to ``g`` over each finite slice, also at large offsets where torch's
    does not (D85)."""
    return LogSumExp.apply(x, axis=axis, keepdims=keepdims)


@_axis_not_dim
def argmax(x: Operand, axis: int | None = None, keepdims: bool = False) -> Tensor:
    """Index of the maximum along ``axis`` (flattened when None) as an int64 tensor with no graph
    (torch ``argmax``; D34). First occurrence wins on ties; a nan counts as the maximum."""
    return Tensor._make(np.asarray(np.argmax(_array(x), axis=axis, keepdims=keepdims), np.int64))


@_axis_not_dim
def argmin(x: Operand, axis: int | None = None, keepdims: bool = False) -> Tensor:
    """Index of the minimum along ``axis`` (flattened when None) as an int64 tensor with no graph
    (torch ``argmin``; D34). First occurrence wins on ties; a nan counts as the minimum."""
    return Tensor._make(np.asarray(np.argmin(_array(x), axis=axis, keepdims=keepdims), np.int64))
