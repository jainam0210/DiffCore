"""Activation ops: relu, leaky_relu, sigmoid, tanh, softmax, log_softmax (D12, D14)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.array_utils import normalize_axis_index

from diffcore.autograd import Context, Function
from diffcore.tensor import _axis_not_dim

if TYPE_CHECKING:
    from diffcore.tensor import Operand, Tensor

__all__ = ["relu", "leaky_relu", "sigmoid", "tanh", "softmax", "log_softmax"]


class ReLU(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a)
        out = np.maximum(a, np.zeros((), a.dtype))  # nan propagates, as in torch
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        (out,) = ctx.saved_tensors
        # torch threshold_backward: zero where the output is <= 0, pass g elsewhere (also at nan)
        return (np.where(out <= 0, np.zeros((), g.dtype), g),)


class LeakyReLU(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, slope: float = 0.01) -> np.ndarray:
        a = np.asarray(a)
        ctx.save_for_backward(a)
        ctx.slope = slope
        return np.where(a > 0, a, a * slope)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        (a,) = ctx.saved_tensors
        # torch leaky_relu_backward: g where x > 0, else g * slope (so the slope at 0)
        return (np.where(a > 0, g, g * ctx.slope),)


class Sigmoid(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a)
        # Piecewise (D14) through z = exp(-|x|) <= 1, which never overflows:
        # x >= 0: 1 / (1 + exp(-x)) = 1 / (1 + z);  x < 0: exp(x) / (1 + exp(x)) = z / (1 + z)
        z = np.exp(-np.abs(a))
        out = np.where(a >= 0, 1 / (1 + z), z / (1 + z))
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        (out,) = ctx.saved_tensors
        return (g * (1 - out) * out,)  # torch sigmoid_backward


class Tanh(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        out = np.tanh(a)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        (out,) = ctx.saved_tensors
        return (g * (1 - out * out),)  # torch tanh_backward


def _shifted(a: np.ndarray, axis: int | None) -> np.ndarray:
    """``x - max(x, axis)`` (D14), exactly as torch: a row holding +inf or only -inf has a
    non-finite max, so ``inf - inf`` makes the whole row nan (reported, not hidden)."""
    return a - np.max(a, axis=axis, keepdims=True)


class Softmax(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, axis: int = -1) -> np.ndarray:
        a = np.asarray(a)
        ctx.axis = normalize_axis_index(axis, max(a.ndim, 1)) if a.ndim else None
        with np.errstate(invalid="ignore"):
            e = np.exp(_shifted(a, ctx.axis))
            out = e / np.sum(e, axis=ctx.axis, keepdims=True)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        (s,) = ctx.saved_tensors
        # full Jacobian-vector product (D14): s * (g - sum(g * s))
        return (s * (g - np.sum(g * s, axis=ctx.axis, keepdims=True)),)


class LogSoftmax(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, axis: int = -1) -> np.ndarray:
        a = np.asarray(a)
        ctx.axis = normalize_axis_index(axis, max(a.ndim, 1)) if a.ndim else None
        with np.errstate(invalid="ignore", divide="ignore"):
            z = _shifted(a, ctx.axis)
            out = z - np.log(np.sum(np.exp(z), axis=ctx.axis, keepdims=True))
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        (out,) = ctx.saved_tensors
        # full Jacobian-vector product (D14): g - softmax * sum(g)
        return (g - np.exp(out) * np.sum(g, axis=ctx.axis, keepdims=True),)


def relu(x: Operand) -> Tensor:
    """``max(x, 0)`` elementwise (torch ``relu``). Convention ``relu'(0) = 0`` (D12); the
    gradient is ``g`` where ``x > 0``, exactly 0 where ``x <= 0``, and ``g`` where ``x`` is nan
    (torch, D40)."""
    return ReLU.apply(x)


def leaky_relu(x: Operand, negative_slope: float = 0.01) -> Tensor:
    """``x`` for ``x > 0`` else ``negative_slope * x`` (torch ``leaky_relu``); at 0 the gradient
    is ``negative_slope`` (D12)."""
    return LeakyReLU.apply(x, slope=negative_slope)


def sigmoid(x: Operand) -> Tensor:
    """Logistic function computed piecewise for stability: ``1/(1+exp(-x))`` for ``x >= 0`` and
    ``exp(x)/(1+exp(x))`` otherwise (torch ``sigmoid``; D14). Gradient ``g * s * (1 - s)``."""
    return Sigmoid.apply(x)


def tanh(x: Operand) -> Tensor:
    """Hyperbolic tangent (torch ``tanh``); gradient ``g * (1 - tanh(x)**2)``."""
    return Tanh.apply(x)


@_axis_not_dim
def softmax(x: Operand, axis: int = -1) -> Tensor:
    """Softmax along ``axis`` with max subtraction (torch ``softmax(dim)``). Backward is the full
    Jacobian-vector product ``s * (g - sum(g * s, axis))`` (D14). A row that is all -inf or
    contains +inf gives nan, as in torch."""
    return Softmax.apply(x, axis=axis)


@_axis_not_dim
def log_softmax(x: Operand, axis: int = -1) -> Tensor:
    """``x - logsumexp(x, axis)`` computed stably (torch ``log_softmax(dim)``). Backward
    ``g - softmax(x) * sum(g, axis)`` (D14). A row that is all -inf or contains +inf gives nan,
    as in torch."""
    return LogSoftmax.apply(x, axis=axis)
