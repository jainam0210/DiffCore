"""Activation ops: relu, leaky_relu, sigmoid, tanh, softmax, log_softmax (D12, D14)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from diffcore.autograd import Context, Function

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
        # torch threshold_backward: zero where the output is <= 0, pass g elsewhere
        return (np.where(out <= 0, np.zeros((), g.dtype), g),)


def relu(x: Operand) -> Tensor:
    """``max(x, 0)`` elementwise (torch ``relu``). Convention ``relu'(0) = 0`` (D12); the
    gradient is ``g`` where ``x > 0`` and exactly 0 elsewhere."""
    return ReLU.apply(x)


def leaky_relu(x: Operand, negative_slope: float = 0.01) -> Tensor:
    """``x`` for ``x > 0`` else ``negative_slope * x`` (torch ``leaky_relu``); at 0 the gradient
    is ``negative_slope`` (D12)."""
    raise NotImplementedError("leaky_relu: implemented in step 2/3")


def sigmoid(x: Operand) -> Tensor:
    """Logistic function computed piecewise for stability: ``1/(1+exp(-x))`` for ``x >= 0`` and
    ``exp(x)/(1+exp(x))`` otherwise (torch ``sigmoid``; D14)."""
    raise NotImplementedError("sigmoid: implemented in step 2/3")


def tanh(x: Operand) -> Tensor:
    """Hyperbolic tangent (torch ``tanh``); gradient ``g * (1 - tanh(x)**2)``."""
    raise NotImplementedError("tanh: implemented in step 2/3")


def softmax(x: Operand, axis: int = -1) -> Tensor:
    """Softmax along ``axis`` with max subtraction (torch ``softmax(dim)``). Backward is the full
    Jacobian-vector product ``s * (g - sum(g * s, axis))`` (D14)."""
    raise NotImplementedError("softmax: implemented in step 2/3")


def log_softmax(x: Operand, axis: int = -1) -> Tensor:
    """``x - logsumexp(x, axis)`` computed stably (torch ``log_softmax(dim)``). Backward
    ``g - softmax(x) * sum(g, axis)`` (D14)."""
    raise NotImplementedError("log_softmax: implemented in step 2/3")
