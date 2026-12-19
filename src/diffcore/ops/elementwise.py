"""Elementwise differentiable ops: arithmetic, pow, exp, log and friends (D12).

Every binary op broadcasts like NumPy and routes each input gradient through ``unbroadcast``
(D10). Formulas follow torch's derivative definitions so float64 results agree to ~1 ulp.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from diffcore._broadcast import unbroadcast
from diffcore.autograd import Context, Function

if TYPE_CHECKING:
    from diffcore.tensor import Operand, Tensor

__all__ = [
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "pow",
    "exp",
    "log",
    "sqrt",
    "abs",
    "clip",
    "clamp",
    "maximum",
    "minimum",
    "where",
]

Grads = tuple[np.ndarray | None, ...]


def _weak(x: Any) -> Any:
    """Turn a NumPy scalar computed from a Python operand back into a Python scalar, so it
    stays weakly typed under NEP 50 and does not upcast float32 gradients."""
    return x.item() if isinstance(x, np.generic) else x


class Add(Function):
    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> np.ndarray:
        ctx.shapes = (np.shape(a), np.shape(b))
        return np.add(a, b)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        sa, sb = ctx.shapes
        na, nb = ctx.needs_input_grad
        return (unbroadcast(g, sa) if na else None, unbroadcast(g, sb) if nb else None)


class Sub(Function):
    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> np.ndarray:
        ctx.shapes = (np.shape(a), np.shape(b))
        return np.subtract(a, b)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        sa, sb = ctx.shapes
        na, nb = ctx.needs_input_grad
        return (unbroadcast(g, sa) if na else None, unbroadcast(-g, sb) if nb else None)


class Mul(Function):
    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> np.ndarray:
        ctx.save_for_backward(a, b)
        return np.multiply(a, b)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        a, b = ctx.saved_tensors
        na, nb = ctx.needs_input_grad
        ga = unbroadcast(g * b, np.shape(a)) if na else None
        gb = unbroadcast(g * a, np.shape(b)) if nb else None
        return ga, gb


class Div(Function):
    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> np.ndarray:
        ctx.save_for_backward(a, b)
        return np.true_divide(a, b)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        a, b = ctx.saved_tensors
        na, nb = ctx.needs_input_grad
        ga = unbroadcast(g / b, np.shape(a)) if na else None
        gb = unbroadcast(-g * a / (b * b), np.shape(b)) if nb else None
        return ga, gb


class Neg(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        return np.negative(a)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        return (-g,)


class Pow(Function):
    """``a ** b`` for tensor**scalar, scalar**tensor and tensor**tensor.

    Base gradient ``b * a**(b-1)``, zero where ``b == 0``; exponent gradient ``out * log(a)``,
    zero where ``a == 0 and b >= 0``. Both masks are torch's. The exponent gradient is only
    meaningful for ``a > 0`` (D12): elsewhere it is nan or -inf, reported and not clipped.
    """

    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> np.ndarray:
        out = np.power(a, b)
        ctx.save_for_backward(a, b, out)
        return out

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        a, b, out = ctx.saved_tensors
        na, nb = ctx.needs_input_grad
        ga = gb = None
        with np.errstate(divide="ignore", invalid="ignore"):
            if na:
                d = b * np.power(a, _weak(b - 1))
                d = np.where(np.equal(b, 0), np.zeros((), d.dtype), d)
                ga = unbroadcast(g * d, np.shape(a))
            if nb:
                d = out * _weak(np.log(a))
                zero_base = np.logical_and(np.equal(a, 0), np.greater_equal(b, 0))
                d = np.where(zero_base, np.zeros((), d.dtype), d)
                gb = unbroadcast(g * d, np.shape(b))
        return ga, gb


class Exp(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        out = np.exp(a)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        (out,) = ctx.saved_tensors
        return (g * out,)


class Log(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        ctx.save_for_backward(a)
        return np.log(a)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        (a,) = ctx.saved_tensors
        return (g / a,)


def add(a: Operand, b: Operand) -> Tensor:
    """Elementwise ``a + b`` with NumPy broadcasting and NumPy 2 dtype promotion (torch ``add``)."""
    return Add.apply(a, b)


def sub(a: Operand, b: Operand) -> Tensor:
    """Elementwise ``a - b`` with broadcasting (torch ``sub``)."""
    return Sub.apply(a, b)


def mul(a: Operand, b: Operand) -> Tensor:
    """Elementwise ``a * b`` with broadcasting (torch ``mul``)."""
    return Mul.apply(a, b)


def div(a: Operand, b: Operand) -> Tensor:
    """Elementwise true division ``a / b`` with broadcasting (torch ``div``).

    Integer inputs produce float64 (NumPy promotion; torch would give float32).
    """
    return Div.apply(a, b)


def neg(a: Operand) -> Tensor:
    """Elementwise ``-a`` (torch ``neg``)."""
    return Neg.apply(a)


def pow(a: Operand, b: Operand) -> Tensor:
    """Elementwise ``a ** b`` in all three forms: tensor ** scalar, scalar ** tensor and
    tensor ** tensor (torch ``pow``, including its zero masks at ``b == 0`` for the base gradient
    and at ``a == 0, b >= 0`` for the exponent gradient). The exponent gradient uses ``log(a)``
    and is only meaningful for ``a > 0`` (D12)."""
    return Pow.apply(a, b)


def exp(a: Operand) -> Tensor:
    """Elementwise ``e ** a`` (torch ``exp``). Gradient ``g * exp(a)`` reuses the output."""
    return Exp.apply(a)


def log(a: Operand) -> Tensor:
    """Elementwise natural logarithm (torch ``log``). ``log(0) = -inf`` and ``log(x < 0) = nan``
    are returned as is, never clipped (D14); the gradient is ``g / a``."""
    return Log.apply(a)


def sqrt(a: Operand) -> Tensor:
    """Elementwise square root (torch ``sqrt``). ``sqrt(0)`` has an infinite gradient, reported
    and not clipped (D12)."""
    raise NotImplementedError("sqrt: implemented in step 2/3")


def abs(a: Operand) -> Tensor:
    """Elementwise absolute value (torch ``abs``) with ``abs'(0) = 0`` (D12)."""
    raise NotImplementedError("abs: implemented in step 2/3")


def clip(a: Operand, min: float | None = None, max: float | None = None) -> Tensor:
    """Clamp ``a`` into ``[min, max]`` (torch ``clamp``). The gradient is 1 on the closed interval
    and 0 outside (D12). Either bound may be None."""
    raise NotImplementedError("clip: implemented in step 2/3")


def clamp(a: Operand, min: float | None = None, max: float | None = None) -> Tensor:
    """Alias of :func:`clip` (torch name)."""
    raise NotImplementedError("clamp: implemented in step 2/3")


def maximum(a: Operand, b: Operand) -> Tensor:
    """Elementwise maximum of two operands with broadcasting (torch ``maximum``). Ties split the
    gradient 0.5/0.5 (D12)."""
    raise NotImplementedError("maximum: implemented in step 2/3")


def minimum(a: Operand, b: Operand) -> Tensor:
    """Elementwise minimum of two operands with broadcasting (torch ``minimum``). Ties split the
    gradient 0.5/0.5 (D12)."""
    raise NotImplementedError("minimum: implemented in step 2/3")


def where(condition: Operand, a: Operand, b: Operand) -> Tensor:
    """Pick ``a`` where ``condition`` is true, else ``b``, with broadcasting (torch ``where``).
    The gradient flows to the selected value branch; ``condition`` gets none (D12)."""
    raise NotImplementedError("where: implemented in step 2/3")
