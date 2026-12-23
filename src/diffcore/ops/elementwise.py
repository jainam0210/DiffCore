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
        # torch's order: b * b would overflow or underflow long before the quotient does
        gb = unbroadcast(-g * ((a / b) / b), np.shape(b)) if nb else None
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
                d = b * np.power(a, b - 1)  # b - 1 is weakly typed exactly when b is (NEP 50)
                d = np.where(np.equal(b, 0), np.zeros((), d.dtype), d)
                ga = unbroadcast(g * d, np.shape(a))
            if nb:
                log_a = np.log(a)
                if isinstance(a, int | float) and not isinstance(a, np.generic):
                    log_a = float(log_a)  # keep a Python base weak: no upcast of float32
                d = out * log_a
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


class Sqrt(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        out = np.sqrt(a)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        (out,) = ctx.saved_tensors
        with np.errstate(divide="ignore", invalid="ignore"):
            return (g / (2 * out),)  # torch: grad / (2 * result); inf at 0


class Abs(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        ctx.save_for_backward(a)
        return np.abs(a)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        (a,) = ctx.saved_tensors
        # torch sgn: 1, -1, or 0 at 0 (abs'(0) = 0, D12) and also 0 at nan
        sign = np.greater(a, 0).astype(g.dtype) - np.less(a, 0).astype(g.dtype)
        return (g * sign,)


class Clip(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, lo: Any = None, hi: Any = None) -> np.ndarray:
        ctx.save_for_backward(a)
        ctx.lo, ctx.hi = lo, hi
        return np.clip(a, lo, hi)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        (a,) = ctx.saved_tensors
        # torch 2.16 clamp_backward with scalar bounds (D57): pass g on the open interval
        # (lo, hi); exactly at a bound, outside it and at nan the gradient is 0
        inside = np.ones(np.shape(a), dtype=bool)
        if ctx.lo is not None:
            inside &= np.greater(a, ctx.lo)
        if ctx.hi is not None:
            inside &= np.less(a, ctx.hi)
        return (np.where(inside, g, np.zeros((), g.dtype)),)


class ClipTensor(Function):
    """torch ``clamp.Tensor`` with two tensor bounds (D57); one-sided tensor bounds use
    :class:`Maximum` / :class:`Minimum`, which is what torch's gradients reduce to there."""

    @staticmethod
    def forward(ctx: Context, a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        ctx.save_for_backward(a, lo, hi)
        return np.minimum(np.maximum(a, lo), hi)  # nan in any operand propagates; lo > hi gives hi

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        a, lo, hi = ctx.saved_tensors
        na, nlo, nhi = ctx.needs_input_grad
        # Masks measured against torch 2.16 on a full grid of {0, 0.5, 1, nan}^3 (D57). Every
        # comparison with nan is False, so a nan input passes g to `a` and none to the bounds.
        below, above = np.less(a, lo), np.greater(a, hi)
        lo_lt_hi, lo_le_hi = np.less(lo, hi), np.less_equal(lo, hi)
        zero, half = np.zeros((), g.dtype), g / 2
        ga = glo = ghi = None
        if na:
            tie = lo_lt_hi & (np.equal(a, lo) | np.equal(a, hi))
            ga = unbroadcast(np.where(below | above, zero, np.where(tie, half, g)), np.shape(a))
        if nlo:
            tie = lo_lt_hi & np.equal(a, lo)
            glo = np.where(below & lo_le_hi, g, np.where(tie, half, zero))
            glo = unbroadcast(np.broadcast_to(glo, g.shape), np.shape(lo))
        if nhi:
            tie = lo_lt_hi & np.equal(a, hi)
            ghi = np.where(np.greater(lo, hi) | (above & lo_le_hi), g, np.where(tie, half, zero))
            ghi = unbroadcast(np.broadcast_to(ghi, g.shape), np.shape(hi))
        return ga, glo, ghi


def _tie_split(g: np.ndarray, a: Any, b: Any, loses: Any) -> np.ndarray:
    """torch's maximum/minimum rule: ``g / 2`` on ties, 0 where this side lost, ``g`` else."""
    zero = np.zeros((), g.dtype)
    return np.where(loses, zero, np.where(np.equal(a, b), g / 2, g))


class Maximum(Function):
    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> np.ndarray:
        ctx.save_for_backward(a, b)
        return np.maximum(a, b)  # nan propagates, as in torch

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        a, b = ctx.saved_tensors
        na, nb = ctx.needs_input_grad
        ga = unbroadcast(_tie_split(g, a, b, np.less(a, b)), np.shape(a)) if na else None
        gb = unbroadcast(_tie_split(g, a, b, np.greater(a, b)), np.shape(b)) if nb else None
        return ga, gb


class Minimum(Function):
    @staticmethod
    def forward(ctx: Context, a: Any, b: Any) -> np.ndarray:
        ctx.save_for_backward(a, b)
        return np.minimum(a, b)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        a, b = ctx.saved_tensors
        na, nb = ctx.needs_input_grad
        ga = unbroadcast(_tie_split(g, a, b, np.greater(a, b)), np.shape(a)) if na else None
        gb = unbroadcast(_tie_split(g, a, b, np.less(a, b)), np.shape(b)) if nb else None
        return ga, gb


class Where(Function):
    @staticmethod
    def forward(ctx: Context, cond: Any, a: Any, b: Any) -> np.ndarray:
        cond = np.asarray(cond)
        if cond.dtype != np.bool_:
            raise TypeError(f"where: condition must be a bool tensor, got dtype {cond.dtype}")
        ctx.save_for_backward(cond)
        ctx.shapes = (np.shape(a), np.shape(b))
        return np.where(cond, a, b)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        (cond,) = ctx.saved_tensors
        sa, sb = ctx.shapes
        _, na, nb = ctx.needs_input_grad
        zero = np.zeros((), g.dtype)
        ga = unbroadcast(np.where(cond, g, zero), sa) if na else None
        gb = unbroadcast(np.where(cond, zero, g), sb) if nb else None
        return None, ga, gb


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
    and not clipped (D12); ``sqrt(x < 0)`` is nan. Gradient ``g / (2 * sqrt(a))``."""
    return Sqrt.apply(a)


def abs(a: Operand) -> Tensor:
    """Elementwise absolute value (torch ``abs``) with ``abs'(0) = 0`` (D12); the gradient is
    ``g * sign(a)``, with sign 0 at 0 and at nan (torch)."""
    return Abs.apply(a)


def clip(
    a: Operand, min: float | Tensor | None = None, max: float | Tensor | None = None
) -> Tensor:
    """Clamp ``a`` into ``[min, max]`` (torch ``clamp``). Either bound may be None, but not both
    (``ValueError``, torch raises too). If ``min > max`` every element becomes ``max``.

    Gradients match torch 2.16 (D57). With scalar bounds the gradient is 1 strictly inside
    ``(min, max)`` and 0 at the bounds, outside them and at nan. Tensor (or ndarray) bounds
    broadcast (D10) and receive gradients: a value equal to a bound splits the gradient 0.5/0.5
    with it (unless ``min == max``), and nan passes the full gradient to ``a``. A single tensor
    bound is exactly :func:`maximum` / :func:`minimum`. Mixing a scalar and a tensor bound raises
    ``TypeError``, as in torch."""
    if min is None and max is None:
        raise ValueError("clip: at least one of min and max must not be None")
    from diffcore.tensor import Tensor  # runtime import: tensor.py imports this module

    lo_t, hi_t = isinstance(min, Tensor | np.ndarray), isinstance(max, Tensor | np.ndarray)
    if (lo_t and max is not None and not hi_t) or (hi_t and min is not None and not lo_t):
        raise TypeError("clip: min and max must both be Tensors or both be numbers (torch)")
    if lo_t and hi_t:
        return ClipTensor.apply(a, min, max)
    if lo_t:
        return maximum(a, min)
    if hi_t:
        return minimum(a, max)
    return Clip.apply(a, lo=min, hi=max)


def clamp(
    a: Operand, min: float | Tensor | None = None, max: float | Tensor | None = None
) -> Tensor:
    """Alias of :func:`clip` (torch name)."""
    return clip(a, min, max)


def maximum(a: Operand, b: Operand) -> Tensor:
    """Elementwise maximum of two operands with broadcasting (torch ``maximum``). Ties split the
    gradient 0.5/0.5 (D12); nan propagates and both sides then get the full gradient (torch).
    Both gradients are reduced with ``unbroadcast`` (D10)."""
    return Maximum.apply(a, b)


def minimum(a: Operand, b: Operand) -> Tensor:
    """Elementwise minimum of two operands with broadcasting (torch ``minimum``). Ties split the
    gradient 0.5/0.5 (D12); nan propagates and both sides then get the full gradient (torch).
    Both gradients are reduced with ``unbroadcast`` (D10)."""
    return Minimum.apply(a, b)


def where(condition: Operand, a: Operand, b: Operand) -> Tensor:
    """Pick ``a`` where ``condition`` is true, else ``b``, with broadcasting (torch ``where``).
    The gradient flows to the selected value branch; ``condition`` gets none (D12). The
    condition must have dtype bool (``TypeError`` otherwise, as in torch)."""
    return Where.apply(condition, a, b)
