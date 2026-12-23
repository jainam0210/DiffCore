"""Stateless neural-network functions, imported as ``from diffcore import functional as F``.

Every layer in ``diffcore.nn`` has a functional form here (D16). Axis arguments are named
``axis`` (D35), where torch's functional API says ``dim``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from diffcore import random as _random
from diffcore.autograd import Context, Function, is_grad_enabled
from diffcore.ops import activation as _act
from diffcore.ops import conv as _conv
from diffcore.ops import elementwise as _ew
from diffcore.ops import linalg as _linalg
from diffcore.ops import reduce as _reduce
from diffcore.ops import shape as _shape
from diffcore.tensor import Tensor, _axis_not_dim

if TYPE_CHECKING:
    from diffcore.tensor import Axis

__all__ = [
    "relu",
    "leaky_relu",
    "sigmoid",
    "tanh",
    "softmax",
    "log_softmax",
    "logsumexp",
    "dropout",
    "linear",
    "conv2d",
    "max_pool2d",
    "avg_pool2d",
    "flatten",
    "batch_norm",
    "layer_norm",
    "mse_loss",
    "l1_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "cross_entropy",
    "nll_loss",
]

conv2d = _conv.conv2d
max_pool2d = _conv.max_pool2d
avg_pool2d = _conv.avg_pool2d


def relu(x: Tensor) -> Tensor:
    """``max(x, 0)`` elementwise with ``relu'(0) = 0`` (torch ``F.relu``)."""
    return _act.relu(x)


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    """``x`` if ``x > 0`` else ``negative_slope * x``; gradient at 0 is ``negative_slope``
    (torch ``F.leaky_relu``, D12)."""
    return _act.leaky_relu(x, negative_slope)


def sigmoid(x: Tensor) -> Tensor:
    """Numerically stable logistic sigmoid (torch ``F.sigmoid``, D14)."""
    return _act.sigmoid(x)


def tanh(x: Tensor) -> Tensor:
    """Hyperbolic tangent (torch ``F.tanh``)."""
    return _act.tanh(x)


@_axis_not_dim
def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Stable softmax along ``axis`` (torch ``F.softmax(dim)``, D14)."""
    return _act.softmax(x, axis)


@_axis_not_dim
def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Stable log-softmax along ``axis`` (torch ``F.log_softmax(dim)``, D14)."""
    return _act.log_softmax(x, axis)


@_axis_not_dim
def logsumexp(x: Tensor, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Stable ``log(sum(exp(x)))`` (torch ``logsumexp``, D14)."""
    return _reduce.logsumexp(x, axis, keepdims)


def dropout(
    x: Tensor, p: float = 0.5, training: bool = True, generator: np.random.Generator | None = None
) -> Tensor:
    """Inverted dropout (torch ``F.dropout``): in training, zero each element with probability
    ``p`` and scale survivors by ``1/(1-p)``; identity when ``training`` is False. ``p=0`` is the
    identity and ``p=1`` gives zeros. The mask comes from D21's generator or ``generator``.
    The result is ``x * mask / (1 - p)`` with a constant mask, so the gradient is
    ``g * mask / (1 - p)``. ``p`` outside ``[0, 1]`` raises ``ValueError``."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    if not training or p == 0.0:
        return x
    if p == 1.0:
        return _ew.mul(x, 0.0)
    gen = _random.get_generator() if generator is None else generator
    data = _array(x)
    keep = gen.random(data.shape) >= p
    return _ew.mul(x, keep.astype(data.dtype) / (1.0 - p))


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """``x @ weight.T + bias`` with ``weight`` of shape ``(out, in)`` (torch ``F.linear``).
    ``x`` may have any number of leading batch dims (matmul broadcasting); the bias gradient is
    reduced by ``unbroadcast`` (D10). ``x`` whose last dim is not ``in`` raises ``ValueError``."""
    xs, ws = _array(x).shape, _array(weight).shape
    if len(ws) == 2 and (not xs or xs[-1] != ws[1]):  # matmul would name the transposed weight
        raise ValueError(
            f"linear: expected input of shape (..., {ws[1]}) for weight shape {ws}, got shape {xs}"
        )
    out = _linalg.matmul(x, _shape.transpose(weight))
    return out if bias is None else _ew.add(out, bias)


def flatten(x: Tensor, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    """Merge dims ``start_dim..end_dim`` (torch ``flatten``); see :func:`diffcore.flatten`."""
    return _shape.flatten(x, start_dim, end_dim)


def batch_norm(
    x: Tensor,
    running_mean: np.ndarray | None,
    running_var: np.ndarray | None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    """Batch normalisation of ``(N, C)`` input (torch ``F.batch_norm``). In training it uses the
    biased batch variance and updates the running stats in place, running_var with the unbiased
    variance; otherwise it uses the running stats (D16).

    ``out = (x - mean) / sqrt(var + eps) * weight + bias``, composed from differentiable
    primitives (mean, two-pass var, sub, add, sqrt, div, mul), so its gradient comes from those
    ops. In training, ``mean`` and ``var`` are the batch mean and biased variance over axis 0 and
    each running stat that is not None is updated in place, outside the graph:
    ``r = (1 - momentum) * r + momentum * stat``, with the unbiased variance
    ``var * N / (N - 1)`` for ``running_var``. Training with ``N == 1`` raises ``ValueError``
    (torch). In evaluation both running stats are required (``ValueError`` otherwise) and enter as
    constants. ``weight`` and ``bias`` have shape ``(C,)`` and are optional. Only 2-D input is
    supported. The running stats must be ndarrays; an update into a float32 buffer is rounded
    to float32."""
    name = "batch_norm"
    xd = _array(x)
    if xd.ndim != 2:
        raise ValueError(f"{name}: expected 2-D input (N, C), got shape {xd.shape}")
    if xd.dtype.kind != "f":
        raise TypeError(f"{name}: input must have a floating dtype, got {xd.dtype}")
    c = xd.shape[1]
    for what, value in (("running_mean", running_mean), ("running_var", running_var)):
        if value is not None and (not isinstance(value, np.ndarray) or value.shape != (c,)):
            raise ValueError(
                f"{name}: {what} must be an ndarray of shape ({c},), got "
                f"{getattr(value, 'shape', type(value).__name__)}"
            )
    _check_affine(name, weight, bias, (c,))
    if training:
        n = xd.shape[0]
        if n <= 1:
            raise ValueError(
                f"{name}: expected more than 1 value per channel when training, got input "
                f"shape {xd.shape}"
            )
        mean: Any = _reduce.mean(x, axis=0)
        var: Any = _reduce.var(x, axis=0, correction=0)
        if running_mean is not None:
            running_mean[...] = (1 - momentum) * running_mean + momentum * mean.data
        if running_var is not None:
            running_var[...] = (1 - momentum) * running_var + momentum * (var.data * n / (n - 1))
    else:
        if running_mean is None or running_var is None:
            raise ValueError(
                f"{name}: running_mean and running_var must be given when training=False"
            )
        mean, var = running_mean, running_var
    out = _ew.div(_ew.sub(x, mean), _ew.sqrt(_ew.add(var, eps)))
    return _affine(out, weight, bias)


def layer_norm(
    x: Tensor,
    normalized_shape: int | tuple[int, ...],
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    """Normalise over the trailing ``normalized_shape`` dims with the biased variance, then apply
    the optional affine ``weight``/``bias`` (torch ``F.layer_norm``).

    ``out = (x - mean) / sqrt(var + eps) * weight + bias`` with ``mean`` and ``var`` taken over
    the last ``len(normalized_shape)`` axes (keepdims), composed from differentiable primitives.
    ``normalized_shape`` (an int or a tuple) must equal the trailing shape of ``x`` and
    ``weight``/``bias``, when given, must have exactly that shape; otherwise ``ValueError``."""
    name = "layer_norm"
    shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    xd = _array(x)
    if xd.dtype.kind != "f":
        raise TypeError(f"{name}: input must have a floating dtype, got {xd.dtype}")
    k = len(shape)
    if k == 0 or xd.ndim < k or xd.shape[xd.ndim - k :] != shape:
        raise ValueError(
            f"{name}: normalized_shape {shape} must be non-empty and equal the trailing dims of "
            f"the input shape {xd.shape}"
        )
    _check_affine(name, weight, bias, shape)
    axes = tuple(range(-k, 0))
    mean = _reduce.mean(x, axis=axes, keepdims=True)
    var = _reduce.var(x, axis=axes, correction=0, keepdims=True)
    out = _ew.div(_ew.sub(x, mean), _ew.sqrt(_ew.add(var, eps)))
    return _affine(out, weight, bias)


def _check_affine(name: str, weight: Any, bias: Any, shape: tuple[int, ...]) -> None:
    for what, value in (("weight", weight), ("bias", bias)):
        if value is not None and _array(value).shape != shape:
            raise ValueError(f"{name}: {what} must have shape {shape}, got {_array(value).shape}")


def _affine(out: Tensor, weight: Tensor | None, bias: Tensor | None) -> Tensor:
    if weight is not None:
        out = _ew.mul(out, weight)
    if bias is not None:
        out = _ew.add(out, bias)
    return out


# --------------------------------------------------------------------------- losses (D19)
_REDUCTIONS = ("mean", "sum", "none")
# torch's floor on p(1-p) in the binary_cross_entropy gradient. torch stores 1e-12 as a float32
# constant, so its value is float32(1e-12) = 9.99999996e-13 even in float64 arithmetic; using the
# same value keeps float64 gradients at p in {0, 1} identical to torch's.
_EPSILON = float(np.float32(1e-12))


def _array(x: Any) -> np.ndarray:
    return x.data if isinstance(x, Tensor) else np.asarray(x)


def _check_reduction(name: str, reduction: str) -> None:
    if reduction not in _REDUCTIONS:
        raise ValueError(f"{name}: reduction must be one of {_REDUCTIONS}, got {reduction!r}")


def _check_same_shape(name: str, input: Any, target: Any) -> None:
    a, b = np.shape(_array(input)), np.shape(_array(target))
    if a != b:
        raise ValueError(f"{name}: input shape {a} and target shape {b} must be equal")


def _shapes(input: Any, target: Any) -> str:
    """D19: every input/target validation error names both shapes."""
    return f"(input shape {np.shape(_array(input))}, target shape {np.shape(_array(target))})"


def _check_float(name: str, what: str, input: Any, target: Any) -> None:
    dt = _array(input if what == "input" else target).dtype
    if dt.kind != "f":
        raise ValueError(
            f"{name}: {what} must have a floating dtype, got {dt} {_shapes(input, target)}"
        )


def _constant(name: str, what: str, x: Any, dtype: np.dtype[Any]) -> np.ndarray | None:
    """A per-class weight or pos_weight: no gradient flows to it, so asking for one raises
    instead of silently dropping it (torch raises too)."""
    if x is None:
        return None
    if isinstance(x, Tensor) and x.requires_grad and is_grad_enabled():
        raise NotImplementedError(
            f"{name}: {what} is not differentiable; pass a tensor with requires_grad=False"
        )
    return _array(x).astype(dtype, copy=False)


def _reduce_loss(loss: Tensor, reduction: str, divisor: float | None = None) -> Tensor:
    if reduction == "none":
        return loss
    if reduction == "sum":
        return _reduce.sum(loss)
    if divisor is None:
        return _reduce.mean(loss)
    return _ew.div(_reduce.sum(loss), divisor)


class BinaryCrossEntropy(Function):
    """Elementwise ``-(y * max(log p, -100) + (1 - y) * max(log(1 - p), -100))`` (torch). The
    input gradient is torch's ``g * (p - y) / max(p * (1 - p), 1e-12)``; the target gradient is
    ``g * (log(1 - p) - log(p))`` without clamping, as in torch."""

    @staticmethod
    def forward(ctx: Context, p: np.ndarray, y: np.ndarray) -> np.ndarray:
        p, y = np.asarray(p), np.asarray(y)
        with np.errstate(divide="ignore"):
            log_p = np.maximum(np.log(p), -100)
            log_1mp = np.maximum(np.log1p(-p), -100)
        ctx.save_for_backward(p, y)
        return (y - 1) * log_1mp - y * log_p

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        p, y = ctx.saved_tensors
        np_, ny = ctx.needs_input_grad
        gp = gy = None
        if np_:
            gp = g * (p - y) / np.maximum((1 - p) * p, _EPSILON)
        if ny:
            with np.errstate(divide="ignore", invalid="ignore"):
                gy = g * (np.log1p(-p) - np.log(p))
        return gp, gy


class BinaryCrossEntropyWithLogits(Function):
    """Elementwise ``(1 - y) x + (1 + (pw - 1) y) softplus(-x)`` with
    ``softplus(-x) = log1p(exp(-|x|)) + max(-x, 0)`` (D14); without ``pos_weight`` this is
    ``max(x, 0) - x y + log1p(exp(-|x|))``. Gradients: input ``g (lw sigmoid(x) - pw y)`` with
    ``lw = 1 + (pw - 1) y`` (``g (sigmoid(x) - y)`` without pos_weight); target
    ``g ((pw - 1) softplus(-x) - x)``."""

    @staticmethod
    def forward(ctx: Context, x: np.ndarray, y: np.ndarray, pos_weight: Any = None):
        x, y = np.asarray(x), np.asarray(y)
        z = np.exp(-np.abs(x))
        softplus_neg = np.log1p(z) + np.maximum(-x, 0)
        if pos_weight is None:
            log_weight: Any = 1
        else:
            log_weight = (pos_weight - 1) * y + 1
        # A copy, because a keyword argument is invisible to Function.apply (R3); saved here and
        # not as an attribute, so that free() releases it.
        pw = None if pos_weight is None else pos_weight.copy()
        ctx.save_for_backward(x, y, z, softplus_neg, pw)
        return (1 - y) * x + log_weight * softplus_neg

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        x, y, z, softplus_neg, pw = ctx.saved_tensors
        nx, ny = ctx.needs_input_grad
        gx = gy = None
        if nx:
            sig = np.where(x >= 0, 1 / (1 + z), z / (1 + z))  # piecewise sigmoid (D14)
            if pw is None:
                gx = g * (sig - y)
            else:
                gx = g * (((pw - 1) * y + 1) * sig - pw * y)
        if ny:
            gy = g * -x if pw is None else g * ((pw - 1) * softplus_neg - x)
        return gx, gy


class CrossEntropy(Function):
    """Fused log_softmax + NLL on ``(N, C)`` logits with int targets (D14): per-sample loss
    ``-w[t] * log_softmax(x)[i, t]``; gradient ``(softmax(x) - onehot(t)) * w[t] * g``."""

    @staticmethod
    def forward(ctx: Context, x: np.ndarray, target: Any = None, weight: Any = None):
        x = np.asarray(x)
        z = x - np.max(x, axis=1, keepdims=True)
        with np.errstate(divide="ignore"):
            lsm = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        rows = np.arange(x.shape[0])
        w_t = np.ones(x.shape[0], x.dtype) if weight is None else weight[target]
        ctx.save_for_backward(lsm, target.copy(), w_t)  # the caller may reuse its target array
        return -w_t * lsm[rows, target]

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        lsm, target, w_t = ctx.saved_tensors
        grad = np.exp(lsm)
        grad[np.arange(lsm.shape[0]), target] -= 1
        return (grad * (w_t * g)[:, np.newaxis],)


class NLLLoss(Function):
    """Per-sample ``-w[t] * x[i, t]`` on ``(N, C)`` log-probabilities; the gradient scatters
    ``-w[t] * g`` into the target positions."""

    @staticmethod
    def forward(ctx: Context, x: np.ndarray, target: Any = None, weight: Any = None):
        x = np.asarray(x)
        w_t = np.ones(x.shape[0], x.dtype) if weight is None else weight[target]
        ctx.shape, ctx.dtype = x.shape, x.dtype
        ctx.save_for_backward(target.copy(), w_t)  # the caller may reuse its target array
        return -w_t * x[np.arange(x.shape[0]), target]

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        target, w_t = ctx.saved_tensors
        grad = np.zeros(ctx.shape, ctx.dtype)
        grad[np.arange(ctx.shape[0]), target] = -w_t * g
        return (grad,)


def _class_targets(name: str, input: Any, target: Any) -> np.ndarray:
    """Validate ``(N, C)`` input and int ``(N,)`` targets in ``[0, C)``. A wrong target gets one
    message that names both valid forms, since the caller may have meant either (D68)."""
    x, t = _array(input), _array(target)
    if x.ndim != 2:
        raise ValueError(f"{name}: input must have shape (N, C) {_shapes(x, t)}")
    _check_float(name, "input", x, t)
    is_int = t.dtype.kind in "iu"
    if not is_int or t.shape != (x.shape[0],):
        got = f"shape {t.shape}" if is_int else str(t.dtype)
        what = "" if t.dtype.kind == "f" else "a floating tensor of "
        where = "" if name == "cross_entropy" else f" to cross_entropy ({name} takes only indices)"
        raise ValueError(
            f"{name}: class-index targets must be an integer tensor of shape ({x.shape[0]},) "
            f"(got {got}); for probability targets pass {what}shape {x.shape}{where} "
            f"{_shapes(x, t)}"
        )
    if t.size and (t.min() < 0 or t.max() >= x.shape[1]):
        bad = t[(t < 0) | (t >= x.shape[1])][0]
        raise IndexError(f"{name}: target {bad} is out of bounds for {x.shape[1]} classes")
    return t


def _class_weight(name: str, weight: Any, input: Any) -> np.ndarray | None:
    x = _array(input)
    w = _constant(name, "weight", weight, x.dtype)
    if w is not None and w.shape != (x.shape[1],):
        raise ValueError(f"{name}: weight must have shape ({x.shape[1]},), got {w.shape}")
    return w


def mse_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    """Squared error ``(input - target)**2`` reduced by ``'mean' | 'sum' | 'none'`` (torch
    ``F.mse_loss``). Shape mismatches raise ``ValueError`` naming both shapes (D19). Built
    from differentiable ops, so a target that requires grad also receives a gradient."""
    _check_reduction("mse_loss", reduction)
    _check_same_shape("mse_loss", input, target)
    _check_float("mse_loss", "target", input, target)
    diff = _ew.sub(input, target)
    return _reduce_loss(_ew.mul(diff, diff), reduction)


def l1_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    """Absolute error ``|input - target|`` with gradient 0 at zero error (torch ``F.l1_loss``,
    D19). Built from differentiable ops (``abs'(0) = 0``)."""
    _check_reduction("l1_loss", reduction)
    _check_same_shape("l1_loss", input, target)
    _check_float("l1_loss", "target", input, target)
    return _reduce_loss(_ew.abs(_ew.sub(input, target)), reduction)


def binary_cross_entropy(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    """BCE on probabilities; each log term is clamped at -100 (torch ``F.binary_cross_entropy``,
    D14, D19). Inputs and targets outside ``[0, 1]`` (or nan) raise ``ValueError``, as torch
    raises. The gradient follows torch: ``(p - y) / max(p (1 - p), 1e-12)``."""
    _check_reduction("binary_cross_entropy", reduction)
    _check_same_shape("binary_cross_entropy", input, target)
    _check_float("binary_cross_entropy", "input", input, target)
    _check_float("binary_cross_entropy", "target", input, target)
    p = _array(input)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError(
            "binary_cross_entropy: all elements of input should be between 0 and 1 "
            "(probabilities); for raw logits use binary_cross_entropy_with_logits"
        )
    y = _array(target)
    if not np.all((y >= 0) & (y <= 1)):  # also catches nan
        raise ValueError("binary_cross_entropy: all elements of target should be between 0 and 1")
    return _reduce_loss(BinaryCrossEntropy.apply(input, target), reduction)


def binary_cross_entropy_with_logits(
    input: Tensor,
    target: Tensor,
    reduction: str = "mean",
    pos_weight: Tensor | None = None,
) -> Tensor:
    """BCE on logits computed as ``max(x,0) - x*y + log1p(exp(-|x|))``, with optional
    ``pos_weight`` (torch ``F.binary_cross_entropy_with_logits``, D14, D19). ``pos_weight``
    broadcasts against the input (typically shape ``(C,)``) and, as in torch, receives no
    gradient: passing one that requires grad raises ``NotImplementedError``."""
    name = "binary_cross_entropy_with_logits"
    _check_reduction(name, reduction)
    _check_same_shape(name, input, target)
    _check_float(name, "input", input, target)
    _check_float(name, "target", input, target)
    x = _array(input)
    pw = _constant(name, "pos_weight", pos_weight, x.dtype)
    if pw is not None:
        try:
            fits = np.broadcast_shapes(pw.shape, x.shape) == x.shape
        except ValueError:
            fits = False
        if not fits:
            raise ValueError(f"{name}: pos_weight shape {pw.shape} does not broadcast to {x.shape}")
    return _reduce_loss(BinaryCrossEntropyWithLogits.apply(input, target, pos_weight=pw), reduction)


def cross_entropy(
    input: Tensor,
    target: Tensor,
    weight: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Fused log_softmax + NLL on logits ``(N, C)``. Targets are int class indices ``(N,)`` or
    float probabilities ``(N, C)``, with optional class ``weight``. Mean-reduction gradient
    ``(softmax - onehot) / N`` (torch ``F.cross_entropy`` without ignore_index or label
    smoothing; D14, D19). With index targets and ``weight``, ``'mean'`` divides by
    ``sum(weight[target])``; with probability targets it divides by ``N`` (both torch). Only
    ``(N, C)`` input is supported. ``weight`` receives no gradient (requesting one raises).
    Any other target dtype or shape raises ``ValueError`` naming both valid forms (D68); targets
    out of range raise ``IndexError``."""
    name = "cross_entropy"
    _check_reduction(name, reduction)
    x, t = _array(input), _array(target)
    if t.dtype.kind == "f" and x.ndim == 2 and t.shape == x.shape:  # probabilities, e.g. one-hot
        _check_float(name, "input", input, target)
        w = _class_weight(name, weight, input)
        terms = _ew.mul(target, _act.log_softmax(input, axis=1))
        if w is not None:
            terms = _ew.mul(terms, w)
        return _reduce_loss(_ew.neg(_reduce.sum(terms, axis=1)), reduction)
    t = _class_targets(name, input, target)
    w = _class_weight(name, weight, input)
    loss = CrossEntropy.apply(input, target=t, weight=w)
    divisor = None if w is None else float(np.sum(w[t]))
    return _reduce_loss(loss, reduction, divisor)


def nll_loss(
    input: Tensor,
    target: Tensor,
    weight: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Negative log-likelihood of log-probabilities ``(N, C)`` at int targets ``(N,)``; targets
    out of range raise ``IndexError`` (torch ``F.nll_loss``, D19). With ``weight``, ``'mean'``
    divides by ``sum(weight[target])`` (torch); ``weight`` receives no gradient."""
    _check_reduction("nll_loss", reduction)
    t = _class_targets("nll_loss", input, target)
    w = _class_weight("nll_loss", weight, input)
    loss = NLLLoss.apply(input, target=t, weight=w)
    divisor = None if w is None else float(np.sum(w[t]))
    return _reduce_loss(loss, reduction, divisor)
