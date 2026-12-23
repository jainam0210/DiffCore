"""Convolution and pooling ops in NCHW layout via im2col (D17).

All three ops share one pattern:

* **Forward.** Pad the input, then take ``sliding_window_view`` over H and W and keep every
  ``stride``-th window. The result is a read-only strided **view** of shape
  ``(N, C, Ho, Wo, kh, kw)`` (the im2col "columns"); building it copies nothing. conv2d contracts it
  with the weight in one ``tensordot``, and the pools reduce over its last two axes.
* **Backward (col2im).** The input gradient is assembled in a zero padded buffer with one Python
  iteration per kernel offset ``(i, j)``, ``kh * kw`` iterations in total. Each iteration is a
  single vectorised strided add over the whole batch: offset ``(i, j)`` of every window lands on
  ``padded[:, :, i::stride_h, j::stride_w]``. There is no per-pixel or per-window Python loop.
  Overlapping windows (stride < kernel) accumulate correctly because the adds are sums.

Memory: ``tensordot`` (and max_pool2d's argmax) materialise the columns, so the input is
expanded about ``kh * kw / (stride_h * stride_w)`` times during forward and again while backward
computes the weight gradient (see the memory note in docs/OPS.md).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from diffcore.autograd import Context, Function

if TYPE_CHECKING:
    from diffcore.tensor import Tensor

__all__ = ["conv2d", "max_pool2d", "avg_pool2d"]

IntPair = int | tuple[int, int]
Grads = tuple[np.ndarray | None, ...]


# --------------------------------------------------------------------------- helpers
def _array(x: Any) -> np.ndarray:
    from diffcore.tensor import Tensor

    return x.data if isinstance(x, Tensor) else np.asarray(x)


def _pair(name: str, op: str, value: Any) -> tuple[int, int]:
    """An int or a pair of ints as ``(h, w)``. Bools and floats raise ``TypeError``."""

    def is_int(v: Any) -> bool:
        return isinstance(v, int | np.integer) and not isinstance(v, bool | np.bool_)

    if is_int(value):
        return int(value), int(value)
    if isinstance(value, tuple | list) and len(value) == 2 and all(is_int(v) for v in value):
        return int(value[0]), int(value[1])
    raise TypeError(f"{op}: {name} must be an int or a pair of ints, got {value!r}")


def _check_input(op: str, x: np.ndarray) -> None:
    if x.ndim != 4:
        raise ValueError(f"{op}: expected 4-D input (N, C, H, W), got shape {x.shape}")
    if x.dtype.kind != "f":
        raise TypeError(f"{op}: input must have a floating dtype, got {x.dtype}")


def _output_size(
    op: str, x_shape: tuple[int, ...], kernel: tuple[int, int], stride: tuple[int, int], padding
) -> tuple[int, int]:
    if min(kernel) < 1:
        raise ValueError(f"{op}: kernel size must be positive, got {kernel}")
    if min(stride) < 1:
        raise ValueError(f"{op}: stride must be positive, got {stride}")
    if min(padding) < 0:
        raise ValueError(f"{op}: padding must be non-negative, got {padding}")
    hp, wp = x_shape[2] + 2 * padding[0], x_shape[3] + 2 * padding[1]
    if hp < kernel[0] or wp < kernel[1]:
        raise ValueError(
            f"{op}: kernel size {kernel} is larger than the padded input size ({hp}, {wp}) "
            f"(input shape {x_shape}, padding {padding})"
        )
    return (hp - kernel[0]) // stride[0] + 1, (wp - kernel[1]) // stride[1] + 1


def _pad(x: np.ndarray, padding: tuple[int, int], value: float = 0.0) -> np.ndarray:
    ph, pw = padding
    if ph == 0 and pw == 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=value)


def _windows(xp: np.ndarray, kernel: tuple[int, int], stride: tuple[int, int]) -> np.ndarray:
    """im2col as a read-only strided view of ``xp``: shape ``(N, C, Ho, Wo, kh, kw)``, no copy."""
    view = sliding_window_view(xp, kernel, axis=(2, 3))
    return view[:, :, :: stride[0], :: stride[1]]


def _col2im(
    piece: Callable[[int, int], np.ndarray],
    padded_shape: tuple[int, ...],
    dtype: np.dtype[Any],
    kernel: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    out_hw: tuple[int, int],
) -> np.ndarray:
    """Sum window gradients back onto the input grid (the adjoint of :func:`_windows`).

    ``piece(i, j)`` returns the gradient arriving at kernel offset ``(i, j)`` of every window,
    shape ``(N, C, Ho, Wo)``. One vectorised strided add per offset: ``kh * kw`` Python iterations
    (D17). The padding border is cropped off at the end.
    """
    (kh, kw), (sh, sw), (ph, pw), (ho, wo) = kernel, stride, padding, out_hw
    grad = np.zeros(padded_shape, dtype=dtype)
    for i in range(kh):
        for j in range(kw):
            grad[:, :, i : i + sh * (ho - 1) + 1 : sh, j : j + sw * (wo - 1) + 1 : sw] += piece(
                i, j
            )
    if ph == 0 and pw == 0:
        return grad
    return np.ascontiguousarray(grad[:, :, ph : padded_shape[2] - ph, pw : padded_shape[3] - pw])


# --------------------------------------------------------------------------- Functions
class Conv2d(Function):
    """Fused 2-D cross-correlation (D17).

    Forward: ``out[n, o, y, x] = sum_{c,i,j} cols[n, c, y, x, i, j] * w[o, c, i, j] + b[o]`` as one
    ``tensordot`` over ``(c, i, j)``, with ``cols`` the strided im2col view of the padded input.
    Backward: ``gw = tensordot(g, cols)`` over ``(n, y, x)``; ``gb = sum(g)`` over ``(n, y, x)``;
    ``gx`` is col2im of ``tensordot(w, g)`` over ``o``, one strided add per kernel offset.
    """

    @staticmethod
    def forward(
        ctx: Context,
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray | None = None,
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        kernel = (w.shape[2], w.shape[3])
        xp = _pad(x, padding)
        cols = _windows(xp, kernel, stride)  # (N, C, Ho, Wo, kh, kw) view of xp
        out = np.tensordot(cols, w, axes=([1, 4, 5], [1, 2, 3]))  # (N, Ho, Wo, O)
        out = out.transpose(0, 3, 1, 2)
        if b is not None:
            out = out + b[:, np.newaxis, np.newaxis]
        ctx.save_for_backward(cols, w)
        ctx.padded_shape, ctx.stride, ctx.padding = xp.shape, stride, padding
        ctx.has_bias = b is not None
        return np.ascontiguousarray(out)

    @staticmethod
    def _input_gradient(ctx: Context, w: np.ndarray, g: np.ndarray) -> np.ndarray:
        """col2im of ``w`` times ``g``. A separate function so that ``gcols``, about ``kh * kw``
        times the input, is released before backward expands the windows for ``gw``."""
        # gcols[n, c, i, j, y, x] = sum_o w[o, c, i, j] * g[n, o, y, x]
        gcols = np.tensordot(w, g, axes=([0], [1])).transpose(3, 0, 1, 2, 4, 5)
        return _col2im(
            lambda i, j: gcols[:, :, i, j],
            ctx.padded_shape,
            gcols.dtype,
            (w.shape[2], w.shape[3]),
            ctx.stride,
            ctx.padding,
            g.shape[2:],
        )

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        cols, w = ctx.saved_tensors
        nx, nw, nb = ctx.needs_input_grad
        gw = gb = None
        gx = Conv2d._input_gradient(ctx, w, g) if nx else None
        if nw:
            gw = np.tensordot(g, cols, axes=([0, 2, 3], [0, 2, 3]))  # (O, C, kh, kw)
        if nb and ctx.has_bias:
            gb = g.sum(axis=(0, 2, 3))
        return gx, gw, gb


class MaxPool2d(Function):
    """Max over each window; the gradient goes to **one** element per window (D12), chosen as
    torch 2.16 does: the first maximum in row-major window order; if the window holds a nan, the
    last nan; if every in-bounds element is -inf, the first in-bounds element. Padding is -inf and
    is never chosen. Overlapping windows that pick the same element add their gradients."""

    @staticmethod
    def forward(
        ctx: Context,
        x: np.ndarray,
        kernel: tuple[int, int] = (1, 1),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        kh, kw = kernel
        xp = _pad(x, padding, -np.inf)
        win = _windows(xp, kernel, stride)
        flat = win.reshape(*win.shape[:4], kh * kw)  # materialised columns
        idx = np.argmax(flat, axis=-1)  # first maximum; a nan counts as the maximum
        isnan = np.isnan(flat)
        if isnan.any():  # torch keeps the last nan of a window
            last_nan = kh * kw - 1 - np.argmax(isnan[..., ::-1], axis=-1)
            idx = np.where(isnan.any(axis=-1), last_nan, idx)
        out = np.take_along_axis(flat, idx[..., np.newaxis], axis=-1)[..., 0]
        if padding != (0, 0) and np.any(out == -np.inf):
            # Every in-bounds value is -inf, so argmax may have picked padding; torch picks the
            # first in-bounds element of the window.
            inside = _windows(_pad(np.ones((1, 1, *x.shape[2:]), bool), padding), kernel, stride)
            first_inside = np.argmax(inside.reshape(*inside.shape[:4], kh * kw), axis=-1)
            idx = np.where(out == -np.inf, first_inside, idx)
        ctx.save_for_backward(idx)
        ctx.padded_shape, ctx.kernel, ctx.stride, ctx.padding = xp.shape, kernel, stride, padding
        return out

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        (idx,) = ctx.saved_tensors
        kw = ctx.kernel[1]
        gx = _col2im(
            lambda i, j: np.where(idx == i * kw + j, g, 0),
            ctx.padded_shape,
            g.dtype,
            ctx.kernel,
            ctx.stride,
            ctx.padding,
            g.shape[2:],
        )
        return (gx,)


class AvgPool2d(Function):
    """Mean over each window with zero padding counted in the divisor, ``sum / (kh * kw)``
    (torch ``count_include_pad=True``). Backward: every element of a window gets ``g / (kh*kw)``,
    scattered by col2im."""

    @staticmethod
    def forward(
        ctx: Context,
        x: np.ndarray,
        kernel: tuple[int, int] = (1, 1),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        xp = _pad(x, padding)
        win = _windows(xp, kernel, stride)
        ctx.padded_shape, ctx.kernel, ctx.stride, ctx.padding = xp.shape, kernel, stride, padding
        return win.sum(axis=(4, 5)) / (kernel[0] * kernel[1])

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        share = g / (ctx.kernel[0] * ctx.kernel[1])
        gx = _col2im(
            lambda i, j: share,
            ctx.padded_shape,
            g.dtype,
            ctx.kernel,
            ctx.stride,
            ctx.padding,
            g.shape[2:],
        )
        return (gx,)


# --------------------------------------------------------------------------- public functions
def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: IntPair = 1,
    padding: IntPair = 0,
) -> Tensor:
    """2-D cross-correlation of ``x`` ``(N, C, H, W)`` with ``weight`` ``(O, C, kh, kw)`` plus
    optional ``bias`` ``(O,)`` (torch ``conv2d`` without dilation or groups). One fused Function:
    im2col via ``sliding_window_view``, contraction with ``tensordot``; col2im loops over the
    kh*kw kernel offsets only (D17).

    ``stride`` and ``padding`` are an int or an ``(h, w)`` pair; padding is zeros. The output has
    shape ``(N, O, (H + 2 ph - kh) // sh + 1, (W + 2 pw - kw) // sw + 1)``. Only 4-D floating
    input is accepted; wrong ranks, channel or bias mismatches and a kernel larger than the padded
    input raise ``ValueError``, non-integer stride/padding and integer input raise ``TypeError``.
    """
    s = _pair("stride", "conv2d", stride)
    p = _pair("padding", "conv2d", padding)
    xd, wd = _array(x), _array(weight)
    _check_input("conv2d", xd)
    if wd.ndim != 4:
        raise ValueError(f"conv2d: expected 4-D weight (O, C, kh, kw), got shape {wd.shape}")
    if wd.dtype.kind != "f":
        raise TypeError(f"conv2d: weight must have a floating dtype, got {wd.dtype}")
    if wd.shape[1] != xd.shape[1]:
        raise ValueError(
            f"conv2d: input has {xd.shape[1]} channels but weight shape {wd.shape} expects "
            f"{wd.shape[1]} (input shape {xd.shape})"
        )
    if bias is not None and _array(bias).shape != (wd.shape[0],):
        raise ValueError(f"conv2d: bias must have shape ({wd.shape[0]},), got {_array(bias).shape}")
    _output_size("conv2d", xd.shape, (wd.shape[2], wd.shape[3]), s, p)
    return Conv2d.apply(x, weight, bias, stride=s, padding=p)


def _pool_args(
    op: str, x: Any, kernel_size: Any, stride: Any, padding: Any
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    k = _pair("kernel_size", op, kernel_size)
    s = k if stride is None else _pair("stride", op, stride)
    p = _pair("padding", op, padding)
    xd = _array(x)
    _check_input(op, xd)
    _output_size(op, xd.shape, k, s, p)
    if p[0] > k[0] // 2 or p[1] > k[1] // 2:
        raise ValueError(
            f"{op}: padding should be at most half of the kernel size, got padding {p} for "
            f"kernel size {k} (torch raises too)"
        )
    return k, s, p


def max_pool2d(
    x: Tensor, kernel_size: IntPair, stride: IntPair | None = None, padding: IntPair = 0
) -> Tensor:
    """Max over each window (torch ``max_pool2d``; stride defaults to ``kernel_size``, padding
    with -inf). The gradient goes to one argmax per window (D12).

    Tie-breaking matches torch: the first maximum in row-major window order, the last nan if the
    window contains one (the output is then nan), and the first in-bounds element when all of
    them are -inf. ``padding`` must be at most half the kernel size (``ValueError``, as torch).
    No dilation, ``ceil_mode`` or ``return_indices``."""
    k, s, p = _pool_args("max_pool2d", x, kernel_size, stride, padding)
    return MaxPool2d.apply(x, kernel=k, stride=s, padding=p)


def avg_pool2d(
    x: Tensor, kernel_size: IntPair, stride: IntPair | None = None, padding: IntPair = 0
) -> Tensor:
    """Mean over each window with ``count_include_pad=True`` (torch ``avg_pool2d`` default).

    Zero padding counts in the divisor, so every window divides by ``kh * kw``. ``stride``
    defaults to ``kernel_size``; ``padding`` must be at most half the kernel size (``ValueError``,
    as torch). No ``ceil_mode`` or ``divisor_override``."""
    k, s, p = _pool_args("avg_pool2d", x, kernel_size, stride, padding)
    return AvgPool2d.apply(x, kernel=k, stride=s, padding=p)
