"""Convolution and pooling layers in NCHW layout (D16, D17)."""

from __future__ import annotations

import math

import numpy as np

from diffcore import functional as F
from diffcore.nn import init
from diffcore.nn.module import Module, Parameter
from diffcore.ops.conv import _pair
from diffcore.tensor import Tensor

__all__ = ["Conv2d", "MaxPool2d", "AvgPool2d"]

IntPair = int | tuple[int, int]


class Conv2d(Module):
    """2-D convolution with weight ``(out, in, kh, kw)`` and torch's default init (torch
    ``nn.Conv2d``). ``dilation`` and ``groups`` other than 1 raise ``ValueError`` (D16).

    Init, as torch: ``kaiming_uniform_(weight, a=sqrt(5))``, which is ``U(-b, b)`` with
    ``b = 1/sqrt(fan_in)`` and ``fan_in = in * kh * kw``; the bias is ``U(-b, b)`` with the same
    ``b``. Parameters are float32 (D5). ``kernel_size``, ``stride`` and ``padding`` are stored as
    ``(h, w)`` pairs. Zero padding only (torch ``padding_mode='zeros'``); string padding such as
    ``'same'`` raises ``TypeError``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: IntPair,
        stride: IntPair = 1,
        padding: IntPair = 0,
        bias: bool = True,
        dilation: IntPair = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if _pair("dilation", "Conv2d", dilation) != (1, 1):
            raise ValueError(f"Conv2d: dilation is not supported (D16), got {dilation!r}")
        if groups != 1:
            raise ValueError(f"Conv2d: groups is not supported (D16), got {groups!r}")
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"Conv2d: channel counts must be positive, got ({in_channels}, {out_channels})"
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair("kernel_size", "Conv2d", kernel_size)
        self.stride = _pair("stride", "Conv2d", stride)
        self.padding = _pair("padding", "Conv2d", padding)
        if min(self.kernel_size) < 1 or min(self.stride) < 1 or min(self.padding) < 0:
            raise ValueError(
                f"Conv2d: kernel_size and stride must be positive and padding non-negative, got "
                f"kernel_size={kernel_size!r}, stride={stride!r}, padding={padding!r}"
            )
        shape = (out_channels, in_channels, *self.kernel_size)
        self.weight = Parameter(np.empty(shape, dtype=np.float32))
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            bound = 1.0 / math.sqrt(in_channels * self.kernel_size[0] * self.kernel_size[1])
            self.bias = Parameter(np.empty(out_channels, dtype=np.float32))
            init.uniform_(self.bias, -bound, bound)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """Convolve ``x`` of shape ``(N, C, H, W)``."""
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding)

    def _extra_repr(self) -> str:
        text = (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}"
        )
        if self.padding != (0, 0):
            text += f", padding={self.padding}"
        if self.bias is None:
            text += ", bias=False"
        return text


class _Pool2d(Module):
    def __init__(self, kernel_size: IntPair, stride: IntPair | None, padding: IntPair) -> None:
        super().__init__()
        name = type(self).__name__
        k = _pair("kernel_size", name, kernel_size)
        s = k if stride is None else _pair("stride", name, stride)
        p = _pair("padding", name, padding)
        if min(k) < 1 or min(s) < 1 or min(p) < 0:
            raise ValueError(
                f"{name}: kernel_size and stride must be positive and padding non-negative, got "
                f"kernel_size={kernel_size!r}, stride={stride!r}, padding={padding!r}"
            )
        if p[0] > k[0] // 2 or p[1] > k[1] // 2:
            raise ValueError(
                f"{name}: padding should be at most half of the kernel size, got padding "
                f"{padding!r} for kernel size {kernel_size!r}"
            )
        self.kernel_size, self.stride, self.padding = k, s, p

    def _extra_repr(self) -> str:
        return f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"


class MaxPool2d(_Pool2d):
    """Max pooling; ``stride`` defaults to ``kernel_size`` (torch ``nn.MaxPool2d``).

    Padding is -inf and at most half the kernel size; the gradient goes to one element per window
    with torch's tie-breaking (see :func:`diffcore.functional.max_pool2d`). Arguments are stored
    as ``(h, w)`` pairs."""

    def __init__(
        self, kernel_size: IntPair, stride: IntPair | None = None, padding: IntPair = 0
    ) -> None:
        super().__init__(kernel_size, stride, padding)

    def forward(self, x: Tensor) -> Tensor:
        """Pool ``x`` of shape ``(N, C, H, W)``."""
        return F.max_pool2d(x, self.kernel_size, self.stride, self.padding)


class AvgPool2d(_Pool2d):
    """Average pooling with ``count_include_pad=True`` (torch ``nn.AvgPool2d`` default).

    ``stride`` defaults to ``kernel_size``; zero padding (at most half the kernel size) counts in
    the divisor ``kh * kw``. Arguments are stored as ``(h, w)`` pairs."""

    def __init__(
        self, kernel_size: IntPair, stride: IntPair | None = None, padding: IntPair = 0
    ) -> None:
        super().__init__(kernel_size, stride, padding)

    def forward(self, x: Tensor) -> Tensor:
        """Pool ``x`` of shape ``(N, C, H, W)``."""
        return F.avg_pool2d(x, self.kernel_size, self.stride, self.padding)
