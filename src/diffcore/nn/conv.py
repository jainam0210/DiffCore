"""Convolution and pooling layers in NCHW layout (D16, D17)."""

from __future__ import annotations

from diffcore.nn.module import Module
from diffcore.tensor import Tensor

__all__ = ["Conv2d", "MaxPool2d", "AvgPool2d"]

IntPair = int | tuple[int, int]


class Conv2d(Module):
    """2-D convolution with weight ``(out, in, kh, kw)`` and torch's default init (torch
    ``nn.Conv2d``). ``dilation`` and ``groups`` other than 1 raise ``ValueError`` (D16)."""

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
        raise NotImplementedError("Conv2d: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Convolve ``x`` of shape ``(N, C, H, W)``."""
        raise NotImplementedError("Conv2d.forward: implemented in step 2/3")


class MaxPool2d(Module):
    """Max pooling; ``stride`` defaults to ``kernel_size`` (torch ``nn.MaxPool2d``)."""

    def __init__(
        self, kernel_size: IntPair, stride: IntPair | None = None, padding: IntPair = 0
    ) -> None:
        raise NotImplementedError("MaxPool2d: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Pool ``x`` of shape ``(N, C, H, W)``."""
        raise NotImplementedError("MaxPool2d.forward: implemented in step 2/3")


class AvgPool2d(Module):
    """Average pooling with ``count_include_pad=True`` (torch ``nn.AvgPool2d`` default)."""

    def __init__(
        self, kernel_size: IntPair, stride: IntPair | None = None, padding: IntPair = 0
    ) -> None:
        raise NotImplementedError("AvgPool2d: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Pool ``x`` of shape ``(N, C, H, W)``."""
        raise NotImplementedError("AvgPool2d.forward: implemented in step 2/3")
