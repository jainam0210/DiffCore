"""Convolution and pooling ops in NCHW layout via im2col (D17)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from diffcore.tensor import Tensor

__all__ = ["conv2d", "max_pool2d", "avg_pool2d"]

IntPair = int | tuple[int, int]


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
    kh*kw kernel offsets only (D17)."""
    raise NotImplementedError("conv2d: implemented in step 2/3")


def max_pool2d(
    x: Tensor, kernel_size: IntPair, stride: IntPair | None = None, padding: IntPair = 0
) -> Tensor:
    """Max over each window (torch ``max_pool2d``; stride defaults to ``kernel_size``, padding
    with -inf). The gradient goes to one argmax per window (D12)."""
    raise NotImplementedError("max_pool2d: implemented in step 2/3")


def avg_pool2d(
    x: Tensor, kernel_size: IntPair, stride: IntPair | None = None, padding: IntPair = 0
) -> Tensor:
    """Mean over each window with ``count_include_pad=True`` (torch ``avg_pool2d`` default)."""
    raise NotImplementedError("avg_pool2d: implemented in step 2/3")
