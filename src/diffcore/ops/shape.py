"""Shape ops: reshape, transpose, swapaxes, flatten, squeeze, unsqueeze, broadcast_to, cat,
stack, split, and the identity ``clone`` (D12)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.array_utils import normalize_axis_tuple

from diffcore.autograd import Context, Function

if TYPE_CHECKING:
    from collections.abc import Sequence

    from diffcore.tensor import Axis, Operand, Tensor

__all__ = [
    "reshape",
    "transpose",
    "swapaxes",
    "flatten",
    "squeeze",
    "unsqueeze",
    "broadcast_to",
    "cat",
    "concatenate",
    "stack",
    "split",
]

Grads = tuple[np.ndarray | None, ...]


class Reshape(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        ctx.shape = np.shape(a)
        return np.reshape(a, shape)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        return (np.reshape(g, ctx.shape),)


class Transpose(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, axes: tuple[int, ...] | None) -> np.ndarray:
        a = np.asarray(a)
        if axes is None:
            axes = tuple(reversed(range(a.ndim)))
        elif len(axes) != a.ndim:
            raise ValueError(f"transpose: axes {axes} do not match a tensor with {a.ndim} dims")
        ctx.axes = normalize_axis_tuple(axes, a.ndim)
        return np.transpose(a, ctx.axes)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        return (np.transpose(g, np.argsort(ctx.axes)),)


class Clone(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        return np.array(a, copy=True)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        return (g,)


def clone(x: Tensor) -> Tensor:
    """Differentiable copy (used by ``Tensor.clone``)."""
    return Clone.apply(x)


def reshape(x: Operand, shape: int | tuple[int, ...]) -> Tensor:
    """Give ``x`` a new shape with the same number of elements; one entry may be -1 (torch
    ``reshape``). The gradient is reshaped back to the input's shape."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    return Reshape.apply(x, shape=shape)


def transpose(x: Operand, axes: Sequence[int] | None = None) -> Tensor:
    """Permute axes with NumPy semantics: ``axes=None`` reverses them, otherwise ``axes`` is a
    full permutation (torch ``permute``; torch's two-axis ``transpose`` is :func:`swapaxes`).
    The gradient applies the inverse permutation."""
    return Transpose.apply(x, axes=None if axes is None else tuple(axes))


def swapaxes(x: Operand, axis1: int, axis2: int) -> Tensor:
    """Exchange two axes (torch ``transpose(dim0, dim1)`` / ``swapaxes``)."""
    raise NotImplementedError("swapaxes: implemented in step 2/3")


def flatten(x: Operand, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    """Merge dimensions ``start_dim`` through ``end_dim`` (inclusive) into one (torch
    ``flatten``)."""
    raise NotImplementedError("flatten: implemented in step 2/3")


def squeeze(x: Operand, axis: Axis = None) -> Tensor:
    """Remove size-1 axes, all of them when ``axis`` is None (torch ``squeeze``)."""
    raise NotImplementedError("squeeze: implemented in step 2/3")


def unsqueeze(x: Operand, axis: int) -> Tensor:
    """Insert a size-1 axis at position ``axis`` (torch ``unsqueeze``)."""
    raise NotImplementedError("unsqueeze: implemented in step 2/3")


def broadcast_to(x: Operand, shape: tuple[int, ...]) -> Tensor:
    """Broadcast ``x`` to ``shape`` (torch ``expand`` / ``broadcast_to``); the gradient is
    reduced back with ``unbroadcast`` (D10)."""
    raise NotImplementedError("broadcast_to: implemented in step 2/3")


def cat(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Join tensors along an existing ``axis`` (torch ``cat``); the gradient is split back."""
    raise NotImplementedError("cat: implemented in step 2/3")


def concatenate(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Alias of :func:`cat` (NumPy name)."""
    raise NotImplementedError("concatenate: implemented in step 2/3")


def stack(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Join same-shaped tensors along a new ``axis`` (torch ``stack``)."""
    raise NotImplementedError("stack: implemented in step 2/3")


def split(x: Operand, split_size_or_sections: int | list[int], axis: int = 0) -> list[Tensor]:
    """Split into chunks of ``split_size`` (last may be smaller) or of the listed sizes along
    ``axis`` (torch ``split``). Each chunk is a differentiable view."""
    raise NotImplementedError("split: implemented in step 2/3")
