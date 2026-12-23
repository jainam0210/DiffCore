"""Shape ops: reshape, transpose, swapaxes, flatten, squeeze, unsqueeze, broadcast_to, cat,
stack, split, and the identity ``clone`` (D12)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.array_utils import normalize_axis_index, normalize_axis_tuple

from diffcore._broadcast import unbroadcast
from diffcore.autograd import Context, Function
from diffcore.ops import index as _index
from diffcore.tensor import Tensor, _axis_not_dim

if TYPE_CHECKING:
    from collections.abc import Sequence

    from diffcore.tensor import Axis, Operand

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


class BroadcastTo(Function):
    @staticmethod
    def forward(ctx: Context, a: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        ctx.shape = np.shape(a)
        return np.broadcast_to(a, shape)  # read-only view, like torch's expand

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        return (unbroadcast(g, ctx.shape),)


class Cat(Function):
    @staticmethod
    def forward(ctx: Context, *arrays: np.ndarray, axis: int = 0) -> np.ndarray:
        arrays = tuple(np.asarray(a) for a in arrays)
        if not arrays:
            raise ValueError("cat: expected a non-empty sequence of tensors")
        if any(a.ndim == 0 for a in arrays):
            raise ValueError("cat: zero-dimensional tensors cannot be concatenated")
        ctx.axis = normalize_axis_index(axis, arrays[0].ndim)
        ctx.save_for_backward(np.cumsum([a.shape[ctx.axis] for a in arrays])[:-1])
        return np.concatenate(arrays, axis=ctx.axis)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        (offsets,) = ctx.saved_tensors
        return tuple(np.split(g, offsets, axis=ctx.axis))


class Stack(Function):
    @staticmethod
    def forward(ctx: Context, *arrays: np.ndarray, axis: int = 0) -> np.ndarray:
        if not arrays:
            raise ValueError("stack: expected a non-empty sequence of tensors")
        shapes = {np.shape(a) for a in arrays}
        if len(shapes) != 1:
            raise ValueError(f"stack: all tensors must have the same shape, got {sorted(shapes)}")
        ctx.axis = normalize_axis_index(axis, np.ndim(arrays[0]) + 1)
        return np.stack(arrays, axis=ctx.axis)

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> Grads:
        return tuple(np.moveaxis(g, ctx.axis, 0))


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


def _ndim(x: Operand) -> int:
    return x.ndim if isinstance(x, Tensor) else np.ndim(x)


def _shape_of(x: Operand) -> tuple[int, ...]:
    return x.shape if isinstance(x, Tensor) else np.shape(x)


def swapaxes(x: Operand, axis1: int, axis2: int) -> Tensor:
    """Exchange two axes (torch ``transpose(dim0, dim1)`` / ``swapaxes``). Implemented as a
    :func:`transpose` with the matching permutation, so the gradient swaps them back."""
    ndim = _ndim(x)
    a1, a2 = normalize_axis_index(axis1, ndim), normalize_axis_index(axis2, ndim)
    perm = list(range(ndim))
    perm[a1], perm[a2] = perm[a2], perm[a1]
    return Transpose.apply(x, axes=tuple(perm))


def flatten(x: Operand, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    """Merge dimensions ``start_dim`` through ``end_dim`` (inclusive) into one (torch
    ``flatten``). A 0-d tensor becomes shape ``(1,)``, as in torch. Implemented as a reshape."""
    shape = _shape_of(x)
    if len(shape) == 0:
        return Reshape.apply(x, shape=(1,))
    start = normalize_axis_index(start_dim, len(shape))
    end = normalize_axis_index(end_dim, len(shape))
    if start > end:
        raise ValueError(f"flatten: start_dim {start_dim} comes after end_dim {end_dim}")
    merged = math.prod(shape[start : end + 1])
    return Reshape.apply(x, shape=shape[:start] + (merged,) + shape[end + 1 :])


@_axis_not_dim
def squeeze(x: Operand, axis: Axis = None) -> Tensor:
    """Remove size-1 axes, all of them when ``axis`` is None (torch ``squeeze``). As in torch,
    and unlike NumPy, a listed axis whose size is not 1 is left alone instead of raising."""
    shape = _shape_of(x)
    if axis is None:
        drop = {i for i, n in enumerate(shape) if n == 1}
    else:
        drop = {i for i in normalize_axis_tuple(axis, len(shape)) if shape[i] == 1}
    return Reshape.apply(x, shape=tuple(n for i, n in enumerate(shape) if i not in drop))


@_axis_not_dim
def unsqueeze(x: Operand, axis: int) -> Tensor:
    """Insert a size-1 axis at position ``axis`` in ``[-ndim-1, ndim]`` (torch ``unsqueeze``)."""
    shape = _shape_of(x)
    pos = normalize_axis_index(axis, len(shape) + 1)
    return Reshape.apply(x, shape=shape[:pos] + (1,) + shape[pos:])


def broadcast_to(x: Operand, shape: tuple[int, ...]) -> Tensor:
    """Broadcast ``x`` to ``shape`` (torch ``expand`` / ``broadcast_to``); the gradient is
    reduced back with ``unbroadcast`` (D10). The result's data is a read-only NumPy view, as
    torch's ``expand`` is a view. Unlike torch's ``expand``, -1 entries are not accepted."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    return BroadcastTo.apply(x, shape=shape)


@_axis_not_dim
def cat(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Join tensors along an existing ``axis`` (torch ``cat``); the gradient is split back."""
    return Cat.apply(*tensors, axis=axis)


@_axis_not_dim
def concatenate(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Alias of :func:`cat` (NumPy name)."""
    return Cat.apply(*tensors, axis=axis)


@_axis_not_dim
def stack(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Join same-shaped tensors along a new ``axis`` (torch ``stack``)."""
    return Stack.apply(*tensors, axis=axis)


@_axis_not_dim
def split(x: Operand, split_size_or_sections: int | list[int], axis: int = 0) -> list[Tensor]:
    """Split into chunks of ``split_size`` (last may be smaller) or of the listed sizes along
    ``axis`` (torch ``split``). Each chunk is a differentiable slice (one getitem node each);
    a list of sizes must sum to the length of ``axis``."""
    shape = _shape_of(x)
    if len(shape) == 0:
        raise ValueError("split: cannot split a zero-dimensional tensor")
    ax = normalize_axis_index(axis, len(shape))
    n = shape[ax]
    if isinstance(split_size_or_sections, int):
        size = split_size_or_sections
        if size <= 0:
            raise ValueError(f"split: split_size must be positive, got {size}")
        sizes = [size] * (n // size) + ([n % size] if n % size else [])
        sizes = sizes or [0]
    else:
        sizes = [int(s) for s in split_size_or_sections]
        if sum(sizes) != n or any(s < 0 for s in sizes):
            raise ValueError(
                f"split: sections {sizes} must be non-negative and sum to {n} (axis {axis})"
            )
    chunks = []
    start = 0
    for size in sizes:
        index = (slice(None),) * ax + (slice(start, start + size),)
        chunks.append(_index.getitem(x, index))
        start += size
    return chunks
