"""The Tensor class, its constructors and its Python operator protocol (D4-D7).

A Tensor wraps one ``np.ndarray`` (``.data``) and, when it was produced by a differentiable op
while grad mode was on, a reference to the graph node that produced it (``._ctx``, a
:class:`diffcore.autograd.Function`). Gradients are NumPy arrays stored in ``.grad``.
"""

from __future__ import annotations

import functools
import operator
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar

import numpy as np

if TYPE_CHECKING:
    from diffcore.autograd import Function

    Operand: TypeAlias = "Tensor | np.ndarray | float | int | bool"
    Axis: TypeAlias = "int | tuple[int, ...] | None"
    DTypeLike: TypeAlias = "np.dtype[Any] | type | str | None"
    ShapeLike: TypeAlias = "int | tuple[int, ...] | list[int]"

__all__ = [
    "Tensor",
    "tensor",
    "zeros",
    "ones",
    "full",
    "zeros_like",
    "ones_like",
    "arange",
    "eye",
    "rand",
    "randn",
    "randint",
    "from_numpy",
]

_Fn = TypeVar("_Fn", bound=Callable[..., Any])


def _axis_not_dim(func: _Fn) -> _Fn:
    """Decorator for every public function and method with an ``axis`` parameter: passing torch's
    ``dim=`` raises a ``TypeError`` that names ``axis=`` (D35, D70). The signature is unchanged."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if "dim" in kwargs:
            raise TypeError(
                f"{func.__name__}() takes axis=, not dim= (DiffCore follows NumPy naming)"
            )
        return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


# Canonical supported dtypes, keyed by (kind, itemsize) so that equivalent dtypes such as
# 'q' and 'l' (both int64 on Linux) map onto one canonical object (D5).
_CANONICAL: dict[tuple[str, int], np.dtype[Any]] = {
    ("f", 4): np.dtype(np.float32),
    ("f", 8): np.dtype(np.float64),
    ("i", 4): np.dtype(np.int32),
    ("i", 8): np.dtype(np.int64),
    ("b", 1): np.dtype(np.bool_),
}
_SUPPORTED = frozenset(_CANONICAL.values())
_SUPPORTED_NAMES = "float32, float64, int32, int64, bool"


def _canonical_dtype(dtype: Any) -> np.dtype[Any]:
    """Return the canonical supported dtype for ``dtype`` or raise ``TypeError`` (D39)."""
    dt = np.dtype(dtype)
    canonical = _CANONICAL.get((dt.kind, dt.itemsize))
    if canonical is None:
        raise TypeError(f"unsupported dtype {dt}; DiffCore supports {_SUPPORTED_NAMES}")
    return canonical


def _check_array(arr: np.ndarray) -> np.ndarray:
    """Validate an array's dtype: float16 becomes float32 with a warning, other unsupported
    dtypes raise. Returns ``arr`` itself (no copy) when its dtype is already canonical."""
    if arr.dtype in _SUPPORTED:  # non-native byte orders are not equal to the native dtypes
        return arr
    if arr.dtype == np.float16:
        warnings.warn("float16 is not supported; converting to float32", stacklevel=3)
        return arr.astype(np.float32)
    return arr.astype(_canonical_dtype(arr.dtype))


def _int_cast(arr: np.ndarray, dtype: DTypeLike) -> np.ndarray:
    """``arr`` (integers) as a fresh array of integer ``dtype``. Raises ``OverflowError`` when a
    value does not fit, where ``astype`` would wrap a large id into a negative one (D86)."""
    dt = np.dtype(dtype)
    if arr.size:
        info = np.iinfo(dt)
        low, high = int(arr.min()), int(arr.max())
        if low < info.min or high > info.max:
            bad = high if high > info.max else low
            raise OverflowError(f"integer {bad} does not fit in {dt} ({info.min} to {info.max})")
    return arr.astype(dt)


def _is_int_data(data: Any) -> bool:
    """Whether nested Python data holds only integers."""
    return all(
        isinstance(v, int | np.integer) and not isinstance(v, bool)
        for v in np.array(data, dtype=object).flat
    )


def _to_array(data: Any, dtype: DTypeLike) -> np.ndarray:
    """Convert constructor input to a fresh ndarray following the D5 dtype rules. Integers that do
    not fit the resulting integer dtype raise ``OverflowError`` (D86)."""
    if dtype is not None:
        dtype = _canonical_dtype(dtype)
    if isinstance(data, Tensor):
        data = data.data
    if isinstance(data, np.ndarray | np.generic):
        if dtype is not None and dtype.kind == "i" and data.dtype.kind in "iu":
            return _int_cast(np.asarray(data), dtype)
        return _check_array(np.array(data, dtype=dtype, copy=True))
    if dtype is not None:
        return np.array(data, dtype=dtype)  # NumPy raises OverflowError for Python ints
    arr = np.array(data)
    if arr.dtype.kind == "f":  # Python floats default to float32 (torch default)
        # NumPy turns a list mixing ints >= 2**63 with negative ones into floats
        if arr.size and np.max(np.abs(arr)) >= 2.0**63 and _is_int_data(data):
            raise OverflowError("integers in the data do not fit in int64")
        arr = arr.astype(np.float32)
    elif arr.dtype.kind in "iu":  # Python ints become int64
        arr = _int_cast(arr, np.int64)
    return _check_array(arr)


def _shape(shape: tuple[Any, ...]) -> tuple[int, ...]:
    """Accept ``f(2, 3)`` and ``f((2, 3))`` shape spellings."""
    if len(shape) == 1 and isinstance(shape[0], tuple | list):
        shape = tuple(shape[0])
    return tuple(operator.index(s) for s in shape)


def _float_dtype(dtype: DTypeLike) -> np.dtype[Any]:
    dt = np.dtype(np.float32) if dtype is None else _canonical_dtype(dtype)
    return dt


class _VersionCounter:
    """Counts the writes to one piece of storage. Tensors that share memory share one counter."""

    __slots__ = ("value",)

    def __init__(self, value: int = 0) -> None:
        self.value = value


class Tensor:
    """An n-dimensional array that can record the operations applied to it.

    ``Tensor(data, dtype=None, requires_grad=False, *, name=None)`` copies ``data`` into a new
    ndarray, exactly like :func:`tensor`. Python floats default to float32 and Python ints to
    int64; NumPy arrays keep their dtype (D5). Only floating tensors may require grad. ``grad``
    is a NumPy array, not a Tensor: unlike PyTorch, higher-order differentiation is not supported
    (D4).
    ``name`` is a free label shown by ``repr`` and ``dc.viz`` (D73); it is not copied to results.
    """

    __slots__ = (
        "_data",
        "_counter",
        "_requires_grad",
        "grad",
        "_ctx",
        "name",
        "_retains_grad",
        "__weakref__",
    )
    __array_priority__ = 1000  # ndarray (op) Tensor dispatches to the Tensor's reflected method

    _data: np.ndarray
    _counter: _VersionCounter
    grad: np.ndarray | None
    _ctx: Function | None
    name: str | None

    def __init__(
        self,
        data: Any,
        dtype: DTypeLike = None,
        requires_grad: bool = False,
        *,
        name: str | None = None,
    ) -> None:
        if name is not None and not isinstance(name, str):
            raise TypeError(f"name must be a str or None, got {type(name).__name__}")
        self._data = _to_array(data, dtype)
        self._counter = _VersionCounter()
        self.grad = None
        self._ctx = None
        self.name = name
        self._retains_grad = False
        self._requires_grad = False
        self.requires_grad = requires_grad

    @classmethod
    def _make(
        cls,
        data: np.ndarray,
        requires_grad: bool = False,
        ctx: Function | None = None,
        counter: _VersionCounter | None = None,
    ) -> Tensor:
        """Internal constructor: wrap ``data`` without copying or validation. ``counter`` is the
        version counter of the tensor whose memory ``data`` shares, if any."""
        t = object.__new__(Tensor)
        t._data = data
        t._counter = _VersionCounter() if counter is None else counter
        t.grad = None
        t._ctx = ctx
        t.name = None
        t._retains_grad = False
        t._requires_grad = requires_grad
        return t

    # ----------------------------------------------------------------- attributes
    @property
    def data(self) -> np.ndarray:
        """The ndarray holding the values. Assigning to it (``t.data = arr`` or
        ``t.data -= step``) writes outside the graph and bumps the tensor's version, so a graph
        that saved the old values refuses to run backward (D81). Writing through the array itself
        (``t.data[0] = 1``) cannot be seen: do it only when no recorded graph still needs ``t``.
        """
        return self._data

    @data.setter
    def data(self, value: np.ndarray) -> None:
        if isinstance(value, Tensor):
            raise TypeError("Tensor.data must be an ndarray, got a Tensor; assign its .data")
        value = _check_array(np.asarray(value))
        if value is self._data or np.may_share_memory(value, self._data):
            self._counter.value += 1  # an in-place write: every tensor on this storage changed
        else:  # new storage: tensors that shared the old one keep their counter
            self._counter = _VersionCounter(self._counter.value + 1)
        self._data = value

    @property
    def _version(self) -> int:
        """How many framework writes this tensor's storage has seen (torch ``_version``)."""
        return self._counter.value

    def _bump_version(self) -> None:
        """Report an in-place write made through the raw array, as in ``t.data[...] = x``. Every
        framework function that writes that way must call this (D81)."""
        self._counter.value += 1

    @property
    def requires_grad(self) -> bool:
        """Whether gradients flow to this tensor. Settable on leaves; floating dtypes only."""
        return self._requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        value = bool(value)
        if value and self.data.dtype.kind != "f":
            raise TypeError(
                f"only floating tensors can require gradients, got dtype {self.data.dtype}"
            )
        if self._ctx is not None and not value:
            raise RuntimeError(
                "requires_grad can only be changed on leaf tensors; use detach() instead"
            )
        self._requires_grad = value

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape tuple of ``data``."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return self.data.ndim

    @property
    def dtype(self) -> np.dtype[Any]:
        """The NumPy dtype of ``data``."""
        return self.data.dtype

    @property
    def size(self) -> int:
        """Total number of elements (torch ``numel()``)."""
        return self.data.size

    @property
    def is_leaf(self) -> bool:
        """True when the tensor was not produced by a recorded op (``_ctx is None``)."""
        return self._ctx is None

    @property
    def T(self) -> Tensor:
        """All axes reversed, NumPy semantics (torch ``permute(*reversed(dims))``)."""
        return _shape_ops.transpose(self)

    # ----------------------------------------------------------------- conversions
    def numpy(self) -> np.ndarray:
        """Return a copy of the data as an ndarray (torch shares memory; DiffCore copies, D4)."""
        return self.data.copy()

    def item(self) -> float | int | bool:
        """Return the single element as a Python scalar; raises ``ValueError`` otherwise."""
        if self.data.size != 1:
            raise ValueError(
                f"only one-element tensors can be converted to Python scalars, got shape "
                f"{self.data.shape}"
            )
        return self.data.item()

    def detach(self) -> Tensor:
        """Return a new leaf that shares ``data`` and records no graph (torch ``detach``)."""
        return Tensor._make(self._data, counter=self._counter)

    def clone(self) -> Tensor:
        """Return a differentiable copy: new data, gradient flows back unchanged (torch)."""
        return _shape_ops.clone(self)

    def retain_grad(self) -> None:
        """Keep ``.grad`` on this non-leaf tensor during backward (torch ``retain_grad``).

        No-op on leaves. Raises ``RuntimeError`` if the tensor does not require grad.
        """
        if not self._requires_grad:
            raise RuntimeError("cannot retain_grad on a tensor that does not require grad")
        if self._ctx is not None:
            self._retains_grad = True

    def backward(
        self, gradient: Tensor | np.ndarray | None = None, retain_graph: bool = False
    ) -> None:
        """Backpropagate from this tensor, accumulating into leaf ``.grad`` (D9, torch).

        A one-element output defaults ``gradient`` to ones; any other output needs a floating
        ``gradient`` of exactly its shape. Without ``retain_graph=True`` the graph's saved arrays
        are freed and a second backward through it raises ``RuntimeError``.
        """
        _autograd.backward(self, gradient, retain_graph)

    # ----------------------------------------------------------------- protocol
    def __repr__(self) -> str:
        body = np.array2string(self.data, separator=", ", prefix="tensor(")
        parts = [f"tensor({body}", f"dtype={self.data.dtype}"]
        if self._requires_grad:
            parts.append("requires_grad=True")
        if self._ctx is not None:
            parts.append(f"grad_fn=<{self._ctx.name}>")
        if self.name is not None:
            parts.append(f"name={self.name!r}")
        return ", ".join(parts) + ")"

    __hash__ = object.__hash__  # identity hash although __eq__ is elementwise (D7)

    def __len__(self) -> int:
        if self.data.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self.data.shape[0]

    def __bool__(self) -> bool:
        if self.data.size != 1:
            raise ValueError(
                f"the truth value of a tensor with {self.data.size} elements is ambiguous"
            )
        return bool(self.data)

    def __add__(self, other: Operand) -> Tensor:
        return _ew.add(self, other)

    def __radd__(self, other: Operand) -> Tensor:
        return _ew.add(other, self)

    def __sub__(self, other: Operand) -> Tensor:
        return _ew.sub(self, other)

    def __rsub__(self, other: Operand) -> Tensor:
        return _ew.sub(other, self)

    def __mul__(self, other: Operand) -> Tensor:
        return _ew.mul(self, other)

    def __rmul__(self, other: Operand) -> Tensor:
        return _ew.mul(other, self)

    def __truediv__(self, other: Operand) -> Tensor:
        return _ew.div(self, other)

    def __rtruediv__(self, other: Operand) -> Tensor:
        return _ew.div(other, self)

    def __pow__(self, other: Operand) -> Tensor:
        return _ew.pow(self, other)

    def __rpow__(self, other: Operand) -> Tensor:
        return _ew.pow(other, self)

    def __matmul__(self, other: Operand) -> Tensor:
        return _linalg.matmul(self, other)

    def __rmatmul__(self, other: Operand) -> Tensor:
        return _linalg.matmul(other, self)

    def __neg__(self) -> Tensor:
        return _ew.neg(self)

    def __getitem__(self, index: Any) -> Tensor:
        return _index.getitem(self, index)

    # Comparisons return bool tensors and never record a graph (D5, D7).
    def _compare(self, other: Operand, op: Callable[[Any, Any], Any]) -> Tensor:
        o = other.data if isinstance(other, Tensor) else other
        return Tensor._make(np.asarray(op(self.data, o)))

    def __lt__(self, other: Operand) -> Tensor:
        return self._compare(other, operator.lt)

    def __le__(self, other: Operand) -> Tensor:
        return self._compare(other, operator.le)

    def __gt__(self, other: Operand) -> Tensor:
        return self._compare(other, operator.gt)

    def __ge__(self, other: Operand) -> Tensor:
        return self._compare(other, operator.ge)

    def __eq__(self, other: object) -> Tensor:  # type: ignore[override]
        return self._compare(other, operator.eq)  # type: ignore[arg-type]

    def __ne__(self, other: object) -> Tensor:  # type: ignore[override]
        return self._compare(other, operator.ne)  # type: ignore[arg-type]

    # Augmented assignment (D13, D38): never in place. Raises when the tensor requires grad;
    # otherwise rebinds the name to a new, out-of-place result.
    def _no_inplace(self, symbol: str) -> None:
        if self._requires_grad:
            raise RuntimeError(
                f"in-place '{symbol}' on a tensor that requires grad is not supported; "
                f"write x = x {symbol[:-1]} y instead"
            )

    def __iadd__(self, other: Operand) -> Tensor:
        self._no_inplace("+=")
        return self + other

    def __isub__(self, other: Operand) -> Tensor:
        self._no_inplace("-=")
        return self - other

    def __imul__(self, other: Operand) -> Tensor:
        self._no_inplace("*=")
        return self * other

    def __itruediv__(self, other: Operand) -> Tensor:
        self._no_inplace("/=")
        return self / other

    def __ipow__(self, other: Operand) -> Tensor:
        self._no_inplace("**=")
        return self**other

    def __imatmul__(self, other: Operand) -> Tensor:
        self._no_inplace("@=")
        return self @ other

    # ----------------------------------------------------------------- op methods
    def pow(self, exponent: Operand) -> Tensor:
        """``self ** exponent``; see :func:`diffcore.pow`."""
        return _ew.pow(self, exponent)

    def exp(self) -> Tensor:
        """Elementwise e**x; see :func:`diffcore.exp`."""
        return _ew.exp(self)

    def log(self) -> Tensor:
        """Elementwise natural log; see :func:`diffcore.log`."""
        return _ew.log(self)

    def sqrt(self) -> Tensor:
        """Elementwise square root; see :func:`diffcore.sqrt`."""
        return _ew.sqrt(self)

    def abs(self) -> Tensor:
        """Elementwise absolute value; see :func:`diffcore.abs`."""
        return _ew.abs(self)

    def clip(self, min: float | Tensor | None = None, max: float | Tensor | None = None) -> Tensor:
        """Clamp values into ``[min, max]``; see :func:`diffcore.clip`."""
        return _ew.clip(self, min, max)

    def clamp(self, min: float | Tensor | None = None, max: float | Tensor | None = None) -> Tensor:
        """Alias of :meth:`clip` (torch name)."""
        return _ew.clamp(self, min, max)

    def maximum(self, other: Operand) -> Tensor:
        """Elementwise maximum with broadcasting; see :func:`diffcore.maximum`."""
        return _ew.maximum(self, other)

    def minimum(self, other: Operand) -> Tensor:
        """Elementwise minimum with broadcasting; see :func:`diffcore.minimum`."""
        return _ew.minimum(self, other)

    @_axis_not_dim
    def sum(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """Sum over ``axis`` (all axes when None); see :func:`diffcore.sum`."""
        return _reduce.sum(self, axis, keepdims)

    @_axis_not_dim
    def mean(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """Arithmetic mean over ``axis``; see :func:`diffcore.mean`."""
        return _reduce.mean(self, axis, keepdims)

    @_axis_not_dim
    def max(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """Maximum over ``axis`` (torch ``amax``); see :func:`diffcore.max`."""
        return _reduce.max(self, axis, keepdims)

    @_axis_not_dim
    def min(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """Minimum over ``axis`` (torch ``amin``); see :func:`diffcore.min`."""
        return _reduce.min(self, axis, keepdims)

    @_axis_not_dim
    def var(self, axis: Axis = None, correction: int = 1, keepdims: bool = False) -> Tensor:
        """Variance with Bessel ``correction``; see :func:`diffcore.var`."""
        return _reduce.var(self, axis, correction, keepdims)

    @_axis_not_dim
    def std(self, axis: Axis = None, correction: int = 1, keepdims: bool = False) -> Tensor:
        """Standard deviation with Bessel ``correction``; see :func:`diffcore.std`."""
        return _reduce.std(self, axis, correction, keepdims)

    @_axis_not_dim
    def logsumexp(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """Stable log(sum(exp(x))) over ``axis``; see :func:`diffcore.logsumexp`."""
        return _reduce.logsumexp(self, axis, keepdims)

    @_axis_not_dim
    def argmax(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        """Index of the maximum (int64, no graph); see :func:`diffcore.argmax`."""
        return _reduce.argmax(self, axis, keepdims)

    @_axis_not_dim
    def argmin(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        """Index of the minimum (int64, no graph); see :func:`diffcore.argmin`."""
        return _reduce.argmin(self, axis, keepdims)

    def matmul(self, other: Operand) -> Tensor:
        """Matrix product ``self @ other``; see :func:`diffcore.matmul`."""
        return _linalg.matmul(self, other)

    def dot(self, other: Operand) -> Tensor:
        """Inner product of two 1-D tensors; see :func:`diffcore.dot`."""
        return _linalg.dot(self, other)

    def reshape(self, *shape: int | tuple[int, ...]) -> Tensor:
        """Reshape (``x.reshape(2, 3)`` or ``x.reshape((2, 3))``); see :func:`diffcore.reshape`."""
        return _shape_ops.reshape(self, _shape(shape))

    def view(self, *shape: int | tuple[int, ...]) -> Tensor:
        """Alias of :meth:`reshape`. Unlike torch, there is no contiguity requirement."""
        return _shape_ops.reshape(self, _shape(shape))

    def transpose(self, *axes: int | tuple[int, ...]) -> Tensor:
        """Permute axes, NumPy semantics; see :func:`diffcore.transpose`."""
        return _shape_ops.transpose(self, _shape(axes) if axes else None)

    def swapaxes(self, axis1: int, axis2: int) -> Tensor:
        """Swap two axes (torch ``transpose(dim0, dim1)``); see :func:`diffcore.swapaxes`."""
        return _shape_ops.swapaxes(self, axis1, axis2)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> Tensor:
        """Merge dims ``start_dim..end_dim`` into one; see :func:`diffcore.flatten`."""
        return _shape_ops.flatten(self, start_dim, end_dim)

    @_axis_not_dim
    def squeeze(self, axis: Axis = None) -> Tensor:
        """Remove size-1 axes; see :func:`diffcore.squeeze`."""
        return _shape_ops.squeeze(self, axis)

    @_axis_not_dim
    def unsqueeze(self, axis: int) -> Tensor:
        """Insert a size-1 axis at ``axis``; see :func:`diffcore.unsqueeze`."""
        return _shape_ops.unsqueeze(self, axis)

    def expand(self, *shape: int | tuple[int, ...]) -> Tensor:
        """Broadcast to ``shape`` (torch ``expand``); see :func:`diffcore.broadcast_to`."""
        return _shape_ops.broadcast_to(self, _shape(shape))

    def broadcast_to(self, shape: tuple[int, ...]) -> Tensor:
        """Broadcast to ``shape``; see :func:`diffcore.broadcast_to`."""
        return _shape_ops.broadcast_to(self, shape)

    @_axis_not_dim
    def split(self, split_size_or_sections: int | list[int], axis: int = 0) -> list[Tensor]:
        """Split into chunks along ``axis`` (torch ``split``); see :func:`diffcore.split`."""
        return _shape_ops.split(self, split_size_or_sections, axis)

    def relu(self) -> Tensor:
        """Rectified linear unit; see :func:`diffcore.relu`."""
        return _act.relu(self)

    def sigmoid(self) -> Tensor:
        """Logistic sigmoid; see :func:`diffcore.sigmoid`."""
        return _act.sigmoid(self)

    def tanh(self) -> Tensor:
        """Hyperbolic tangent; see :func:`diffcore.tanh`."""
        return _act.tanh(self)

    @_axis_not_dim
    def softmax(self, axis: int = -1) -> Tensor:
        """Stable softmax along ``axis``; see :func:`diffcore.softmax`."""
        return _act.softmax(self, axis)

    @_axis_not_dim
    def log_softmax(self, axis: int = -1) -> Tensor:
        """Stable log-softmax along ``axis``; see :func:`diffcore.log_softmax`."""
        return _act.log_softmax(self, axis)


# --------------------------------------------------------------------- constructors
def tensor(
    data: Any,
    dtype: DTypeLike = None,
    requires_grad: bool = False,
    *,
    name: str | None = None,
) -> Tensor:
    """Create a leaf tensor holding a copy of ``data`` (torch ``tensor``).

    Python floats default to float32, Python ints to int64 and bools to bool; NumPy arrays and
    scalars keep their dtype (float16 becomes float32 with a warning). ``dtype`` overrides.
    Supported dtypes are float32, float64, int32, int64 and bool; others raise ``TypeError``.
    ``name`` sets ``Tensor.name``, the label ``dc.viz`` draws (D73).
    """
    return Tensor(data, dtype=dtype, requires_grad=requires_grad, name=name)


def _leaf(arr: np.ndarray, requires_grad: bool) -> Tensor:
    t = Tensor._make(_check_array(arr))
    t.requires_grad = requires_grad
    return t


def zeros(
    *shape: int | tuple[int, ...], dtype: DTypeLike = None, requires_grad: bool = False
) -> Tensor:
    """Tensor of zeros, float32 unless ``dtype`` is given (torch ``zeros``)."""
    return _leaf(np.zeros(_shape(shape), dtype=_float_dtype(dtype)), requires_grad)


def ones(
    *shape: int | tuple[int, ...], dtype: DTypeLike = None, requires_grad: bool = False
) -> Tensor:
    """Tensor of ones, float32 unless ``dtype`` is given (torch ``ones``)."""
    return _leaf(np.ones(_shape(shape), dtype=_float_dtype(dtype)), requires_grad)


def full(
    shape: int | tuple[int, ...],
    fill_value: float | int | bool,
    dtype: DTypeLike = None,
    requires_grad: bool = False,
) -> Tensor:
    """Tensor filled with ``fill_value``; dtype inferred from it like :func:`tensor` (torch)."""
    value = _to_array(fill_value, dtype)
    return _leaf(np.full(_shape((shape,)), value, dtype=value.dtype), requires_grad)


def zeros_like(
    input: Tensor | np.ndarray, dtype: DTypeLike = None, requires_grad: bool = False
) -> Tensor:
    """Zeros with the shape of ``input`` and its dtype unless ``dtype`` is given (torch)."""
    arr = input.data if isinstance(input, Tensor) else np.asarray(input)
    dt = arr.dtype if dtype is None else _canonical_dtype(dtype)
    return _leaf(np.zeros(arr.shape, dtype=dt), requires_grad)


def ones_like(
    input: Tensor | np.ndarray, dtype: DTypeLike = None, requires_grad: bool = False
) -> Tensor:
    """Ones with the shape of ``input`` and its dtype unless ``dtype`` is given (torch)."""
    arr = input.data if isinstance(input, Tensor) else np.asarray(input)
    dt = arr.dtype if dtype is None else _canonical_dtype(dtype)
    return _leaf(np.ones(arr.shape, dtype=dt), requires_grad)


def arange(
    start: float,
    end: float | None = None,
    step: float = 1,
    dtype: DTypeLike = None,
    requires_grad: bool = False,
) -> Tensor:
    """Values in ``[start, end)`` spaced by ``step``; ``arange(n)`` counts from 0.

    Like torch, the dtype is int64 when every argument is an int and float32 otherwise.
    """
    if end is None:
        start, end = 0, start
    if dtype is None:
        all_int = all(isinstance(v, int | np.integer) for v in (start, end, step))
        dtype = np.int64 if all_int else np.float32
    return _leaf(np.arange(start, end, step, dtype=_canonical_dtype(dtype)), requires_grad)


def eye(
    n: int, m: int | None = None, dtype: DTypeLike = None, requires_grad: bool = False
) -> Tensor:
    """2-D identity-like tensor of shape ``(n, m or n)``, float32 by default (torch ``eye``)."""
    return _leaf(np.eye(n, m, dtype=_float_dtype(dtype)), requires_grad)


def _generator(generator: np.random.Generator | None) -> np.random.Generator:
    return _random.get_generator() if generator is None else generator


def _random_float_dtype(dtype: DTypeLike) -> np.dtype[Any]:
    dt = _float_dtype(dtype)
    if dt.kind != "f":
        raise TypeError(f"random floating constructors need a floating dtype, got {dt}")
    return dt


def rand(
    *shape: int | tuple[int, ...],
    dtype: DTypeLike = None,
    requires_grad: bool = False,
    generator: np.random.Generator | None = None,
) -> Tensor:
    """Uniform samples in ``[0, 1)`` from the global generator or ``generator`` (D21).

    Matches torch ``rand`` in distribution, not in stream: seeds do not reproduce torch values.
    """
    dt = _random_float_dtype(dtype)
    return _leaf(_generator(generator).random(_shape(shape), dtype=dt), requires_grad)


def randn(
    *shape: int | tuple[int, ...],
    dtype: DTypeLike = None,
    requires_grad: bool = False,
    generator: np.random.Generator | None = None,
) -> Tensor:
    """Standard normal samples from the global generator or ``generator`` (D21, torch ``randn``)."""
    dt = _random_float_dtype(dtype)
    return _leaf(_generator(generator).standard_normal(_shape(shape), dtype=dt), requires_grad)


def randint(
    low: int,
    high: int | None = None,
    size: int | tuple[int, ...] = (),
    *,
    dtype: DTypeLike = None,
    generator: np.random.Generator | None = None,
) -> Tensor:
    """Uniform integers in ``[low, high)``, or ``[0, low)`` when ``high`` is None; int64 default.

    Same interval semantics as torch ``randint``; draws come from D21's generator.
    """
    if high is None:
        low, high = 0, low
    dt = np.dtype(np.int64) if dtype is None else _canonical_dtype(dtype)
    if dt.kind != "i":
        raise TypeError(f"randint needs an integer dtype, got {dt}")
    arr = _generator(generator).integers(low, high, size=_shape((size,)), dtype=dt)
    return _leaf(np.asarray(arr), False)


def from_numpy(array: np.ndarray) -> Tensor:
    """Wrap ``array`` without copying: the tensor and the array share memory (torch).

    Writes to ``array`` are invisible to the version check of ``backward`` (D81): do not change it
    between a forward pass and its backward. Arrays of unsupported dtype raise ``TypeError``;
    float16 is converted to float32 (a copy, so memory is then not shared) with a warning.
    """
    if not isinstance(array, np.ndarray):
        raise TypeError(f"from_numpy expects an np.ndarray, got {type(array).__name__}")
    return Tensor._make(_check_array(array))


# Imported last: these modules import Tensor from this module (D3 layering).
from diffcore import autograd as _autograd  # noqa: E402
from diffcore import random as _random  # noqa: E402
from diffcore.ops import activation as _act  # noqa: E402
from diffcore.ops import elementwise as _ew  # noqa: E402
from diffcore.ops import index as _index  # noqa: E402
from diffcore.ops import linalg as _linalg  # noqa: E402
from diffcore.ops import reduce as _reduce  # noqa: E402
from diffcore.ops import shape as _shape_ops  # noqa: E402
