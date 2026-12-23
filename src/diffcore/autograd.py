"""Graph nodes, the reverse-mode backward engine and grad mode (D8, D9, D11).

Every differentiable op is a :class:`Function` subclass with a static ``forward`` working on
ndarrays and a static ``backward`` returning one gradient per positional input. ``apply`` runs
forward and, when grad mode is on and an input requires grad, returns a tensor whose ``_ctx`` is
the Function instance itself: that instance is both the ``ctx`` passed to forward/backward and
the graph node (D37).
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

from diffcore.tensor import Tensor, _check_array, _VersionCounter

__all__ = [
    "Context",
    "Function",
    "backward",
    "no_grad",
    "enable_grad",
    "set_grad_enabled",
    "is_grad_enabled",
]

F = TypeVar("F", bound=Callable[..., Any])
_SCALAR = (int, float, np.generic)  # bool is an int


# --------------------------------------------------------------------------- grad mode
class _GradMode(threading.local):
    enabled: bool = True


_MODE = _GradMode()


def is_grad_enabled() -> bool:
    """Return whether ops currently record a graph (torch ``is_grad_enabled``)."""
    return _MODE.enabled


class _GuardState(threading.local):
    """What one guard object remembers, separately for each thread that uses it (D84)."""

    def __init__(self) -> None:
        self.previous: list[bool] = []  # modes to restore, innermost last
        self.called = False  # set_grad_enabled(mode) took effect but no ``with`` entered it yet


class _GradModeGuard:
    """Shared machinery: a context manager that is also a decorator. One object may be entered
    repeatedly, nested, and by several threads at once."""

    def __init__(self, mode: bool) -> None:
        self._mode = bool(mode)
        self._state = _GuardState()

    def __enter__(self) -> None:
        self._state.previous.append(_MODE.enabled)
        _MODE.enabled = self._mode

    def __exit__(self, *exc_info: object) -> None:
        _MODE.enabled = self._state.previous.pop()

    def __call__(self, func: F) -> F:
        mode = self._mode

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            guard = _GradModeGuard(mode)
            with guard:
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]


class no_grad(_GradModeGuard):
    """Disable graph recording inside a ``with`` block or a function decorated ``@no_grad()``.

    Ops still compute values, but outputs have ``requires_grad=False`` and no node is built
    (torch ``no_grad``). Thread-local. Note that ``Module.eval()`` does not do this (D11).
    """

    def __init__(self) -> None:
        super().__init__(False)


class enable_grad(_GradModeGuard):
    """Re-enable graph recording inside a ``no_grad`` region (torch ``enable_grad``)."""

    def __init__(self) -> None:
        super().__init__(True)


class set_grad_enabled(_GradModeGuard):
    """Set grad mode to ``mode``: as a call it takes effect immediately; as a context manager
    or decorator the previous mode is restored on exit (torch ``set_grad_enabled``)."""

    def __init__(self, mode: bool) -> None:
        super().__init__(mode)
        super().__enter__()
        self._state.called = True

    def __enter__(self) -> None:
        if self._state.called:  # __init__ already saved the mode to restore
            self._state.called = False
            _MODE.enabled = self._mode
        else:  # entered again, or in another thread than the one that created it
            super().__enter__()

    def __call__(self, func: F) -> F:
        if self._state.called:  # decorating must not change the current mode
            self._state.called = False
            self.__exit__()
        return super().__call__(func)


# --------------------------------------------------------------------------- nodes
class Context:
    """State a :class:`Function` keeps between forward and backward.

    ``save_for_backward(*arrays)`` stores the arrays backward needs (every array must go through
    it so it can be freed); shapes and small parameters may be plain attributes.
    ``needs_input_grad[i]`` tells backward whether input ``i`` needs a gradient. After a
    backward without ``retain_graph=True`` the node is freed and ``saved_tensors`` raises.
    """

    def __init__(self) -> None:
        self._saved: tuple[Any, ...] = ()
        # (slot, version) of every tensor whose memory a saved array uses; slot i is input i and
        # _OUTPUT the result. A slot number, not the tensor, so no reference cycle appears.
        self._versions: tuple[tuple[int, int], ...] = ()
        self._freed = False
        self.needs_input_grad: tuple[bool, ...] = ()

    def save_for_backward(self, *arrays: Any) -> None:
        """Store arrays (or Python scalars) for use in ``backward``."""
        self._saved = arrays

    @property
    def saved_tensors(self) -> tuple[Any, ...]:
        """The saved arrays; raises ``RuntimeError`` once the node has been freed (D9.7)."""
        if self._freed:
            raise RuntimeError(self._freed_message())
        return self._saved

    @property
    def freed(self) -> bool:
        """Whether a backward pass already released this node's saved arrays."""
        return self._freed

    def free(self) -> None:
        """Release saved arrays and mark the node freed. Parent links are kept (D9.7, D25)."""
        self._saved = ()
        self._versions = ()
        self._freed = True

    def _freed_message(self) -> str:
        return (
            f"trying to backward through {type(self).__name__} a second time, but its saved "
            "arrays were already freed; call backward(retain_graph=True) the first time"
        )


_OUTPUT = -1


def _shares(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two arrays use the same memory. Two arrays that own their data cannot."""
    if a is b:
        return True
    return (a.base is not None or b.base is not None) and bool(np.may_share_memory(a, b))


def _check_scalar(value: np.generic) -> np.generic:
    """Apply the array dtype rules to a NumPy scalar operand (D39, D86)."""
    return _check_array(np.asarray(value))[()]


class Function(Context):
    """Base class of differentiable ops (D8). Subclasses implement two static methods:

    ``forward(ctx, *args, **params) -> ndarray`` receives the ndarray of each Tensor input and
    any non-Tensor operand (e.g. a Python scalar) unchanged; ``backward(ctx, grad_out)`` returns
    one gradient (or None) per positional input. Call ``Cls.apply(*args, **params)``.
    """

    # (position, value) of each Python or NumPy scalar operand, for display only (D74).
    _scalars: tuple[tuple[int, Any], ...] = ()

    def __init__(self) -> None:
        super().__init__()
        self.inputs: tuple[Tensor | None, ...] = ()

    @property
    def name(self) -> str:
        """Op name used in repr, errors and visualisation: the class name."""
        return type(self).__name__

    @property
    def parents(self) -> tuple[Tensor, ...]:
        """The Tensor inputs of this node, in argument order."""
        return tuple(t for t in self.inputs if t is not None)

    @staticmethod
    def forward(ctx: Context, *args: Any, **params: Any) -> np.ndarray:
        """Compute the op on arrays. Must be overridden."""
        raise NotImplementedError(f"{type(ctx).__name__}.forward is not implemented")

    @staticmethod
    def backward(ctx: Context, grad_out: np.ndarray) -> tuple[np.ndarray | None, ...]:
        """Return the gradient for each positional input. Ops without a rule raise (D12)."""
        raise NotImplementedError(
            f"{type(ctx).__name__} has no backward rule; gradients cannot flow through it"
        )

    @classmethod
    def apply(cls, *args: Any, **params: Any) -> Tensor:
        """Run ``forward`` and, if grad mode is on and an input requires grad, record a node.

        A recorded node keeps the version of every tensor whose memory it saved; ``backward``
        refuses to run if one has changed (D81). ndarray operands have no version, so they are
        copied when a node may be recorded (D82)."""
        node = cls()
        tensors: list[Tensor | None] = []
        arrays: list[Any] = []
        raw: list[int] = []  # positions of ndarray operands
        for i, arg in enumerate(args):
            if isinstance(arg, np.ndarray):
                raw.append(i)
                arg = Tensor._make(_check_array(arg))
            if isinstance(arg, Tensor):
                tensors.append(arg)
                arrays.append(arg._data)
            else:  # Python scalars stay weakly typed for NEP 50 promotion (D5, D37)
                if isinstance(arg, np.generic):
                    arg = _check_scalar(arg)
                if isinstance(arg, _SCALAR):
                    node._scalars += ((i, arg),)
                tensors.append(None)
                arrays.append(arg)
        needs = tuple([t is not None and t._requires_grad for t in tensors])
        record = _MODE.enabled and True in needs
        if record:
            for i in raw:
                arrays[i] = arrays[i].copy()
                tensors[i] = Tensor._make(arrays[i])
        out = _check_array(np.asarray(cls.forward(node, *arrays, **params)))
        counter: _VersionCounter | None = None
        for t in tensors:  # a view of an input is the same storage, so it shares the version
            if t is not None and _shares(out, t._data):
                counter = t._counter
                break
        if not (record and out.dtype.kind == "f"):
            return Tensor._make(out, counter=counter)
        node.inputs = tuple(tensors)
        node.needs_input_grad = needs
        node._record_versions(out, 0 if counter is None else counter.value)
        return Tensor._make(out, requires_grad=True, ctx=node, counter=counter)

    def _record_versions(self, out: np.ndarray, out_version: int) -> None:
        """Remember the version of each input, and of the result, whose memory was saved (D81)."""
        versions: list[tuple[int, int]] = []
        for s in self._saved:
            if not isinstance(s, np.ndarray):
                continue
            for i, t in enumerate(self.inputs):
                if t is not None and _shares(s, t._data):
                    versions.append((i, t._counter.value))
            if _shares(s, out):
                versions.append((_OUTPUT, out_version))
        self._versions = tuple(versions)


# --------------------------------------------------------------------------- engine
def _check_usable(t: Tensor, ctx: Function) -> None:
    """Raise ``RuntimeError`` if the node that produced ``t`` was freed (D9.7) or saved a tensor
    that has been written to since (D81)."""
    if ctx._freed:
        raise RuntimeError(ctx._freed_message())
    for slot, version in ctx._versions:
        used = t if slot == _OUTPUT else ctx.inputs[slot]
        assert used is not None  # versions are recorded for tensors only
        if used._counter.value != version:
            what = "its output" if slot == _OUTPUT else f"input {slot}"
            label = f"{used.name!r}, " if used.name is not None else ""
            raise RuntimeError(
                f"cannot backward through {ctx.name}: {what} ({label}shape {used.shape}, "
                f"{used.dtype}) was modified after the forward pass that saved it (saved at "
                f"version {version}, now at version {used._counter.value}); run the forward pass "
                "again, or call backward before changing the tensor"
            )


def _topological_order(root: Tensor) -> list[Tensor]:
    """Tensors reachable from ``root`` through grad-requiring edges, inputs before outputs.

    Raises if any node on the way cannot run backward, so that a rejected graph is left exactly
    as it was: no gradient written, no node freed (D83). Iterative post-order DFS (no recursion,
    so depth 10**5 works); each tensor appears once.
    """
    order: list[Tensor] = []
    visited: set[int] = set()
    stack: list[tuple[Tensor, bool]] = [(root, False)]
    while stack:
        t, expanded = stack.pop()
        if expanded:
            order.append(t)
            continue
        if id(t) in visited:
            continue
        visited.add(id(t))
        stack.append((t, True))
        ctx = t._ctx
        if ctx is not None:
            _check_usable(t, ctx)
            for parent in ctx.inputs:
                if parent is not None and parent._requires_grad and id(parent) not in visited:
                    stack.append((parent, False))
    return order


def _accumulate(t: Tensor, g: np.ndarray) -> None:
    """Add ``g`` to ``t.grad``, which is always an owned, writable ndarray, also for shape ``()``
    (``ndarray + ndarray`` would give a NumPy scalar there; D82)."""
    grad = t.grad
    if grad is None:
        t.grad = np.array(g, dtype=t._data.dtype, copy=True)  # own, writable, never aliased
    elif isinstance(grad, np.ndarray) and grad.flags.writeable:
        np.add(grad, g, out=grad)
    else:  # assigned by the user: a NumPy scalar or a read-only array
        t.grad = np.array(grad + g, dtype=t._data.dtype, copy=True)


def _root_gradient(root: Tensor, gradient: Tensor | np.ndarray | None) -> np.ndarray:
    if not root._requires_grad:
        raise RuntimeError("backward() called on a tensor that does not require grad")
    if gradient is None:
        if root.data.size != 1:
            raise RuntimeError(
                f"grad can be implicitly created only for one-element outputs; output has shape "
                f"{root.data.shape}, pass gradient= with that shape"
            )
        return np.ones_like(root.data)
    g = gradient.data if isinstance(gradient, Tensor) else np.asarray(gradient)
    if g.dtype.kind != "f":
        raise TypeError(f"gradient must have a floating dtype, got {g.dtype}")
    if g.shape != root.data.shape:
        raise RuntimeError(
            f"gradient has shape {g.shape} but the output has shape {root.data.shape}"
        )
    # A copy: gradient may be some leaf's .grad, which this backward accumulates into (D82).
    return g.astype(root.data.dtype, copy=True)


def backward(
    root: Tensor, gradient: Tensor | np.ndarray | None = None, retain_graph: bool = False
) -> None:
    """Reverse-mode differentiation from ``root`` (D9); prefer ``root.backward(...)``.

    Upstream gradients accumulate per tensor (keyed by ``id``) so each node's backward runs
    exactly once with its total upstream gradient. Leaves that require grad accumulate into
    ``.grad`` across calls (torch). Unless ``retain_graph`` is True, every visited node is freed.
    A graph holding a freed node, or one whose saved tensors have been written to, raises
    ``RuntimeError`` before anything changes (D81, D83).
    """
    grads: dict[int, np.ndarray] = {id(root): _root_gradient(root, gradient)}
    for t in reversed(_topological_order(root)):
        g = grads.pop(id(t), None)
        if g is None:
            continue
        ctx = t._ctx
        if ctx is None:
            _accumulate(t, g)
            continue
        if t._retains_grad:
            _accumulate(t, g)
        input_grads = ctx.backward(ctx, g)
        if not isinstance(input_grads, tuple) or len(input_grads) != len(ctx.inputs):
            raise RuntimeError(
                f"{ctx.name}.backward must return a tuple of {len(ctx.inputs)} gradients"
            )
        for parent, needed, pg in zip(ctx.inputs, ctx.needs_input_grad, input_grads, strict=True):
            if not needed or pg is None or parent is None:
                continue
            pg = np.asarray(pg)
            if pg.shape != parent.data.shape:
                raise RuntimeError(
                    f"{ctx.name}.backward returned a gradient of shape {pg.shape} for an input "
                    f"of shape {parent.data.shape}"
                )
            if pg.dtype != parent.data.dtype:
                pg = pg.astype(parent.data.dtype)
            prev = grads.get(id(parent))
            grads[id(parent)] = pg if prev is None else prev + pg
        if not retain_graph:
            ctx.free()
