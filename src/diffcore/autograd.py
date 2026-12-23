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

from diffcore.tensor import Tensor, _check_array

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


class _GradModeGuard:
    """Shared machinery: a context manager that is also a decorator."""

    def __init__(self, mode: bool) -> None:
        self._mode = bool(mode)
        self._prev: list[bool] = []

    def __enter__(self) -> None:
        self._prev.append(_MODE.enabled)
        _MODE.enabled = self._mode

    def __exit__(self, *exc_info: object) -> None:
        _MODE.enabled = self._prev.pop()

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
        self._prev.append(_MODE.enabled)
        _MODE.enabled = self._mode

    def __enter__(self) -> None:
        pass  # the mode was already set by __init__

    def __call__(self, func: F) -> F:
        _MODE.enabled = self._prev.pop()  # decorating must not change the current mode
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
        self._freed = True

    def _freed_message(self) -> str:
        return (
            f"trying to backward through {type(self).__name__} a second time, but its saved "
            "arrays were already freed; call backward(retain_graph=True) the first time"
        )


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
        """Run ``forward`` and, if grad mode is on and an input requires grad, record a node."""
        node = cls()
        tensors: list[Tensor | None] = []
        arrays: list[Any] = []
        for arg in args:
            if isinstance(arg, np.ndarray):
                arg = Tensor._make(_check_array(arg))
            if isinstance(arg, Tensor):
                tensors.append(arg)
                arrays.append(arg.data)
            else:  # Python scalars stay weakly typed for NEP 50 promotion (D5, D37)
                if isinstance(arg, _SCALAR):
                    node._scalars += ((len(tensors), arg),)
                tensors.append(None)
                arrays.append(arg)
        out = np.asarray(cls.forward(node, *arrays, **params))
        needs = tuple(t is not None and t._requires_grad for t in tensors)
        if not (_MODE.enabled and out.dtype.kind == "f" and any(needs)):
            return Tensor._make(out)
        node.inputs = tuple(tensors)
        node.needs_input_grad = needs
        return Tensor._make(out, requires_grad=True, ctx=node)


# --------------------------------------------------------------------------- engine
def _topological_order(root: Tensor) -> list[Tensor]:
    """Tensors reachable from ``root`` through grad-requiring edges, inputs before outputs.

    Iterative post-order DFS (no recursion, so depth 10**5 works); each tensor appears once.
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
            for parent in ctx.inputs:
                if parent is not None and parent._requires_grad and id(parent) not in visited:
                    stack.append((parent, False))
    return order


def _accumulate(t: Tensor, g: np.ndarray) -> None:
    if t.grad is None:
        t.grad = np.array(g, dtype=t.data.dtype, copy=True)  # own, writable, never aliased
    else:
        t.grad = t.grad + g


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
    return g.astype(root.data.dtype, copy=False)


def backward(
    root: Tensor, gradient: Tensor | np.ndarray | None = None, retain_graph: bool = False
) -> None:
    """Reverse-mode differentiation from ``root`` (D9); prefer ``root.backward(...)``.

    Upstream gradients accumulate per tensor (keyed by ``id``) so each node's backward runs
    exactly once with its total upstream gradient. Leaves that require grad accumulate into
    ``.grad`` across calls (torch). Unless ``retain_graph`` is True, every visited node is freed.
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
        if ctx.freed:
            raise RuntimeError(ctx._freed_message())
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
