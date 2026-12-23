"""Verification helpers: finite-difference ``gradcheck`` and closeness assertions (D27)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from diffcore.autograd import no_grad
from diffcore.tensor import Tensor

__all__ = [
    "GradcheckError",
    "GradcheckResult",
    "gradcheck",
    "assert_close",
    "FLOAT64_TOL",
    "FLOAT64_FUSED_TOL",
    "FLOAT32_TOL",
]

#: D27 torch-reference tolerances for single ops in float64.
FLOAT64_TOL: dict[str, float] = {"rtol": 1e-10, "atol": 1e-12}
#: D27 looser float64 tolerance for fused multi-step ops and 20-step optimizer trajectories.
FLOAT64_FUSED_TOL: dict[str, float] = {"rtol": 1e-7, "atol": 1e-12}
#: D27 torch-reference tolerances in float32.
FLOAT32_TOL: dict[str, float] = {"rtol": 1e-5, "atol": 1e-6}


class GradcheckError(AssertionError):
    """Raised by :func:`gradcheck` when analytic and numeric gradients disagree."""


@dataclass
class GradcheckResult:
    """Outcome of :func:`gradcheck`; truthy when every Jacobian entry is within tolerance.

    ``worst`` describes the entry with the largest violation (or largest error if all passed):
    ``input_index``, ``element_index`` (index into that input), ``output_index``, ``analytic``,
    ``numeric``, ``abs_error`` and ``rel_error``.
    """

    passed: bool
    max_abs_error: float
    max_rel_error: float
    worst: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.passed

    def report(self) -> str:
        """Human-readable one-paragraph summary used in the failure message."""
        w = self.worst
        status = "passed" if self.passed else "FAILED"
        return (
            f"gradcheck {status}: max abs error {self.max_abs_error:.3e}, max rel error "
            f"{self.max_rel_error:.3e}; worst entry: input {w.get('input_index')} element "
            f"{w.get('element_index')} -> output {w.get('output_index')}: analytic "
            f"{w.get('analytic')!r} vs numeric {w.get('numeric')!r} (abs {w.get('abs_error'):.3e}, "
            f"rel {w.get('rel_error'):.3e})"
        )


def _analytic_jacobians(out: Tensor, xs: list[Tensor]) -> list[np.ndarray]:
    jac = [np.zeros((out.size, x.size)) for x in xs]
    for j in range(out.size):
        for x in xs:
            x.grad = None
        if out.requires_grad:  # otherwise the output does not depend on any input
            seed = np.zeros(out.shape, dtype=out.dtype)
            seed.flat[j] = 1.0
            out.backward(seed, retain_graph=True)
        for k, x in enumerate(xs):
            if x.grad is not None:
                jac[k][j] = x.grad.ravel()
    return jac


def _write(x: Tensor, idx: tuple[Any, ...], value: Any) -> None:
    x.data[idx] = value
    x._bump_version()  # a write through the array is invisible to the version counter (D81)


def _numeric_jacobians(
    fn: Callable[..., Tensor], inputs: tuple[Any, ...], xs: list[Tensor], eps: float
) -> list[np.ndarray]:
    def evaluate() -> np.ndarray:
        with no_grad():
            return np.array(fn(*inputs).data, dtype=np.float64, copy=True)

    out_size = evaluate().size
    jac = []
    for x in xs:
        cols = np.zeros((out_size, x.size))
        for m in range(x.size):
            idx = np.unravel_index(m, x.shape)
            original = x.data[idx]
            try:
                _write(x, idx, original + eps)
                plus = evaluate()
                _write(x, idx, original - eps)
                minus = evaluate()
            finally:
                _write(x, idx, original)
            cols[:, m] = ((plus - minus) / (2.0 * eps)).ravel()
        jac.append(cols)
    return jac


def _uses_any(out: Tensor, tensors: list[Tensor]) -> bool:
    """Whether the graph of ``out`` contains one of ``tensors``."""
    wanted = {id(t) for t in tensors}
    seen: set[int] = set()
    stack = [out]
    while stack:
        t = stack.pop()
        if id(t) in wanted:
            return True
        if id(t) not in seen:
            seen.add(id(t))
            stack.extend(t._ctx.parents if t._ctx is not None else ())
    return False


def gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[Any],
    eps: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-4,
    raise_exception: bool = True,
) -> GradcheckResult:
    """Compare backward's full Jacobian with central finite differences (D27, torch
    ``gradcheck``).

    ``fn(*inputs)`` must return a Tensor. Every Tensor input with ``requires_grad=True`` must be
    float64. For each output element one backward pass (``retain_graph=True``) gives a Jacobian
    row; each input element is perturbed by ``+-eps`` for the numeric column. An entry passes
    when ``|analytic - numeric| <= atol + rtol * |numeric|``. Raises :class:`GradcheckError` on
    failure unless ``raise_exception`` is False.

    ``fn`` receives leaf copies of the inputs that require grad, so the caller's data, ``.grad``
    and graph are never touched, even if ``fn`` raises, and a non-leaf input is checked like any
    other. ``fn`` must therefore use its arguments: one that closes over an input raises
    ``ValueError``, because perturbing the copy would not reach it (D97).
    """
    inputs = tuple(inputs)
    positions = [i for i, x in enumerate(inputs) if isinstance(x, Tensor) and x.requires_grad]
    if not positions:
        raise ValueError("gradcheck needs at least one Tensor input with requires_grad=True")
    originals = [inputs[i] for i in positions]
    for i, x in zip(positions, originals, strict=True):
        if x.dtype != np.float64:
            raise TypeError(f"gradcheck input {i} must be float64, got {x.dtype}")
    xs = [Tensor(x.data, requires_grad=True, name=x.name) for x in originals]  # Tensor() copies
    copies = dict(zip(positions, xs, strict=True))
    inputs = tuple(copies.get(i, x) for i, x in enumerate(inputs))
    out = fn(*inputs)
    if not isinstance(out, Tensor):
        raise TypeError(f"gradcheck: fn must return a Tensor, got {type(out).__name__}")
    if _uses_any(out, originals):
        raise ValueError(
            "gradcheck: fn uses one of the checked inputs directly (e.g. from its closure); it "
            "must use the arguments it is called with"
        )
    analytic = _analytic_jacobians(out, xs)
    numeric = _numeric_jacobians(fn, inputs, xs, eps)

    result = GradcheckResult(passed=True, max_abs_error=0.0, max_rel_error=0.0)
    worst_excess = -np.inf
    for k, (a, n) in enumerate(zip(analytic, numeric, strict=True)):
        if a.size == 0:
            continue
        abs_err = np.abs(a - n)
        rel_err = abs_err / np.maximum(np.abs(n), np.finfo(np.float64).tiny)
        excess = abs_err - (atol + rtol * np.abs(n))
        excess = np.where(np.isnan(excess), np.inf, excess)  # nan never passes
        result.max_abs_error = float(np.nanmax([result.max_abs_error, np.nanmax(abs_err)]))
        result.max_rel_error = float(np.nanmax([result.max_rel_error, np.nanmax(rel_err)]))
        flat = int(np.argmax(excess))
        if excess.flat[flat] > 0:
            result.passed = False
        if excess.flat[flat] > worst_excess:
            worst_excess = excess.flat[flat]
            row, col = np.unravel_index(flat, a.shape)
            result.worst = {
                "input_index": positions[k],
                "element_index": tuple(int(v) for v in np.unravel_index(col, xs[k].shape)),
                "output_index": tuple(int(v) for v in np.unravel_index(row, out.shape)),
                "analytic": float(a[row, col]),
                "numeric": float(n[row, col]),
                "abs_error": float(abs_err[row, col]),
                "rel_error": float(rel_err[row, col]),
            }
    if not result.passed and raise_exception:
        raise GradcheckError(result.report())
    return result


def _as_array(x: Any) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.data
    if hasattr(x, "detach") and hasattr(x, "numpy"):  # a torch tensor, without importing torch
        return x.detach().numpy()
    return np.asarray(x)


def assert_close(
    actual: Any, expected: Any, *, rtol: float, atol: float, check_dtype: bool = True
) -> None:
    """Assert ``|actual - expected| <= atol + rtol * |expected|`` elementwise, with equal shapes
    and (when ``check_dtype``) equal dtypes. Accepts Tensors, ndarrays, scalars and torch
    tensors; nan positions must match."""
    a, e = _as_array(actual), _as_array(expected)
    if a.shape != e.shape:
        raise AssertionError(f"shape mismatch: actual {a.shape} vs expected {e.shape}")
    if check_dtype and a.dtype != e.dtype:
        raise AssertionError(f"dtype mismatch: actual {a.dtype} vs expected {e.dtype}")
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
