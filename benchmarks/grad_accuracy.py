"""Gradient accuracy (SPEC 6.3): DiffCore's analytic gradients against central finite
differences and against torch, per op, in float32 and float64.

Coverage: every differentiable op of D12 has a case, except those in ``NOT_MEASURED``, which
gives the reason for each; the list is copied into the output. ``--quick`` leaves out the cases
marked ``quick=False`` and lists them as ``omitted_by_quick``. The losses, ``linear`` and
``layer_norm`` are measured on top of D12's list.

For each op ``f`` with inputs ``x_1..x_k`` and a fixed random cotangent ``w`` the scalar
``L = sum(w * f(x))`` is differentiated three ways. All three use the same inputs, constants and
``w``: the float64 draws are rounded to the row's dtype once, and the finite differences widen
those rounded values. Otherwise a float32 row would mostly measure the rounding of its inputs.

* ``dc``: DiffCore's backward in the row's dtype (``f(x).backward(w)``);
* ``fd``: central differences of ``L`` with ``eps = 1e-6`` (D27), evaluated with DiffCore's
  forward in **float64** for both dtypes, perturbations and arithmetic included. It is the
  reference, so float32 rows measure the float32 rounding of the analytic gradient;
* ``torch``: torch's backward in the row's dtype (null without torch).

Reported for each pair (dc-fd, torch-fd, dc-torch) over all input elements: max and mean
absolute error, and max and mean relative error ``|a - b| / max(|b|, 1e-8)``. Inputs are drawn
away from non-differentiable points (kinks, ties, log/sqrt domain edges).

Run: ``python benchmarks/grad_accuracy.py [--quick] [--threads 1|default|both]``
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from _bench import main, optional_torch

import diffcore as dc
from diffcore import functional as F

EPS = 1e-6
REL_FLOOR = 1e-8


def _draw(rng: np.random.Generator, kind: str, shape: tuple[int, ...]) -> np.ndarray:
    if kind == "normal":
        return rng.standard_normal(shape)
    if kind == "pos":  # log, sqrt, pow base, divisor
        return rng.uniform(0.5, 2.0, shape)
    if kind == "away0":  # abs, relu, l1: |x| >= 0.1
        return np.sign(rng.standard_normal(shape)) * rng.uniform(0.1, 1.5, shape)
    if kind == "prob":  # BCE probabilities and targets
        return rng.uniform(0.1, 0.9, shape)
    raise ValueError(kind)


@dataclass
class Case:
    """``dc_fn(*inputs, **consts)`` and ``torch_fn(torch, *inputs, **consts)``; ``inputs`` is a
    list of ``(shape, kind)``; ``consts`` builds non-differentiable operands from an rng."""

    name: str
    inputs: list[tuple[tuple[int, ...], str]]
    dc_fn: Callable[..., Any]
    torch_fn: Callable[..., Any]
    consts: Callable[[np.random.Generator], dict[str, np.ndarray]] = field(default=lambda r: {})
    quick: bool = True


def _cls(n: int, c: int) -> Callable[[np.random.Generator], dict[str, np.ndarray]]:
    return lambda rng: {"y": rng.integers(0, c, n)}


def _like(shape: tuple[int, ...], kind: str) -> Callable[[np.random.Generator], dict]:
    return lambda rng: {"y": _draw(rng, kind, shape)}


def _split_and_swap(split: Callable, cat: Callable, a: Any) -> Any:
    """Split ``a`` unevenly along axis 1 and join the pieces in the other order, so that a
    gradient routed to the wrong piece shows up."""
    first, second = split(a, [1, 3], 1)
    return cat([second, first], 1)


M = (3, 4)
MASK = np.arange(12).reshape(M) % 3 == 0
# Fractional Python scalars in the cases (0.5, 0.125) are exact in float32, like the inputs.
CASES = [
    Case("add", [(M, "normal"), (M, "normal")], lambda a, b: a + b, lambda t, a, b: a + b),
    Case("sub", [(M, "normal"), (M, "normal")], lambda a, b: a - b, lambda t, a, b: a - b),
    Case("mul", [(M, "normal"), (M, "normal")], lambda a, b: a * b, lambda t, a, b: a * b),
    Case("div", [(M, "normal"), (M, "pos")], lambda a, b: a / b, lambda t, a, b: a / b),
    Case(
        "broadcast_mul",
        [(M, "normal"), ((4,), "normal")],
        lambda a, b: a * b,
        lambda t, a, b: a * b,
    ),
    Case("neg", [(M, "normal")], lambda a: -a, lambda t, a: -a),
    Case("pow_scalar", [(M, "normal")], lambda a: a**3, lambda t, a: a**3),
    Case("pow_scalar_base", [(M, "normal")], lambda a: 2.0**a, lambda t, a: 2.0**a),
    Case("pow_tensor", [(M, "pos"), (M, "normal")], lambda a, b: a**b, lambda t, a, b: a**b),
    Case("exp", [(M, "normal")], dc.exp, lambda t, a: t.exp(a)),
    Case("log", [(M, "pos")], dc.log, lambda t, a: t.log(a)),
    Case("sqrt", [(M, "pos")], dc.sqrt, lambda t, a: t.sqrt(a)),
    Case("abs", [(M, "away0")], dc.abs, lambda t, a: t.abs(a)),
    Case(
        "clip", [(M, "normal")], lambda a: dc.clip(a, -0.5, 0.5), lambda t, a: t.clamp(a, -0.5, 0.5)
    ),
    Case("maximum", [(M, "normal"), (M, "normal")], dc.maximum, lambda t, a, b: t.maximum(a, b)),
    Case("minimum", [(M, "normal"), (M, "normal")], dc.minimum, lambda t, a, b: t.minimum(a, b)),
    Case(
        "where",
        [(M, "normal"), (M, "normal")],
        lambda a, b, cond: dc.where(cond, a, b),
        lambda t, a, b, cond: t.where(cond, a, b),
        lambda rng: {"cond": MASK},
    ),
    Case("relu", [(M, "away0")], F.relu, lambda t, a: t.relu(a)),
    Case(
        "leaky_relu",
        [(M, "away0")],
        lambda a: F.leaky_relu(a, 0.125),
        lambda t, a: t.nn.functional.leaky_relu(a, 0.125),
    ),
    Case("sigmoid", [(M, "normal")], F.sigmoid, lambda t, a: t.sigmoid(a)),
    Case("tanh", [(M, "normal")], F.tanh, lambda t, a: t.tanh(a)),
    Case("softmax", [(M, "normal")], lambda a: F.softmax(a, axis=1), lambda t, a: a.softmax(1)),
    Case(
        "log_softmax",
        [(M, "normal")],
        lambda a: F.log_softmax(a, axis=1),
        lambda t, a: a.log_softmax(1),
    ),
    Case(
        "logsumexp",
        [(M, "normal")],
        lambda a: dc.logsumexp(a, axis=1),
        lambda t, a: t.logsumexp(a, dim=1),
    ),
    Case("sum", [(M, "normal")], lambda a: a.sum(axis=0), lambda t, a: a.sum(0)),
    Case("mean", [(M, "normal")], lambda a: a.mean(axis=1), lambda t, a: a.mean(1)),
    Case("max", [(M, "normal")], lambda a: dc.max(a, axis=1), lambda t, a: t.amax(a, dim=1)),
    Case("min", [(M, "normal")], lambda a: dc.min(a, axis=1), lambda t, a: t.amin(a, dim=1)),
    Case("var", [(M, "normal")], lambda a: dc.var(a, axis=1), lambda t, a: t.var(a, dim=1)),
    Case("std", [(M, "normal")], lambda a: dc.std(a, axis=1), lambda t, a: t.std(a, dim=1)),
    Case("matmul", [(M, "normal"), ((4, 5), "normal")], dc.matmul, lambda t, a, b: a @ b),
    Case(
        "matmul_batched",
        [((2, 3, 4), "normal"), ((4, 5), "normal")],
        dc.matmul,
        lambda t, a, b: a @ b,
    ),
    Case("dot", [((5,), "normal"), ((5,), "normal")], dc.dot, lambda t, a, b: t.dot(a, b)),
    Case(
        "transpose",
        [((2, 3, 4), "normal")],
        lambda a: dc.transpose(a, (2, 0, 1)),
        lambda t, a: a.permute(2, 0, 1),
    ),
    Case("reshape", [(M, "normal")], lambda a: a.reshape(2, 6), lambda t, a: a.reshape(2, 6)),
    Case(
        "broadcast_to",
        [((3, 1), "normal")],
        lambda a: dc.broadcast_to(a, (2, 3, 4)),
        lambda t, a: t.broadcast_to(a, (2, 3, 4)),
    ),
    Case(
        "split",
        [(M, "normal")],
        lambda a: _split_and_swap(dc.split, dc.cat, a),
        lambda t, a: _split_and_swap(t.split, t.cat, a),
    ),
    Case(
        "getitem_repeated",
        [(M, "normal")],
        lambda a: a[[0, 0, 2], 1:],
        lambda t, a: a[[0, 0, 2], 1:],
    ),
    Case(
        "cat",
        [((2, 3), "normal"), ((4, 3), "normal")],
        lambda a, b: dc.cat([a, b], axis=0),
        lambda t, a, b: t.cat([a, b], dim=0),
    ),
    Case(
        "stack",
        [(M, "normal"), (M, "normal")],
        lambda a, b: dc.stack([a, b], axis=1),
        lambda t, a, b: t.stack([a, b], dim=1),
    ),
    Case(
        "linear",
        [(M, "normal"), ((5, 4), "normal"), ((5,), "normal")],
        F.linear,
        lambda t, x, w, b: t.nn.functional.linear(x, w, b),
    ),
    Case(
        "mse_loss",
        [(M, "normal")],
        lambda a, y: F.mse_loss(a, y),
        lambda t, a, y: t.nn.functional.mse_loss(a, y),
        _like(M, "normal"),
    ),
    Case(
        "l1_loss",
        [(M, "normal")],
        lambda a, y: F.l1_loss(a, y),
        lambda t, a, y: t.nn.functional.l1_loss(a, y),
        lambda rng: {"y": rng.standard_normal(M) + 3.0},  # residuals far from 0
    ),
    Case(
        "binary_cross_entropy",
        [(M, "prob")],
        lambda a, y: F.binary_cross_entropy(a, y),
        lambda t, a, y: t.nn.functional.binary_cross_entropy(a, y),
        _like(M, "prob"),
    ),
    Case(
        "bce_with_logits",
        [(M, "normal")],
        lambda a, y: F.binary_cross_entropy_with_logits(a, y),
        lambda t, a, y: t.nn.functional.binary_cross_entropy_with_logits(a, y),
        _like(M, "prob"),
    ),
    Case(
        "cross_entropy",
        [((5, 4), "normal")],
        lambda a, y: F.cross_entropy(a, y),
        lambda t, a, y: t.nn.functional.cross_entropy(a, y),
        _cls(5, 4),
    ),
    Case(
        "nll_loss",
        [((5, 4), "normal")],
        lambda a, y: F.nll_loss(a, y),
        lambda t, a, y: t.nn.functional.nll_loss(a, y),
        _cls(5, 4),
    ),
    Case(
        "conv2d",
        [((2, 2, 5, 5), "normal"), ((3, 2, 3, 3), "normal"), ((3,), "normal")],
        lambda x, w, b: F.conv2d(x, w, b, stride=1, padding=1),
        lambda t, x, w, b: t.nn.functional.conv2d(x, w, b, stride=1, padding=1),
        quick=False,
    ),
    Case(
        "max_pool2d",
        [((2, 2, 4, 4), "normal")],
        lambda x: F.max_pool2d(x, 2),
        lambda t, x: t.nn.functional.max_pool2d(x, 2),
        quick=False,
    ),
    Case(
        "avg_pool2d",
        [((2, 2, 4, 4), "normal")],
        lambda x: F.avg_pool2d(x, 2),
        lambda t, x: t.nn.functional.avg_pool2d(x, 2),
        quick=False,
    ),
    Case(
        "layer_norm",
        [(M, "normal"), ((4,), "normal"), ((4,), "normal")],
        lambda x, w, b: F.layer_norm(x, 4, w, b),
        lambda t, x, w, b: t.nn.functional.layer_norm(x, (4,), w, b),
        quick=False,
    ),
]
_RESHAPE = "a reshape with another target shape: same backward as the 'reshape' case"
NOT_MEASURED = {  # D12 ops without a case of their own, and why
    "swapaxes": "a transpose with another permutation: same backward as the 'transpose' case",
    "flatten": _RESHAPE,
    "squeeze": _RESHAPE,
    "unsqueeze": _RESHAPE,
    "dropout": "torch cannot reproduce DiffCore's random mask (D21): no common function",
}


def _errors(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    rel = diff / np.maximum(np.abs(b.astype(np.float64)), REL_FLOOR)
    return {
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "max_rel": float(rel.max()),
        "mean_rel": float(rel.mean()),
    }


def _round_to(x: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """``x`` rounded to ``dtype`` if it is floating; integer and bool arrays are unchanged."""
    return x.astype(dtype) if x.dtype.kind == "f" else x


def _dc_consts(consts: dict[str, np.ndarray], dtype: np.dtype) -> dict[str, dc.Tensor]:
    return {k: dc.tensor(_round_to(v, dtype)) for k, v in consts.items()}


def finite_differences(case: Case, xs: list[np.ndarray], w: np.ndarray, consts: dict) -> list:
    """Central differences of ``sum(w * f(x))`` in float64 for every input element, at exactly
    the values given (float32 values are widened, which is exact)."""
    xs, w = [x.astype(np.float64) for x in xs], w.astype(np.float64)
    k = _dc_consts(consts, np.dtype(np.float64))

    def loss(arrays: list[np.ndarray]) -> float:
        with dc.no_grad():
            out = case.dc_fn(*[dc.tensor(a) for a in arrays], **k)
        return float(np.sum(w * out.data))

    grads = []
    for i, x in enumerate(xs):
        g = np.zeros_like(x)
        for idx in np.ndindex(x.shape):
            plus = [a.copy() for a in xs]
            minus = [a.copy() for a in xs]
            plus[i][idx] += EPS
            minus[i][idx] -= EPS
            g[idx] = (loss(plus) - loss(minus)) / (2 * EPS)
        grads.append(g)
    return grads


def measure(case: Case, dtype: str, torch: Any, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    # Rounded here, once: every path below starts from these values.
    xs = [_round_to(_draw(rng, kind, shape), dt) for shape, kind in case.inputs]
    consts = {k: _round_to(v, dt) for k, v in case.consts(rng).items()}
    leaves = [dc.tensor(x, requires_grad=True) for x in xs]
    out = case.dc_fn(*leaves, **_dc_consts(consts, dt))
    w = _round_to(rng.standard_normal(out.shape), dt)
    out.backward(w)
    dc_grads = [leaf.grad for leaf in leaves]
    fd_grads = finite_differences(case, xs, w, consts)
    row: dict[str, Any] = {"elements": int(sum(x.size for x in xs))}
    row["dc_vs_fd"] = _errors(
        np.concatenate([g.ravel() for g in dc_grads]), np.concatenate([g.ravel() for g in fd_grads])
    )
    if torch is None:
        row["torch_vs_fd"] = row["dc_vs_torch"] = None
        return row
    t_leaves = [torch.tensor(x, requires_grad=True) for x in xs]  # torch.tensor keeps the dtype
    t_consts = {k: torch.tensor(v) for k, v in consts.items()}
    t_out = case.torch_fn(torch, *t_leaves, **t_consts)
    t_out.backward(torch.tensor(w))
    t_grads = np.concatenate([leaf.grad.numpy().ravel() for leaf in t_leaves])
    row["torch_vs_fd"] = _errors(t_grads, np.concatenate([g.ravel() for g in fd_grads]))
    row["dc_vs_torch"] = _errors(np.concatenate([g.ravel() for g in dc_grads]), t_grads)
    return row


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch = optional_torch()
    results: dict[str, Any] = {
        "eps": EPS,
        "rel_floor": REL_FLOOR,
        "ops": {},
        "not_measured": NOT_MEASURED,
        "omitted_by_quick": [c.name for c in CASES if args.quick and not c.quick],
    }
    for case in CASES:
        if args.quick and not case.quick:
            continue
        results["ops"][case.name] = {}
        for dtype in ("float64", "float32"):
            row = measure(case, dtype, torch, seed=0)
            results["ops"][case.name][dtype] = row
            parts = [f"dc-fd max_rel {row['dc_vs_fd']['max_rel']:.2e}"]
            if row["dc_vs_torch"] is not None:
                parts.append(f"dc-torch max_rel {row['dc_vs_torch']['max_rel']:.2e}")
            print(f"{case.name:>20} {dtype}: " + ", ".join(parts), flush=True)
    print(f"not measured: {', '.join(NOT_MEASURED)} (reasons in the JSON)")
    if results["omitted_by_quick"]:
        print(f"omitted by --quick: {', '.join(results['omitted_by_quick'])}")
    return results


if __name__ == "__main__":
    main("grad_accuracy", __doc__.splitlines()[0], run)
