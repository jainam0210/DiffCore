"""Numerical-stability cases for docs/OPS.md (SPEC 3.3, D14).

Runs each case through DiffCore (value and the gradient of the first output element) and through
the naive NumPy composition that the fused op replaces, then writes
``docs/results/ops_stability.json``. The stability table in docs/OPS.md is copied from that file.

torch is not used here: hard rule 3 keeps it out of scripts. Agreement with torch for every case
is asserted by ``tests/reference/test_stability_reference.py``, which imports ``CASES`` from this
file. ``tests/unit/test_stability.py`` checks that the committed JSON still matches what the
code produces.

Usage: ``PYTHONPATH=src python scripts/ops_stability.py [output.json]`` writes the report;
``... scripts/ops_stability.py --markdown [report.json]`` prints the docs/OPS.md table from it.
"""

from __future__ import annotations

import json
import platform
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import diffcore as dc
from diffcore import functional as F

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "ops_stability.json"

INF, NAN = np.inf, np.nan


@dataclass(frozen=True)
class Case:
    """One stability case. ``dc_fn`` and ``torch_fn`` take the input tensors (``torch_fn`` gets
    the torch module first). ``naive`` is the textbook NumPy composition, or None."""

    id: str
    op: str
    description: str
    inputs: tuple[list[Any], ...]
    dtype: str
    dc_fn: Callable[..., dc.Tensor]
    torch_fn: Callable[..., Any]
    naive: Callable[..., np.ndarray] | None
    test: str


def _naive_softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def _naive_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


T = "tests/unit/test_stability.py::"
BIG = [1e4, 0.0, -1e4]

CASES: tuple[Case, ...] = tuple(
    Case(*args)
    for args in [
        (
            "softmax_big_logits",
            "softmax",
            "logits +-1e4",
            (BIG,),
            "float32",
            lambda x: dc.softmax(x),
            lambda T_, x: T_.softmax(x, -1),
            _naive_softmax,
            T + "test_softmax_family_big_logits",
        ),
        (
            "softmax_big_logits_f64",
            "softmax",
            "logits +-1e4 (float64)",
            (BIG,),
            "float64",
            lambda x: dc.softmax(x),
            lambda T_, x: T_.softmax(x, -1),
            _naive_softmax,
            T + "test_softmax_family_big_logits",
        ),
        (
            "log_softmax_big_logits",
            "log_softmax",
            "logits +-1e4",
            (BIG,),
            "float32",
            lambda x: dc.log_softmax(x),
            lambda T_, x: T_.log_softmax(x, -1),
            lambda x: np.log(_naive_softmax(x)),
            T + "test_softmax_family_big_logits",
        ),
        (
            "logsumexp_big",
            "logsumexp",
            "two logits of 1e4",
            ([1e4, 1e4],),
            "float32",
            lambda x: dc.logsumexp(x, -1, keepdims=True),
            lambda T_, x: T_.logsumexp(x, -1, keepdim=True),
            lambda x: np.log(np.exp(x).sum(-1, keepdims=True)),
            T + "test_logsumexp_big_and_neg_inf",
        ),
        (
            "logsumexp_all_neg_inf",
            "logsumexp",
            "row of all -inf",
            ([-INF, -INF, -INF],),
            "float64",
            lambda x: dc.logsumexp(x, -1, keepdims=True),
            lambda T_, x: T_.logsumexp(x, -1, keepdim=True),
            lambda x: np.log(np.exp(x).sum(-1, keepdims=True)),
            T + "test_logsumexp_big_and_neg_inf",
        ),
        (
            "softmax_all_neg_inf",
            "softmax",
            "row of all -inf",
            ([-INF, -INF, -INF],),
            "float64",
            lambda x: dc.softmax(x),
            lambda T_, x: T_.softmax(x, -1),
            _naive_softmax,
            T + "test_softmax_family_non_finite_rows",
        ),
        (
            "log_softmax_partial_neg_inf",
            "log_softmax",
            "row with some -inf (masked logits)",
            ([-INF, 0.0, 1.0],),
            "float64",
            lambda x: dc.log_softmax(x),
            lambda T_, x: T_.log_softmax(x, -1),
            lambda x: np.log(_naive_softmax(x)),
            T + "test_softmax_family_non_finite_rows",
        ),
        (
            "sigmoid_big",
            "sigmoid",
            "inputs +-1e4",
            (BIG,),
            "float32",
            lambda x: dc.sigmoid(x),
            lambda T_, x: T_.sigmoid(x),
            _naive_sigmoid,
            T + "test_sigmoid_tanh_big_inputs",
        ),
        (
            "tanh_big",
            "tanh",
            "inputs +-1e4",
            (BIG,),
            "float32",
            lambda x: dc.tanh(x),
            lambda T_, x: T_.tanh(x),
            None,
            T + "test_sigmoid_tanh_big_inputs",
        ),
        (
            "bce_logits_big",
            "binary_cross_entropy_with_logits",
            "logits +-1e4, targets 1, 0, 1",
            (BIG, [1.0, 0.0, 1.0]),
            "float32",
            lambda x, y: F.binary_cross_entropy_with_logits(x, y, "none"),
            lambda T_, x, y: T_.nn.functional.binary_cross_entropy_with_logits(
                x, y, reduction="none"
            ),
            lambda x, y: -(y * np.log(_naive_sigmoid(x)) + (1 - y) * np.log(1 - _naive_sigmoid(x))),
            T + "test_bce_with_logits_big_logits",
        ),
        (
            "cross_entropy_big",
            "cross_entropy",
            "logits [[1e4, 0, -1e4]], target 2",
            ([BIG],),
            "float32",
            lambda x: F.cross_entropy(x, dc.tensor([2])),
            lambda T_, x: T_.nn.functional.cross_entropy(x, T_.tensor([2])),
            lambda x: -np.log(_naive_softmax(x))[:, 2].mean(),
            T + "test_cross_entropy_big_logits",
        ),
        (
            "bce_prob_edges",
            "binary_cross_entropy",
            "p = 0, 1 with the wrong target",
            ([0.0, 1.0], [1.0, 0.0]),
            "float64",
            lambda p, y: F.binary_cross_entropy(p, y, "none"),
            lambda T_, p, y: T_.nn.functional.binary_cross_entropy(p, y, reduction="none"),
            lambda p, y: -(y * np.log(p) + (1 - y) * np.log(1 - p)),
            T + "test_bce_probability_edges",
        ),
        (
            "log_near_zero",
            "log",
            "0, 1e-300, -1",
            ([0.0, 1e-300, -1.0],),
            "float64",
            lambda x: dc.log(x),
            lambda T_, x: T_.log(x),
            None,
            T + "test_log_sqrt_near_zero",
        ),
        (
            "sqrt_near_zero",
            "sqrt",
            "0, 1e-300, -1",
            ([0.0, 1e-300, -1.0],),
            "float64",
            lambda x: dc.sqrt(x),
            lambda T_, x: T_.sqrt(x),
            None,
            T + "test_log_sqrt_near_zero",
        ),
        (
            "var_large_offset",
            "var",
            "1e9 + [0, 1, 2] (two-pass)",
            ([1e9, 1e9 + 1, 1e9 + 2],),
            "float64",
            lambda x: dc.var(x, keepdims=True),
            lambda T_, x: T_.var(x, keepdim=True),
            lambda x: np.atleast_1d(((x * x).mean() - x.mean() ** 2) * len(x) / (len(x) - 1)),
            T + "test_var_two_pass",
        ),
        (
            "exp_overflow",
            "exp",
            "exp(89) and exp(710) overflow float32 to inf",
            ([89.0, 710.0],),
            "float32",
            lambda x: dc.exp(x),
            lambda T_, x: T_.exp(x),
            None,
            T + "test_nan_inf_propagation",
        ),
        (
            "nan_through_relu_max",
            "relu + max",
            "nan input: relu passes nan, max returns nan",
            ([NAN, 1.0, 2.0],),
            "float64",
            lambda x: dc.max(dc.relu(x), keepdims=True),
            lambda T_, x: T_.amax(T_.relu(x), 0, keepdim=True),
            None,
            T + "test_nan_inf_propagation",
        ),
        (
            "nan_through_softmax",
            "softmax",
            "one nan logit",
            ([NAN, 0.0, 1.0],),
            "float64",
            lambda x: dc.softmax(x),
            lambda T_, x: T_.softmax(x, -1),
            None,
            T + "test_nan_inf_propagation",
        ),
    ]
)


def _encode(x: Any) -> Any:
    """JSON-safe list: non-finite floats become the strings 'nan', 'inf', '-inf'."""
    arr = np.asarray(x, dtype=np.float64)
    out = [v if np.isfinite(v) else str(v) for v in arr.ravel().tolist()]
    return out


def run_case(case: Case) -> dict[str, Any]:
    """DiffCore value and gradient of the first output element w.r.t. the first input,
    plus warnings emitted, plus the naive composition."""
    xs = [dc.tensor(v, dtype=case.dtype, requires_grad=True) for v in case.inputs]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = case.dc_fn(*xs)
        seed = np.zeros(out.shape, out.dtype)
        seed.flat[0] = 1
        out.backward(seed)
    result: dict[str, Any] = {
        "id": case.id,
        "op": case.op,
        "description": case.description,
        "dtype": case.dtype,
        "inputs": [_encode(v) for v in case.inputs],
        "value": _encode(out.data),
        "grad_of_first_output": _encode(xs[0].grad),
        "warnings": sorted({str(w.message) for w in caught}),
        "test": case.test,
    }
    if case.naive is not None:
        with np.errstate(all="ignore"):
            arrays = [np.asarray(v, dtype=case.dtype) for v in case.inputs]
            result["naive_value"] = _encode(case.naive(*arrays))
    return result


def environment() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "diffcore": dc.__version__,
        "platform": platform.platform(),
    }


def _fmt(values: list[Any]) -> str:
    """Compact list: 10 significant digits, non-finite values as stored ('nan', 'inf')."""
    parts = []
    for v in values:
        if isinstance(v, str):
            parts.append(v)
        elif v == 0:
            parts.append("-0" if np.signbit(v) else "0")
        else:
            parts.append(f"{v:.10g}")
    return "[" + ", ".join(parts) + "]"


def markdown_table(report: dict[str, Any]) -> str:
    """The stability table of docs/OPS.md, rendered from a report (the JSON file)."""
    rows = [
        "| id | op | dtype | input | DiffCore value | d out[0] / d x | naive NumPy | warnings "
        "| test |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in report["cases"]:
        inputs = " ; ".join(_fmt(v) for v in c["inputs"])
        naive = _fmt(c["naive_value"]) if "naive_value" in c else "-"
        warned = "; ".join(c["warnings"]) or "none"
        test = c["test"].split("::")[1]
        rows.append(
            f"| `{c['id']}` | {c['op']} | {c['dtype']} | {c['description']}: {inputs} "
            f"| {_fmt(c['value'])} | {_fmt(c['grad_of_first_output'])} | {naive} | {warned} "
            f"| `{test}` |"
        )
    return "\n".join(rows)


def main(argv: list[str]) -> None:
    if argv and argv[0] == "--markdown":  # render the committed (or given) JSON, run nothing
        path = Path(argv[1]) if len(argv) > 1 else OUTPUT
        print(markdown_table(json.loads(path.read_text())))
        return
    path = Path(argv[0]) if argv else OUTPUT
    report = {"environment": environment(), "cases": [run_case(c) for c in CASES]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {len(report['cases'])} cases to {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
