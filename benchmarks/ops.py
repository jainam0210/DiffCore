"""Op microbenchmarks (SPEC 6.1, D30).

Ops: add, mul, broadcast add (matrix + row vector), matmul (64, 256 and 1024 square; batched),
sum, mean, relu and softmax, at a small and a large size, in float32.

Columns, all in seconds per call:

* ``numpy``: the plain NumPy computation (softmax with max subtraction, as DiffCore's);
* ``dc_no_grad``: DiffCore forward under ``no_grad`` (no graph);
* ``dc_forward``: DiffCore forward with ``requires_grad`` inputs (builds the graph);
* ``dc_forward_backward``: forward plus ``backward`` with an upstream gradient of ones;
* ``torch_forward`` / ``torch_forward_backward``: the same in torch on CPU (null without torch).

Gradients are reset to None inside every timed call, in both frameworks, so accumulation is
never timed. Each cell: 5 warm-up calls, then ``timeit`` repeats; median and IQR (D30).

Run: ``python benchmarks/ops.py [--quick] [--threads 1|default|both]``
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

import numpy as np
from _bench import main, optional_torch, time_call

import diffcore as dc


def _np_softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# name -> (input shapes per size, numpy fn, diffcore fn, torch fn)
OPS: dict[str, tuple[dict[str, list[tuple[int, ...]]], Callable, Callable, Callable]] = {
    "add": (
        {"small": [(64, 64), (64, 64)], "large": [(1024, 1024), (1024, 1024)]},
        np.add,
        lambda a, b: a + b,
        lambda a, b: a + b,
    ),
    "mul": (
        {"small": [(64, 64), (64, 64)], "large": [(1024, 1024), (1024, 1024)]},
        np.multiply,
        lambda a, b: a * b,
        lambda a, b: a * b,
    ),
    "broadcast_add": (
        {"small": [(64, 64), (64,)], "large": [(1024, 1024), (1024,)]},
        np.add,
        lambda a, b: a + b,
        lambda a, b: a + b,
    ),
    "matmul": (
        {
            "64": [(64, 64), (64, 64)],
            "256": [(256, 256), (256, 256)],
            "1024": [(1024, 1024), (1024, 1024)],
            "batched_32x128": [(32, 128, 128), (32, 128, 128)],
        },
        np.matmul,
        lambda a, b: a @ b,
        lambda a, b: a @ b,
    ),
    "sum": (
        {"small": [(64, 64)], "large": [(1024, 1024)]},
        lambda a: a.sum(axis=1),
        lambda a: a.sum(axis=1),
        lambda a: a.sum(dim=1),
    ),
    "mean": (
        {"small": [(64, 64)], "large": [(1024, 1024)]},
        lambda a: a.mean(axis=1),
        lambda a: a.mean(axis=1),
        lambda a: a.mean(dim=1),
    ),
    "relu": (
        {"small": [(64, 64)], "large": [(1024, 1024)]},
        lambda a: np.maximum(a, 0),
        lambda a: a.relu(),
        lambda a: a.relu(),
    ),
    "softmax": (
        {"small": [(64, 64)], "large": [(1024, 1024)]},
        _np_softmax,
        lambda a: dc.softmax(a, axis=-1),
        lambda a: a.softmax(dim=-1),
    ),
}
QUICK_SIZES = {"small", "64", "batched_32x128"}


def bench_case(fns: tuple, shapes: list[tuple[int, ...]], repeat: int, torch: Any) -> dict:
    np_fn, dc_fn, torch_fn = fns
    rng = np.random.default_rng(0)
    arrays = [rng.standard_normal(s).astype(np.float32) for s in shapes]
    row: dict[str, Any] = {"shapes": shapes, "dtype": "float32"}

    row["numpy"] = time_call(lambda: np_fn(*arrays), repeat)
    plain = [dc.tensor(a) for a in arrays]

    def dc_no_grad() -> None:
        with dc.no_grad():
            dc_fn(*plain)

    row["dc_no_grad"] = time_call(dc_no_grad, repeat)
    leaves = [dc.tensor(a, requires_grad=True) for a in arrays]
    upstream = np.ones_like(dc_fn(*leaves).data)
    row["dc_forward"] = time_call(lambda: dc_fn(*leaves), repeat)

    def dc_forward_backward() -> None:
        for leaf in leaves:
            leaf.grad = None
        dc_fn(*leaves).backward(upstream)

    row["dc_forward_backward"] = time_call(dc_forward_backward, repeat)

    if torch is None:
        row["torch_forward"] = row["torch_forward_backward"] = None
        return row
    t_leaves = [torch.from_numpy(a.copy()).requires_grad_() for a in arrays]
    t_up = torch.ones_like(torch_fn(*t_leaves))

    def torch_forward() -> None:
        torch_fn(*t_leaves)

    def torch_forward_backward() -> None:
        for leaf in t_leaves:
            leaf.grad = None
        torch_fn(*t_leaves).backward(t_up)

    row["torch_forward"] = time_call(torch_forward, repeat)
    row["torch_forward_backward"] = time_call(torch_forward_backward, repeat)
    return row


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch = optional_torch()
    repeat = 3 if args.quick else 7
    results: dict[str, Any] = {"repeat": repeat, "unit": "seconds per call", "ops": {}}
    for name, (sizes, *fns) in OPS.items():
        results["ops"][name] = {}
        for size, shapes in sizes.items():
            if args.quick and size not in QUICK_SIZES:
                continue
            row = bench_case(tuple(fns), shapes, repeat, torch)
            results["ops"][name][size] = row
            cells = "  ".join(
                f"{col} {row[col]['median'] * 1e6:9.1f}us"
                for col in ("numpy", "dc_no_grad", "dc_forward_backward", "torch_forward_backward")
                if row[col] is not None
            )
            print(f"{name:>13} {size:>15}: {cells}", flush=True)
    return results


if __name__ == "__main__":
    main("ops", __doc__.splitlines()[0], run)
