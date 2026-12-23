"""Why backward of large ``mul`` and ``relu`` costs so much more than the plain NumPy op, for
docs/LIMITATIONS.md.

All cells use 1024 x 1024 float32 arrays, as the ``large`` cells of ``benchmarks/ops.py`` do, and
1 BLAS thread. Each cell is timed in a fresh process, because the memory allocator remembers what
earlier code did. Cells change one thing at a time:

* ``mul`` and ``relu``: DiffCore forward plus backward from ``grad = None``, as in the benchmark;
* ``mul_numpy``: the arrays that ``mul`` creates, with the same lifetimes, in plain NumPy;
* ``mul_numpy_no_leaf_copy``: the same without the two copies into ``.grad`` (D82);
* ``where_random``: the ``np.where`` call of the ``relu`` backward, on its own;
* ``where_sorted``: the same call with the same values sorted, so that the CPU can predict which
  side each element takes. The amount of work and memory is identical;
* ``multiply`` and ``maximum``: the NumPy forward ops, for scale.

``allocator`` is ``default``, or ``keep`` with ``MALLOC_TRIM_THRESHOLD_`` and
``MALLOC_MMAP_THRESHOLD_`` at 1 GiB, which stops glibc from returning freed memory to the system.
``faults`` counts minor page faults per call: the first touch of memory fresh from the system.

Usage: ``PYTHONPATH=src python scripts/backward_profile.py [output.json]`` takes about half a
minute, writes ``docs/results/backward_profile.json`` and prints the table that
docs/LIMITATIONS.md quotes. Run it with nothing else running. Linux with glibc only.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import timeit
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from _bench import WARMUP, environment, summarize, thread_env  # noqa: E402

import diffcore as dc  # noqa: E402

SIZE = 1024
REPEATS, CALLS = 7, 30
KEEP = {"MALLOC_TRIM_THRESHOLD_": str(2**30), "MALLOC_MMAP_THRESHOLD_": str(2**30)}


def cells() -> dict[str, Callable[[], Any]]:
    rng = np.random.default_rng(0)
    a, b = (rng.standard_normal((SIZE, SIZE)).astype(np.float32) for _ in range(2))
    upstream, zero = np.ones_like(a), np.zeros((), np.float32)
    ta, tb = dc.tensor(a, requires_grad=True), dc.tensor(b, requires_grad=True)
    relu_out = np.maximum(a, 0)
    relu_sorted = np.sort(relu_out, axis=None).reshape(a.shape)
    grads: list[np.ndarray | None] = [None, None]

    def mul() -> None:
        ta.grad = tb.grad = None
        (ta * tb).backward(upstream)

    def relu() -> None:
        ta.grad = None
        ta.relu().backward(upstream)

    def mul_numpy(copy: bool = True) -> None:
        grads[:] = None, None
        out = a * b  # alive until the end, like the output tensor
        root = upstream.astype(out.dtype, copy=True)
        products = [root * a, root * b]
        del root
        for i in range(2):  # the engine drops each product once its leaf has it
            product = products.pop()
            grads[i] = np.array(product, copy=True) if copy else product

    return {
        "multiply": lambda: np.multiply(a, b),
        "mul": mul,
        "mul_numpy": mul_numpy,
        "mul_numpy_no_leaf_copy": lambda: mul_numpy(copy=False),
        "maximum": lambda: np.maximum(a, zero),
        "relu": relu,
        "where_random": lambda: np.where(relu_out <= 0, zero, upstream),
        "where_sorted": lambda: np.where(relu_sorted <= 0, zero, upstream),
    }


def measure(name: str) -> dict[str, Any]:
    """One cell, in this process."""
    fn = cells()[name]
    for _ in range(WARMUP):
        fn()
    before = resource.getrusage(resource.RUSAGE_SELF)
    seconds = [t / CALLS for t in timeit.Timer(fn).repeat(REPEATS, CALLS)]
    after = resource.getrusage(resource.RUSAGE_SELF)
    calls = REPEATS * CALLS
    return summarize(seconds) | {
        "faults": (after.ru_minflt - before.ru_minflt) / calls,
        "system_s": (after.ru_stime - before.ru_stime) / calls,
    }


def spawn(name: str, allocator: str) -> dict[str, Any]:
    env = thread_env("1") | (KEEP if allocator == "keep" else {})
    cmd = [sys.executable, __file__, "--cell", name]
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return {"cell": name, "allocator": allocator} | json.loads(done.stdout)


def markdown(report: dict[str, Any]) -> str:
    rows = {(r["cell"], r["allocator"]): r for r in report["rows"]}
    lines = ["| Cell | default, us | faults | keep, us | faults |", "|---|---|---|---|---|"]
    for name in dict.fromkeys(r["cell"] for r in report["rows"]):
        pair = [rows[name, allocator] for allocator in ("default", "keep")]
        values = [f"{r['median'] * 1e6:,.0f} | {r['faults']:,.0f}" for r in pair]
        lines.append(f"| {name} | {' | '.join(values)} |")
    return "\n".join(lines)


def main() -> None:
    if sys.argv[1:2] == ["--cell"]:
        print(json.dumps(measure(sys.argv[2])))
        return
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/results/backward_profile.json"
    load = os.getloadavg()  # before the measurement adds to it
    report = {
        "environment": environment(),
        "load_average_before": load,
        "settings": {"size": SIZE, "repeats": REPEATS, "calls": CALLS, "warmup": WARMUP}
        | {"keep": KEEP},
        "rows": [spawn(name, allocator) for name in cells() for allocator in ("default", "keep")],
    }
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(markdown(report))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
