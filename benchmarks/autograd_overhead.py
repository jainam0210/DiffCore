"""Autograd overhead (SPEC 6.2, D30): graph build time, backward time and memory as functions of
graph depth, tensor size and branching factor.

Graphs (float32, ``C = 1.0001``):

* ``depth``: a chain ``h = h * C`` of ``depth`` ops on a tensor of 100 elements, depth 10 to
  10,000 (the backward engine is iterative, D9, so no recursion limit applies).
* ``size``: the same chain at depth 100, for tensors of 1 to 1,000,000 elements.
* ``branching``: 20 levels; at each level ``h`` feeds ``b`` multiplications whose results are
  summed, ``h = h*C_1 + ... + h*C_b`` (``2b - 1`` ops per level), for ``b`` in 1, 2, 4, 8.

For each graph: ``build`` (forward with graph recording), ``backward`` (from an upstream of
ones) and ``numpy`` (the same arithmetic on plain arrays) in seconds, 5 warm-up runs then
``repeat`` timed runs, median and IQR. ``nodes`` is the number of graph nodes. Memory is the
``tracemalloc`` peak of a separate build-plus-backward pass (tracing slows Python down, so it is
never measured during timing), also given per node.

Run: ``python benchmarks/autograd_overhead.py [--quick] [--threads 1|default|both]``
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
from _bench import WARMUP, main, summarize

import diffcore as dc

C = 1.0001


def chain(h: Any, depth: int) -> Any:
    for _ in range(depth):
        h = h * C
    return h


def branched(h: Any, levels: int, branches: int) -> Any:
    consts = [C + 1e-4 * i for i in range(branches)]
    for _ in range(levels):
        out = h * consts[0]
        for c in consts[1:]:
            out = out + h * c
        h = out
    return h


def measure(graph: Callable[[Any], Any], size: int, nodes: int, repeat: int) -> dict[str, Any]:
    """Time build, backward and the NumPy baseline of ``graph``; trace one pass for memory."""
    data = np.random.default_rng(0).standard_normal(size).astype(np.float32)
    upstream = np.ones_like(data)
    build, backward, baseline = [], [], []
    for i in range(WARMUP + repeat):
        x = dc.tensor(data, requires_grad=True)
        t0 = time.perf_counter()
        out = graph(x)
        t1 = time.perf_counter()
        out.backward(upstream)
        t2 = time.perf_counter()
        graph(data)
        t3 = time.perf_counter()
        if i >= WARMUP:
            build.append(t1 - t0)
            backward.append(t2 - t1)
            baseline.append(t3 - t2)
        del out, x
    tracemalloc.start()
    try:
        x = dc.tensor(data, requires_grad=True)
        out = graph(x)
        after_build = tracemalloc.get_traced_memory()[1]
        out.backward(upstream)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {
        "nodes": nodes,
        "size": size,
        "build_s": summarize(build),
        "backward_s": summarize(backward),
        "numpy_s": summarize(baseline),
        "tracemalloc_peak_build_bytes": after_build,
        "tracemalloc_peak_bytes": peak,
        "peak_bytes_per_node": peak / nodes,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    repeat = 3 if args.quick else 11
    depths = [10, 100, 1000] if args.quick else [10, 100, 1000, 10_000]
    sizes = [1, 100, 10_000] if args.quick else [1, 100, 10_000, 1_000_000]
    branches = [1, 2, 4] if args.quick else [1, 2, 4, 8]
    levels = 20
    results: dict[str, Any] = {"repeat": repeat, "dtype": "float32", "depth": {}, "size": {}}
    results["branching"] = {}

    def report(kind: str, key: int, row: dict[str, Any]) -> None:
        print(
            f"{kind:>9} {key:>8}: nodes {row['nodes']:>6}, build "
            f"{row['build_s']['median'] * 1e3:8.3f} ms, backward "
            f"{row['backward_s']['median'] * 1e3:8.3f} ms, numpy "
            f"{row['numpy_s']['median'] * 1e3:8.3f} ms, peak {row['tracemalloc_peak_bytes']:>10} B",
            flush=True,
        )

    for depth in depths:
        row = measure(lambda h, d=depth: chain(h, d), 100, depth, repeat)
        results["depth"][str(depth)] = row
        report("depth", depth, row)
    for size in sizes:
        row = measure(lambda h: chain(h, 100), size, 100, repeat)
        results["size"][str(size)] = row
        report("size", size, row)
    for b in branches:
        row = measure(lambda h, b=b: branched(h, levels, b), 100, levels * (2 * b - 1), repeat)
        row["levels"] = levels
        results["branching"][str(b)] = row
        report("branching", b, row)
    return results


if __name__ == "__main__":
    main("autograd_overhead", __doc__.splitlines()[0], run)
