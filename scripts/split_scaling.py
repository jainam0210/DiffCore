"""Cost of backward through many ``split`` chunks (REVIEW R25, D106), for docs/LIMITATIONS.md.

Each chunk is its own slice node, and the backward of a slice builds a gradient of the size of the
whole parent. ``n`` chunks of an ``(n, WIDTH)`` tensor therefore allocate ``n * n * WIDTH``
elements. The script counts the elements requested from ``np.zeros`` during backward (exact, the
same on every machine) and times backward, for three ways to compute the same gradient:

* ``flat``: ``split(x, 1)``, one op per chunk, ``cat``;
* ``two_level``: split into ``sqrt(n)`` pieces first and split each piece again;
* ``whole``: the op applied to the whole tensor, no split.

Usage: ``PYTHONPATH=src python scripts/split_scaling.py [output.json]`` writes
``docs/results/split_scaling.json`` and prints the table that docs/LIMITATIONS.md quotes.
"""

from __future__ import annotations

import json
import math
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

import diffcore as dc

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (64, 256, 1024, 4096)
WIDTH = 64
REPEATS = 5


def flat(x: dc.Tensor) -> dc.Tensor:
    return dc.cat([chunk * 2.0 for chunk in dc.split(x, 1)])


def two_level(x: dc.Tensor) -> dc.Tensor:
    size = math.isqrt(len(x))
    return dc.cat([chunk * 2.0 for piece in dc.split(x, size) for chunk in dc.split(piece, 1)])


def whole(x: dc.Tensor) -> dc.Tensor:
    return x * 2.0


VARIANTS: dict[str, Callable[[dc.Tensor], dc.Tensor]] = {
    "flat": flat,
    "two_level": two_level,
    "whole": whole,
}


def backward_zeros(fn: Callable[[dc.Tensor], dc.Tensor], n: int) -> int:
    """Elements requested from ``np.zeros`` during one backward."""
    x = dc.tensor(np.ones((n, WIDTH), np.float32), requires_grad=True)
    out = fn(x).sum()
    zeros, total = np.zeros, 0

    def counting(shape: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal total
        result = zeros(shape, *args, **kwargs)
        total += result.size
        return result

    with mock.patch.object(np, "zeros", counting):
        out.backward()
    np.testing.assert_array_equal(x.grad, np.full((n, WIDTH), 2.0, np.float32))
    return total


def backward_seconds(fn: Callable[[dc.Tensor], dc.Tensor], n: int) -> list[float]:
    times = []
    for _ in range(REPEATS):
        x = dc.tensor(np.ones((n, WIDTH), np.float32), requires_grad=True)
        out = fn(x).sum()
        start = time.perf_counter()
        out.backward()
        times.append(time.perf_counter() - start)
    return times


def measure() -> dict[str, Any]:
    rows = [
        {
            "variant": name,
            "n": n,
            "zeros_elements": backward_zeros(fn, n),
            "backward_s": backward_seconds(fn, n),
        }
        for name, fn in VARIANTS.items()
        for n in LENGTHS
    ]
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    return {"environment": environment, "width": WIDTH, "rows": rows}


def markdown(report: dict[str, Any]) -> str:
    cells = {
        (r["variant"], r["n"]): f"{r['zeros_elements']:,} / "
        f"{statistics.median(r['backward_s']) * 1e3:.2f} ms"
        for r in report["rows"]
    }
    lines = ["| Chunks n | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    lines += [f"| {n} | " + " | ".join(cells[v, n] for v in VARIANTS) + " |" for n in LENGTHS]
    return "\n".join(lines)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/results/split_scaling.json"
    report = measure()
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(markdown(report))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
