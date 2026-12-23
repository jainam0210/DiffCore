"""Shared benchmark harness (D30): command line, thread pinning, environment block, timing,
external memory monitoring and raw JSON output.

Every benchmark script calls :func:`main` with a worker function. ``--threads both`` (the
default) reruns the script in two fresh subprocesses, one pinned to 1 thread and one at the
machine default, because BLAS libraries read ``OMP_NUM_THREADS`` and friends only when they are
loaded. A process whose environment does not match its ``--threads`` mode re-executes itself
with the right environment before doing any work.

Each run writes ``<script>_threads-<mode>.json`` into ``benchmarks/results/<UTC timestamp>/``
(``<UTC timestamp>-quick/`` for ``--quick`` runs, which are smoke tests, not results). Every
file holds the environment block (CPU, OS, Python, NumPy, torch, BLAS from
``np.show_config(mode='dicts')``, thread settings, git commit) and the raw measurements.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import timeit
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
WARMUP = 5  # D30: five warm-up runs before timing
MIN_REPEAT_S = 0.05  # one timeit repeat lasts at least this long ...
MAX_CALLS = 1_000_000  # ... unless it already makes this many calls
RSS_INTERVAL_S = 0.001  # pause between two RSS samples of the external monitor


def timing_constants() -> dict[str, float]:
    """Every constant above that affects a measurement, for the manifest of a final run."""
    return {
        "WARMUP": WARMUP,
        "MIN_REPEAT_S": MIN_REPEAT_S,
        "MAX_CALLS": MAX_CALLS,
        "RSS_INTERVAL_S": RSS_INTERVAL_S,
    }


# --------------------------------------------------------------------------- command line
def main(
    name: str,
    description: str,
    worker: Callable[[argparse.Namespace], dict[str, Any]],
    add_arguments: Callable[[argparse.ArgumentParser], None] | None = None,
    argv: list[str] | None = None,
) -> Path:
    """Parse the common flags, then either fan out over thread modes or run ``worker`` once in
    this process and write its result. Returns the results directory."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true", help="small sizes: a smoke test only")
    parser.add_argument("--threads", choices=["1", "default", "both"], default="both")
    parser.add_argument("--out", type=Path, default=None, help="results directory")
    if add_arguments is not None:
        add_arguments(parser)
    args = parser.parse_args(argv)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if args.threads != "both":
        _ensure_thread_env(args.threads)  # may re-execute: before anything touches the disk
    out = args.out or new_results_dir(args.quick)
    out.mkdir(parents=True, exist_ok=True)

    if args.threads == "both":
        child_argv = _strip_options(raw_argv, ("--threads", "--out"))
        for mode in ("1", "default"):
            cmd = [sys.executable, sys.argv[0], *child_argv, "--threads", mode, "--out", str(out)]
            print(f"== {name}: threads={mode}", flush=True)
            subprocess.run(cmd, env=thread_env(mode), check=True)
        print(f"results in {out}")
        return out

    torch = optional_torch()
    if torch is not None and args.threads == "1":
        torch.set_num_threads(1)
    result = worker(args)
    record = {
        "benchmark": name,
        "quick": args.quick,
        "threads": args.threads,
        "argv": raw_argv,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": environment(),
        "results": result,
    }
    path = out / f"{name}_threads-{args.threads}.json"
    path.write_text(json.dumps(record, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return out


def new_results_dir(quick: bool) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return RESULTS / (stamp + ("-quick" if quick else ""))


def _strip_options(argv: list[str], options: tuple[str, ...]) -> list[str]:
    """Remove ``--opt value`` and ``--opt=value`` occurrences of ``options`` from ``argv``."""
    out, skip = [], False
    for item in argv:
        if skip:
            skip = False
            continue
        if item in options:
            skip = True
            continue
        if any(item.startswith(opt + "=") for opt in options):
            continue
        out.append(item)
    return out


# --------------------------------------------------------------------------- threads
def thread_env(mode: str) -> dict[str, str]:
    """A copy of ``os.environ`` pinned to one thread (``'1'``) or with the pins removed
    (``'default'``, the machine default)."""
    env = dict(os.environ)
    for var in THREAD_VARS:
        if mode == "1":
            env[var] = "1"
        else:
            env.pop(var, None)
    return env


def _ensure_thread_env(mode: str) -> None:
    """Re-execute this process if its thread variables do not match ``mode``."""
    wanted = thread_env(mode)
    if all(os.environ.get(v) == wanted.get(v) for v in THREAD_VARS):
        return
    os.execve(sys.executable, [sys.executable, *sys.argv], wanted)


def openblas_threads() -> int | None:
    """The thread count OpenBLAS uses in this process, asked from the library NumPy bundles.
    None when NumPy was built with another BLAS."""
    libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
    for path in libs.glob("*openblas*"):
        lib = ctypes.CDLL(str(path))
        for name in ("scipy_openblas_get_num_threads64_", "openblas_get_num_threads64_"):
            if hasattr(lib, name):
                return int(getattr(lib, name)())
    return None


def optional_torch() -> Any | None:
    """``torch`` if installed (the ``ref`` extra), else None. Benchmarks may use torch (rule 3)."""
    try:
        import torch
    except ImportError:
        return None
    return torch


# --------------------------------------------------------------------------- environment
def environment() -> dict[str, Any]:
    import diffcore

    torch = optional_torch()
    try:
        import psutil

        cpus = {"logical": psutil.cpu_count(), "physical": psutil.cpu_count(logical=False)}
        memory_gb = round(psutil.virtual_memory().total / 2**30, 2)
    except ImportError:
        cpus, memory_gb = {"logical": os.cpu_count(), "physical": None}, None
    return {
        "cpu": _cpu_model(),
        "cpu_count": cpus,
        "memory_gb": memory_gb,
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "diffcore": diffcore.__version__,
        "diffcore_path": str(Path(diffcore.__file__).parent),
        "torch": None if torch is None else torch.__version__,
        "blas": _numpy_config(),
        "threads": {
            "env": {v: os.environ.get(v) for v in THREAD_VARS},
            "torch_num_threads": None if torch is None else torch.get_num_threads(),
            "openblas_num_threads": openblas_threads(),
        },
        "git": _git(),
    }


def _cpu_model() -> str:
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _numpy_config() -> Any:
    try:
        config = np.show_config(mode="dicts")
        deps = config.get("Build Dependencies", {})
        return {"blas": deps.get("blas"), "lapack": deps.get("lapack")}
    except Exception as exc:  # probing must never break a benchmark
        return {"error": f"{type(exc).__name__}: {exc}"}


def _git() -> dict[str, Any]:
    """Commit and dirty flag of the checkout (read-only git)."""

    def run(*cmd: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *cmd], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


# --------------------------------------------------------------------------- timing
def time_call(fn: Callable[[], Any], repeat: int, min_time: float = MIN_REPEAT_S) -> dict[str, Any]:
    """D30 microbenchmark: ``WARMUP`` warm-up calls, then ``timeit`` with ``repeat`` repeats of
    ``number`` calls each (``number`` chosen so one repeat takes at least ``min_time`` s).
    Returns seconds per call: median, first and third quartile, IQR, and the raw repeats."""
    for _ in range(WARMUP):
        fn()
    timer = timeit.Timer(fn)
    number = 1
    while True:
        elapsed = timer.timeit(number)
        if elapsed >= min_time or number >= MAX_CALLS:
            break
        number *= 10 if elapsed < min_time / 10 else 2
    per_call = [t / number for t in timer.repeat(repeat=repeat, number=number)]
    return summarize(per_call) | {"number": number}


def summarize(samples: list[float]) -> dict[str, Any]:
    """Median, quartiles and IQR of ``samples`` (with fewer than 2 samples, IQR is 0)."""
    s = sorted(samples)
    if len(s) >= 2:
        q1, _, q3 = statistics.quantiles(s, n=4, method="inclusive")
    else:
        q1 = q3 = s[0]
    return {"median": statistics.median(s), "q1": q1, "q3": q3, "iqr": q3 - q1, "samples": s}


# --------------------------------------------------------------------------- memory
# The monitored process and its monitor share a pipe and move in lockstep: "ready" -> baseline
# -> "go" -> the window, sampled from outside -> "done" -> "ack". The monitored process waits at
# both ends, so nothing it does before or after the window is ever sampled.
def _expect(conn: Connection, message: bytes) -> None:
    got = conn.recv_bytes()  # EOFError if the other process died
    if got != message:
        raise RuntimeError(f"memory monitor: expected {message!r}, got {got!r}")


@contextmanager
def monitored_window(conn: Connection) -> Iterator[None]:
    """The code to measure, in the monitored process; :func:`monitor_rss` runs at the other end."""
    conn.send_bytes(b"ready")
    _expect(conn, b"go")
    yield
    conn.send_bytes(b"done")
    _expect(conn, b"ack")


def monitor_rss(
    conn: Connection, read_rss: Callable[[], int], interval: float = RSS_INTERVAL_S
) -> dict[str, Any]:
    """Sample ``read_rss()`` (bytes, of the other process) about every ``interval`` seconds while
    the other end of ``conn`` is inside :func:`monitored_window`.

    The baseline is read just before the window opens. The sampled maximum is a lower bound on
    the true peak: memory held for less than the gap between two samples can be missed, so the
    largest gap is reported too."""
    _expect(conn, b"ready")
    baseline = peak = read_rss()
    conn.send_bytes(b"go")
    start = last = time.perf_counter()
    samples, gap, running = 0, 0.0, True
    while running:
        running = not conn.poll(interval)  # returns early when the window closes
        peak = max(peak, read_rss())
        now = time.perf_counter()
        samples, gap, last = samples + 1, max(gap, now - last), now
    _expect(conn, b"done")
    conn.send_bytes(b"ack")
    return {
        "rss_baseline_bytes": baseline,
        "rss_sampled_max_bytes": peak,
        "rss_increase_bytes": peak - baseline,
        "rss_interval_s": interval,
        "rss_samples": samples,
        "rss_largest_gap_s": gap,
        "rss_window_s": last - start,
    }


def process_lifetime_peak_rss() -> tuple[int, str]:
    """High-water mark of this process's RSS since it started, in bytes, and its source.

    ``VmHWM`` is preferred where it exists: Linux carries ``ru_maxrss`` across ``exec``, so a
    subprocess starts from the peak of the process that launched it."""
    try:
        with open("/proc/self/status", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024, "VmHWM"
    except OSError:
        pass
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == "darwin" else 1024), "ru_maxrss"


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialise {type(value).__name__}")
