"""How BLAS thread counts affect DiffCore training on this machine (D105).

Times training epochs of the ``examples/mnist_mlp.py`` model (10,000 images, batch 128) and the
``examples/mnist_cnn.py`` model (2,000 images, batch 64) with ``OMP_NUM_THREADS``,
``OPENBLAS_NUM_THREADS`` and ``MKL_NUM_THREADS`` at 1, 2, 4, 8 and unset. Every (configuration,
round) is a fresh process, because OpenBLAS reads these variables when it is loaded. The order is
shuffled within each round, so that a drift in clock speed or background load does not favour one
configuration.

Each process runs one untimed epoch, then ``EPOCHS`` timed epochs, then:

* ``blas``: ``TRACED_EPOCHS`` extra epochs with a timer around every BLAS call (``np.matmul``
  and the ``dot`` inside ``np.tensordot``), which splits an epoch into BLAS and everything else,
  with the median time per operand shape;
* ``cpu_per_wall_after_matmul``: CPU seconds per wall second in successive 20 ms sleeps after one
  matmul. The process does nothing in them, so anything above 0 is OpenBLAS threads spinning;
* ``python_probe``: the time of a fixed pure-Python loop when the machine is quiet and right after
  a matmul, while those threads spin.

The MLP also runs at 12 and 20 threads, and with these controls, each changing one thing:

* ``timeout``: ``OPENBLAS_THREAD_TIMEOUT=4`` makes idle threads sleep almost at once, no spinning;
* ``pcores``: unset, but restricted to the performance cores of a hybrid CPU (Linux only);
* ``monitor``: the external 1 ms RSS sampler of ``benchmarks/_bench.py`` watches the timed epochs.

Run it on an otherwise idle machine: ``PYTHONPATH=src python scripts/thread_scaling.py [--rounds N]
[--out FILE]``. It needs MNIST in the cache and psutil (the ``bench`` extra), takes about a minute
per round and writes ``docs/results/threads/<UTC timestamp>.json``. ``--markdown FILE`` prints the
table of a report instead.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "examples")]

import mnist_cnn  # noqa: E402
import mnist_mlp  # noqa: E402
from _bench import THREAD_VARS, environment, monitor_rss, monitored_window  # noqa: E402

import diffcore as dc  # noqa: E402
from diffcore import nn, optim  # noqa: E402
from diffcore.data import DataLoader, TensorDataset, load_mnist  # noqa: E402

THREADS = ("1", "2", "4", "8", "unset")
EXTRA_THREADS = ("12", "20")  # MLP only: between 8 and every logical CPU
MODELS = ("mlp", "cnn")
SAMPLES = {"mlp": 10_000, "cnn": 2_000}
BATCH = {"mlp": 128, "cnn": 64}
LR = {"mlp": 1e-3, "cnn": 3e-3}
EPOCHS = {"mlp": 5, "cnn": 3}
TRACED_EPOCHS = 2
PAUSE_S = 1.0  # between processes, to let the CPU cool
P_CORES = Path("/sys/devices/cpu_core/cpus")  # exists on hybrid Intel CPUs under Linux


def configurations() -> list[dict[str, str]]:
    main = [{"model": m, "threads": t, "control": "none"} for m in MODELS for t in THREADS]
    controls = [("8", "timeout"), ("unset", "timeout"), ("1", "monitor"), ("unset", "monitor")]
    if P_CORES.exists():
        controls.append(("unset", "pcores"))
    controls += [(t, "none") for t in EXTRA_THREADS]
    return main + [{"model": "mlp", "threads": t, "control": c} for t, c in controls]


# --------------------------------------------------------------------------- worker
def openblas_threads() -> int | None:
    """The thread count OpenBLAS chose, asked from the library NumPy bundles."""
    libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
    for path in libs.glob("*openblas*"):
        lib = ctypes.CDLL(str(path))
        for name in ("scipy_openblas_get_num_threads64_", "openblas_get_num_threads64_"):
            if hasattr(lib, name):
                return int(getattr(lib, name)())
    return None


@contextmanager
def timed_blas(calls: dict[str, list[float]]) -> Iterator[None]:
    """Record the duration of every ``np.matmul`` and ``tensordot`` -> ``dot`` call by shape."""
    numeric = np._core.numeric
    originals = np.matmul, numeric.dot

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        def timed(a: np.ndarray, b: np.ndarray) -> Any:
            start = time.perf_counter()
            out = fn(a, b)
            calls[f"{a.shape} @ {b.shape}"].append(time.perf_counter() - start)
            return out

        return timed

    np.matmul, numeric.dot = map(wrap, originals)
    try:
        yield
    finally:
        np.matmul, numeric.dot = originals


def spinning() -> list[float]:
    """CPU seconds per wall second in 20 ms sleeps after one matmul."""
    a, b = np.ones((128, 784), np.float32), np.ones((784, 128), np.float32)
    time.sleep(0.3)  # threads of earlier calls go to sleep
    _ = a @ b
    out = []
    for _ in range(8):
        wall, cpu = time.perf_counter(), time.process_time()
        time.sleep(0.02)
        out.append((time.process_time() - cpu) / (time.perf_counter() - wall))
    return out


def python_probe() -> dict[str, float]:
    """Median time of a fixed Python loop, quiet and right after a matmul."""
    a, b = np.ones((128, 784), np.float32), np.ones((784, 128), np.float32)

    def loop() -> float:
        start = time.perf_counter()
        total = 0
        for i in range(100_000):
            total += i
        return time.perf_counter() - start

    time.sleep(0.3)
    for _ in range(20):  # raise the clock from idle
        loop()
    quiet = statistics.median(loop() for _ in range(20))
    after = []
    for _ in range(20):
        _ = a @ b
        after.append(loop())
    return {"quiet_s": quiet, "after_matmul_s": statistics.median(after)}


def worker(model_name: str, data: Path, monitor: Connection | None) -> dict[str, Any]:
    with np.load(data) as npz:
        x, y = npz["x"][: SAMPLES[model_name]], npz["y"][: SAMPLES[model_name]]
    if model_name == "mlp":
        x = x.reshape(len(x), -1)
    loader = DataLoader(TensorDataset(x, y), BATCH[model_name], shuffle=True, seed=0)
    dc.manual_seed(0)
    model = {"mlp": mnist_mlp, "cnn": mnist_cnn}[model_name].build()
    optimizer = optim.Adam(model.parameters(), lr=LR[model_name])
    criterion = nn.CrossEntropyLoss()

    def epoch() -> float:
        start = time.perf_counter()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        return time.perf_counter() - start

    epoch()
    with nullcontext() if monitor is None else monitored_window(monitor):
        before, wall = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
        times = [epoch() for _ in range(EPOCHS[model_name])]
        wall, after = time.perf_counter() - wall, resource.getrusage(resource.RUSAGE_SELF)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    calls: dict[str, list[float]] = defaultdict(list)
    with timed_blas(calls):
        traced = [epoch() for _ in range(TRACED_EPOCHS)]
    return {
        "openblas_threads": openblas_threads(),
        "epoch_s": times,
        "cpu_per_wall": cpu / wall,
        "involuntary_context_switches": after.ru_nivcsw - before.ru_nivcsw,
        "blas": {
            "epoch_s": sum(traced) / TRACED_EPOCHS,
            "blas_s_per_epoch": sum(map(sum, calls.values())) / TRACED_EPOCHS,
            "calls": {
                shape: {"per_epoch": len(t) / TRACED_EPOCHS, "median_s": statistics.median(t)}
                for shape, t in calls.items()
            },
        },
        "cpu_per_wall_after_matmul": spinning(),
        "python_probe": python_probe(),
    }


# --------------------------------------------------------------------------- driver
def spawn(config: dict[str, str], data: Path) -> dict[str, Any]:
    env = {k: v for k, v in os.environ.items() if k not in THREAD_VARS}
    if config["threads"] != "unset":
        env |= dict.fromkeys(THREAD_VARS, config["threads"])
    if config["control"] == "timeout":
        env["OPENBLAS_THREAD_TIMEOUT"] = "4"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "row.json"
        cmd = [sys.executable, __file__, "--worker", config["model"], "--out", str(out)]
        cmd += ["--data", str(data)]
        if config["control"] == "pcores":
            cmd = ["taskset", "-c", P_CORES.read_text().strip(), *cmd]
        if config["control"] != "monitor":
            subprocess.run(cmd, env=env, check=True)
            return json.loads(out.read_text(encoding="utf-8"))

        import psutil

        ours, theirs = Pipe()
        cmd += ["--monitor-fd", str(theirs.fileno())]
        with subprocess.Popen(cmd, env=env, pass_fds=[theirs.fileno()]) as proc:
            theirs.close()
            with ours:
                process = psutil.Process(proc.pid)
                rss = monitor_rss(ours, lambda: process.memory_info().rss)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        return json.loads(out.read_text(encoding="utf-8")) | {"rss_samples": rss["rss_samples"]}


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One line per configuration: medians over rounds, and quartiles of all epoch times."""
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["model"], row["threads"], row["control"]].append(row)
    out = []
    for (model, threads, control), group in groups.items():
        epochs = [t for r in group for t in r["epoch_s"]]
        q1, median, q3 = statistics.quantiles(epochs, n=4, method="inclusive")
        blas = statistics.median(r["blas"]["blas_s_per_epoch"] for r in group)
        rest = statistics.median(
            r["blas"]["epoch_s"] - r["blas"]["blas_s_per_epoch"] for r in group
        )
        probe = [r["python_probe"] for r in group]
        out.append(
            {
                "model": model,
                "threads": threads,
                "control": control,
                "openblas_threads": group[0]["openblas_threads"],
                "epoch_median_s": median,
                "epoch_q1_s": q1,
                "epoch_q3_s": q3,
                "epoch_min_s": min(epochs),
                "blas_s": blas,
                "outside_blas_s": rest,
                "cpu_per_wall": statistics.median(r["cpu_per_wall"] for r in group),
                "python_slowdown": statistics.median(
                    p["after_matmul_s"] / p["quiet_s"] for p in probe
                ),
            }
        )
    return out


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "| Model | Threads | Control | Epoch median (IQR), ms | Fastest, ms | BLAS, ms "
        "| Outside BLAS, ms | CPU s per wall s | Python loop slowdown |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in report["summary"]:
        threads = s["threads"]
        if threads == "unset":
            threads = f"unset ({s['openblas_threads']})"
        ms = {k: f"{v * 1e3:.0f}" for k, v in s.items() if k.endswith("_s")}
        lines.append(
            f"| {s['model'].upper()} | {threads} | {s['control']} "
            f"| {ms['epoch_median_s']} ({ms['epoch_q1_s']}-{ms['epoch_q3_s']}) "
            f"| {ms['epoch_min_s']} | {ms['blas_s']} | {ms['outside_blas_s']} "
            f"| {s['cpu_per_wall']:.1f} | {s['python_slowdown']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None, metavar="FILE")
    parser.add_argument("--worker", choices=MODELS, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--monitor-fd", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.markdown is not None:
        print(markdown(json.loads(args.markdown.read_text(encoding="utf-8"))))
        return
    if args.worker is not None:
        monitor = None if args.monitor_fd is None else Connection(args.monitor_fd)
        args.out.write_text(json.dumps(worker(args.worker, args.data, monitor)), encoding="utf-8")
        return

    created = datetime.now(UTC)
    load_before = os.getloadavg()
    shuffler, rows = random.Random(0), []
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "mnist.npz"  # decoded once, not in every process
        x, y = load_mnist("train", flatten=False, download=False)
        np.savez(data, x=x[: max(SAMPLES.values())], y=y[: max(SAMPLES.values())])
        for r in range(args.rounds):
            configs = configurations()
            shuffler.shuffle(configs)
            for config in configs:
                time.sleep(PAUSE_S)
                row = {"round": r, **config, **spawn(config, data)}
                rows.append(row)
                print(
                    f"round {r} {config['model']} threads={config['threads']} "
                    f"{config['control']}: {statistics.median(row['epoch_s']) * 1e3:.0f} ms/epoch",
                    flush=True,
                )
    order = {tuple(c.values()): i for i, c in enumerate(configurations())}
    report = {
        "created_utc": created.isoformat(timespec="seconds"),
        "environment": environment(),
        "load_average_before": load_before,
        "settings": {
            "rounds": args.rounds,
            "epochs_per_round": EPOCHS,
            "traced_epochs_per_round": TRACED_EPOCHS,
            "samples": SAMPLES,
            "batch_size": BATCH,
        },
        "summary": sorted(
            summarize(rows), key=lambda s: order[s["model"], s["threads"], s["control"]]
        ),
        "rows": rows,
    }
    out = args.out or ROOT / f"docs/results/threads/{created:%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(markdown(report))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
