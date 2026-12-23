"""MNIST training: DiffCore against torch on CPU (SPEC 6.5).

Both frameworks train the model chosen by ``--model`` with cross-entropy and Adam for ``--epochs``
epochs, at the learning rate and batch size its example's sweep chose:

* ``mlp`` (default): the ``examples/mnist_mlp.py`` model (784-128-64-10, ReLU), lr 1e-3, batch 128;
* ``cnn``: the ``examples/mnist_cnn.py`` model (two convolutions, 784-64-10), lr 3e-3, batch 64.

Both models write the same file name, so give each its own ``--out``. What is held equal:

* **same seed**: run ``i`` uses seed ``--seed + i`` (0, 1, 2 by default) in both frameworks and
  both modes, for the initial weights and the batch order. The spread over the runs is therefore
  a spread over seeds, and frameworks are compared seed by seed;
* **same initial weights**: DiffCore initialises the model under ``dc.manual_seed(seed)``; the
  torch model loads a copy of that state dict. Each worker hashes and counts the parameters of
  the model it is about to train, just before the first update. The comparison fails if any two
  workers of one run differ, or if two runs have the same weights or batch order;
* **same batch order**: both iterate the index batches of one seeded DiffCore ``DataLoader``
  (the SHA-256 of the full order is recorded per run so the two can be compared);
* **same data**: the first 55,000 training images (D33) and the 10,000 test images.

Every (mode, framework, run) is a fresh subprocess, so memory and timings do not leak between
runs; frameworks alternate within each repeat. ``N`` runs (default 3) of each mode, at 1 thread
and at the machine default (``--threads both``). The two modes train identically but never share
a process, so no memory probe runs while the clock does:

* ``timing``: time per epoch, total training time, train loss per epoch (sample-weighted mean)
  and test accuracy (evaluated once after training);
* ``memory``: this driver samples the worker's RSS from outside, about every ``RSS_INTERVAL_S``
  (1 ms), only between the start of the first training step and the end of the last. Reported:
  the baseline just before the first step (interpreter, libraries, data and model), the sampled
  maximum and their difference. The maximum is a lower bound: memory held for less than the gap
  between two samples can be missed, and steps that reuse memory freed during setup do not raise
  RSS. Two other numbers are kept apart from it.
  ``process_lifetime_peak_rss_bytes`` is the high-water mark since the process started, imports
  and data loading included. ``tracemalloc_peak_bytes_20_steps`` (DiffCore only; torch
  allocations are invisible to tracemalloc) comes from 20 extra steps after the window.

Requires torch (the ``ref`` extra) and psutil (the ``bench`` extra). Use
``scripts/run_mnist_comparison.sh`` for the full run.

Run: ``python benchmarks/mnist_compare.py [--quick] [--model mlp|cnn] [--runs 3]
[--epochs 5]``
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
from _bench import (
    main,
    monitor_rss,
    monitored_window,
    openblas_threads,
    optional_torch,
    process_lifetime_peak_rss,
    summarize,
)

import diffcore as dc
from diffcore import nn, optim
from diffcore.data import DataLoader, TensorDataset, load_mnist, synthetic
from diffcore.data.mnist import MEAN, STD

MODELS = ("mlp", "cnn")
LR = {"mlp": 1e-3, "cnn": 3e-3}  # LR and BATCH of examples/mnist_mlp.py and mnist_cnn.py
BATCH = {"mlp": 128, "cnn": 64}
TRACED_STEPS = 20
MODES = ("timing", "memory")
FRAMEWORKS = ("diffcore", "torch")


def build(model: str = "mlp") -> nn.Sequential:
    """The examples/mnist_mlp.py or examples/mnist_cnn.py model."""
    if model == "cnn":
        return nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
    return nn.Sequential(
        nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)
    )


def load_data(args: argparse.Namespace) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if args.synthetic:
        data = {
            "train": synthetic.make_fake_digits(6000, seed=0),
            "test": synthetic.make_fake_digits(1000, seed=2),
        }
        data = {k: ((x - np.float32(MEAN)) / np.float32(STD), y) for k, (x, y) in data.items()}
    else:
        data = {s: load_mnist(s, root=args.root) for s in ("train", "test")}
    if args.model == "cnn":
        data = {k: (x.reshape(-1, 1, 28, 28), y) for k, (x, y) in data.items()}
    if args.train_subset is not None:
        x, y = data["train"]
        data["train"] = (x[: args.train_subset], y[: args.train_subset])
    return data


def batch_order(n: int, epochs: int, seed: int, batch: int) -> list[list[np.ndarray]]:
    """Index batches of every epoch, from the same seeded DataLoader DiffCore training uses."""
    loader = DataLoader(TensorDataset(np.arange(n)), batch_size=batch, shuffle=True, seed=seed)
    return [[item[0].data for item in loader] for _ in range(epochs)]


# --------------------------------------------------------------------------- one run (worker)
@dataclass
class Trainee:
    """A constructed model and what a worker does with it, in either framework."""

    model: Any
    named_parameters: Callable[[], list[tuple[str, np.ndarray]]]  # the model's live values
    num_parameters: Callable[[], int]
    step: Callable[[np.ndarray, np.ndarray], float]
    evaluate: Callable[[np.ndarray], np.ndarray]


def parameters_sha256(named: Iterable[tuple[str, np.ndarray]]) -> str:
    """SHA-256 of the names, dtypes, shapes and values of ``named``, in name order."""
    digest = hashlib.sha256()
    for name, value in sorted(named, key=lambda item: item[0]):
        digest.update(repr((name, value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def train(
    trainee: Trainee, x: np.ndarray, y: np.ndarray, order: list[list[np.ndarray]]
) -> tuple[list[float], list[float]]:
    """Train on every batch of ``order``; returns the time and mean loss of each epoch."""
    epoch_times, epoch_loss = [], []
    for epoch_batches in order:
        total = 0.0
        start = time.perf_counter()
        for idx in epoch_batches:
            total += trainee.step(x[idx], y[idx]) * len(idx)
        epoch_times.append(time.perf_counter() - start)
        epoch_loss.append(total / len(x))
    return epoch_times, epoch_loss


def thread_counts(framework: str) -> dict[str, int | None]:
    """The thread counts this worker runs with. A DiffCore worker never imports torch, so its
    torch count is None; the environment block of the driver has the count torch would use."""
    torch = optional_torch() if framework == "torch" else None
    return {
        "openblas_num_threads": openblas_threads(),
        "torch_num_threads": None if torch is None else torch.get_num_threads(),
    }


def worker(args: argparse.Namespace, monitor: Connection | None = None) -> dict[str, Any]:
    """One run. ``args.mode == 'memory'`` needs ``monitor``, the pipe to :func:`monitor_rss`."""
    data = load_data(args)
    x_train, y_train = data["train"]
    order = batch_order(len(x_train), args.epochs, args.seed, BATCH[args.model])
    dc.manual_seed(args.seed)
    dc_model = build(args.model)
    if args.framework == "diffcore":
        trainee = _diffcore_fns(dc_model, LR[args.model])
    else:
        trainee = _torch_fns(dc_model.state_dict(), args.threads, args.model)
    row = {
        "framework": args.framework,
        "mode": args.mode,
        "run_index": args.run_index,
        "seed": args.seed,
        "epochs": args.epochs,
        "train_samples": len(x_train),
        "batch_order_sha256": hashlib.sha256(
            b"".join(b.tobytes() for e in order for b in e)
        ).hexdigest(),
        # of the model trained below, not of the state dict it was built from
        "params": trainee.num_parameters(),
        "initial_parameters_sha256": parameters_sha256(trainee.named_parameters()),
        "model": repr(trainee.model),
    }
    if args.mode == "timing":
        epoch_times, epoch_loss = train(trainee, x_train, y_train, order)
        x_test, y_test = data["test"]
        accuracy = float(np.mean(trainee.evaluate(x_test).argmax(axis=1) == y_test))
        return row | {
            "threads": thread_counts(args.framework),
            "epoch_time_s": epoch_times,
            "total_train_time_s": float(sum(epoch_times)),
            "train_loss": epoch_loss,
            "final_train_loss": epoch_loss[-1],
            "test_accuracy": accuracy,
        }

    with monitored_window(monitor):
        train(trainee, x_train, y_train, order)
    lifetime_peak, source = process_lifetime_peak_rss()  # before tracing adds its own memory
    traced_peak = None
    if args.framework == "diffcore":
        tracemalloc.start()
        for idx in order[0][:TRACED_STEPS]:
            trainee.step(x_train[idx], y_train[idx])
        traced_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return row | {
        "threads": thread_counts(args.framework),  # read last, so that no measurement sees it
        "process_lifetime_peak_rss_bytes": lifetime_peak,
        "process_lifetime_peak_rss_source": source,
        "tracemalloc_peak_bytes_20_steps": traced_peak,
    }


def _diffcore_fns(model: nn.Module, lr: float) -> Trainee:
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    def step(x: np.ndarray, y: np.ndarray) -> float:
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(dc.from_numpy(x)), dc.from_numpy(y))
        loss.backward()
        optimizer.step()
        return loss.item()

    def evaluate(x: np.ndarray) -> np.ndarray:
        model.eval()
        with dc.no_grad():
            return model(dc.from_numpy(x)).data

    def named_parameters() -> list[tuple[str, np.ndarray]]:
        return [(name, p.data) for name, p in model.named_parameters()]

    return Trainee(model, named_parameters, model.num_parameters, step, evaluate)


def _torch_model(torch: Any, model: str) -> Any:
    """:func:`build` in torch, with the same parameter names."""
    if model == "cnn":
        return torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(8, 16, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Flatten(),
            torch.nn.Linear(16 * 7 * 7, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 10),
        )
    return torch.nn.Sequential(
        torch.nn.Linear(784, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 10),
    )


def _torch_fns(initial: dict[str, np.ndarray], threads: str, model_name: str) -> Trainee:
    torch = optional_torch()
    if torch is None:
        raise SystemExit("mnist_compare needs torch: pip install -e '.[ref]'")
    if threads == "1":
        torch.set_num_threads(1)
    model = _torch_model(torch, model_name)
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in initial.items()})
    optimizer = torch.optim.Adam(model.parameters(), lr=LR[model_name])
    criterion = torch.nn.CrossEntropyLoss()

    def step(x: np.ndarray, y: np.ndarray) -> float:
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(torch.from_numpy(x)), torch.from_numpy(y))
        loss.backward()
        optimizer.step()
        return loss.item()

    def evaluate(x: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()

    def named_parameters() -> list[tuple[str, np.ndarray]]:
        return [(name, p.detach().numpy()) for name, p in model.named_parameters()]

    def num_parameters() -> int:
        return sum(p.numel() for p in model.parameters())

    return Trainee(model, named_parameters, num_parameters, step, evaluate)


# --------------------------------------------------------------------------- driver
def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", choices=MODELS, default="mlp", help="which example's model")
    parser.add_argument("--runs", type=int, default=None, help="N (default 3; 1 with --quick)")
    parser.add_argument("--epochs", type=int, default=None, help="default 5; 1 with --quick")
    parser.add_argument("--seed", type=int, default=0, help="seed of run 0; run i uses seed + i")
    parser.add_argument("--train-subset", type=int, default=None, help="default all; --quick 5000")
    parser.add_argument(
        "--root",
        default=None,
        help="MNIST cache directory (default: $DIFFCORE_DATA or ~/.cache/diffcore/mnist)",
    )
    parser.add_argument("--synthetic", action="store_true", help="fake digits (offline check)")


def spawn_worker(framework: str, mode: str, run_index: int, passthrough: list[str]) -> dict:
    """Run one worker subprocess, monitoring its RSS from this process in ``memory`` mode."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "row.json"
        cmd = [sys.executable, __file__, "--worker", framework, "--mode", mode]
        cmd += ["--run-index", str(run_index), "--json", str(out), *passthrough]
        if mode == "timing":
            subprocess.run(cmd, check=True)
            return json.loads(out.read_text(encoding="utf-8"))

        import psutil

        ours, theirs = Pipe()
        cmd += ["--monitor-fd", str(theirs.fileno())]
        rss, error = {}, None
        with subprocess.Popen(cmd, pass_fds=[theirs.fileno()]) as proc:
            theirs.close()  # so that a worker that dies closes the pipe
            with ours:  # closed before Popen waits, so a waiting worker cannot hang
                try:
                    process = psutil.Process(proc.pid)
                    rss = monitor_rss(ours, lambda: process.memory_info().rss)
                except Exception as exc:
                    error = exc
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd) from error
        if error is not None:
            raise error
        return json.loads(out.read_text(encoding="utf-8")) | rss


def check_identical(row: dict[str, Any], reference: dict[str, Any]) -> None:
    """Raise unless ``row`` used the same seed, initial parameters and batch order as
    ``reference``, the first worker of the same run."""
    for key in ("seed", "initial_parameters_sha256", "params", "batch_order_sha256"):
        if row[key] != reference[key]:
            a, b = (f"{r['framework']} {r['mode']} run {r['run_index']}" for r in (reference, row))
            raise RuntimeError(f"{key} differs: {a} has {reference[key]}, {b} has {row[key]}")


def check_seeds_differ(references: list[dict[str, Any]]) -> None:
    """Raise if two runs share their initial parameters or batch order: the seed had no effect,
    and the spread over the runs would not be a spread over seeds."""
    for key in ("initial_parameters_sha256", "batch_order_sha256"):
        if len({r[key] for r in references}) != len(references):
            raise RuntimeError(f"two runs with different seeds have the same {key}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    if optional_torch() is None:
        raise SystemExit("mnist_compare needs torch: pip install -e '.[ref]'")
    if importlib.util.find_spec("psutil") is None:
        raise SystemExit("mnist_compare needs psutil: pip install -e '.[bench]'")
    runs = args.runs or (1 if args.quick else 3)
    epochs = args.epochs or (1 if args.quick else 5)
    subset = args.train_subset or (5000 if args.quick else None)
    load_data(args)  # download (if needed) before any timed worker starts
    seeds = [args.seed + i for i in range(runs)]
    passthrough = ["--epochs", str(epochs), "--threads", args.threads]
    passthrough += ["--model", args.model]
    if subset is not None:
        passthrough += ["--train-subset", str(subset)]
    if args.root is not None:
        passthrough += ["--root", args.root]
    if args.synthetic:
        passthrough.append("--synthetic")

    rows: list[dict[str, Any]] = []
    references: dict[int, dict[str, Any]] = {}  # the first worker of each run
    for mode in MODES:
        for i, seed in enumerate(seeds):
            for framework in FRAMEWORKS:
                row = spawn_worker(framework, mode, i, [*passthrough, "--seed", str(seed)])
                rows.append(row)
                check_identical(row, references.setdefault(i, row))
                print(f"{mode} run {i} (seed {seed}) {framework:>8}: {_describe(row)}", flush=True)
        check_seeds_differ(list(references.values()))
    summary: dict[str, Any] = {}
    for framework in FRAMEWORKS:
        timing, memory = (
            [r for r in rows if r["framework"] == framework and r["mode"] == mode] for mode in MODES
        )
        summary[framework] = {
            "params": timing[0]["params"],
            "time_per_epoch_s": summarize([t for r in timing for t in r["epoch_time_s"]]),
        }
        for key in ("total_train_time_s", "final_train_loss", "test_accuracy"):
            summary[framework][key] = summarize([r[key] for r in timing])
        for key in (
            "rss_baseline_bytes",
            "rss_sampled_max_bytes",
            "rss_increase_bytes",
            "process_lifetime_peak_rss_bytes",
        ):
            summary[framework][key] = summarize([r[key] for r in memory])
    return {
        "model": args.model,
        "runs": runs,
        "seeds": seeds,
        "epochs": epochs,
        "train_subset": subset,
        "lr": LR[args.model],
        "batch_size": BATCH[args.model],
        "data": "synthetic" if args.synthetic else "MNIST",
        # within each run, between the frameworks and modes; check_identical raised otherwise
        "identical_batch_order_and_init": True,
        "summary": summary,
        "timing_runs": [r for r in rows if r["mode"] == "timing"],
        "memory_runs": [r for r in rows if r["mode"] == "memory"],
    }


def _describe(row: dict[str, Any]) -> str:
    if row["mode"] == "timing":
        return (
            f"{np.mean(row['epoch_time_s']):.2f} s/epoch, final train loss "
            f"{row['final_train_loss']:.4f}, test acc {row['test_accuracy']:.4f}"
        )
    return (
        f"RSS {row['rss_baseline_bytes'] / 2**20:.0f} MiB before training, sampled maximum "
        f"{row['rss_sampled_max_bytes'] / 2**20:.0f} MiB ({row['rss_samples']} samples)"
    )


def _worker_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=FRAMEWORKS, dest="framework")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--monitor-fd", type=int, default=None)
    parser.add_argument("--run-index", type=int, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", required=True)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--root", default=None)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    monitor = None if args.monitor_fd is None else Connection(args.monitor_fd)
    args.json.write_text(json.dumps(worker(args, monitor)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main(sys.argv[1:])
    else:
        main("mnist_compare", __doc__.splitlines()[0], run, add_arguments)
