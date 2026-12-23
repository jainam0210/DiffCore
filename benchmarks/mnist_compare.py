"""MNIST training: DiffCore against torch on CPU (SPEC 6.5).

Both frameworks train the ``examples/mnist_mlp.py`` model (784-128-64-10, ReLU) with
cross-entropy and Adam (lr 1e-3, the MLP sweep's choice), batch 128, for ``--epochs`` epochs:

* **same initial weights**: DiffCore initialises the model under ``dc.manual_seed(seed)``; the
  torch model loads a copy of that state dict;
* **same batch order**: both iterate the index batches of one seeded DiffCore ``DataLoader``
  (the SHA-256 of the full order is recorded per run so the two can be compared);
* **same data**: the first 55,000 training images (D33) and the 10,000 test images.

Every (framework, run) is a fresh subprocess, so peak memory and timings do not leak between
runs; frameworks alternate within each repeat. ``N`` runs (default 3), at 1 thread and at the
machine default (``--threads both``). Per run: time per epoch, total training time, train loss
per epoch (sample-weighted mean), test accuracy (evaluated once after training), parameter count,
peak RSS (psutil, sampled after every batch, plus ``ru_maxrss``) and, for DiffCore, the
``tracemalloc`` peak of 20 extra training steps traced after the timed run (tracing distorts
timing, so it never runs during it; torch allocations are invisible to tracemalloc).

Requires torch (the ``ref`` extra) and psutil (the ``bench`` extra). Use
``scripts/run_mnist_comparison.sh`` for the full run.

Run: ``python benchmarks/mnist_compare.py [--quick] [--runs 3] [--epochs 5]``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
from _bench import main, optional_torch, summarize

import diffcore as dc
from diffcore import nn, optim
from diffcore.data import DataLoader, TensorDataset, load_mnist, synthetic
from diffcore.data.mnist import MEAN, STD

LR, BATCH = 1e-3, 128
TRACED_STEPS = 20


def build() -> nn.Sequential:
    """The examples/mnist_mlp.py model."""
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
    if args.train_subset is not None:
        x, y = data["train"]
        data["train"] = (x[: args.train_subset], y[: args.train_subset])
    return data


def batch_order(n: int, epochs: int, seed: int) -> list[list[np.ndarray]]:
    """Index batches of every epoch, from the same seeded DataLoader DiffCore training uses."""
    loader = DataLoader(TensorDataset(np.arange(n)), batch_size=BATCH, shuffle=True, seed=seed)
    return [[batch[0].data for batch in loader] for _ in range(epochs)]


# --------------------------------------------------------------------------- one run (worker)
def worker(args: argparse.Namespace) -> dict[str, Any]:
    import psutil

    process = psutil.Process()
    data = load_data(args)
    x_train, y_train = data["train"]
    x_test, y_test = data["test"]
    order = batch_order(len(x_train), args.epochs, args.seed)
    fingerprint = hashlib.sha256(b"".join(b.tobytes() for e in order for b in e)).hexdigest()
    dc.manual_seed(args.seed)
    dc_model = build()
    initial = dc_model.state_dict()
    peak_rss = process.memory_info().rss

    if args.framework == "diffcore":
        model, step, evaluate = dc_model, *_diffcore_fns(dc_model)
    else:
        model, step, evaluate = _torch_fns(initial, args.threads)

    epoch_times, epoch_loss = [], []
    for epoch_batches in order:
        total = 0.0
        start = time.perf_counter()
        for idx in epoch_batches:
            total += step(x_train[idx], y_train[idx]) * len(idx)
            peak_rss = max(peak_rss, process.memory_info().rss)
        epoch_times.append(time.perf_counter() - start)
        epoch_loss.append(total / len(x_train))
    test_accuracy = float(np.mean(evaluate(x_test).argmax(axis=1) == y_test))

    traced_peak = None
    if args.framework == "diffcore":  # after timing: tracing slows every allocation
        tracemalloc.start()
        for idx in order[0][:TRACED_STEPS]:
            step(x_train[idx], y_train[idx])
        traced_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    max_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
    return {
        "framework": args.framework,
        "run_index": args.run_index,
        "params": int(sum(v.size for v in initial.values())),
        "epochs": args.epochs,
        "train_samples": len(x_train),
        "batch_order_sha256": fingerprint,
        "initial_weights_sha256": hashlib.sha256(
            b"".join(initial[k].tobytes() for k in sorted(initial))
        ).hexdigest(),
        "epoch_time_s": epoch_times,
        "total_train_time_s": float(sum(epoch_times)),
        "train_loss": epoch_loss,
        "final_train_loss": epoch_loss[-1],
        "test_accuracy": test_accuracy,
        "peak_rss_bytes_sampled": peak_rss,
        "ru_maxrss_bytes": max_rss_kb * (1 if sys.platform == "darwin" else 1024),
        "tracemalloc_peak_bytes_20_steps": traced_peak,
        "model": repr(model),
    }


def _diffcore_fns(model: nn.Module) -> tuple:
    optimizer = optim.Adam(model.parameters(), lr=LR)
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

    return step, evaluate


def _torch_fns(initial: dict[str, np.ndarray], threads: str) -> tuple:
    torch = optional_torch()
    if torch is None:
        raise SystemExit("mnist_compare needs torch: pip install -e '.[ref]'")
    if threads == "1":
        torch.set_num_threads(1)
    model = torch.nn.Sequential(
        torch.nn.Linear(784, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 10),
    )
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in initial.items()})
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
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

    return model, step, evaluate


# --------------------------------------------------------------------------- driver
def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs", type=int, default=None, help="N (default 3; 1 with --quick)")
    parser.add_argument("--epochs", type=int, default=None, help="default 5; 1 with --quick")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-subset", type=int, default=None, help="default all; --quick 5000")
    parser.add_argument(
        "--root",
        default=None,
        help="MNIST cache directory (default: $DIFFCORE_DATA or ~/.cache/diffcore/mnist)",
    )
    parser.add_argument("--synthetic", action="store_true", help="fake digits (offline check)")


def run(args: argparse.Namespace) -> dict[str, Any]:
    if optional_torch() is None:
        raise SystemExit("mnist_compare needs torch: pip install -e '.[ref]'")
    runs = args.runs or (1 if args.quick else 3)
    epochs = args.epochs or (1 if args.quick else 5)
    subset = args.train_subset or (5000 if args.quick else None)
    load_data(args)  # download (if needed) before any timed worker starts
    passthrough = ["--epochs", str(epochs), "--seed", str(args.seed), "--threads", args.threads]
    if subset is not None:
        passthrough += ["--train-subset", str(subset)]
    if args.root is not None:
        passthrough += ["--root", args.root]
    if args.synthetic:
        passthrough.append("--synthetic")

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(runs):
            for framework in ("diffcore", "torch"):
                out = Path(tmp) / f"{framework}_{i}.json"
                cmd = [
                    sys.executable,
                    __file__,
                    "--worker",
                    framework,
                    "--run-index",
                    str(i),
                    "--json",
                    str(out),
                    *passthrough,
                ]
                subprocess.run(cmd, check=True)
                row = json.loads(out.read_text(encoding="utf-8"))
                results.append(row)
                print(
                    f"run {i} {framework:>8}: {np.mean(row['epoch_time_s']):.2f} s/epoch, final "
                    f"train loss {row['final_train_loss']:.4f}, test acc "
                    f"{row['test_accuracy']:.4f}, peak RSS "
                    f"{row['peak_rss_bytes_sampled'] / 2**20:.0f} MiB",
                    flush=True,
                )
    orders = {r["batch_order_sha256"] for r in results}
    inits = {r["initial_weights_sha256"] for r in results}
    if len(orders) != 1 or len(inits) != 1:
        raise RuntimeError("runs differ in batch order or initial weights")
    summary = {}
    for framework in ("diffcore", "torch"):
        rows = [r for r in results if r["framework"] == framework]
        summary[framework] = {
            "time_per_epoch_s": summarize([t for r in rows for t in r["epoch_time_s"]]),
            "total_train_time_s": summarize([r["total_train_time_s"] for r in rows]),
            "final_train_loss": summarize([r["final_train_loss"] for r in rows]),
            "test_accuracy": summarize([r["test_accuracy"] for r in rows]),
            "peak_rss_bytes": summarize([r["peak_rss_bytes_sampled"] for r in rows]),
            "params": rows[0]["params"],
        }
    return {
        "runs": runs,
        "epochs": epochs,
        "train_subset": subset,
        "lr": LR,
        "batch_size": BATCH,
        "data": "synthetic" if args.synthetic else "MNIST",
        "identical_batch_order_and_init": True,
        "summary": summary,
        "per_run": results,
    }


def _worker_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["diffcore", "torch"], dest="framework")
    parser.add_argument("--run-index", type=int, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", required=True)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--root", default=None)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    args.json.write_text(json.dumps(worker(args)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main(sys.argv[1:])
    else:
        main("mnist_compare", __doc__.splitlines()[0], run, add_arguments)
