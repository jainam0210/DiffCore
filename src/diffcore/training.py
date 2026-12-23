"""Training utilities: ``fit``, ``evaluate``, ``History`` and run records (D26)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from os import PathLike
from typing import Any

import numpy as np

from diffcore import metrics as _metrics
from diffcore.autograd import no_grad
from diffcore.data.dataloader import DataLoader
from diffcore.nn.module import Module
from diffcore.optim.lr_scheduler import LRScheduler
from diffcore.optim.optimizer import Optimizer
from diffcore.tensor import Tensor, from_numpy

__all__ = ["History", "fit", "evaluate", "run_record"]

Metric = Callable[[Tensor, Tensor], float] | str
LossFn = Callable[[Tensor, Tensor], Tensor]


@dataclass
class History:
    """Per-epoch training record returned by :func:`fit`: ``train_loss``, ``val_loss``,
    ``metrics`` (name -> list of per-epoch values, ``val_`` prefixed for validation) and
    ``epoch_time`` in seconds."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    metrics: dict[str, list[float]] = field(default_factory=dict)
    epoch_time: list[float] = field(default_factory=list)


def fit(
    model: Module,
    train_loader: DataLoader,
    loss_fn: LossFn,
    optimizer: Optimizer,
    epochs: int,
    val_loader: DataLoader | None = None,
    metrics: Sequence[Metric] = (),
    scheduler: LRScheduler | None = None,
    log_every: int | None = None,
) -> History:
    """Train for ``epochs``: ``model.train()``, zero_grad, forward, loss, backward, step per
    batch; then validation under ``model.eval()`` and ``no_grad``; then ``scheduler.step()``.
    Records loss, metrics and wall time per epoch and prints one line per epoch (D26).

    Each batch is ``(x, y, ...)``: the model sees ``x`` and the loss gets ``(model(x), y)``.
    The epoch loss is the sample-weighted mean of the batch losses, which equals the dataset
    mean when ``loss_fn`` uses mean reduction. Metrics are ``'accuracy' | 'mse' | 'mae' | 'r2'``
    or callables ``(output, target) -> float``, computed once per epoch on all of the epoch's
    outputs. ``log_every`` additionally prints the running loss every that many batches.
    Printed losses have 4 significant digits and metrics 4 decimals (D72); ``History`` keeps the
    full precision."""
    if epochs < 0:
        raise ValueError(f"epochs must be non-negative, got {epochs}")
    named = _resolve_metrics(metrics)
    history = History()
    for name, _ in named:
        history.metrics[name] = []
        if val_loader is not None:
            history.metrics["val_" + name] = []
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        outputs: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        for b, batch in enumerate(train_loader, start=1):
            x, y = batch[0], batch[1]
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            n = len(x)
            total += loss.item() * n
            count += n
            if named:
                outputs.append(out.data)
                targets.append(y.data)
            if log_every and b % log_every == 0:
                running = _loss_text(total / count)
                print(f"  epoch {epoch} batch {b}/{len(train_loader)}: loss {running}")
        if count == 0:
            raise ValueError("train_loader produced no batches")
        history.train_loss.append(total / count)
        parts = [f"train_loss {_loss_text(total / count)}"]
        for name, fn in named:
            value = _apply(fn, outputs, targets)
            history.metrics[name].append(value)
            parts.append(f"{name} {value:.4f}")
        if val_loader is not None:
            result = evaluate(model, val_loader, loss_fn, metrics)
            history.val_loss.append(result["loss"])
            parts.append(f"val_loss {_loss_text(result['loss'])}")
            for name, _ in named:
                history.metrics["val_" + name].append(result[name])
                parts.append(f"val_{name} {result[name]:.4f}")
        if scheduler is not None:
            scheduler.step()
        elapsed = time.perf_counter() - start
        history.epoch_time.append(elapsed)
        print(f"epoch {epoch}/{epochs}: " + ", ".join(parts) + f" ({elapsed:.2f}s)")
    return history


def evaluate(
    model: Module, loader: DataLoader, loss_fn: LossFn, metrics: Sequence[Metric] = ()
) -> dict[str, float]:
    """Mean loss and metrics over ``loader`` in eval mode under ``no_grad`` (D26).

    Returns ``{'loss': ..., <metric name>: ...}``. The loss is the sample-weighted mean of the
    batch losses. The model's previous ``training`` mode is restored afterwards."""
    named = _resolve_metrics(metrics)
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    outputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    try:
        with no_grad():
            for batch in loader:
                x, y = batch[0], batch[1]
                out = model(x)
                n = len(x)
                total += loss_fn(out, y).item() * n
                count += n
                outputs.append(out.data)
                targets.append(y.data)
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("loader produced no batches")
    result = {"loss": total / count}
    for name, fn in named:
        result[name] = _apply(fn, outputs, targets)
    return result


def run_record(
    path: str | PathLike[str],
    *,
    model: Module,
    hyperparameters: dict[str, Any],
    seed: int,
    init_scheme: str | None = None,
    history: History | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write and return a JSON run record: hyperparameters, seed, ``repr(model)``, parameter
    count, init scheme, history, Python/NumPy/DiffCore versions, platform, CPU model and BLAS
    info (D26).

    Parent directories are created. NumPy scalars and arrays in ``hyperparameters`` or
    ``extra`` are converted to plain JSON values; the returned dict is what the file holds."""
    from diffcore import __version__

    record = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "hyperparameters": hyperparameters,
        "init_scheme": init_scheme,
        "model": repr(model),
        "num_parameters": model.num_parameters(),
        "history": asdict(history) if history is not None else None,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "diffcore": __version__,
            "platform": platform.platform(),
            "cpu": _cpu_model(),
            "blas": _blas_info(),
        },
        "extra": extra or {},
    }
    text = json.dumps(record, indent=2, default=_json_default)
    path = os.fspath(path)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return json.loads(text)


# --------------------------------------------------------------------------- helpers
_BUILTIN_METRICS: dict[str, Callable[[Any, Any], float]] = {
    "accuracy": _metrics.accuracy,
    "mse": _metrics.mse,
    "mae": _metrics.mae,
    "r2": _metrics.r2,
}


def _loss_text(value: float) -> str:
    """A loss with exactly 4 significant digits, trailing zeros kept: ``0.5000``, ``12.30``,
    ``1.000e-05`` (D72). A plain ``.4g`` would drop the zeros and vary the width."""
    return f"{value:#.4g}".rstrip(".")  # '#' keeps the zeros, but turns 1234 into '1234.'


def _resolve_metrics(metrics: Sequence[Metric]) -> list[tuple[str, Callable[..., float]]]:
    if isinstance(metrics, str):
        metrics = (metrics,)
    named = []
    for m in metrics:
        if isinstance(m, str):
            if m not in _BUILTIN_METRICS:
                raise ValueError(f"unknown metric {m!r}; choose from {sorted(_BUILTIN_METRICS)}")
            named.append((m, _BUILTIN_METRICS[m]))
        elif callable(m):
            named.append((getattr(m, "__name__", type(m).__name__), m))
        else:
            raise TypeError(f"a metric must be a name or a callable, got {m!r}")
    names = [n for n, _ in named]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate metric names: {names}")
    return named


def _apply(fn: Callable[..., float], outputs: list[np.ndarray], targets: list[np.ndarray]) -> float:
    out = from_numpy(np.concatenate(outputs))
    tgt = from_numpy(np.concatenate(targets))
    return float(fn(out, tgt))


def _cpu_model() -> str:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def _blas_info() -> dict[str, Any]:
    try:
        config = np.show_config(mode="dicts")
        deps = config.get("Build Dependencies", {})
        return {"blas": deps.get("blas"), "lapack": deps.get("lapack")}
    except Exception as exc:  # environment probing must never break a run
        return {"error": f"{type(exc).__name__}: {exc}"}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, set | frozenset):
        return sorted(value)
    raise TypeError(f"run_record cannot serialise {type(value).__name__}: {value!r}")
