"""Training utilities: ``fit``, ``evaluate``, ``History`` and run records (D26)."""

from __future__ import annotations

import functools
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

from diffcore import functional as F
from diffcore import metrics as _metrics
from diffcore.autograd import no_grad
from diffcore.data.dataloader import DataLoader
from diffcore.nn.losses import CrossEntropyLoss, NLLLoss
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
    For the built-in losses with mean reduction the epoch loss is the summed numerator over the
    summed denominator, so batch boundaries do not matter. The denominator is the sample count,
    or ``sum(weight[target])`` for ``CrossEntropyLoss``, ``NLLLoss``, ``F.cross_entropy`` and
    ``F.nll_loss`` (also as a ``functools.partial``) with class weights and index targets. A batch
    whose targets all have weight 0 has no mean loss (0/0): it adds nothing to the epoch loss and
    makes no update. For any other callable, and for ``'sum'`` reduction, the epoch loss is the
    sample-weighted mean of the batch losses; that is the dataset mean only if the callable
    averages over samples. Metrics are ``'accuracy' | 'mse' | 'mae' | 'r2'``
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
        total, count = 0.0, 0.0
        b = 0
        outputs: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        for b, batch in enumerate(train_loader, start=1):
            x, y = batch[0], batch[1]
            optimizer.zero_grad()
            out = model(x)
            loss, n = _batch_loss(loss_fn, out, y, len(x))
            if n != 0:  # the gradients of a zero-weight batch are nan
                loss.backward()
                optimizer.step()
                total += loss.item() * n
                count += n
            if named:
                outputs.append(out.data)
                targets.append(y.data)
            if log_every and b % log_every == 0:
                running = _loss_text(_mean(total, count))
                print(f"  epoch {epoch} batch {b}/{len(train_loader)}: loss {running}")
        if b == 0:
            raise ValueError("train_loader produced no batches")
        history.train_loss.append(_mean(total, count))
        parts = [f"train_loss {_loss_text(history.train_loss[-1])}"]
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

    Returns ``{'loss': ..., <metric name>: ...}``. Batch losses are combined as in :func:`fit`:
    for a built-in loss with mean reduction the result equals the loss of the whole dataset,
    class weights included; for any other callable it is the sample-weighted mean of the batch
    losses (D93). Every module's own ``training`` flag is restored afterwards, also when an
    exception is raised, so frozen submodules stay frozen (D94)."""
    named = _resolve_metrics(metrics)
    modes = [(module, module.training) for module in model.modules()]
    total, count = 0.0, 0.0
    batches = 0
    outputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    try:
        model.eval()
        with no_grad():
            for batches, batch in enumerate(loader, start=1):  # noqa: B007 (used below)
                x, y = batch[0], batch[1]
                out = model(x)
                loss, n = _batch_loss(loss_fn, out, y, len(x))
                if n != 0:
                    total += loss.item() * n
                    count += n
                if named:
                    outputs.append(out.data)
                    targets.append(y.data)
    finally:
        for module, mode in modes:  # not model.train(mode), which would set every descendant
            module.training = mode
    if batches == 0:
        raise ValueError("loader produced no batches")
    result = {"loss": _mean(total, count)}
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


def _class_weight(loss_fn: LossFn) -> Any:
    """The class weights of a built-in index loss with mean reduction, else None. Only these
    losses divide by something other than the sample count."""
    if isinstance(loss_fn, functools.partial):
        if loss_fn.func in (F.cross_entropy, F.nll_loss) and not loss_fn.args:
            if loss_fn.keywords.get("reduction", "mean") == "mean":
                return loss_fn.keywords.get("weight")
    elif getattr(type(loss_fn), "forward", None) in (CrossEntropyLoss.forward, NLLLoss.forward):
        if loss_fn.reduction == "mean":
            return loss_fn.weight
    return None


def _batch_loss(loss_fn: LossFn, out: Tensor, target: Tensor, n: int) -> tuple[Tensor, float]:
    """The batch loss and the denominator of its mean: ``sum(weight[target])`` for weighted index
    losses, else the ``n`` samples (D93)."""
    weight = _class_weight(loss_fn)
    if weight is None or target.dtype.kind != "i":  # probability targets divide by n (D48)
        return loss_fn(out, target), n
    w = np.asarray(weight.data if isinstance(weight, Tensor) else weight, dtype=out.dtype)
    t = target.data
    if w.ndim != 1 or (t.size and (t.min() < 0 or t.max() >= len(w))):
        return loss_fn(out, target), n  # raises: the loss validates its weight and targets
    denominator = float(np.sum(w[t]))
    if denominator != 0:
        return loss_fn(out, target), denominator
    with np.errstate(divide="ignore", invalid="ignore"):  # 0/0; still validates its arguments
        return loss_fn(out, target), denominator


def _mean(total: float, count: float) -> float:
    return total / count if count != 0 else float("nan")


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
