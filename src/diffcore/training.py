"""Training utilities: ``fit``, ``evaluate``, ``History`` and run records (D26)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from os import PathLike
from typing import Any

from diffcore.data.dataloader import DataLoader
from diffcore.nn.module import Module
from diffcore.optim.lr_scheduler import LRScheduler
from diffcore.optim.optimizer import Optimizer
from diffcore.tensor import Tensor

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
    Records loss, metrics and wall time per epoch and prints one line per epoch (D26)."""
    raise NotImplementedError("fit: implemented in step 2/3")


def evaluate(
    model: Module, loader: DataLoader, loss_fn: LossFn, metrics: Sequence[Metric] = ()
) -> dict[str, float]:
    """Mean loss and metrics over ``loader`` in eval mode under ``no_grad`` (D26)."""
    raise NotImplementedError("evaluate: implemented in step 2/3")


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
    info (D26)."""
    raise NotImplementedError("run_record: implemented in step 2/3")
