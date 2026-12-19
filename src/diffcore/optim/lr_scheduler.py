"""Learning-rate schedulers that rewrite ``param_groups[i]['lr']`` (D20)."""

from __future__ import annotations

from typing import Any

from diffcore.optim.optimizer import Optimizer

__all__ = ["LRScheduler", "StepLR", "ExponentialLR", "CosineAnnealingLR"]


class LRScheduler:
    """Base scheduler: remembers each group's initial lr; ``step()`` advances ``last_epoch``
    and sets the new lrs (torch ``optim.lr_scheduler.LRScheduler``)."""

    def __init__(self, optimizer: Optimizer, last_epoch: int = -1) -> None:
        raise NotImplementedError("LRScheduler: implemented in step 2/3")

    def step(self) -> None:
        """Advance one epoch and update every group's lr."""
        raise NotImplementedError("LRScheduler.step: implemented in step 2/3")

    def get_last_lr(self) -> list[float]:
        """The lrs set by the most recent ``step`` (one per param group)."""
        raise NotImplementedError("LRScheduler.get_last_lr: implemented in step 2/3")

    def state_dict(self) -> dict[str, Any]:
        """Scheduler state (everything except the optimizer)."""
        raise NotImplementedError("LRScheduler.state_dict: implemented in step 2/3")

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore state from :meth:`state_dict`."""
        raise NotImplementedError("LRScheduler.load_state_dict: implemented in step 2/3")


class StepLR(LRScheduler):
    """``lr = base_lr * gamma ** (epoch // step_size)`` (torch ``StepLR``)."""

    def __init__(
        self, optimizer: Optimizer, step_size: int, gamma: float = 0.1, last_epoch: int = -1
    ) -> None:
        raise NotImplementedError("StepLR: implemented in step 2/3")


class ExponentialLR(LRScheduler):
    """``lr = base_lr * gamma ** epoch`` (torch ``ExponentialLR``)."""

    def __init__(self, optimizer: Optimizer, gamma: float, last_epoch: int = -1) -> None:
        raise NotImplementedError("ExponentialLR: implemented in step 2/3")


class CosineAnnealingLR(LRScheduler):
    """Closed form ``eta_min + (base_lr - eta_min) * (1 + cos(pi * epoch / T_max)) / 2`` (torch
    ``CosineAnnealingLR``'s documented formula, D20)."""

    def __init__(
        self, optimizer: Optimizer, T_max: int, eta_min: float = 0.0, last_epoch: int = -1
    ) -> None:
        raise NotImplementedError("CosineAnnealingLR: implemented in step 2/3")
