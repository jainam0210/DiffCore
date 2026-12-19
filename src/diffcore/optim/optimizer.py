"""Optimizer base class (D20)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from diffcore.tensor import Tensor

__all__ = ["Optimizer"]


class Optimizer:
    """Base optimizer holding ``param_groups`` (a list of dicts with ``params`` and
    hyperparameters, so schedulers can change ``lr``) and per-parameter ``state`` (torch
    ``optim.Optimizer``, D20). Parameters whose ``grad`` is None are skipped by ``step``;
    updates modify ``param.data`` in place outside the graph (D13)."""

    param_groups: list[dict[str, Any]]
    state: dict[int, dict[str, Any]]

    def __init__(
        self, params: Iterable[Tensor] | Iterable[dict[str, Any]], defaults: dict[str, Any]
    ) -> None:
        raise NotImplementedError("Optimizer: implemented in step 2/3")

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Reset gradients: to None by default, else to zeros (torch)."""
        raise NotImplementedError("Optimizer.zero_grad: implemented in step 2/3")

    def step(self) -> None:
        """Apply one update to every parameter with a gradient."""
        raise NotImplementedError("Optimizer.step: implemented in step 2/3")

    def state_dict(self) -> dict[str, Any]:
        """``{'state': {param_index: {name: ndarray}}, 'param_groups': [...]}``; arrays only, step
        counts as int64 arrays, parameters referred to by index (D20, D24)."""
        raise NotImplementedError("Optimizer.state_dict: implemented in step 2/3")

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore state saved by :meth:`state_dict` so training resumes exactly (SPEC 3.5)."""
        raise NotImplementedError("Optimizer.load_state_dict: implemented in step 2/3")
