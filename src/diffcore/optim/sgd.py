"""Stochastic gradient descent (D20)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from diffcore.optim.optimizer import Optimizer
from diffcore.tensor import Tensor

__all__ = ["SGD"]


class SGD(Optimizer):
    """SGD with momentum, dampening, Nesterov and L2 weight decay, exactly torch's equations:
    ``g = g + wd*p``; with momentum ``buf = g`` on the first step else
    ``buf = mu*buf + (1-dampening)*g``, then ``g = g + mu*buf`` if nesterov else ``buf``;
    ``p -= lr*g`` (torch ``optim.SGD``, D20)."""

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        raise NotImplementedError("SGD: implemented in step 2/3")

    def step(self) -> None:
        """Apply one SGD update."""
        raise NotImplementedError("SGD.step: implemented in step 2/3")
