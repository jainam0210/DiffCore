"""Adam and AdamW (D20)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from diffcore.optim.optimizer import Optimizer
from diffcore.tensor import Tensor

__all__ = ["Adam", "AdamW"]


class Adam(Optimizer):
    """Adam with L2-style weight decay, torch's equations: ``g = g + wd*p``;
    ``m = b1*m + (1-b1)*g``; ``v = b2*v + (1-b2)*g*g``; ``m_hat = m/(1-b1^t)``;
    ``v_hat = v/(1-b2^t)``; ``p -= lr*m_hat/(sqrt(v_hat)+eps)`` (torch ``optim.Adam``, D20)."""

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        raise NotImplementedError("Adam: implemented in step 2/3")

    def step(self) -> None:
        """Apply one Adam update."""
        raise NotImplementedError("Adam.step: implemented in step 2/3")


class AdamW(Optimizer):
    """Adam with decoupled weight decay: ``p *= (1 - lr*wd)`` first, then the Adam update
    without the L2 term (torch ``optim.AdamW``, D20). Not equal to Adam(weight_decay)."""

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        raise NotImplementedError("AdamW: implemented in step 2/3")

    def step(self) -> None:
        """Apply one AdamW update."""
        raise NotImplementedError("AdamW.step: implemented in step 2/3")
