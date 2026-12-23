"""Adam and AdamW (D20)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from diffcore.autograd import no_grad
from diffcore.optim.optimizer import _ADAM_STATE, Optimizer
from diffcore.tensor import Tensor

__all__ = ["Adam", "AdamW"]


def _defaults(
    lr: float, betas: tuple[float, float], eps: float, weight_decay: float
) -> dict[str, Any]:
    if lr < 0.0:
        raise ValueError(f"invalid learning rate: {lr}")
    if eps < 0.0:
        raise ValueError(f"invalid epsilon value: {eps}")
    for i, b in enumerate(betas):
        if not 0.0 <= b < 1.0:
            raise ValueError(f"invalid beta parameter at index {i}: {b}")
    if weight_decay < 0.0:
        raise ValueError(f"invalid weight_decay value: {weight_decay}")
    return {"lr": lr, "betas": tuple(betas), "eps": eps, "weight_decay": weight_decay}


def _lerp_(start: np.ndarray, end: np.ndarray, weight: float) -> None:
    """In-place ``start += weight * (end - start)``, split at 0.5 like torch's ``lerp_``."""
    if weight < 0.5:
        start += weight * (end - start)
    else:
        start[...] = end - (end - start) * (1 - weight)


def _adam_step(opt: Optimizer, decoupled: bool) -> None:
    """One Adam/AdamW update in the arithmetic order of torch's single-tensor implementation."""
    with no_grad():
        for group, idx, p in opt._indexed():
            if p.grad is None:
                continue
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            state = opt.state.get(idx)
            if not state:
                state = opt.state[idx] = {
                    "step": 0,
                    "exp_avg": np.zeros_like(p.data),
                    "exp_avg_sq": np.zeros_like(p.data),
                }
            state["step"] += 1
            t = state["step"]
            g = p.grad
            if decoupled:
                p.data *= 1 - lr * wd  # TODO(R3): as below
            elif wd != 0:
                g = g + wd * p.data
            m, v = state["exp_avg"], state["exp_avg_sq"]
            _lerp_(m, g, 1 - b1)
            v *= b2
            v += (1 - b2) * g * g
            bias_correction1 = 1 - b1**t
            bias_correction2 = 1 - b2**t
            step_size = lr / bias_correction1
            denom = np.sqrt(v) / math.sqrt(bias_correction2) + eps
            # TODO(R3): this write must bump p's version (lane A).
            p.data += -step_size * (m / denom)


class Adam(Optimizer):
    """Adam with L2-style weight decay, torch's equations: ``g = g + wd*p``;
    ``m = b1*m + (1-b1)*g``; ``v = b2*v + (1-b2)*g*g``; ``m_hat = m/(1-b1^t)``;
    ``v_hat = v/(1-b2^t)``; ``p -= lr*m_hat/(sqrt(v_hat)+eps)`` (torch ``optim.Adam``, D20)."""

    _state_names = _ADAM_STATE

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, _defaults(lr, betas, eps, weight_decay))

    def step(self) -> None:
        """Apply one Adam update."""
        _adam_step(self, decoupled=False)


class AdamW(Optimizer):
    """Adam with decoupled weight decay: ``p *= (1 - lr*wd)`` first, then the Adam update
    without the L2 term (torch ``optim.AdamW``, D20). Not equal to Adam(weight_decay)."""

    _state_names = _ADAM_STATE

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(params, _defaults(lr, betas, eps, weight_decay))

    def step(self) -> None:
        """Apply one AdamW update."""
        _adam_step(self, decoupled=True)
