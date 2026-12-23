"""Stochastic gradient descent (D20)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from diffcore.autograd import no_grad
from diffcore.optim.optimizer import _SGD_STATE, Optimizer
from diffcore.tensor import Tensor

__all__ = ["SGD"]


class SGD(Optimizer):
    """SGD with momentum, dampening, Nesterov and L2 weight decay, exactly torch's equations:
    ``g = g + wd*p``; with momentum ``buf = g`` on the first step else
    ``buf = mu*buf + (1-dampening)*g``, then ``g = g + mu*buf`` if nesterov else ``buf``;
    ``p -= lr*g`` (torch ``optim.SGD``, D20)."""

    _state_names = _SGD_STATE

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"invalid weight_decay value: {weight_decay}")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "dampening": dampening,
            "weight_decay": weight_decay,
            "nesterov": nesterov,
        }
        super().__init__(params, defaults)

    def step(self) -> None:
        """Apply one SGD update."""
        with no_grad():
            for group, idx, p in self._indexed():
                if p.grad is None:
                    continue
                lr, mu = group["lr"], group["momentum"]
                wd, damp = group["weight_decay"], group["dampening"]
                g = p.grad
                if wd != 0:
                    g = g + wd * p.data
                if mu != 0:
                    state = self.state.setdefault(idx, {})
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        # np.array, not g.copy(): for a 0-d parameter g can be a NumPy scalar,
                        # which the in-place updates below would not change (D91).
                        buf = state["momentum_buffer"] = np.array(g, copy=True)
                    else:
                        buf *= mu
                        buf += (1 - damp) * g
                    g = g + mu * buf if group["nesterov"] else buf
                # TODO(R3): this write must bump p's version (lane A).
                p.data += -lr * g
