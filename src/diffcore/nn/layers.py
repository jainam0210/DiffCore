"""Dense and shape layers: Linear, Dropout, Flatten (D16)."""

from __future__ import annotations

import math

import numpy as np

from diffcore import functional as F
from diffcore.nn import init
from diffcore.nn.module import Module, Parameter
from diffcore.tensor import Tensor

__all__ = ["Linear", "Dropout", "Flatten"]


class Linear(Module):
    """``y = x @ weight.T + bias`` with ``weight`` of shape ``(out_features, in_features)``.
    Weight and bias are initialised from ``U(-1/sqrt(in), 1/sqrt(in))``, torch's default
    (torch ``nn.Linear``, D16)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        if in_features < 0 or out_features < 0:
            raise ValueError(
                f"Linear sizes must be non-negative, got ({in_features}, {out_features})"
            )
        self.in_features = in_features
        self.out_features = out_features
        bound = 1.0 / math.sqrt(in_features) if in_features > 0 else 0.0
        self.weight = Parameter(np.empty((out_features, in_features), dtype=np.float32))
        init.uniform_(self.weight, -bound, bound)
        if bias:
            self.bias = Parameter(np.empty(out_features, dtype=np.float32))
            init.uniform_(self.bias, -bound, bound)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """Apply the affine map to the last dimension of ``x``, which must have size
        ``in_features`` (``ValueError`` naming this layer otherwise, D69)."""
        shape = np.shape(x.data if isinstance(x, Tensor) else x)
        if not shape or shape[-1] != self.in_features:
            got = f"last dimension {shape[-1]}" if shape else "a 0-d input"
            raise ValueError(
                f"{type(self).__name__}(in_features={self.in_features}, "
                f"out_features={self.out_features}): expected input of shape "
                f"(..., {self.in_features}), got {got} (input shape {shape})"
            )
        # Built from differentiable primitives; the bias add broadcasts over leading dims and
        # its gradient is unbroadcast by Add (D10).
        out = x @ self.weight.T
        return out if self.bias is None else out + self.bias

    def _extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


class Dropout(Module):
    """Inverted dropout: scale by ``1/(1-p)`` in training, identity in eval; ``p=0`` and ``p=1``
    handled (torch ``nn.Dropout``, D16)."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0:  # torch raises at construction, not at the first forward
            raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        """Apply dropout when ``training``."""
        return F.dropout(x, self.p, self.training)

    def _extra_repr(self) -> str:
        return f"p={self.p}"


class Flatten(Module):
    """Flatten dims ``start_dim..end_dim``, keeping the batch dim by default (torch
    ``nn.Flatten``)."""

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x: Tensor) -> Tensor:
        """Flatten ``x``."""
        return F.flatten(x, self.start_dim, self.end_dim)

    def _extra_repr(self) -> str:
        return f"start_dim={self.start_dim}, end_dim={self.end_dim}"
