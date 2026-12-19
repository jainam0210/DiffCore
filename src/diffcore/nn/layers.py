"""Dense and shape layers: Linear, Dropout, Flatten (D16)."""

from __future__ import annotations

from diffcore.nn.module import Module
from diffcore.tensor import Tensor

__all__ = ["Linear", "Dropout", "Flatten"]


class Linear(Module):
    """``y = x @ weight.T + bias`` with ``weight`` of shape ``(out_features, in_features)``.
    Weight and bias are initialised from ``U(-1/sqrt(in), 1/sqrt(in))``, torch's default
    (torch ``nn.Linear``, D16)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        raise NotImplementedError("Linear: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Apply the affine map to the last dimension of ``x``."""
        raise NotImplementedError("Linear.forward: implemented in step 2/3")


class Dropout(Module):
    """Inverted dropout: scale by ``1/(1-p)`` in training, identity in eval; ``p=0`` and ``p=1``
    handled (torch ``nn.Dropout``, D16)."""

    def __init__(self, p: float = 0.5) -> None:
        raise NotImplementedError("Dropout: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Apply dropout when ``training``."""
        raise NotImplementedError("Dropout.forward: implemented in step 2/3")


class Flatten(Module):
    """Flatten dims ``start_dim..end_dim``, keeping the batch dim by default (torch
    ``nn.Flatten``)."""

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        raise NotImplementedError("Flatten: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Flatten ``x``."""
        raise NotImplementedError("Flatten.forward: implemented in step 2/3")
