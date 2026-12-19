"""Loss modules (D19). Reductions are ``'mean' | 'sum' | 'none'``; shape and dtype mismatches
raise ``ValueError`` with both shapes in the message."""

from __future__ import annotations

from diffcore.nn.module import Module
from diffcore.tensor import Tensor

__all__ = ["MSELoss", "L1Loss", "BCELoss", "BCEWithLogitsLoss", "CrossEntropyLoss", "NLLLoss"]


class MSELoss(Module):
    """Mean squared error (torch ``nn.MSELoss``, D19)."""

    def __init__(self, reduction: str = "mean") -> None:
        raise NotImplementedError("MSELoss: implemented in step 2/3")

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        raise NotImplementedError("MSELoss.forward: implemented in step 2/3")


class L1Loss(Module):
    """Mean absolute error with gradient 0 at zero error (torch ``nn.L1Loss``, D19)."""

    def __init__(self, reduction: str = "mean") -> None:
        raise NotImplementedError("L1Loss: implemented in step 2/3")

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        raise NotImplementedError("L1Loss.forward: implemented in step 2/3")


class BCELoss(Module):
    """Binary cross-entropy on probabilities, log terms clamped at -100 (torch ``nn.BCELoss``,
    D14, D19)."""

    def __init__(self, reduction: str = "mean") -> None:
        raise NotImplementedError("BCELoss: implemented in step 2/3")

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        raise NotImplementedError("BCELoss.forward: implemented in step 2/3")


class BCEWithLogitsLoss(Module):
    """Stable binary cross-entropy on logits with optional ``pos_weight`` (torch
    ``nn.BCEWithLogitsLoss``, D14, D19)."""

    def __init__(self, reduction: str = "mean", pos_weight: Tensor | None = None) -> None:
        raise NotImplementedError("BCEWithLogitsLoss: implemented in step 2/3")

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        raise NotImplementedError("BCEWithLogitsLoss.forward: implemented in step 2/3")


class CrossEntropyLoss(Module):
    """Fused log_softmax + NLL on logits ``(N, C)``; int class targets ``(N,)`` or float
    probability targets ``(N, C)``; optional class ``weight`` (torch ``nn.CrossEntropyLoss``
    without ignore_index or label smoothing, D19)."""

    def __init__(self, weight: Tensor | None = None, reduction: str = "mean") -> None:
        raise NotImplementedError("CrossEntropyLoss: implemented in step 2/3")

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        raise NotImplementedError("CrossEntropyLoss.forward: implemented in step 2/3")


class NLLLoss(Module):
    """Negative log-likelihood on log-probabilities (torch ``nn.NLLLoss``, D19)."""

    def __init__(self, weight: Tensor | None = None, reduction: str = "mean") -> None:
        raise NotImplementedError("NLLLoss: implemented in step 2/3")

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        raise NotImplementedError("NLLLoss.forward: implemented in step 2/3")
