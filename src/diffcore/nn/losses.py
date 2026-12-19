"""Loss modules (D19). Reductions are ``'mean' | 'sum' | 'none'``; shape and dtype mismatches
raise ``ValueError`` with both shapes in the message."""

from __future__ import annotations

from diffcore import functional as F
from diffcore.nn.module import Module
from diffcore.tensor import Tensor

__all__ = ["MSELoss", "L1Loss", "BCELoss", "BCEWithLogitsLoss", "CrossEntropyLoss", "NLLLoss"]

_REDUCTIONS = ("mean", "sum", "none")


class _Loss(Module):
    """Shared base: validates ``reduction`` eagerly (torch validates on first call).
    ``weight`` / ``pos_weight`` are kept as plain attributes, so they are not part of
    ``state_dict`` (torch registers them as buffers)."""

    def __init__(self, reduction: str) -> None:
        super().__init__()
        if reduction not in _REDUCTIONS:
            raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {reduction!r}")
        self.reduction = reduction

    def _extra_repr(self) -> str:
        return f"reduction={self.reduction!r}"


class MSELoss(_Loss):
    """Mean squared error (torch ``nn.MSELoss``, D19)."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__(reduction)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        return F.mse_loss(input, target, reduction=self.reduction)


class L1Loss(_Loss):
    """Mean absolute error with gradient 0 at zero error (torch ``nn.L1Loss``, D19)."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__(reduction)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        return F.l1_loss(input, target, reduction=self.reduction)


class BCELoss(_Loss):
    """Binary cross-entropy on probabilities, log terms clamped at -100 (torch ``nn.BCELoss``,
    D14, D19)."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__(reduction)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        return F.binary_cross_entropy(input, target, reduction=self.reduction)


class BCEWithLogitsLoss(_Loss):
    """Stable binary cross-entropy on logits with optional ``pos_weight`` (torch
    ``nn.BCEWithLogitsLoss``, D14, D19)."""

    def __init__(self, reduction: str = "mean", pos_weight: Tensor | None = None) -> None:
        super().__init__(reduction)
        self.pos_weight = pos_weight

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        return F.binary_cross_entropy_with_logits(
            input, target, reduction=self.reduction, pos_weight=self.pos_weight
        )


class CrossEntropyLoss(_Loss):
    """Fused log_softmax + NLL on logits ``(N, C)``; int class targets ``(N,)`` or float
    probability targets ``(N, C)``; optional class ``weight`` (torch ``nn.CrossEntropyLoss``
    without ignore_index or label smoothing, D19)."""

    def __init__(self, weight: Tensor | None = None, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.weight = weight

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        return F.cross_entropy(input, target, weight=self.weight, reduction=self.reduction)


class NLLLoss(_Loss):
    """Negative log-likelihood on log-probabilities (torch ``nn.NLLLoss``, D19)."""

    def __init__(self, weight: Tensor | None = None, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.weight = weight

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute the loss of ``input`` against ``target``."""
        return F.nll_loss(input, target, weight=self.weight, reduction=self.reduction)
