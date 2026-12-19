"""Normalisation layers: BatchNorm1d, LayerNorm (D16)."""

from __future__ import annotations

from diffcore.nn.module import Module
from diffcore.tensor import Tensor

__all__ = ["BatchNorm1d", "LayerNorm"]


class BatchNorm1d(Module):
    """Batch norm over ``(N, C)`` input (torch ``nn.BatchNorm1d``, D16). Training normalises with
    the biased batch variance and updates ``running_var`` with the unbiased one; eval uses the
    running stats. Built from differentiable primitives."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        raise NotImplementedError("BatchNorm1d: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Normalise ``x``."""
        raise NotImplementedError("BatchNorm1d.forward: implemented in step 2/3")


class LayerNorm(Module):
    """Normalise over the trailing ``normalized_shape`` dims with optional elementwise affine
    (torch ``nn.LayerNorm``, D16)."""

    def __init__(
        self,
        normalized_shape: int | tuple[int, ...],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        raise NotImplementedError("LayerNorm: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Normalise ``x``."""
        raise NotImplementedError("LayerNorm.forward: implemented in step 2/3")
