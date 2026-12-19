"""Normalisation layers: BatchNorm1d, LayerNorm (D16)."""

from __future__ import annotations

import numpy as np

from diffcore import functional as F
from diffcore.nn.module import Module, Parameter
from diffcore.tensor import Tensor

__all__ = ["BatchNorm1d", "LayerNorm"]


class BatchNorm1d(Module):
    """Batch norm over ``(N, C)`` input (torch ``nn.BatchNorm1d``, D16). Training normalises with
    the biased batch variance and updates ``running_var`` with the unbiased one; eval uses the
    running stats. Built from differentiable primitives.

    Parameters ``weight`` (ones) and ``bias`` (zeros) of shape ``(C,)`` exist when ``affine``.
    With ``track_running_stats`` the buffers ``running_mean`` (zeros), ``running_var`` (ones) and
    ``num_batches_tracked`` (int64 0-d, counting training batches) are registered, so they appear
    in ``state_dict`` with torch's names; otherwise they are None and the layer always uses batch
    statistics, also in eval (torch). Parameters and running stats are float32 (D5). ``momentum``
    must be a float (torch's ``momentum=None`` cumulative average is not supported).
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError(f"BatchNorm1d: num_features must be positive, got {num_features}")
        if not isinstance(momentum, int | float) or isinstance(momentum, bool):
            raise TypeError(f"BatchNorm1d: momentum must be a float, got {momentum!r}")
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        if affine:
            self.weight = Parameter(np.ones(num_features, dtype=np.float32))
            self.bias = Parameter(np.zeros(num_features, dtype=np.float32))
        else:
            self.weight = None
            self.bias = None
        if track_running_stats:
            self.register_buffer("running_mean", np.zeros(num_features, dtype=np.float32))
            self.register_buffer("running_var", np.ones(num_features, dtype=np.float32))
            self.register_buffer("num_batches_tracked", np.array(0, dtype=np.int64))
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)
            self.register_buffer("num_batches_tracked", None)

    def forward(self, x: Tensor) -> Tensor:
        """Normalise ``x``."""
        # torch's rule: batch statistics in training, and always when no running stats exist.
        use_batch_stats = self.training or self.running_mean is None
        update = self.training and self.track_running_stats
        out = F.batch_norm(
            x,
            self.running_mean if (update or not self.training) else None,
            self.running_var if (update or not self.training) else None,
            self.weight,
            self.bias,
            training=use_batch_stats,
            momentum=self.momentum,
            eps=self.eps,
        )
        if update:
            self.num_batches_tracked[...] += 1
        return out

    def _extra_repr(self) -> str:
        return (
            f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, "
            f"affine={self.affine}, track_running_stats={self.track_running_stats}"
        )


class LayerNorm(Module):
    """Normalise over the trailing ``normalized_shape`` dims with optional elementwise affine
    (torch ``nn.LayerNorm``, D16).

    ``normalized_shape`` is stored as a tuple. With ``elementwise_affine`` the parameters
    ``weight`` (ones) and ``bias`` (zeros) have that shape and are float32 (D5). Train and eval
    behave the same: there are no running statistics.
    """

    def __init__(
        self,
        normalized_shape: int | tuple[int, ...],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            shape: tuple[int, ...] = (normalized_shape,)
        elif isinstance(normalized_shape, tuple | list):
            shape = tuple(normalized_shape)
        else:
            raise TypeError(
                f"LayerNorm: normalized_shape must be an int or a tuple of ints, got "
                f"{normalized_shape!r}"
            )
        if not shape or any(not isinstance(d, int) or d <= 0 for d in shape):
            raise ValueError(
                f"LayerNorm: normalized_shape must be a positive int or a non-empty tuple of "
                f"positive ints, got {normalized_shape!r}"
            )
        self.normalized_shape = shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = Parameter(np.ones(shape, dtype=np.float32))
            self.bias = Parameter(np.zeros(shape, dtype=np.float32))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """Normalise ``x``."""
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)

    def _extra_repr(self) -> str:
        return (
            f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"
        )
