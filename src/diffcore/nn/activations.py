"""Activation modules (D16). Each wraps the function of the same name in ``functional``."""

from __future__ import annotations

from diffcore import functional as F
from diffcore.nn.module import Module
from diffcore.tensor import Tensor

__all__ = ["ReLU", "LeakyReLU", "Sigmoid", "Tanh", "Softmax", "LogSoftmax"]


class ReLU(Module):
    """Elementwise ``max(x, 0)`` (torch ``nn.ReLU``)."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        return F.relu(x)


class LeakyReLU(Module):
    """``x`` if ``x > 0`` else ``negative_slope * x`` (torch ``nn.LeakyReLU``)."""

    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        return F.leaky_relu(x, self.negative_slope)

    def _extra_repr(self) -> str:
        return f"negative_slope={self.negative_slope}"


class Sigmoid(Module):
    """Stable logistic sigmoid (torch ``nn.Sigmoid``, D14)."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        return F.sigmoid(x)


class Tanh(Module):
    """Hyperbolic tangent (torch ``nn.Tanh``)."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        return F.tanh(x)


class Softmax(Module):
    """Stable softmax along ``dim`` (torch ``nn.Softmax(dim)``, D14, D16)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        return F.softmax(x, axis=self.dim)

    def _extra_repr(self) -> str:
        return f"dim={self.dim}"


class LogSoftmax(Module):
    """Stable log-softmax along ``dim`` (torch ``nn.LogSoftmax(dim)``, D14, D16)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        return F.log_softmax(x, axis=self.dim)

    def _extra_repr(self) -> str:
        return f"dim={self.dim}"
