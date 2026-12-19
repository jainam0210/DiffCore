"""Activation modules (D16). Each wraps the function of the same name in ``functional``."""

from __future__ import annotations

from diffcore.nn.module import Module
from diffcore.tensor import Tensor

__all__ = ["ReLU", "LeakyReLU", "Sigmoid", "Tanh", "Softmax", "LogSoftmax"]


class ReLU(Module):
    """Elementwise ``max(x, 0)`` (torch ``nn.ReLU``)."""

    def __init__(self) -> None:
        raise NotImplementedError("ReLU: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        raise NotImplementedError("ReLU.forward: implemented in step 2/3")


class LeakyReLU(Module):
    """``x`` if ``x > 0`` else ``negative_slope * x`` (torch ``nn.LeakyReLU``)."""

    def __init__(self, negative_slope: float = 0.01) -> None:
        raise NotImplementedError("LeakyReLU: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        raise NotImplementedError("LeakyReLU.forward: implemented in step 2/3")


class Sigmoid(Module):
    """Stable logistic sigmoid (torch ``nn.Sigmoid``, D14)."""

    def __init__(self) -> None:
        raise NotImplementedError("Sigmoid: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        raise NotImplementedError("Sigmoid.forward: implemented in step 2/3")


class Tanh(Module):
    """Hyperbolic tangent (torch ``nn.Tanh``)."""

    def __init__(self) -> None:
        raise NotImplementedError("Tanh: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        raise NotImplementedError("Tanh.forward: implemented in step 2/3")


class Softmax(Module):
    """Stable softmax along ``dim`` (torch ``nn.Softmax(dim)``, D14, D16)."""

    def __init__(self, dim: int) -> None:
        raise NotImplementedError("Softmax: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        raise NotImplementedError("Softmax.forward: implemented in step 2/3")


class LogSoftmax(Module):
    """Stable log-softmax along ``dim`` (torch ``nn.LogSoftmax(dim)``, D14, D16)."""

    def __init__(self, dim: int) -> None:
        raise NotImplementedError("LogSoftmax: implemented in step 2/3")

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        raise NotImplementedError("LogSoftmax.forward: implemented in step 2/3")
