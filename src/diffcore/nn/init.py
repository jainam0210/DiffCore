"""Parameter initialisers with torch's formulas (D18).

All functions modify ``tensor.data`` in place outside the graph, draw from D21's generator unless
``generator`` is given, and return the tensor.
"""

from __future__ import annotations

import numpy as np

from diffcore.tensor import Tensor

__all__ = [
    "calculate_gain",
    "uniform_",
    "normal_",
    "constant_",
    "zeros_",
    "ones_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
]


def calculate_gain(nonlinearity: str, param: float | None = None) -> float:
    """Recommended gain: linear/sigmoid 1, tanh 5/3, relu sqrt(2), leaky_relu
    ``sqrt(2 / (1 + slope**2))`` with ``param`` the slope (default 0.01) (torch)."""
    raise NotImplementedError("calculate_gain: implemented in step 2/3")


def uniform_(
    tensor: Tensor, a: float = 0.0, b: float = 1.0, generator: np.random.Generator | None = None
) -> Tensor:
    """Fill with samples from ``U(a, b)`` (torch ``nn.init.uniform_``)."""
    raise NotImplementedError("uniform_: implemented in step 2/3")


def normal_(
    tensor: Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    generator: np.random.Generator | None = None,
) -> Tensor:
    """Fill with samples from ``N(mean, std**2)`` (torch ``nn.init.normal_``)."""
    raise NotImplementedError("normal_: implemented in step 2/3")


def constant_(tensor: Tensor, val: float) -> Tensor:
    """Fill with ``val`` (torch ``nn.init.constant_``)."""
    raise NotImplementedError("constant_: implemented in step 2/3")


def zeros_(tensor: Tensor) -> Tensor:
    """Fill with 0 (torch ``nn.init.zeros_``)."""
    raise NotImplementedError("zeros_: implemented in step 2/3")


def ones_(tensor: Tensor) -> Tensor:
    """Fill with 1 (torch ``nn.init.ones_``)."""
    raise NotImplementedError("ones_: implemented in step 2/3")


def xavier_uniform_(
    tensor: Tensor, gain: float = 1.0, generator: np.random.Generator | None = None
) -> Tensor:
    """``U(-a, a)`` with ``a = gain * sqrt(6 / (fan_in + fan_out))`` (torch
    ``nn.init.xavier_uniform_``)."""
    raise NotImplementedError("xavier_uniform_: implemented in step 2/3")


def xavier_normal_(
    tensor: Tensor, gain: float = 1.0, generator: np.random.Generator | None = None
) -> Tensor:
    """``N(0, std**2)`` with ``std = gain * sqrt(2 / (fan_in + fan_out))`` (torch
    ``nn.init.xavier_normal_``)."""
    raise NotImplementedError("xavier_normal_: implemented in step 2/3")


def kaiming_uniform_(
    tensor: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: np.random.Generator | None = None,
) -> Tensor:
    """``U(-b, b)`` with ``b = gain * sqrt(3 / fan)``, ``gain = calculate_gain(nonlinearity, a)``
    and ``fan`` chosen by ``mode`` (torch ``nn.init.kaiming_uniform_``)."""
    raise NotImplementedError("kaiming_uniform_: implemented in step 2/3")


def kaiming_normal_(
    tensor: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: np.random.Generator | None = None,
) -> Tensor:
    """``N(0, std**2)`` with ``std = gain / sqrt(fan)`` (torch ``nn.init.kaiming_normal_``)."""
    raise NotImplementedError("kaiming_normal_: implemented in step 2/3")
