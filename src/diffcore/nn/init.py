"""Parameter initialisers with torch's formulas (D18).

All functions modify ``tensor.data`` in place outside the graph, draw from D21's generator unless
``generator`` is given, and return the tensor.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from diffcore import random as _random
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


def _fans(tensor: Tensor) -> tuple[int, int]:
    """``(fan_in, fan_out)`` exactly as torch computes them: ``size(1) * receptive`` and
    ``size(0) * receptive`` where ``receptive`` is the product of the trailing dims."""
    shape = tensor.shape
    if len(shape) < 2:
        raise ValueError(
            f"fan in and fan out cannot be computed for a tensor with fewer than 2 dimensions "
            f"(shape {shape})"
        )
    receptive = math.prod(shape[2:])
    return shape[1] * receptive, shape[0] * receptive


def _fill(
    tensor: Tensor,
    draw: Callable[[np.random.Generator, tuple[int, ...]], np.ndarray],
    generator: np.random.Generator | None,
) -> Tensor:
    """Write a draw into ``tensor.data`` in place: dtype and identity kept, no graph (D18)."""
    gen = _random.get_generator() if generator is None else generator
    tensor.data[...] = draw(gen, tensor.shape)  # TODO(R3): needs an explicit version bump
    return tensor


def calculate_gain(nonlinearity: str, param: float | None = None) -> float:
    """Recommended gain: linear/sigmoid 1, tanh 5/3, relu sqrt(2), leaky_relu
    ``sqrt(2 / (1 + slope**2))`` with ``param`` the slope (default 0.01) (torch).

    The conv/transposed-conv names give 1 and ``'selu'`` gives 3/4, as in torch; any other name
    raises ``ValueError``."""
    linear_fns = (
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
    )
    if nonlinearity in linear_fns or nonlinearity == "sigmoid":
        return 1
    if nonlinearity == "tanh":
        return 5.0 / 3
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        if param is None:
            slope = 0.01
        elif isinstance(param, int | float) and not isinstance(param, bool):
            slope = param
        else:
            raise ValueError(f"negative_slope {param!r} is not a valid number")
        return math.sqrt(2.0 / (1 + slope**2))
    if nonlinearity == "selu":
        return 3.0 / 4
    raise ValueError(f"unsupported nonlinearity {nonlinearity!r}")


def uniform_(
    tensor: Tensor, a: float = 0.0, b: float = 1.0, generator: np.random.Generator | None = None
) -> Tensor:
    """Fill with samples from ``U(a, b)`` (torch ``nn.init.uniform_``)."""
    return _fill(tensor, lambda g, shape: g.uniform(a, b, shape), generator)


def normal_(
    tensor: Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    generator: np.random.Generator | None = None,
) -> Tensor:
    """Fill with samples from ``N(mean, std**2)`` (torch ``nn.init.normal_``)."""
    return _fill(tensor, lambda g, shape: g.normal(mean, std, shape), generator)


def constant_(tensor: Tensor, val: float) -> Tensor:
    """Fill with ``val`` (torch ``nn.init.constant_``)."""
    tensor.data[...] = val  # TODO(R3): needs an explicit version bump
    return tensor


def zeros_(tensor: Tensor) -> Tensor:
    """Fill with 0 (torch ``nn.init.zeros_``)."""
    return constant_(tensor, 0)


def ones_(tensor: Tensor) -> Tensor:
    """Fill with 1 (torch ``nn.init.ones_``)."""
    return constant_(tensor, 1)


def xavier_uniform_(
    tensor: Tensor, gain: float = 1.0, generator: np.random.Generator | None = None
) -> Tensor:
    """``U(-a, a)`` with ``a = gain * sqrt(6 / (fan_in + fan_out))`` (torch
    ``nn.init.xavier_uniform_``)."""
    fan_in, fan_out = _fans(tensor)
    bound = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return uniform_(tensor, -bound, bound, generator)


def xavier_normal_(
    tensor: Tensor, gain: float = 1.0, generator: np.random.Generator | None = None
) -> Tensor:
    """``N(0, std**2)`` with ``std = gain * sqrt(2 / (fan_in + fan_out))`` (torch
    ``nn.init.xavier_normal_``)."""
    fan_in, fan_out = _fans(tensor)
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    return normal_(tensor, 0.0, std, generator)


def _kaiming_std(tensor: Tensor, a: float, mode: str, nonlinearity: str) -> float:
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"mode must be 'fan_in' or 'fan_out', got {mode!r}")
    fan_in, fan_out = _fans(tensor)
    fan = fan_in if mode == "fan_in" else fan_out
    if fan == 0:
        raise ValueError(f"cannot initialise a tensor with {mode} == 0 (shape {tensor.shape})")
    return calculate_gain(nonlinearity, a) / math.sqrt(fan)


def kaiming_uniform_(
    tensor: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: np.random.Generator | None = None,
) -> Tensor:
    """``U(-b, b)`` with ``b = gain * sqrt(3 / fan)``, ``gain = calculate_gain(nonlinearity, a)``
    and ``fan`` chosen by ``mode`` (torch ``nn.init.kaiming_uniform_``)."""
    bound = math.sqrt(3.0) * _kaiming_std(tensor, a, mode, nonlinearity)
    return uniform_(tensor, -bound, bound, generator)


def kaiming_normal_(
    tensor: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: np.random.Generator | None = None,
) -> Tensor:
    """``N(0, std**2)`` with ``std = gain / sqrt(fan)`` (torch ``nn.init.kaiming_normal_``)."""
    return normal_(tensor, 0.0, _kaiming_std(tensor, a, mode, nonlinearity), generator)
