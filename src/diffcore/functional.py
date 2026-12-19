"""Stateless neural-network functions, imported as ``from diffcore import functional as F``.

Every layer in ``diffcore.nn`` has a functional form here (D16). Axis arguments are named
``axis`` (D35), where torch's functional API says ``dim``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from diffcore.ops import activation as _act
from diffcore.ops import conv as _conv
from diffcore.ops import reduce as _reduce

if TYPE_CHECKING:
    from diffcore.tensor import Axis, Tensor

__all__ = [
    "relu",
    "leaky_relu",
    "sigmoid",
    "tanh",
    "softmax",
    "log_softmax",
    "logsumexp",
    "dropout",
    "linear",
    "conv2d",
    "max_pool2d",
    "avg_pool2d",
    "flatten",
    "batch_norm",
    "layer_norm",
    "mse_loss",
    "l1_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "cross_entropy",
    "nll_loss",
]

conv2d = _conv.conv2d
max_pool2d = _conv.max_pool2d
avg_pool2d = _conv.avg_pool2d


def relu(x: Tensor) -> Tensor:
    """``max(x, 0)`` elementwise with ``relu'(0) = 0`` (torch ``F.relu``)."""
    return _act.relu(x)


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    """``x`` if ``x > 0`` else ``negative_slope * x``; gradient at 0 is ``negative_slope``
    (torch ``F.leaky_relu``, D12)."""
    return _act.leaky_relu(x, negative_slope)


def sigmoid(x: Tensor) -> Tensor:
    """Numerically stable logistic sigmoid (torch ``F.sigmoid``, D14)."""
    return _act.sigmoid(x)


def tanh(x: Tensor) -> Tensor:
    """Hyperbolic tangent (torch ``F.tanh``)."""
    return _act.tanh(x)


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Stable softmax along ``axis`` (torch ``F.softmax(dim)``, D14)."""
    return _act.softmax(x, axis)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Stable log-softmax along ``axis`` (torch ``F.log_softmax(dim)``, D14)."""
    return _act.log_softmax(x, axis)


def logsumexp(x: Tensor, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Stable ``log(sum(exp(x)))`` (torch ``logsumexp``, D14)."""
    return _reduce.logsumexp(x, axis, keepdims)


def dropout(
    x: Tensor, p: float = 0.5, training: bool = True, generator: np.random.Generator | None = None
) -> Tensor:
    """Inverted dropout (torch ``F.dropout``): in training, zero each element with probability
    ``p`` and scale survivors by ``1/(1-p)``; identity when ``training`` is False. ``p=0`` is the
    identity and ``p=1`` gives zeros. The mask comes from D21's generator or ``generator``."""
    raise NotImplementedError("dropout: implemented in step 2/3")


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """``x @ weight.T + bias`` with ``weight`` of shape ``(out, in)`` (torch ``F.linear``)."""
    raise NotImplementedError("linear: implemented in step 2/3")


def flatten(x: Tensor, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    """Merge dims ``start_dim..end_dim`` (torch ``flatten``)."""
    raise NotImplementedError("flatten: implemented in step 2/3")


def batch_norm(
    x: Tensor,
    running_mean: np.ndarray | None,
    running_var: np.ndarray | None,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    """Batch normalisation of ``(N, C)`` input (torch ``F.batch_norm``). In training it uses the
    biased batch variance and updates the running stats in place, running_var with the unbiased
    variance; otherwise it uses the running stats (D16)."""
    raise NotImplementedError("batch_norm: implemented in step 2/3")


def layer_norm(
    x: Tensor,
    normalized_shape: int | tuple[int, ...],
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    """Normalise over the trailing ``normalized_shape`` dims with the biased variance, then apply
    the optional affine ``weight``/``bias`` (torch ``F.layer_norm``)."""
    raise NotImplementedError("layer_norm: implemented in step 2/3")


def mse_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    """Squared error ``(input - target)**2`` reduced by ``'mean' | 'sum' | 'none'`` (torch
    ``F.mse_loss``). Shape mismatches raise ``ValueError`` naming both shapes (D19)."""
    raise NotImplementedError("mse_loss: implemented in step 2/3")


def l1_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    """Absolute error ``|input - target|`` with gradient 0 at zero error (torch ``F.l1_loss``,
    D19)."""
    raise NotImplementedError("l1_loss: implemented in step 2/3")


def binary_cross_entropy(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    """BCE on probabilities; each log term is clamped at -100 (torch ``F.binary_cross_entropy``,
    D14, D19)."""
    raise NotImplementedError("binary_cross_entropy: implemented in step 2/3")


def binary_cross_entropy_with_logits(
    input: Tensor,
    target: Tensor,
    reduction: str = "mean",
    pos_weight: Tensor | None = None,
) -> Tensor:
    """BCE on logits computed as ``max(x,0) - x*y + log1p(exp(-|x|))``, with optional
    ``pos_weight`` (torch ``F.binary_cross_entropy_with_logits``, D14, D19)."""
    raise NotImplementedError("binary_cross_entropy_with_logits: implemented in step 2/3")


def cross_entropy(
    input: Tensor,
    target: Tensor,
    weight: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Fused log_softmax + NLL on logits ``(N, C)``. Targets are int class indices ``(N,)`` or
    float probabilities ``(N, C)``, with optional class ``weight``. Mean-reduction gradient
    ``(softmax - onehot) / N`` (torch ``F.cross_entropy`` without ignore_index or label
    smoothing; D14, D19)."""
    raise NotImplementedError("cross_entropy: implemented in step 2/3")


def nll_loss(
    input: Tensor,
    target: Tensor,
    weight: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Negative log-likelihood of log-probabilities ``(N, C)`` at int targets ``(N,)``; targets
    out of range raise (torch ``F.nll_loss``, D19)."""
    raise NotImplementedError("nll_loss: implemented in step 2/3")
