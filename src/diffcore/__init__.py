"""DiffCore: an educational, CPU-only deep learning framework on NumPy.

``import diffcore as dc``; ``from diffcore import nn, optim``. Independent educational
implementation, not affiliated with PyTorch or any MiniTorch project (D1).
"""

__version__ = "0.1.0"

# tensor must be imported first: it wires up autograd and ops at the end of its module.
from diffcore.tensor import (  # isort: skip
    Tensor,
    arange,
    eye,
    from_numpy,
    full,
    ones,
    ones_like,
    rand,
    randint,
    randn,
    tensor,
    zeros,
    zeros_like,
)
from diffcore import (
    data,
    functional,
    metrics,
    nn,
    optim,
    random,
    testing,
    training,
    viz,
)
from diffcore.autograd import enable_grad, is_grad_enabled, no_grad, set_grad_enabled
from diffcore.ops.activation import log_softmax, relu, sigmoid, softmax, tanh
from diffcore.ops.elementwise import (
    abs,
    add,
    clamp,
    clip,
    div,
    exp,
    log,
    maximum,
    minimum,
    mul,
    neg,
    pow,
    sqrt,
    sub,
    where,
)
from diffcore.ops.linalg import dot, matmul
from diffcore.ops.reduce import argmax, argmin, logsumexp, max, mean, min, std, sum, var
from diffcore.ops.shape import (
    broadcast_to,
    cat,
    concatenate,
    flatten,
    reshape,
    split,
    squeeze,
    stack,
    swapaxes,
    transpose,
    unsqueeze,
)
from diffcore.random import manual_seed
from diffcore.serialization import load, save

# dtype aliases (D36): NumPy dtype objects, usable wherever ``dtype=`` is accepted.
import numpy as _np  # isort: skip

float32 = _np.dtype(_np.float32)
float64 = _np.dtype(_np.float64)
int32 = _np.dtype(_np.int32)
int64 = _np.dtype(_np.int64)
bool = _np.dtype(_np.bool_)  # noqa: A001  (shadows the builtin inside this module only)

__all__ = [
    "__version__",
    # tensor and constructors
    "Tensor",
    "tensor",
    "zeros",
    "ones",
    "full",
    "zeros_like",
    "ones_like",
    "arange",
    "eye",
    "rand",
    "randn",
    "randint",
    "from_numpy",
    # dtypes
    "float32",
    "float64",
    "int32",
    "int64",
    "bool",
    # grad mode and randomness
    "no_grad",
    "enable_grad",
    "set_grad_enabled",
    "is_grad_enabled",
    "manual_seed",
    # ops
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "pow",
    "exp",
    "log",
    "sqrt",
    "abs",
    "clip",
    "clamp",
    "maximum",
    "minimum",
    "where",
    "sum",
    "mean",
    "max",
    "min",
    "var",
    "std",
    "logsumexp",
    "argmax",
    "argmin",
    "matmul",
    "dot",
    "reshape",
    "transpose",
    "swapaxes",
    "flatten",
    "squeeze",
    "unsqueeze",
    "broadcast_to",
    "cat",
    "concatenate",
    "stack",
    "split",
    "relu",
    "sigmoid",
    "tanh",
    "softmax",
    "log_softmax",
    # persistence
    "save",
    "load",
    # submodules
    "nn",
    "optim",
    "functional",
    "data",
    "viz",
    "testing",
    "random",
    "training",
    "metrics",
]
