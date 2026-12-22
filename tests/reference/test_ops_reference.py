"""Every step-1 op against PyTorch in float64 and float32 (D27 tolerances)."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

RNG = np.random.default_rng(42)


def u(shape: tuple[int, ...], low: float = -2.0, high: float = 2.0) -> np.ndarray:
    return RNG.uniform(low, high, shape)


UNARY = {
    "neg": (lambda x: -x, lambda x: -x, (-2.0, 2.0)),
    "neg_fn": (dc.neg, torch.neg, (-2.0, 2.0)),
    "exp": (dc.exp, torch.exp, (-3.0, 3.0)),
    "log": (dc.log, torch.log, (0.1, 5.0)),
    "relu": (dc.relu, torch.relu, (-2.0, 2.0)),
    "relu_functional": (F.relu, torch.nn.functional.relu, (-2.0, 2.0)),
    "pow_int": (lambda x: x**3, lambda x: x**3, (-2.0, 2.0)),
    "pow_float": (lambda x: x**2.5, lambda x: x**2.5, (0.1, 2.0)),
    "pow_negative": (lambda x: x**-1.5, lambda x: x**-1.5, (0.5, 2.0)),
    "rpow": (lambda x: 2.5**x, lambda x: 2.5**x, (-2.0, 2.0)),
    "clone": (lambda x: x.clone(), lambda x: x.clone(), (-2.0, 2.0)),
}


@pytest.mark.parametrize("name", sorted(UNARY))
def test_unary(name: str, dtype: type, compare) -> None:
    dc_fn, t_fn, (low, high) = UNARY[name]
    compare(dc_fn, t_fn, [u((3, 4), low, high)], dtype)


BINARY = {
    "add": (lambda a, b: a + b, (-2.0, 2.0)),
    "sub": (lambda a, b: a - b, (-2.0, 2.0)),
    "mul": (lambda a, b: a * b, (-2.0, 2.0)),
    "div": (lambda a, b: a / b, (0.5, 2.0)),
    "pow": (lambda a, b: a**b, (0.5, 2.0)),
}
SHAPES = [
    ((3, 4), (3, 4)),
    ((), (3, 4)),
    ((4,), (3, 4)),
    ((3, 1), (3, 4)),
    ((1, 3, 1), (2, 3, 4)),
    ((2, 1, 4), (1, 3, 1)),
    ((4,), (2, 3, 4)),
]


@pytest.mark.parametrize("shapes", SHAPES, ids=str)
@pytest.mark.parametrize("name", sorted(BINARY))
def test_binary_broadcasting(name: str, shapes, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    fn, (low, high) = BINARY[name]
    a, b = u(shapes[0], low, high), u(shapes[1], low, high)
    compare(fn, fn, [a, b], dtype)
    compare(fn, fn, [b, a], dtype)


@pytest.mark.parametrize("name", sorted(BINARY))
def test_binary_with_python_scalar(name: str, dtype: type, compare) -> None:
    fn, (low, high) = BINARY[name]
    x = u((2, 3), max(low, 0.5), high)
    compare(lambda a: fn(a, 1.5), lambda a: fn(a, 1.5), [x], dtype)
    compare(lambda a: fn(1.5, a), lambda a: fn(1.5, a), [x], dtype)


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")  # 0**-1 = inf, as torch
def test_pow_zero_base_and_zero_exponent_masks(dtype: type, compare) -> None:
    a = np.array([0.0, 0.0, 1.0, 0.0, 2.0])
    b = np.array([0.0, 2.0, 0.0, -1.0, 0.5])
    compare(lambda x, y: x**y, lambda x, y: x**y, [a, b], dtype)
    compare(lambda x: x**0, lambda x: x**0, [a], dtype)


def test_relu_at_zero_and_nan(dtype: type, compare) -> None:
    x = np.array([-1.0, 0.0, 2.0, np.nan])
    compare(dc.relu, torch.relu, [x], dtype)


def _torch_dims(axis, ndim: int, keepdims: bool):  # type: ignore[no-untyped-def]
    return tuple(range(ndim)) if axis is None else axis


@pytest.mark.parametrize("axis", [None, 0, 1, 2, -1, (0, 2), (1, -1)], ids=lambda a: f"axis={a}")
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("name", ["sum", "mean"])
def test_reductions(name: str, axis, keepdims: bool, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    x = u((2, 3, 4))
    dims = _torch_dims(axis, 3, keepdims)
    compare(
        lambda a: getattr(a, name)(axis=axis, keepdims=keepdims),
        lambda a: getattr(torch, name)(a, dim=dims, keepdim=keepdims),
        [x],
        dtype,
        reduced=("out",),  # a sum of mixed-sign terms (D65); the gradient is a broadcast
    )


@pytest.mark.parametrize(
    ("shape", "new_shape"), [((2, 3, 4), (6, 4)), ((2, 3, 4), (-1,)), ((6,), (2, 1, 3))]
)
def test_reshape(shape, new_shape, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    compare(lambda a: a.reshape(new_shape), lambda a: a.reshape(new_shape), [u(shape)], dtype)


@pytest.mark.parametrize(
    ("shape", "axes"), [((2, 3), None), ((2, 3, 4), None), ((2, 3, 4), (2, 0, 1))]
)
def test_transpose_matches_permute(shape, axes, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    perm = tuple(reversed(range(len(shape)))) if axes is None else axes
    compare(lambda a: dc.transpose(a, axes), lambda a: a.permute(*perm), [u(shape)], dtype)
    if len(shape) == 2:
        compare(lambda a: a.T, lambda a: a.T, [u(shape)], dtype)


@pytest.mark.parametrize(
    ("shape_a", "shape_b"),
    [
        ((4,), (4,)),
        ((4,), (4, 3)),
        ((3, 4), (4,)),
        ((3, 4), (4, 2)),
        ((5, 3, 4), (5, 4, 2)),
        ((5, 3, 4), (4, 2)),
        ((3, 4), (5, 4, 2)),
        ((2, 1, 3, 4), (5, 4, 2)),
        ((4,), (5, 4, 2)),
        ((5, 3, 4), (4,)),
    ],
    ids=str,
)
def test_matmul(shape_a, shape_b, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    # The value and both gradients are sums of mixed-sign products (D65).
    a, b = u(shape_a, -1, 1), u(shape_b, -1, 1)
    compare(lambda x, y: x @ y, torch.matmul, [a, b], dtype, reduced=("out", 0, 1))
