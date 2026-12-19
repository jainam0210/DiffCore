"""Finite-difference gradcheck for every op implemented in step 1 (D12, D27)."""

from collections.abc import Callable

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore.testing import gradcheck

RNG = np.random.default_rng(0)


def t(shape: tuple[int, ...], low: float = -2.0, high: float = 2.0) -> dc.Tensor:
    return dc.tensor(RNG.uniform(low, high, shape), dtype=dc.float64, requires_grad=True)


def away_from_zero(shape: tuple[int, ...]) -> dc.Tensor:
    """Values with |x| in [0.1, 2] so relu's kink at 0 is far from +-eps."""
    mag = RNG.uniform(0.1, 2.0, shape)
    sign = RNG.choice([-1.0, 1.0], shape)
    return dc.tensor(mag * sign, dtype=dc.float64, requires_grad=True)


def positive(shape: tuple[int, ...]) -> dc.Tensor:
    return t(shape, 0.5, 2.0)


UNARY: dict[str, tuple[Callable[..., dc.Tensor], Callable[[], dc.Tensor]]] = {
    "neg": (lambda x: -x, lambda: t((3, 4))),
    "neg_fn": (dc.neg, lambda: t((2, 3))),
    "exp": (dc.exp, lambda: t((3, 4))),
    "exp_method": (lambda x: x.exp(), lambda: t((5,))),
    "log": (dc.log, lambda: positive((3, 4))),
    "log_method": (lambda x: x.log(), lambda: positive((2, 2))),
    "relu": (dc.relu, lambda: away_from_zero((4, 5))),
    "relu_method": (lambda x: x.relu(), lambda: away_from_zero((6,))),
    "relu_functional": (F.relu, lambda: away_from_zero((2, 3))),
    "pow_scalar_int": (lambda x: x**3, lambda: t((3, 3))),
    "pow_scalar_float": (lambda x: x**2.5, lambda: positive((3, 3))),
    "pow_scalar_negative": (lambda x: x**-1.5, lambda: positive((4,))),
    "pow_scalar_zero": (lambda x: x**0, lambda: t((3,))),
    "pow_method": (lambda x: x.pow(2), lambda: t((2, 2))),
    "rpow_scalar_base": (lambda x: 2.0**x, lambda: t((3, 4))),
    "rpow_fractional_base": (lambda x: 0.5**x, lambda: t((3,))),
    "clone": (lambda x: x.clone() * 2, lambda: t((2, 3))),
    "scalar_0d": (lambda x: x * x + x, lambda: t(())),
}


@pytest.mark.parametrize("name", sorted(UNARY))
def test_unary(name: str) -> None:
    fn, make = UNARY[name]
    assert gradcheck(fn, [make()])


BINARY: dict[str, Callable[[dc.Tensor, dc.Tensor], dc.Tensor]] = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "add_fn": dc.add,
    "sub_fn": dc.sub,
    "mul_fn": dc.mul,
    "div_fn": dc.div,
    "pow_tensor_tensor": lambda a, b: a**b,
    "pow_fn": dc.pow,
}


@pytest.mark.parametrize("name", sorted(BINARY))
def test_binary_same_shape(name: str) -> None:
    a, b = positive((3, 4)), positive((3, 4))
    assert gradcheck(BINARY[name], [a, b])


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_binary_with_python_scalar_both_sides(op: str) -> None:
    fn = BINARY[op]
    x = positive((2, 3))
    assert gradcheck(lambda a: fn(a, 1.7), [x])
    assert gradcheck(lambda a: fn(1.7, a), [x])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "axis", [None, 0, 1, 2, -1, (0, 2), (1, -1), ()], ids=lambda a: f"axis={a}"
)
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_reductions(reduction: str, axis: object, keepdims: bool) -> None:
    x = t((2, 3, 4))
    fn = getattr(dc, reduction)
    assert gradcheck(lambda a: fn(a, axis=axis, keepdims=keepdims), [x])
    method = getattr(x, reduction)
    out = method(axis, keepdims)
    np.testing.assert_allclose(
        out.data, getattr(np, reduction)(x.data, axis=axis, keepdims=keepdims)
    )


def test_reductions_of_0d_and_1d() -> None:
    assert gradcheck(lambda a: a.sum(), [t(())])
    assert gradcheck(lambda a: a.mean(axis=0), [t((5,))])


@pytest.mark.parametrize(
    ("shape", "new_shape"),
    [((2, 3, 4), (6, 4)), ((2, 3, 4), (-1,)), ((6,), (2, 1, 3)), ((), (1, 1)), ((4, 1), (4,))],
)
def test_reshape(shape: tuple[int, ...], new_shape: tuple[int, ...]) -> None:
    x = t(shape)
    assert gradcheck(lambda a: a.reshape(new_shape), [x])
    assert gradcheck(lambda a: a.reshape(*new_shape) * 2, [x])
    assert gradcheck(lambda a: a.view(new_shape), [x])
    assert gradcheck(lambda a: dc.reshape(a, new_shape), [x])


@pytest.mark.parametrize(
    ("shape", "axes"),
    [
        ((2, 3), None),
        ((2, 3, 4), None),
        ((2, 3, 4), (1, 0, 2)),
        ((2, 3, 4), (2, 0, 1)),
        ((2, 3, 4), (-1, 0, 1)),
        ((5,), None),
    ],
)
def test_transpose(shape: tuple[int, ...], axes: tuple[int, ...] | None) -> None:
    x = t(shape)
    expected = np.transpose(x.data, axes)
    np.testing.assert_array_equal(dc.transpose(x, axes).data, expected)
    assert gradcheck(lambda a: dc.transpose(a, axes), [x])
    if axes is None:
        assert gradcheck(lambda a: a.T, [x])
        assert gradcheck(lambda a: a.transpose(), [x])
    else:
        assert gradcheck(lambda a: a.transpose(*axes), [x])


def test_transpose_wrong_axes_raises() -> None:
    with pytest.raises(ValueError):
        dc.transpose(dc.zeros(2, 3), (0,))


@pytest.mark.parametrize(
    ("shape_a", "shape_b"),
    [
        ((4,), (4,)),  # 1-D . 1-D -> scalar
        ((4,), (4, 3)),  # 1-D @ 2-D
        ((3, 4), (4,)),  # 2-D @ 1-D
        ((3, 4), (4, 2)),  # 2-D @ 2-D
        ((5, 3, 4), (5, 4, 2)),  # batched
        ((5, 3, 4), (4, 2)),  # batch broadcast on the left
        ((3, 4), (5, 4, 2)),  # batch broadcast on the right
        ((2, 1, 3, 4), (5, 4, 2)),  # batch dims broadcast against each other
        ((1, 3, 4), (5, 4, 2)),
        ((4,), (5, 4, 2)),  # 1-D with batched
        ((5, 3, 4), (4,)),
    ],
)
def test_matmul(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> None:
    a, b = t(shape_a), t(shape_b)
    np.testing.assert_allclose((a @ b).data, np.matmul(a.data, b.data))
    assert gradcheck(lambda x, y: x @ y, [a, b])
    assert gradcheck(dc.matmul, [a, b])
    assert gradcheck(lambda x, y: x.matmul(y), [a, b])


def test_matmul_with_constant_operand() -> None:
    a = t((3, 4))
    w = np.ones((4, 2))
    assert gradcheck(lambda x: x @ w, [a])
    assert gradcheck(lambda x: w.T @ x.T, [a])


def test_composite_linear_mse() -> None:
    """The Linear + MSE graph that lane B builds on: x @ W.T + b, then mean squared error."""
    x = dc.tensor(RNG.standard_normal((6, 4)), dtype=dc.float64)
    y = dc.tensor(RNG.standard_normal((6, 3)), dtype=dc.float64)
    w, b = t((3, 4)), t((3,))
    assert gradcheck(lambda w_, b_: ((x @ w_.T + b_ - y) ** 2).mean(), [w, b])


def test_composite_two_layer_mlp() -> None:
    x = dc.tensor(RNG.standard_normal((5, 3)), dtype=dc.float64)
    w1, b1, w2, b2 = t((3, 4)), t((4,)), t((4, 2)), t((2,))

    def mlp(w1_, b1_, w2_, b2_):  # type: ignore[no-untyped-def]
        return ((x @ w1_ + b1_).relu() @ w2_ + b2_).exp().log().sum(axis=1)

    assert gradcheck(mlp, [w1, b1, w2, b2])
