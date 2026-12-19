"""Finite-difference gradcheck for leaky_relu, sigmoid, tanh, softmax and log_softmax (D12,
D14, D27). softmax and log_softmax get non-uniform upstream gradients through the full Jacobian,
which is what catches an elementwise-only backward."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore.testing import gradcheck

RNG = np.random.default_rng(5)


def t(shape: tuple[int, ...], low: float = -3.0, high: float = 3.0) -> dc.Tensor:
    return dc.tensor(RNG.uniform(low, high, shape), dtype=dc.float64, requires_grad=True)


def away_from_zero(shape: tuple[int, ...]) -> dc.Tensor:
    mag = RNG.uniform(0.1, 3.0, shape)
    return dc.tensor(mag * RNG.choice([-1.0, 1.0], shape), dtype=dc.float64, requires_grad=True)


@pytest.mark.parametrize("slope", [0.01, 0.2, 1.5, -0.3])
def test_leaky_relu(slope: float) -> None:
    x = away_from_zero((3, 4))
    assert gradcheck(lambda a: F.leaky_relu(a, slope), [x])
    assert gradcheck(lambda a: F.leaky_relu(a, negative_slope=slope), [x])


def test_leaky_relu_default_slope() -> None:
    assert gradcheck(F.leaky_relu, [away_from_zero((5,))])


@pytest.mark.parametrize("name", ["sigmoid", "tanh"])
def test_sigmoid_tanh(name: str) -> None:
    x = t((3, 4), -6.0, 6.0)
    assert gradcheck(getattr(dc, name), [x])
    assert gradcheck(getattr(F, name), [x])
    assert gradcheck(lambda a: getattr(a, name)(), [t(())])


def test_sigmoid_both_branches_and_large_inputs() -> None:
    x = dc.tensor([-30.0, -5.0, -0.5, 0.5, 5.0, 30.0], dtype=dc.float64, requires_grad=True)
    assert gradcheck(dc.sigmoid, [x])


@pytest.mark.parametrize("axis", [-1, 0, 1, 2])
@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_softmax_family(name: str, axis: int) -> None:
    x = t((2, 3, 4))
    w = np.random.default_rng(9).uniform(-1.0, 1.0, x.shape)  # non-uniform upstream gradient
    for fn in (getattr(dc, name), getattr(F, name), lambda a, axis: getattr(a, name)(axis)):
        assert gradcheck(lambda a, fn=fn: fn(a, axis) * w, [x])
    np.testing.assert_allclose(
        dc.softmax(x, axis).data.sum(axis=axis), np.ones(np.delete(x.shape, axis)), rtol=1e-12
    )


@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_softmax_family_large_logits_and_1d(name: str) -> None:
    x = dc.tensor(
        [[1000.0, 1001.0, 999.5], [-1000.0, -1002.0, -999.0]], dtype=dc.float64, requires_grad=True
    )
    w = np.array([[0.3, -1.0, 2.0], [1.0, 0.5, -0.7]])
    assert gradcheck(lambda a: getattr(F, name)(a, axis=1) * w, [x])
    assert gradcheck(lambda a: getattr(dc, name)(a) * np.array([1.0, -2.0, 0.5, 3.0]), [t((4,))])
