"""Finite-difference gradcheck for dot (D12, D27)."""

import numpy as np
import pytest

import diffcore as dc
from diffcore.testing import gradcheck

RNG = np.random.default_rng(6)


def t(shape: tuple[int, ...]) -> dc.Tensor:
    return dc.tensor(RNG.uniform(-2.0, 2.0, shape), dtype=dc.float64, requires_grad=True)


@pytest.mark.parametrize("n", [1, 5])
def test_dot(n: int) -> None:
    a, b = t((n,)), t((n,))
    assert dc.dot(a, b).shape == ()
    np.testing.assert_allclose(dc.dot(a, b).data, np.dot(a.data, b.data), rtol=1e-14)
    assert gradcheck(dc.dot, [a, b])
    assert gradcheck(lambda x, y: x.dot(y), [a, b])
    assert gradcheck(lambda x: dc.dot(x, x), [a])  # same tensor on both sides


def test_dot_with_constant() -> None:
    assert gradcheck(lambda x: dc.dot(x, np.arange(4.0)), [t((4,))])
    assert gradcheck(lambda x: dc.dot(np.arange(4.0), x), [t((4,))])
