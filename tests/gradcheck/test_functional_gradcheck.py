"""Finite-difference gradcheck for the functional losses with every reduction, plus linear,
dropout and flatten (D14, D16, D19, D27)."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore.testing import gradcheck

RNG = np.random.default_rng(8)
REDUCTIONS = ["mean", "sum", "none"]


def t(shape: tuple[int, ...], low: float = -2.0, high: float = 2.0) -> dc.Tensor:
    return dc.tensor(RNG.uniform(low, high, shape), dtype=dc.float64, requires_grad=True)


def weighted(out: dc.Tensor) -> dc.Tensor:
    """For reduction='none', weight each element so the full Jacobian is exercised."""
    if out.ndim == 0:
        return out
    return out * np.random.default_rng(1).uniform(0.5, 1.5, out.shape)


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_mse_loss(reduction: str) -> None:
    x, y = t((4, 3)), t((4, 3))
    assert gradcheck(lambda a, b: weighted(F.mse_loss(a, b, reduction)), [x, y])


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_l1_loss(reduction: str) -> None:
    x = t((4, 3))
    y = dc.tensor(
        x.data + RNG.choice([-1.0, 1.0], x.shape) * RNG.uniform(0.1, 1.0, x.shape),
        dtype=dc.float64,
        requires_grad=True,
    )  # |x - y| >= 0.1: away from the kink
    assert gradcheck(lambda a, b: weighted(F.l1_loss(a, b, reduction=reduction)), [x, y])


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_binary_cross_entropy(reduction: str) -> None:
    p, y = t((4, 3), 0.05, 0.95), t((4, 3), 0.0, 1.0)
    assert gradcheck(lambda a, b: weighted(F.binary_cross_entropy(a, b, reduction)), [p, y])


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("pos_weight", [None, (3,), (), (4, 1)], ids=str)
def test_binary_cross_entropy_with_logits(reduction: str, pos_weight: object) -> None:
    x, y = t((4, 3), -6.0, 6.0), t((4, 3), 0.0, 1.0)
    pw = (
        None
        if pos_weight is None
        else dc.tensor(RNG.uniform(0.2, 3.0, pos_weight), dtype=dc.float64)
    )
    assert gradcheck(
        lambda a, b: weighted(F.binary_cross_entropy_with_logits(a, b, reduction, pw)), [x, y]
    )


TARGETS = dc.tensor([0, 2, 1, 2, 2])


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("use_weight", [False, True])
def test_cross_entropy_index_targets(reduction: str, use_weight: bool) -> None:
    x = t((5, 3), -4.0, 4.0)
    w = dc.tensor([0.5, 2.0, 1.5], dtype=dc.float64) if use_weight else None
    assert gradcheck(lambda a: weighted(F.cross_entropy(a, TARGETS, w, reduction)), [x])


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("use_weight", [False, True])
def test_cross_entropy_probability_targets(reduction: str, use_weight: bool) -> None:
    x = t((5, 3), -4.0, 4.0)
    probs = np.random.default_rng(2).dirichlet(np.ones(3), 5)
    y = dc.tensor(probs, dtype=dc.float64, requires_grad=True)
    w = np.array([0.5, 2.0, 1.5]) if use_weight else None
    assert gradcheck(lambda a, b: weighted(F.cross_entropy(a, b, w, reduction)), [x, y])


def test_cross_entropy_large_logits() -> None:
    x = dc.tensor(
        [[1000.0, 1001.0, 999.0], [-500.0, -501.0, -499.5]], dtype=dc.float64, requires_grad=True
    )
    assert gradcheck(lambda a: F.cross_entropy(a, dc.tensor([1, 0])), [x])


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("use_weight", [False, True])
def test_nll_loss(reduction: str, use_weight: bool) -> None:
    x = t((5, 3), -3.0, 0.0)
    w = np.array([0.5, 2.0, 1.5]) if use_weight else None
    assert gradcheck(lambda a: weighted(F.nll_loss(a, TARGETS, w, reduction)), [x])
    # composed with log_softmax it must agree with the fused cross_entropy
    composed = F.nll_loss(F.log_softmax(x, axis=1), TARGETS, w, reduction)
    np.testing.assert_allclose(
        composed.data, F.cross_entropy(x, TARGETS, w, reduction).data, rtol=1e-12
    )


@pytest.mark.parametrize("x_shape", [(4,), (5, 4), (2, 5, 4)])
@pytest.mark.parametrize("bias", [True, False])
def test_linear(x_shape: tuple[int, ...], bias: bool) -> None:
    x, w = t(x_shape), t((3, 4))
    if bias:
        b = t((3,))
        assert gradcheck(lambda a, ww, bb: F.linear(a, ww, bb), [x, w, b])
    else:
        assert gradcheck(F.linear, [x, w])


@pytest.mark.parametrize("p", [0.0, 0.3, 0.9, 1.0])
def test_dropout(p: float) -> None:
    x = t((4, 5))
    # a fresh generator per call gives the same mask on every evaluation
    assert gradcheck(lambda a: F.dropout(a, p, generator=np.random.default_rng(0)), [x])
    assert gradcheck(lambda a: F.dropout(a, p, training=False), [x])


def test_flatten() -> None:
    assert gradcheck(lambda a: F.flatten(a, 1), [t((2, 3, 4))])
