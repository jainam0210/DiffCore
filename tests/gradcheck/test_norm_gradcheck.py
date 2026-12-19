"""Finite-difference gradcheck (float64, D27) for batch_norm and layer_norm (D16). Both are
composed from differentiable primitives, so this checks the composition end to end."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore.testing import gradcheck

RNG = np.random.default_rng(23)


def t(shape: tuple[int, ...], scale: float = 1.0, shift: float = 0.0) -> dc.Tensor:
    data = RNG.standard_normal(shape) * scale + shift
    return dc.tensor(data, dtype=dc.float64, requires_grad=True)


@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("track", [True, False])
def test_batch_norm_training(affine: bool, track: bool) -> None:
    x = t((5, 3), scale=2.0, shift=1.0)
    w, b = (t((3,)), t((3,))) if affine else (None, None)
    rm = np.zeros(3) if track else None
    rv = np.ones(3) if track else None
    inputs = [x] + ([w, b] if affine else [])

    def fn(xx, ww=None, bb=None):
        return F.batch_norm(xx, rm, rv, ww, bb, training=True, momentum=0.1)

    assert gradcheck(fn, inputs)


def test_batch_norm_training_batch_of_two() -> None:
    """N = 2 is the smallest batch that trains: the normalised values are +-1."""
    x, w, b = t((2, 4)), t((4,)), t((4,))
    assert gradcheck(lambda a, c, d: F.batch_norm(a, None, None, c, d, training=True), [x, w, b])


def test_batch_norm_eval() -> None:
    x, w, b = t((4, 3)), t((3,)), t((3,))
    rm, rv = RNG.standard_normal(3), RNG.uniform(0.5, 2.0, 3)
    assert gradcheck(lambda a, c, d: F.batch_norm(a, rm, rv, c, d, training=False), [x, w, b])


@pytest.mark.parametrize("shape", [4, (4,), (3, 4)], ids=str)
@pytest.mark.parametrize("affine", [True, False])
def test_layer_norm(shape, affine: bool) -> None:
    x = t((2, 3, 4), scale=1.5, shift=-0.5)
    norm_shape = (shape,) if isinstance(shape, int) else shape
    if affine:
        w, b = t(norm_shape), t(norm_shape)
        assert gradcheck(lambda a, c, d: F.layer_norm(a, shape, c, d), [x, w, b])
    else:
        assert gradcheck(lambda a: F.layer_norm(a, shape), [x])


def test_layer_norm_weight_only_and_bias_only() -> None:
    x, w, b = t((3, 5)), t((5,)), t((5,))
    assert gradcheck(lambda a, c: F.layer_norm(a, 5, weight=c), [x, w])
    assert gradcheck(lambda a, d: F.layer_norm(a, 5, bias=d), [x, b])
