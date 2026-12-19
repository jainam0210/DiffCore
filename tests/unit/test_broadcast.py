"""unbroadcast (D10), including Hypothesis-generated broadcast shapes (D28)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import mutually_broadcastable_shapes

import diffcore as dc
from diffcore._broadcast import unbroadcast


@pytest.mark.parametrize(
    ("grad_shape", "shape", "expected"),
    [
        ((2, 3), (2, 3), None),
        ((2, 3), (), 6.0),
        ((2, 3), (3,), [2.0, 2.0, 2.0]),
        ((2, 3), (1, 3), [[2.0, 2.0, 2.0]]),
        ((2, 3), (2, 1), [[3.0], [3.0]]),
        ((4, 2, 3), (2, 3), None),
        ((4, 2, 3), (1, 1, 1), [[[24.0]]]),
        ((4, 2, 3), (4, 1, 3), None),
    ],
)
def test_unbroadcast_cases(grad_shape, shape, expected) -> None:  # type: ignore[no-untyped-def]
    g = np.ones(grad_shape)
    out = unbroadcast(g, shape)
    assert out.shape == shape
    if expected is not None:
        np.testing.assert_array_equal(out, expected)
    assert out.sum() == g.sum()


def test_unbroadcast_rejects_impossible_shapes() -> None:
    with pytest.raises(ValueError):
        unbroadcast(np.ones((2, 3)), (4,))
    with pytest.raises(ValueError):
        unbroadcast(np.ones((3,)), (2, 3))


@settings(max_examples=60, deadline=None)
@given(
    shapes=mutually_broadcastable_shapes(num_shapes=2, min_dims=0, max_dims=4, max_side=3),
    seed=st.integers(0, 2**16),
)
def test_unbroadcast_inverts_broadcasting(shapes, seed: int) -> None:  # type: ignore[no-untyped-def]
    (shape_a, shape_b), out_shape = shapes
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(out_shape)
    for shape in (shape_a, shape_b):
        r = unbroadcast(g, shape)
        assert r.shape == shape
        # adjoint identity: <g, broadcast(v)> == <unbroadcast(g), v>
        v = rng.standard_normal(shape)
        lhs = np.sum(g * np.broadcast_to(v, out_shape))
        np.testing.assert_allclose(lhs, np.sum(r * v), rtol=1e-12, atol=1e-12)


@settings(max_examples=40, deadline=None)
@given(shapes=mutually_broadcastable_shapes(num_shapes=2, min_dims=0, max_dims=3, max_side=3))
def test_binary_op_grads_have_input_shapes(shapes) -> None:  # type: ignore[no-untyped-def]
    (shape_a, shape_b), out_shape = shapes
    a = dc.ones(shape_a, dtype=dc.float64, requires_grad=True)
    b = dc.full(shape_b, 2.0, dtype=dc.float64, requires_grad=True)
    out = (a * b + a / b - b).sum()
    out.backward()
    assert a.grad.shape == shape_a and b.grad.shape == shape_b
    n_out = int(np.prod(out_shape))
    # d/da sum(a*b + a/b - b) = sum over broadcast copies of (b + 1/b) = 2.5 per copy
    np.testing.assert_allclose(a.grad.sum(), 2.5 * n_out)
