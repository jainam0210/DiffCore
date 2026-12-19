"""Bounded generated cases for NumPy-style broadcasting."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import diffcore as dc

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference

BROADCAST_OPS = ["add", "sub", "mul", "div", "pow", "maximum", "minimum", "where", "matmul"]


@st.composite
def compatible_shapes(draw):
    base = tuple(draw(st.lists(st.integers(0, 4), max_size=4)))

    def operand():
        rank = draw(st.integers(0, len(base)))
        return tuple(draw(st.sampled_from((1, size))) for size in base[len(base) - rank :])

    return operand(), operand()


@st.composite
def incompatible_shapes(draw):
    a_shape, b_shape = draw(compatible_shapes())
    a_size = draw(st.integers(2, 4))
    b_size = draw(st.sampled_from([size for size in range(2, 5) if size != a_size]))
    return (*a_shape, a_size), (*b_shape, b_size)


def input_shapes(op, shapes):
    if op == "matmul":
        a_shape, b_shape = shapes
        return (*a_shape, 2, 3), (*b_shape, 3, 4)
    return shapes


def operands(op, a, b):
    return (a > 1, a, b) if op == "where" else (a, b)


@pytest.mark.parametrize("op", BROADCAST_OPS)
@given(shapes=compatible_shapes())
@settings(max_examples=25, deadline=None)
def test_compatible_shapes(op, shapes):
    """D10, D12, D27, D28: fold gradients into each original shape, including empty axes."""
    a_values, b_values = [
        np.linspace(0.4, 1.6, int(np.prod(shape)), dtype=np.float64).reshape(shape)
        for shape in input_shapes(op, shapes)
    ]
    a = dc.tensor(a_values.copy(), requires_grad=True)
    b = dc.tensor(b_values.copy(), requires_grad=True)
    ta = torch.tensor(a_values, device="cpu", requires_grad=True)
    tb = torch.tensor(b_values, device="cpu", requires_grad=True)
    result = getattr(dc, op)(*operands(op, a, b))
    reference = getattr(torch, op)(*operands(op, ta, tb))
    np.testing.assert_allclose(
        result.data, reference.detach().numpy(), rtol=1e-10, atol=1e-12, strict=True
    )
    upstream = np.linspace(-0.7, 1.3, reference.numel()).reshape(tuple(reference.shape))
    result.backward(upstream.copy())
    reference.backward(torch.tensor(upstream, device="cpu"))
    for actual, expected in ((a.grad, ta.grad), (b.grad, tb.grad)):
        np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-10, atol=1e-12, strict=True)


@pytest.mark.parametrize("op", BROADCAST_OPS)
@given(shapes=incompatible_shapes())
@settings(max_examples=20, deadline=None)
def test_incompatible_shapes_raise(op, shapes):
    """D10, D12, D28: a mismatched non-singleton dimension cannot be silently broadcast."""
    a_values, b_values = (np.ones(shape, dtype=np.float64) for shape in input_shapes(op, shapes))
    a = dc.tensor(a_values.copy(), requires_grad=True)
    b = dc.tensor(b_values.copy(), requires_grad=True)
    ta = torch.tensor(a_values, device="cpu", requires_grad=True)
    tb = torch.tensor(b_values, device="cpu", requires_grad=True)
    with pytest.raises(RuntimeError):
        getattr(torch, op)(*operands(op, ta, tb))
    with pytest.raises((ValueError, RuntimeError)):
        getattr(dc, op)(*operands(op, a, b))
