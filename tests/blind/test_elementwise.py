"""Elementwise reference cases from the public contract."""

import operator

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference


@pytest.mark.parametrize("name", ["add", "sub", "mul", "div", "pow", "maximum", "minimum"])
def test_binary_tensor_ops(name, dtype, tensor_pair, compare_vjp):
    """D10, D12, D27: check both operand gradients through independent broadcast axes."""
    a, ta = tensor_pair(np.array([[0.5], [1.4], [2.2]], dtype=dtype))
    b, tb = tensor_pair(np.array([[1.4, 0.8, 2.2, 3.1]], dtype=dtype))
    torch_name = "true_divide" if name == "div" else name
    compare_vjp(getattr(dc, name)(a, b), getattr(torch, torch_name)(ta, tb), [(a, ta), (b, tb)])


@pytest.mark.parametrize(
    "op", [operator.add, operator.sub, operator.mul, operator.truediv, operator.pow]
)
@pytest.mark.parametrize("reflected", [False, True], ids=["tensor-first", "scalar-first"])
def test_binary_scalar_operators(op, reflected, dtype, tensor_pair, compare_vjp):
    """D5, D7, D12, D37: scalar operators preserve dtype and reflect operand order."""
    x, tx = tensor_pair(np.array([0.25, 1.2, 2.3], dtype=dtype))
    dc_args = (1.7, x) if reflected else (x, 1.7)
    torch_args = (1.7, tx) if reflected else (tx, 1.7)
    compare_vjp(op(*dc_args), op(*torch_args), [(x, tx)])


@pytest.mark.parametrize("name", ["neg", "exp", "log", "sqrt", "abs", "relu", "sigmoid", "tanh"])
def test_unary_ops(name, dtype, tensor_pair, compare_vjp):
    """D12, D14, D27: check forward values and elementwise VJPs in both dtypes."""
    intervals = {
        "log": [1e-12, 0.2, 1.0, 3.0],
        "sqrt": [0.0, 1e-12, 1.0, 3.0],
        "sigmoid": [-1e4, -1.2, 0.0, 1.7, 1e4],
    }
    x, tx = tensor_pair(np.array(intervals.get(name, [-1.3, -0.25, 0.0, 0.5, 2.0]), dtype=dtype))
    compare_vjp(getattr(dc, name)(x), getattr(torch, name)(tx), [(x, tx)])


def test_log_domain_and_relu_nan(tensor_pair, compare_vjp):
    """D12, D14, D40: log preserves domain errors and ReLU passes the NaN input's gradient."""
    x, tx = tensor_pair(np.array([-1.0, 0.0, np.inf, np.nan]))
    with np.errstate(divide="ignore", invalid="ignore"):
        compare_vjp(x.log(), tx.log(), [(x, tx)])
    x, tx = tensor_pair(np.array([-np.inf, 0.0, np.inf, np.nan]))
    compare_vjp(x.relu(), tx.relu(), [(x, tx)])
    np.testing.assert_array_equal(x.grad, np.array([0.0, 0.0, 1.25, 1.75]))


@pytest.mark.parametrize("name", ["abs", "relu", "leaky_relu"])
def test_zero_subgradient(name, tensor_pair, compare_vjp):
    """D12: choose zero at the abs/ReLU kink and the negative slope at the leaky-ReLU kink."""
    x, tx = tensor_pair(np.array([-1.0, 0.0, 1.0]))
    kwargs = {"negative_slope": 0.2} if name == "leaky_relu" else {}
    compare_vjp(
        getattr(F if kwargs else dc, name)(x, **kwargs),
        getattr(torch.nn.functional, name)(tx, **kwargs) if name != "abs" else tx.abs(),
        [(x, tx)],
    )
    expected = {
        "abs": [-0.25, 0.0, 1.75],
        "relu": [0.0, 0.0, 1.75],
        "leaky_relu": [0.05, 0.2, 1.75],
    }
    np.testing.assert_allclose(x.grad, expected[name], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", ["clip", "clamp"])
@pytest.mark.parametrize("bounds", [(-1.0, 1.0), (-1.0, None), (None, 1.0)])
def test_clip_zero_at_scalar_boundaries(name, bounds, dtype, tensor_pair, compare_vjp):
    """D57 (corrects D12): with scalar bounds the VJP is zero at a given bound and outside it,
    and passes the upstream value strictly inside (torch 2.16)."""
    x, tx = tensor_pair(np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=dtype))
    compare_vjp(getattr(x, name)(*bounds), torch.clamp(tx, *bounds), [(x, tx)])
    assert x.grad[2] > 0
    assert (x.grad[1] == 0) == (bounds[0] is not None)
    assert (x.grad[3] == 0) == (bounds[1] is not None)
    if bounds[0] is not None:
        assert x.grad[0] == 0
    if bounds[1] is not None:
        assert x.grad[-1] == 0


@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_elementwise_ties_split_evenly(name, tensor_pair, compare_vjp):
    """D12: only tied entries split the upstream gradient equally between operands."""
    a, ta = tensor_pair(np.array([0.0, 2.0, -1.0]))
    b, tb = tensor_pair(np.array([0.0, 1.0, 3.0]))
    compare_vjp(getattr(a, name)(b), getattr(torch, name)(ta, tb), [(a, ta), (b, tb)])
    assert a.grad[0] == b.grad[0] == 0.125


def test_power_at_zero(tensor_pair, compare_vjp):
    """D40: zero exponents and zero bases apply the documented gradient masks."""
    a, ta = tensor_pair(np.array([0.0, 0.0, 2.0]))
    b, tb = tensor_pair(np.array([0.0, 2.0, 0.0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        compare_vjp(a**b, ta**tb, [(a, ta), (b, tb)])


def test_where_broadcasts_three_arguments(dtype, tensor_pair, compare_vjp):
    """D5, D10, D12: the boolean selector has no graph and gradients reach only chosen values."""
    a, ta = tensor_pair(np.array([[[-0.5]], [[1.4]]], dtype=dtype))
    b, tb = tensor_pair(np.array([[0.1, 0.8, -0.3]], dtype=dtype))
    c, tc = tensor_pair(np.array([[0.5], [-1.0], [1.2], [-0.2]], dtype=dtype))
    condition = c > 0
    assert condition.dtype == np.dtype(np.bool_)
    assert not condition.requires_grad and condition.is_leaf
    compare_vjp(dc.where(condition, a, b), torch.where(tc > 0, ta, tb), [(a, ta), (b, tb), (c, tc)])


@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
@pytest.mark.parametrize("axis", [0, -1])
def test_softmax_extreme_logits(name, axis, dtype, tensor_pair, compare_vjp):
    """D12, D14, D35: max subtraction and the full VJP apply on the requested axis."""
    x, tx = tensor_pair(np.array([[1e4, 9999, -1e4], [9998, -1e4, 9997]], dtype=dtype))
    compare_vjp(getattr(F, name)(x, axis=axis), getattr(torch, name)(tx, dim=axis), [(x, tx)])
