"""Axis, tie, and stability cases for reductions."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import diffcore as dc

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min", "var", "std", "logsumexp"])
@pytest.mark.parametrize(
    ("axis", "keepdims"), [(None, False), (None, True), (-1, False), ((0, -1), True)]
)
def test_reductions(name, axis, keepdims, dtype, tensor_pair, compare_vjp):
    """D12, D14, D35: reductions support full, negative-axis and multi-axis reductions."""
    values = np.array(
        [[[2, 2, -1], [-3, -3, 1]], [[2, -1, -1], [4, -3, 4]]],
        dtype=dtype,
    )
    x, tx = tensor_pair(values)
    torch_name = {"max": "amax", "min": "amin"}.get(name, name)
    # Explicit dimensions also work for torch.logsumexp, which requires dim.
    torch_axis = tuple(range(values.ndim)) if axis is None else axis
    compare_vjp(
        getattr(x, name)(axis=axis, keepdims=keepdims),
        getattr(torch, torch_name)(tx, dim=torch_axis, keepdim=keepdims),
        [(x, tx)],
    )


@pytest.mark.parametrize("name", ["max", "min"])
def test_reduction_ties_split_evenly(name, tensor_pair, compare_vjp):
    """D12: split a reduction VJP by the tie count within each slice."""
    values = np.array([[3.0, 3.0, -1.0, -1.0], [4.0, 4.0, 4.0, -1.0]])
    x, tx = tensor_pair(values)
    torch_name = "amax" if name == "max" else "amin"
    compare_vjp(getattr(dc, name)(x, axis=1), getattr(torch, torch_name)(tx, dim=1), [(x, tx)])
    expected = (
        [[0.125, 0.125, 0.0, 0.0], [1.75 / 3, 1.75 / 3, 1.75 / 3, 0.0]]
        if name == "max"
        else [[0.0, 0.0, 0.125, 0.125], [0.0, 0.0, 0.0, 1.75]]
    )
    np.testing.assert_allclose(x.grad, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", ["var", "std"])
@pytest.mark.parametrize("correction", [0, 2])
def test_variance_correction_with_large_offset(name, correction, tensor_pair, compare_vjp):
    """D12, D14: preserve small variation in a large offset and honor nondefault corrections."""
    values = 2**30 + np.array([[-2.0, -1.0, 1.0, 2.0], [-3.0, -2.0, 2.0, 3.0]])
    # Exact reference first, at the strict D27 float64 tolerance: the deviations from the
    # offset are small integers, so the two-pass var (D14) and its gradient are exact rationals.
    deviations = values - 2**30
    exact_var = (deviations**2).sum(axis=1) / (values.shape[1] - correction)
    exact = exact_var if name == "var" else np.sqrt(exact_var)
    upstream = np.array([0.25, 1.75])
    scale = 2.0 if name == "var" else 1.0 / exact
    exact_grad = (upstream * scale)[:, None] * deviations / (values.shape[1] - correction)
    x = dc.tensor(values, requires_grad=True)
    out = getattr(dc, name)(x, axis=1, correction=correction)
    out.backward(upstream)
    np.testing.assert_allclose(out.data, exact, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(x.grad, exact_grad, rtol=1e-10, atol=1e-12)
    # Loosened against torch (fused, rtol=1e-7): torch 2.16's CPU var is not exact at a 2**30
    # offset. Measured: var row 0 = 2.4999999552965164 (exact 2.5, rel error 1.8e-8) and std
    # gradient errors up to 4e-9, so torch cannot be held to rtol=1e-10 here; the exact
    # comparison above keeps DiffCore to the strict tolerance.
    x, tx = tensor_pair(values)
    compare_vjp(
        getattr(dc, name)(x, axis=1, correction=correction),
        getattr(torch, name)(tx, dim=1, correction=correction),
        [(x, tx)],
        fused=True,
    )


def test_logsumexp_extreme_and_infinite_rows(dtype, tensor_pair, compare_vjp, assert_close):
    """D14: logsumexp is stable for large logits and returns -inf for an all -inf slice."""
    values = np.array([[1e4, 1e4 - 1, -1e4], [-1e4, -1e4 - 2, -1e4 - 3]], dtype=dtype)
    x, tx = tensor_pair(values)
    actual = dc.logsumexp(x, axis=-1)
    expected = torch.logsumexp(tx, dim=-1)
    if dtype == np.float64:
        compare_vjp(actual, expected, [(x, tx)])
    else:
        # Torch's backward exp(x - result) loses float32 precision at this offset.
        # The ordinary reduction cases compare the float32 VJP.
        assert_close(actual.data, expected.detach().numpy())
    values = np.array([[-np.inf, -np.inf], [np.inf, 1.0], [np.nan, 0.0]], dtype=dtype)
    with np.errstate(invalid="ignore", divide="ignore"):
        actual = dc.logsumexp(dc.tensor(values), axis=1).data
    expected = torch.logsumexp(torch.tensor(values, device="cpu"), dim=1).numpy()
    assert_close(actual, expected)


@pytest.mark.parametrize("name", ["argmax", "argmin"])
@pytest.mark.parametrize(
    ("axis", "keepdims"), [(None, False), (None, True), (-1, True), (0, False)]
)
def test_arg_reductions_use_first_index(name, axis, keepdims, tensor_pair):
    """D34: ties pick the first index, results are int64, and no gradient graph is recorded."""
    x, tx = tensor_pair(np.array([[5.0, 5.0, -3.0, -3.0], [5.0, -3.0, -3.0, 5.0]]))
    expected = getattr(torch, name)(tx, dim=axis, keepdim=keepdims).numpy()
    for result in (getattr(dc, name)(x, axis, keepdims), getattr(x, name)(axis, keepdims)):
        np.testing.assert_array_equal(result.data, expected, strict=True)
        assert result.is_leaf and not result.requires_grad and result._ctx is None
    assert x.grad is None


@st.composite
def reduction_axes(draw):
    shape = tuple(draw(st.lists(st.integers(1, 4), min_size=1, max_size=4)))
    axes = draw(st.sets(st.integers(0, len(shape) - 1), min_size=1))
    axis = tuple(i - len(shape) if draw(st.booleans()) else i for i in sorted(axes))
    return shape, axis


@given(case=reduction_axes(), keepdims=st.booleans())
@settings(max_examples=25, deadline=None)
def test_generated_reduction_axes(case, keepdims):
    """D9, D12, D28, D35: Hypothesis checks shape and VJP for unique mixed-sign axes."""
    shape, axis = case
    values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    x = dc.tensor(values.copy(), requires_grad=True)
    tx = torch.tensor(values, device="cpu", requires_grad=True)
    y = x.mean(axis=axis, keepdims=keepdims)
    ty = tx.mean(dim=axis, keepdim=keepdims)
    np.testing.assert_allclose(y.data, ty.detach().numpy(), rtol=1e-10, atol=1e-12, strict=True)
    upstream = np.arange(1, ty.numel() + 1, dtype=np.float64).reshape(tuple(ty.shape))
    y.backward(upstream)
    ty.backward(torch.tensor(upstream, device="cpu"))
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), rtol=1e-10, atol=1e-12, strict=True)
