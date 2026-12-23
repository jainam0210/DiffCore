"""Exact conventions at non-differentiable points, error messages, comparisons and graph
behaviour of the step-2 ops (D5, D7, D9, D12, D34). No torch: these pin the documented values in
docs/OPS.md directly."""

import numpy as np
import pytest

import diffcore as dc


def leaf(values: object, dtype: object = dc.float64) -> dc.Tensor:
    return dc.tensor(values, dtype=dtype, requires_grad=True)


def grad_of(fn, x: dc.Tensor) -> np.ndarray:  # type: ignore[no-untyped-def]
    out = fn(x)
    out.backward(np.ones(out.shape, out.dtype))
    assert x.grad is not None
    return x.grad


# ----------------------------------------------------------------------- kinks and ties (D12)
def test_abs_gradient_is_zero_at_zero() -> None:
    np.testing.assert_array_equal(grad_of(dc.abs, leaf([-2.0, 0.0, 3.0])), [-1.0, 0.0, 1.0])


def test_leaky_relu_gradient_at_zero_is_the_slope() -> None:
    g = grad_of(lambda a: dc.functional.leaky_relu(a, 0.2), leaf([-1.0, 0.0, 1.0]))
    np.testing.assert_array_equal(g, [0.2, 0.2, 1.0])


def test_clip_scalar_bounds_gradient_is_zero_at_the_bounds() -> None:
    """D57 (torch 2.16): open interval for scalar bounds; nan gets 0."""
    g = grad_of(lambda a: dc.clip(a, -1.0, 1.0), leaf([-2.0, -1.0, 0.0, 1.0, 2.0, np.nan]))
    np.testing.assert_array_equal(g, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(grad_of(lambda a: dc.clip(a, min=0.0), leaf([0.0, 1.0])), [0, 1])


def test_clip_tensor_bounds_split_ties() -> None:
    """D57: a value on a tensor bound splits 0.5/0.5 with it; min == max gives all to x."""
    x, lo, hi = leaf([0.0, 0.5, 1.0, np.nan, 0.5]), leaf([0.0] * 4 + [0.5]), leaf([1.0] * 4 + [0.5])
    dc.clip(x, lo, hi).sum().backward()
    np.testing.assert_array_equal(x.grad, [0.5, 1.0, 0.5, 1.0, 1.0])
    np.testing.assert_array_equal(lo.grad, [0.5, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(hi.grad, [0.0, 0.0, 0.5, 0.0, 0.0])


def test_clip_mixed_scalar_and_tensor_bounds_raise() -> None:
    with pytest.raises(TypeError, match="both"):
        dc.clip(leaf([1.0]), leaf([0.0]), 2.0)


def test_clip_one_sided_and_inverted_bounds() -> None:
    x = leaf([-2.0, 0.0, 2.0])
    np.testing.assert_array_equal(dc.clip(x, min=0.0).data, [0.0, 0.0, 2.0])
    np.testing.assert_array_equal(dc.clamp(x, max=0.0).data, [-2.0, 0.0, 0.0])
    np.testing.assert_array_equal(dc.clip(x, 1.0, -1.0).data, [-1.0, -1.0, -1.0])  # min > max


def test_clip_without_bounds_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        dc.clip(leaf([1.0]))


@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_maximum_minimum_ties_split_half(name: str) -> None:
    a, b = leaf([1.0, 2.0, 3.0]), leaf([1.0, 0.0, 5.0])
    getattr(dc, name)(a, b).sum().backward()
    if name == "maximum":
        np.testing.assert_array_equal(a.grad, [0.5, 1.0, 0.0])
        np.testing.assert_array_equal(b.grad, [0.5, 0.0, 1.0])
    else:
        np.testing.assert_array_equal(a.grad, [0.5, 0.0, 1.0])
        np.testing.assert_array_equal(b.grad, [0.5, 1.0, 0.0])


def test_maximum_broadcast_gradient_is_unbroadcast() -> None:
    a, b = leaf([[1.0, 5.0], [3.0, -1.0]]), leaf([2.0])
    dc.maximum(a, b).sum().backward()
    assert b.grad.shape == (1,)
    np.testing.assert_array_equal(b.grad, [2.0])
    np.testing.assert_array_equal(a.grad, [[0.0, 1.0], [1.0, 0.0]])


@pytest.mark.parametrize("name", ["max", "min"])
def test_reduction_ties_split_evenly(name: str) -> None:
    x = leaf([[3.0, 3.0, 1.0, 3.0], [0.0, 0.0, 0.0, 0.0]])
    if name == "min":
        x = leaf(-x.data)
    getattr(dc, name)(x, axis=1).sum().backward()
    np.testing.assert_allclose(x.grad, [[1 / 3, 1 / 3, 0.0, 1 / 3], [0.25] * 4], rtol=1e-15)


def test_max_over_all_axes_ties() -> None:
    x = leaf([[2.0, 1.0], [2.0, 0.0]])
    dc.max(x).backward()
    np.testing.assert_array_equal(x.grad, [[0.5, 0.0], [0.5, 0.0]])


def test_sqrt_gradient_at_zero_is_inf() -> None:
    np.testing.assert_array_equal(grad_of(dc.sqrt, leaf([0.0, 4.0])), [np.inf, 0.25])


def test_std_of_constant_slice_has_zero_gradient() -> None:
    np.testing.assert_array_equal(grad_of(dc.std, leaf([2.0, 2.0, 2.0])), [0.0, 0.0, 0.0])


def test_log_softmax_of_a_scalar_is_zero_with_zero_gradient() -> None:
    # one element normalised against itself: log(1) = 0 whatever x is, so nothing flows back
    x = leaf(2.0)
    out = dc.log_softmax(x)
    assert out.shape == () and out.item() == 0.0
    out.backward(np.array(3.0))
    np.testing.assert_array_equal(x.grad, np.array(0.0), strict=True)


def test_where_gradient_goes_to_selected_branch_only() -> None:
    a, b = leaf([1.0, 2.0, 3.0]), leaf([10.0, 20.0, 30.0])
    cond = dc.tensor([True, False, True])
    dc.where(cond, a, b).sum().backward()
    np.testing.assert_array_equal(a.grad, [1.0, 0.0, 1.0])
    np.testing.assert_array_equal(b.grad, [0.0, 1.0, 0.0])


def test_where_needs_bool_condition() -> None:
    with pytest.raises(TypeError, match="bool"):
        dc.where(dc.tensor([1, 0]), leaf([1.0, 2.0]), 0.0)


# ----------------------------------------------------------------------- dtypes (D5, NEP 50)
@pytest.mark.parametrize(
    "fn",
    [
        dc.sqrt,
        dc.abs,
        lambda a: dc.clip(a, 0.5, 1.5),
        lambda a: dc.maximum(a, 1.0),
        lambda a: dc.minimum(1.0, a),
        lambda a: dc.where(a > 1, a, 0.0),
        dc.sigmoid,
        dc.tanh,
        dc.softmax,
        dc.log_softmax,
        lambda a: dc.functional.leaky_relu(a, 0.1),
        dc.max,
        dc.var,
        dc.std,
        dc.logsumexp,
        lambda a: dc.dot(a, a),
        lambda a: a[[0, 0]],
        lambda a: dc.cat([a, a]),
        lambda a: dc.stack([a, a]),
        lambda a: a.expand(2, 3),
    ],
)
def test_float32_stays_float32(fn) -> None:  # type: ignore[no-untyped-def]
    x = leaf([0.5, 1.0, 2.0], dtype=dc.float32)
    out = fn(x)
    assert out.dtype == np.float32
    out.backward(np.ones(out.shape, np.float32))
    assert x.grad.dtype == np.float32


# ----------------------------------------------------------------------- argmax/argmin (D34)
@pytest.mark.parametrize("name", ["argmax", "argmin"])
def test_argmax_argmin_int64_no_graph_first_occurrence(name: str) -> None:
    x = leaf([[1.0, 5.0, 5.0], [-2.0, -2.0, 0.0]])
    out = getattr(x, name)(axis=1)
    assert out.dtype == np.int64 and not out.requires_grad and out.is_leaf
    np.testing.assert_array_equal(out.data, [1, 2] if name == "argmax" else [0, 0])
    flat = getattr(dc, name)(x)
    assert flat.shape == () and flat.item() == (1 if name == "argmax" else 3)
    assert getattr(dc, name)(x, keepdims=True).shape == (1, 1)
    assert getattr(dc, name)(x, 0, keepdims=True).shape == (1, 3)


# ----------------------------------------------------------------------- comparisons (D5, D7)
@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("__lt__", [[True, False, False], [True, False, False]]),
        ("__le__", [[True, True, False], [True, True, False]]),
        ("__gt__", [[False, False, True], [False, False, True]]),
        ("__ge__", [[False, True, True], [False, True, True]]),
        ("__eq__", [[False, True, False], [False, True, False]]),
        ("__ne__", [[True, False, True], [True, False, True]]),
    ],
)
def test_comparisons_broadcast_and_record_no_graph(op: str, expected: list) -> None:
    x = leaf([[0.0, 1.0, 2.0], [-1.0, 1.0, 3.0]])
    for other in (dc.tensor([1.0]), np.ones(3), 1.0, 1):
        out = getattr(x, op)(other)
        assert out.dtype == np.bool_ and not out.requires_grad and out.is_leaf
        np.testing.assert_array_equal(out.data, expected)


def test_reflected_comparison_with_ndarray_dispatches_to_tensor() -> None:
    x = leaf([0.0, 2.0])
    out = np.ones(2) < x
    assert isinstance(out, dc.Tensor)
    np.testing.assert_array_equal(out.data, [False, True])


def test_comparison_incompatible_shapes_raise() -> None:
    with pytest.raises(ValueError):
        _ = leaf([1.0, 2.0]) < dc.ones(3)


# ----------------------------------------------------------------------- shape-op errors
def test_shape_op_errors() -> None:
    x = leaf(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        dc.broadcast_to(x, (3, 3))
    with pytest.raises(ValueError, match="start_dim"):
        dc.flatten(x, 1, 0)
    with pytest.raises(ValueError, match="non-empty"):
        dc.cat([])
    with pytest.raises(ValueError, match="zero-dimensional"):
        dc.cat([leaf(1.0), leaf(2.0)])
    with pytest.raises(ValueError, match="same shape"):
        dc.stack([x, leaf(np.zeros((3, 2)))])
    with pytest.raises(ValueError, match="sum to"):
        x.split([1, 1], axis=1)
    with pytest.raises(ValueError, match="positive"):
        x.split(0)
    with pytest.raises(np.exceptions.AxisError):
        x.unsqueeze(3)
    with pytest.raises(ValueError, match="1-D"):
        dc.dot(x, x)
    with pytest.raises(ValueError, match="sizes 2 and 1 differ"):
        dc.dot(leaf([1.0, 2.0]), leaf([1.0]))


def test_getitem_errors_and_float_index() -> None:
    x = leaf([1.0, 2.0])
    with pytest.raises(IndexError):
        x[5]
    with pytest.raises(IndexError, match="integer or bool"):
        x[dc.tensor([0.0])]


def test_broadcast_to_data_is_read_only_view() -> None:
    x = leaf([1.0, 2.0])
    out = x.expand(3, 2)
    assert not out.data.flags.writeable


def test_split_and_getitem_accept_an_ndarray() -> None:
    chunks = dc.split(np.arange(4.0), 2)
    assert [c.data.tolist() for c in chunks] == [[0.0, 1.0], [2.0, 3.0]]


def test_split_chunks_are_independent_nodes() -> None:
    x = leaf(np.arange(5.0))
    a, b, c = x.split(2)
    assert [p.shape for p in (a, b, c)] == [(2,), (2,), (1,)]
    (a.sum() * 1 + c.sum() * 3).backward()
    np.testing.assert_array_equal(x.grad, [1.0, 1.0, 0.0, 0.0, 3.0])


# ----------------------------------------------------------------------- graph freeing (D9.7)
def test_freed_nodes_keep_no_arrays() -> None:
    """REVIEW R26: backward releases every array, so none may live in a plain node attribute."""
    from diffcore.functional import avg_pool2d, conv2d, leaky_relu, max_pool2d
    from diffcore.ops import activation, conv, elementwise, index, linalg, reduce, shape

    x = leaf([[1.0, 2.0], [3.0, 5.0]])
    im = leaf(np.arange(16.0).reshape(1, 1, 4, 4))
    lo, hi = dc.tensor(np.zeros((2, 2))), dc.tensor(np.full((2, 2), 4.0))
    outs = [
        *(x + 1, x - x, x * x, x / x, -x, x**2, x.exp(), x.log(), x.sqrt(), x.abs()),
        *(x.clip(0.0, 4.0), dc.clip(x, lo, hi), dc.maximum(x, lo), dc.minimum(x, lo)),
        *(dc.where(x > 1, x, 0.0), x[np.array([0, 1])], x @ x, dc.dot(x[0], x[1])),
        *(x.sum(), x.mean(), x.max(), x.min(), x.var(), x.std(), x.logsumexp()),
        *(x.relu(), leaky_relu(x), x.sigmoid(), x.tanh(), x.softmax(), x.log_softmax()),
        *(x.reshape(4), x.T, x.expand(3, 2, 2), dc.cat([x, x]), dc.stack([x, x]), x.clone()),
        *(conv2d(im, leaf(np.ones((1, 1, 2, 2)))), max_pool2d(im, 2), avg_pool2d(im, 2)),
    ]
    covered = {out._ctx.name for out in outs}
    for module in (elementwise, index, linalg, reduce, activation, shape, conv):
        ops = {n for n, c in vars(module).items() if isinstance(c, type) and "forward" in vars(c)}
        assert ops - {"Function"} <= covered, module.__name__
    for out in outs:
        out.backward(np.ones(out.shape), retain_graph=False)
        node = out._ctx
        held = [k for k, v in vars(node).items() if isinstance(v, np.ndarray)]
        assert node.freed and node._saved == () and not held, (node.name, held)


@pytest.mark.parametrize(
    "fn",
    [
        lambda a: a[[0, 1]].sum(),
        lambda a: dc.max(a),
        lambda a: dc.var(a),
        lambda a: dc.logsumexp(a),
        lambda a: dc.softmax(a).sum(),
        lambda a: dc.sigmoid(a).sum(),
        lambda a: dc.functional.cross_entropy(a.reshape(1, 3), dc.tensor([1])),
    ],
)
def test_second_backward_raises(fn) -> None:  # type: ignore[no-untyped-def]
    x = leaf([1.0, 2.0, 3.0])
    out = fn(x)
    out.backward()
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        out.backward()
