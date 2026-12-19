"""Python operator protocol: operators, reflected forms, NumPy dispatch, hash, bool, len, in-place
rules (D7, D13, D38)."""

import operator

import numpy as np
import pytest

import diffcore as dc

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.5, -1.0], [2.0, 0.25]])


@pytest.mark.parametrize(
    "op",
    [operator.add, operator.sub, operator.mul, operator.truediv, operator.pow, operator.matmul],
)
def test_binary_operators_match_numpy(op) -> None:  # type: ignore[no-untyped-def]
    a, b = dc.tensor(A), dc.tensor(np.abs(B) + 0.5)
    np.testing.assert_allclose(op(a, b).data, op(A, np.abs(B) + 0.5))


@pytest.mark.parametrize(
    "op", [operator.add, operator.sub, operator.mul, operator.truediv, operator.pow]
)
def test_reflected_operators_with_python_scalars(op) -> None:  # type: ignore[no-untyped-def]
    t = dc.tensor(A)
    np.testing.assert_allclose(op(2.0, t).data, op(2.0, A))
    np.testing.assert_allclose(op(t, 2.0).data, op(A, 2.0))


def test_ndarray_on_left_dispatches_to_tensor() -> None:
    t = dc.tensor(A, requires_grad=True)
    for out in (B + t, B - t, B * t, B / t, B @ t, B**t):
        assert isinstance(out, dc.Tensor) and out.requires_grad


def test_numpy_scalar_on_left_dispatches_to_tensor() -> None:
    t = dc.tensor([1.0, 2.0], requires_grad=True)
    out = np.float64(2.0) * t
    assert isinstance(out, dc.Tensor) and out.requires_grad
    out.sum().backward()
    np.testing.assert_array_equal(t.grad, [2.0, 2.0])


def test_neg() -> None:
    np.testing.assert_array_equal((-dc.tensor(A)).data, -A)


def test_hash_is_identity_based() -> None:
    a, b = dc.tensor([1.0]), dc.tensor([1.0])
    assert hash(a) != hash(b) or a is b
    assert len({a, b}) == 2
    assert {a: 1}[a] == 1


def test_eq_is_elementwise() -> None:
    out = dc.tensor([1, 2]) == dc.tensor([1, 3])
    assert isinstance(out, dc.Tensor)
    np.testing.assert_array_equal(out.data, [True, False])
    np.testing.assert_array_equal((A == dc.tensor(A)).data, np.ones((2, 2), bool))


def test_bool_single_element_only() -> None:
    assert bool(dc.tensor([1.0]))
    assert not bool(dc.tensor(0))
    with pytest.raises(ValueError, match="ambiguous"):
        bool(dc.tensor([1.0, 2.0]))
    with pytest.raises(ValueError):
        bool(dc.zeros(0))


def test_len_is_first_dim() -> None:
    assert len(dc.zeros(3, 2)) == 3
    with pytest.raises(TypeError):
        len(dc.tensor(1.0))


@pytest.mark.parametrize(
    ("symbol", "op"),
    [
        ("+=", operator.iadd),
        ("-=", operator.isub),
        ("*=", operator.imul),
        ("/=", operator.itruediv),
        ("**=", operator.ipow),
        ("@=", operator.imatmul),
    ],
)
def test_inplace_ops_raise_when_requires_grad(symbol: str, op) -> None:  # type: ignore[no-untyped-def]
    x = dc.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    with pytest.raises(RuntimeError, match="in-place"):
        op(x, x)
    y = x * 2  # non-leaf also requires grad
    with pytest.raises(RuntimeError):
        op(y, 1.0 if symbol != "@=" else x)


def test_augmented_assignment_without_grad_is_out_of_place() -> None:
    x = dc.tensor([1.0, 2.0])
    alias = x
    x += 1
    np.testing.assert_array_equal(x.data, [2.0, 3.0])
    np.testing.assert_array_equal(alias.data, [1.0, 2.0])  # original untouched
    assert x is not alias


def test_incompatible_shapes_raise_value_error() -> None:
    with pytest.raises(ValueError):
        dc.ones(2, 3) + dc.ones(4)
    with pytest.raises(ValueError):
        dc.ones(2, 3) @ dc.ones(2, 3)
