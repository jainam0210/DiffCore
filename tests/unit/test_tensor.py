"""Tensor construction, attributes, conversions and repr (D4, D6, D7)."""

import numpy as np
import pytest

import diffcore as dc


def test_tensor_from_scalar_is_0d_ndarray() -> None:
    t = dc.tensor(2.5)
    assert isinstance(t.data, np.ndarray)
    assert t.shape == () and t.ndim == 0 and t.size == 1
    assert t.item() == 2.5


def test_tensor_attributes_defaults() -> None:
    t = dc.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert t.shape == (2, 2) and t.ndim == 2 and t.size == 4
    assert t.dtype == np.float32
    assert t.requires_grad is False and t.grad is None and t._ctx is None and t.name is None
    assert t.is_leaf


def test_tensor_class_constructor_equals_function() -> None:
    a = dc.Tensor([1.0, 2.0], requires_grad=True)
    b = dc.tensor([1.0, 2.0], requires_grad=True)
    assert a.dtype == b.dtype and np.array_equal(a.data, b.data) and a.requires_grad


def test_tensor_copies_ndarray_but_from_numpy_shares() -> None:
    arr = np.arange(3.0)
    copied = dc.tensor(arr)
    shared = dc.from_numpy(arr)
    arr[0] = 100.0
    assert copied.data[0] == 0.0
    assert shared.data[0] == 100.0
    assert np.shares_memory(shared.data, arr)


def test_tensor_from_tensor_copies_and_detaches() -> None:
    x = dc.tensor([1.0, 2.0], requires_grad=True)
    y = dc.tensor(x * 2)
    assert y.is_leaf and not y.requires_grad
    assert not np.shares_memory(y.data, x.data)


def test_from_numpy_rejects_non_arrays() -> None:
    with pytest.raises(TypeError):
        dc.from_numpy([1.0, 2.0])  # type: ignore[arg-type]


def test_numpy_returns_copy() -> None:
    t = dc.tensor([1.0, 2.0])
    out = t.numpy()
    out[0] = 5.0
    assert t.data[0] == 1.0


def test_item_requires_one_element() -> None:
    assert dc.tensor([[3]]).item() == 3
    with pytest.raises(ValueError, match="one-element"):
        dc.tensor([1.0, 2.0]).item()


def test_detach_shares_data_and_has_no_graph() -> None:
    x = dc.tensor([1.0, 2.0], requires_grad=True)
    y = x * 3
    d = y.detach()
    assert d.is_leaf and not d.requires_grad
    assert np.shares_memory(d.data, y.data)


def test_clone_copies_and_is_differentiable() -> None:
    x = dc.tensor([1.0, 2.0], requires_grad=True)
    c = x.clone()
    assert not np.shares_memory(c.data, x.data)
    assert c.requires_grad and not c.is_leaf
    (c * 2).sum().backward()
    np.testing.assert_array_equal(x.grad, [2.0, 2.0])


@pytest.mark.parametrize(
    ("factory", "shape", "dtype"),
    [
        (lambda: dc.zeros(2, 3), (2, 3), np.float32),
        (lambda: dc.zeros((2, 3)), (2, 3), np.float32),
        (lambda: dc.ones(4, dtype=dc.float64), (4,), np.float64),
        (lambda: dc.ones([2, 2], dtype="int32"), (2, 2), np.int32),
        (lambda: dc.full((2, 2), 1.5), (2, 2), np.float32),
        (lambda: dc.full(3, 7), (3,), np.int64),
        (lambda: dc.full((1,), True), (1,), np.bool_),
        (lambda: dc.zeros_like(dc.ones(2, dtype=dc.float64)), (2,), np.float64),
        (lambda: dc.ones_like(np.zeros((2, 1), np.int32)), (2, 1), np.int32),
        (lambda: dc.ones_like(dc.ones(2), dtype=dc.int64), (2,), np.int64),
        (lambda: dc.arange(5), (5,), np.int64),
        (lambda: dc.arange(1, 2, 0.25), (4,), np.float32),
        (lambda: dc.eye(3), (3, 3), np.float32),
        (lambda: dc.eye(2, 4, dtype=dc.float64), (2, 4), np.float64),
        (lambda: dc.rand(2, 3), (2, 3), np.float32),
        (lambda: dc.randn((4,), dtype=dc.float64), (4,), np.float64),
        (lambda: dc.randint(5, size=(3, 2)), (3, 2), np.int64),
        (lambda: dc.randint(2, 4, 6, dtype=dc.int32), (6,), np.int32),
    ],
)
def test_constructors_shape_and_dtype(factory, shape, dtype) -> None:  # type: ignore[no-untyped-def]
    t = factory()
    assert t.shape == shape and t.dtype == dtype and t.is_leaf


def test_constructor_values() -> None:
    np.testing.assert_array_equal(dc.arange(2, 8, 2).data, [2, 4, 6])
    np.testing.assert_array_equal(dc.eye(2).data, [[1, 0], [0, 1]])
    np.testing.assert_array_equal(dc.full((2,), 3.0).data, [3.0, 3.0])
    r = dc.randint(3, 5, size=100)
    assert r.data.min() >= 3 and r.data.max() < 5
    u = dc.rand(1000)
    assert 0.0 <= u.data.min() and u.data.max() < 1.0


def test_constructors_requires_grad() -> None:
    assert dc.zeros(2, requires_grad=True).requires_grad
    assert dc.randn(2, requires_grad=True).requires_grad
    with pytest.raises(TypeError):
        dc.arange(3, requires_grad=True)


def test_random_constructors_reject_bad_dtypes() -> None:
    with pytest.raises(TypeError):
        dc.rand(2, dtype=dc.int64)
    with pytest.raises(TypeError):
        dc.randint(3, size=2, dtype=dc.float32)


def test_name_attribute_is_settable() -> None:
    t = dc.tensor(1.0)
    t.name = "x"
    assert "name='x'" in repr(t)


def test_slots_reject_unknown_attributes() -> None:
    t = dc.tensor(1.0)
    with pytest.raises(AttributeError):
        t.foo = 1  # type: ignore[attr-defined]


def test_repr_shows_data_dtype_grad_and_op() -> None:
    x = dc.tensor([1.0, 2.0], requires_grad=True)
    assert repr(x) == "tensor([1., 2.], dtype=float32, requires_grad=True)"
    y = x * 2
    assert repr(y) == "tensor([2., 4.], dtype=float32, requires_grad=True, grad_fn=<Mul>)"
    assert repr(dc.tensor([1, 2])) == "tensor([1, 2], dtype=int64)"
    assert "\n" in repr(dc.zeros(2, 2))


def test_T_reverses_axes() -> None:
    t = dc.zeros(2, 3, 4)
    assert t.T.shape == (4, 3, 2)
