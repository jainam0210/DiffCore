"""Dtype defaults, promotion and validation (D5, D39)."""

import warnings

import numpy as np
import pytest

import diffcore as dc


@pytest.mark.parametrize(
    ("data", "dtype"),
    [
        (1.0, np.float32),
        ([1.0, 2], np.float32),
        ([[1.5]], np.float32),
        ([], np.float32),
        (1, np.int64),
        ([1, 2, 3], np.int64),
        (True, np.bool_),
        ([True, False], np.bool_),
        (np.float64(2.0), np.float64),
        (np.arange(3, dtype=np.int32), np.int32),
        (np.ones(2, dtype=np.float64), np.float64),
        (np.ones(2, dtype=np.float32), np.float32),
    ],
)
def test_default_dtypes(data, dtype) -> None:  # type: ignore[no-untyped-def]
    assert dc.tensor(data).dtype == dtype


def test_dtype_override() -> None:
    assert dc.tensor([1, 2], dtype=dc.float64).dtype == np.float64
    assert dc.tensor(np.ones(2), dtype="float32").dtype == np.float32
    assert dc.tensor([1.7], dtype=np.int32).data[0] == 1


def test_float16_converts_with_warning() -> None:
    with pytest.warns(UserWarning, match="float16"):
        t = dc.tensor(np.ones(2, dtype=np.float16))
    assert t.dtype == np.float32
    with pytest.warns(UserWarning):
        assert dc.from_numpy(np.ones(2, dtype=np.float16)).dtype == np.float32


@pytest.mark.parametrize(
    "arr",
    [
        np.ones(2, dtype=np.uint8),
        np.ones(2, dtype=np.int16),
        np.ones(2, dtype=np.complex128),
        np.array(["a"]),
        np.array([object()]),
    ],
)
def test_unsupported_dtypes_raise(arr: np.ndarray) -> None:
    with pytest.raises(TypeError, match="unsupported dtype"):
        dc.tensor(arr)
    with pytest.raises(TypeError, match="unsupported dtype"):
        dc.from_numpy(arr)


def test_unsupported_requested_dtype_raises() -> None:
    with pytest.raises(TypeError):
        dc.tensor([1.0], dtype=np.float16)
    with pytest.raises(TypeError):
        dc.zeros(2, dtype=np.uint8)


def test_equivalent_int64_spellings_are_canonical() -> None:
    t = dc.tensor(np.ones(2, dtype=np.longlong))
    assert t.dtype == np.int64


@pytest.mark.parametrize("dtype", [dc.int64, dc.int32, dc.bool])
def test_requires_grad_only_on_floats(dtype: np.dtype) -> None:
    with pytest.raises(TypeError, match="floating"):
        dc.tensor([1, 0], dtype=dtype, requires_grad=True)
    t = dc.tensor([1, 0], dtype=dtype)
    with pytest.raises(TypeError):
        t.requires_grad = True


def test_requires_grad_setter_on_leaf_and_non_leaf() -> None:
    t = dc.tensor([1.0])
    t.requires_grad = True
    assert t.requires_grad
    t.requires_grad = False
    assert not t.requires_grad
    y = dc.tensor([1.0], requires_grad=True) * 2
    with pytest.raises(RuntimeError, match="leaf"):
        y.requires_grad = False


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (np.float32, np.float32, np.float32),
        (np.float32, np.float64, np.float64),
        (np.float64, np.float32, np.float64),
        (np.int64, np.float32, np.float64),  # NumPy 2: int64 with float32 -> float64
        (np.int32, np.float32, np.float64),
        (np.int32, np.int64, np.int64),
        (np.bool_, np.int32, np.int32),
        (np.bool_, np.float32, np.float32),
    ],
)
def test_binary_promotion_follows_numpy(a, b, expected) -> None:  # type: ignore[no-untyped-def]
    x = dc.tensor(np.ones(2, dtype=a))
    y = dc.tensor(np.ones(2, dtype=b))
    assert (x + y).dtype == expected
    assert (x * y).dtype == expected


@pytest.mark.parametrize("scalar", [2, 2.5, True])
def test_python_scalars_never_upcast_floats(scalar: object) -> None:
    x = dc.tensor([1.0, 2.0])  # float32
    for out in (x + scalar, scalar + x, x * scalar, x - scalar, scalar / x, x**scalar):
        assert out.dtype == np.float32


def test_python_float_with_int_tensor_promotes_to_float64() -> None:
    assert (dc.tensor([1, 2]) * 2.5).dtype == np.float64
    assert (dc.tensor([1, 2]) + 1).dtype == np.int64


def test_int_division_gives_float64() -> None:
    assert (dc.tensor([1, 2]) / dc.tensor([2, 2])).dtype == np.float64


def test_float32_op_float64_grad_cast_back() -> None:
    a = dc.tensor([1.0, 2.0], requires_grad=True)  # float32
    b = dc.tensor([3.0, 4.0], dtype=dc.float64, requires_grad=True)
    out = a * b
    assert out.dtype == np.float64
    out.sum().backward()
    assert a.grad.dtype == np.float32 and b.grad.dtype == np.float64
    np.testing.assert_array_equal(a.grad, [3.0, 4.0])


def test_comparisons_return_bool_without_graph() -> None:
    x = dc.tensor([1.0, 2.0, 3.0], requires_grad=True)
    for out in (x < 2, x <= 2, x > 2, x >= 2, x == 2, x != 2, x < dc.tensor([3.0, 1.0, 3.0])):
        assert out.dtype == np.bool_ and not out.requires_grad and out.is_leaf
    np.testing.assert_array_equal((x == 2).data, [False, True, False])


def test_no_warnings_on_normal_construction() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dc.tensor([1.0, 2.0])
        dc.tensor(np.ones(3))


# ------------------------------------------------------------------ REVIEW R13 (D86)
UNSUPPORTED_SCALARS = [np.complex64(1j), np.complex128(1j), np.longdouble(0.5), np.uint8(1)]


@pytest.mark.parametrize("scalar", UNSUPPORTED_SCALARS, ids=lambda s: type(s).__name__)
@pytest.mark.parametrize("form", ["scalar", "ndarray"])
@pytest.mark.parametrize("requires_grad", [True, False])
def test_unsupported_operands_raise(scalar: np.generic, form: str, requires_grad: bool) -> None:
    x = dc.tensor([2.0], requires_grad=requires_grad)
    operand = scalar if form == "scalar" else np.array([scalar])
    for op in (dc.add, dc.mul, dc.pow, dc.maximum):
        with pytest.raises(TypeError, match="unsupported dtype"):
            op(x, operand)
        with pytest.raises(TypeError, match="unsupported dtype"):
            op(operand, x)


def test_results_of_unsupported_dtype_raise() -> None:
    x = dc.tensor([2.0], requires_grad=True)
    with pytest.raises(TypeError, match="unsupported dtype complex64"):
        _ = x + 1j  # a Python complex is no operand type, so only the result shows it
    with pytest.raises(TypeError, match="unsupported dtype"):
        dc.clip(x, min=np.longdouble(0.5))
    with pytest.raises(TypeError, match="unsupported dtype int8"):
        _ = dc.tensor([True]) ** dc.tensor([True])


def test_float16_scalars_and_results_become_float32() -> None:
    x = dc.tensor([2.0], requires_grad=True)
    with pytest.warns(UserWarning, match="float16"):
        y = x * np.float16(0.5)
    assert y.dtype == np.float32 and y.requires_grad
    with pytest.warns(UserWarning, match="float16"):
        assert dc.exp(dc.tensor([True])).dtype == np.float32  # NumPy computes this in float16


def test_supported_scalars_keep_their_promotion() -> None:
    x = dc.tensor([2.0])
    assert (x * 0.5).dtype == (x * 2).dtype == (x * True).dtype == np.float32  # weak (D37)
    assert (x * np.float32(0.5)).dtype == np.float32
    assert (x * np.float64(0.5)).dtype == np.float64  # typed scalars are strong


# ------------------------------------------------------------------ REVIEW R18 (D86)
MAX = 2**63 - 1


@pytest.mark.parametrize(
    "data",
    [
        2**63,
        2**64 - 1,
        [0, 2**64 - 1],
        [2**63, -1],  # NumPy makes this a float array
    ],
)
def test_ints_beyond_int64_raise(data: object) -> None:
    with pytest.raises(OverflowError):
        dc.tensor(data)
    with pytest.raises(OverflowError):
        dc.tensor(data, dtype=dc.int64)


def test_ints_up_to_the_signed_limits_are_kept() -> None:
    for data in (MAX, -MAX - 1, [MAX, -1]):
        t = dc.tensor(data)
        assert t.dtype == np.int64 and t.data.tolist() == data
    ok = dc.tensor(np.array([0, MAX], np.uint64), dtype=dc.int64)
    assert ok.dtype == np.int64 and ok.data.tolist() == [0, MAX]
    assert dc.tensor([1e30, 1.0]).dtype == np.float32  # real floats are untouched


def test_explicit_integer_conversion_is_range_checked() -> None:
    with pytest.raises(OverflowError, match="18446744073709551615 does not fit in int64"):
        dc.tensor(np.array([1, 2**64 - 1], np.uint64), dtype=dc.int64)
    with pytest.raises(OverflowError, match="-2147483649 does not fit in int32"):
        dc.tensor(np.array([-(2**31) - 1]), dtype=dc.int32)
    assert dc.tensor(np.array([], np.uint64), dtype=dc.int64).shape == (0,)
