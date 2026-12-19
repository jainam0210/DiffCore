"""Finite-difference gradcheck for getitem: basic, integer-array and boolean indexing (D12)."""

import numpy as np
import pytest

import diffcore as dc
from diffcore.testing import gradcheck

RNG = np.random.default_rng(2)


def t(shape: tuple[int, ...]) -> dc.Tensor:
    return dc.tensor(RNG.uniform(-2.0, 2.0, shape), dtype=dc.float64, requires_grad=True)


MASK = np.array(
    [[True, False, True, False], [False, False, True, True], [True, True, False, False]]
)

INDEXES = {
    "int": 1,
    "negative_int": -1,
    "slice": slice(0, 2),
    "strided_slice": (slice(None), slice(None, None, 2)),
    "reverse_slice": slice(None, None, -1),
    "int_and_slice": (1, slice(1, 3)),
    "ellipsis": (Ellipsis, 2),
    "newaxis": (None, slice(None), 0),
    "scalar_element": (2, 3),
    "int_array": [2, 0],
    "repeated_int_array": [0, 2, 0, 0],
    "int_array_2d": np.array([[0, 1], [1, 1]]),
    "paired_int_arrays": ([0, 2, 2], [1, 3, 1]),
    "repeated_pairs": ([1, 1, 1], [2, 2, 0]),
    "array_and_slice": (slice(None), [3, 0, 3]),
    "bool_mask_full": MASK,
    "bool_mask_rows": np.array([True, False, True]),
    "bool_mask_cols": (slice(None), np.array([False, True, True, False])),
    "int_tensor": dc.tensor([2, 2, 1]),
    "bool_tensor": dc.tensor(MASK),
}


@pytest.mark.parametrize("name", sorted(INDEXES))
def test_getitem(name: str) -> None:
    index = INDEXES[name]
    x = t((3, 4))
    plain = index.data if isinstance(index, dc.Tensor) else index
    np.testing.assert_array_equal(x[index].data, x.data[plain])
    w = np.random.default_rng(3).uniform(0.5, 1.5, x.data[plain].shape)
    assert gradcheck(lambda a: a[index] * w, [x])


def test_repeated_indices_accumulate() -> None:
    x = dc.tensor([1.0, 2.0, 3.0], dtype=dc.float64, requires_grad=True)
    x[[0, 0, 2, 0]].sum().backward()
    np.testing.assert_array_equal(x.grad, [3.0, 0.0, 1.0])


def test_getitem_3d_mixed() -> None:
    x = t((2, 3, 4))
    assert gradcheck(lambda a: a[1, [0, 2, 2], 1:3], [x])
    assert gradcheck(lambda a: a[..., [3, 3]], [x])
    assert gradcheck(lambda a: a[a.data > 0], [x])
