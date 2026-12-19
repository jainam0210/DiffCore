"""getitem against PyTorch indexing in float64 and float32, including repeated indices."""

import numpy as np
import pytest

import diffcore as dc

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

MASK = np.array(
    [[True, False, True, False], [False, False, True, True], [True, True, False, False]]
)

# (DiffCore index, torch index): torch needs tensors for advanced indexes.
INDEXES = {
    "int": (1, 1),
    "slice": (slice(0, 2), slice(0, 2)),
    "strided": ((slice(None), slice(None, None, 2)), (slice(None), slice(None, None, 2))),
    "int_and_slice": ((1, slice(1, 3)), (1, slice(1, 3))),
    "ellipsis": ((Ellipsis, 2), (Ellipsis, 2)),
    "newaxis": ((None, slice(None), 0), (None, slice(None), 0)),
    "element": ((2, 3), (2, 3)),
    "int_array": ([2, 0], torch.tensor([2, 0])),
    "repeated": ([0, 2, 0, 0], torch.tensor([0, 2, 0, 0])),
    "pairs_repeated": (([1, 1, 2], [2, 2, 0]), (torch.tensor([1, 1, 2]), torch.tensor([2, 2, 0]))),
    "array_and_slice": ((slice(None), [3, 0, 3]), (slice(None), torch.tensor([3, 0, 3]))),
    "int_tensor": (dc.tensor([2, 2, 1]), torch.tensor([2, 2, 1])),
    "bool_mask": (MASK, torch.from_numpy(MASK)),
    "bool_tensor": (dc.tensor(MASK), torch.from_numpy(MASK)),
    "bool_rows": (np.array([True, False, True]), torch.tensor([True, False, True])),
}


@pytest.mark.parametrize("name", sorted(INDEXES))
def test_getitem(name: str, dtype: type, compare) -> None:
    dc_index, t_index = INDEXES[name]
    x = np.random.default_rng(5).uniform(-2.0, 2.0, (3, 4))
    compare(lambda a: a[dc_index], lambda a: a[t_index], [x], dtype)
