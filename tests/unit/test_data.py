"""Dataset, TensorDataset and DataLoader (D22): determinism, drop_last, transforms, dtypes."""

import numpy as np
import pytest

import diffcore as dc
from diffcore.data import DataLoader, Dataset, TensorDataset


def _ds(n: int = 10) -> TensorDataset:
    x = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    return TensorDataset(x, np.arange(n))


def _epoch(loader: DataLoader) -> list[np.ndarray]:
    return [y.data.copy() for _, y in loader]


# ------------------------------------------------------------------ TensorDataset
def test_tensor_dataset_len_and_getitem() -> None:
    x, y = np.ones((4, 3)), dc.tensor([0, 1, 2, 3])
    ds = TensorDataset(x, y)
    assert len(ds) == 4
    row_x, row_y = ds[2]
    np.testing.assert_array_equal(row_x, np.ones(3))
    assert row_y == 2
    assert ds.arrays[1] is y.data  # no copy


@pytest.mark.parametrize(
    ("args", "exc", "match"),
    [
        ((), ValueError, "at least one"),
        ((np.ones((3, 2)), np.ones(4)), ValueError, r"first dims differ in \(3, 2\), \(4,\)"),
        ((np.float64(1.0),), TypeError, "Tensor or np.ndarray"),
        ((np.array(1.0),), ValueError, "0-d"),
        (([1, 2, 3],), TypeError, "got list"),
    ],
)
def test_tensor_dataset_errors(args, exc, match: str) -> None:
    with pytest.raises(exc, match=match):
        TensorDataset(*args)


def test_dataset_base_is_abstract() -> None:
    with pytest.raises(NotImplementedError, match="Dataset must implement __len__"):
        len(Dataset())
    with pytest.raises(NotImplementedError, match="Dataset must implement __getitem__"):
        Dataset()[0]


# ------------------------------------------------------------------ batching
def test_no_shuffle_order_and_shapes() -> None:
    batches = list(DataLoader(_ds(10), batch_size=4))
    assert len(batches) == 3
    assert [b[0].shape for b in batches] == [(4, 2), (4, 2), (2, 2)]
    np.testing.assert_array_equal(np.concatenate([b[1].data for b in batches]), np.arange(10))
    assert all(isinstance(t, dc.Tensor) and not t.requires_grad for b in batches for t in b)


@pytest.mark.parametrize(
    ("n", "bs", "drop", "expected"),
    [
        (10, 4, False, 3),
        (10, 4, True, 2),
        (8, 4, True, 2),
        (8, 4, False, 2),
        (3, 5, True, 0),
        (3, 5, False, 1),
        (0, 2, False, 0),
    ],
)
def test_len_and_drop_last(n: int, bs: int, drop: bool, expected: int) -> None:
    loader = DataLoader(_ds(n), batch_size=bs, drop_last=drop, shuffle=True, seed=0)
    assert len(loader) == expected
    batches = list(loader)
    assert len(batches) == expected
    assert all(b[0].shape[0] == bs for b in batches[: n // bs])
    if drop:
        assert all(b[0].shape[0] == bs for b in batches)


def test_every_sample_seen_once_per_epoch() -> None:
    loader = DataLoader(_ds(23), batch_size=5, shuffle=True, seed=3)
    for _ in range(3):
        seen = np.concatenate(_epoch(loader))
        np.testing.assert_array_equal(np.sort(seen), np.arange(23))


def test_rows_stay_aligned_after_shuffle() -> None:
    for x, y in DataLoader(_ds(17), batch_size=4, shuffle=True, seed=1):
        np.testing.assert_array_equal(x.data[:, 0], 2 * y.data)


# ------------------------------------------------------------------ determinism
def test_same_seed_same_epochs_and_epochs_differ() -> None:
    a = DataLoader(_ds(30), batch_size=7, shuffle=True, seed=42)
    b = DataLoader(_ds(30), batch_size=7, shuffle=True, seed=42)
    epochs_a = [np.concatenate(_epoch(a)) for _ in range(3)]
    epochs_b = [np.concatenate(_epoch(b)) for _ in range(3)]
    for ea, eb in zip(epochs_a, epochs_b, strict=True):
        np.testing.assert_array_equal(ea, eb)
    assert not np.array_equal(epochs_a[0], epochs_a[1])
    assert not np.array_equal(epochs_a[0], np.arange(30))


def test_epoch_k_is_the_kth_permutation_of_the_seed_stream() -> None:
    loader = DataLoader(_ds(12), batch_size=12, shuffle=True, seed=5)
    rng = np.random.Generator(np.random.PCG64(5))
    for _ in range(3):
        np.testing.assert_array_equal(_epoch(loader)[0], rng.permutation(12))


def test_different_seeds_differ() -> None:
    a = np.concatenate(_epoch(DataLoader(_ds(30), batch_size=30, shuffle=True, seed=1)))
    b = np.concatenate(_epoch(DataLoader(_ds(30), batch_size=30, shuffle=True, seed=2)))
    assert not np.array_equal(a, b)


def test_seedless_shuffle_follows_manual_seed() -> None:
    dc.manual_seed(11)
    a = np.concatenate(_epoch(DataLoader(_ds(30), batch_size=8, shuffle=True)))
    dc.manual_seed(11)
    b = np.concatenate(_epoch(DataLoader(_ds(30), batch_size=8, shuffle=True)))
    np.testing.assert_array_equal(a, b)


def test_seeded_loader_ignores_global_stream() -> None:
    dc.manual_seed(0)
    a = _epoch(DataLoader(_ds(30), batch_size=30, shuffle=True, seed=9))[0]
    dc.manual_seed(1)
    b = _epoch(DataLoader(_ds(30), batch_size=30, shuffle=True, seed=9))[0]
    np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------------ dtypes and transforms
@pytest.mark.parametrize(
    ("src", "expected"),
    [
        (np.float64, np.float64),
        (np.float32, np.float32),
        (np.float16, np.float32),
        (np.int32, np.int64),
        (np.int64, np.int64),
        (np.int16, np.int64),
        (np.uint8, np.int64),
        (np.bool_, np.bool_),
    ],
)
def test_batch_dtypes(src: type, expected: type) -> None:
    """D58: floating arrays keep their dtype (float16 -> float32), integers -> int64, bool kept."""
    values = np.arange(4).reshape(4, 1) % 2
    ds = TensorDataset(values.astype(src), values[:, 0].astype(src))
    for loader in (DataLoader(ds, batch_size=3), DataLoader(_Generic(ds), batch_size=3)):
        for x, y in loader:
            assert (x.dtype, y.dtype) == (expected, expected)
            np.testing.assert_array_equal(x.data[:, 0], y.data)


class _Generic(Dataset):
    """Per-sample path over a TensorDataset's arrays (not the TensorDataset fast path)."""

    def __init__(self, ds: TensorDataset) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index: int):  # type: ignore[no-untyped-def]
        return self.ds[index]


def test_mixed_dtypes_in_one_batch() -> None:
    ds = TensorDataset(
        np.ones((4, 2), np.float64), np.arange(4, dtype=np.int32), np.zeros(4, dtype=bool)
    )
    x, y, m = next(iter(DataLoader(ds, batch_size=4)))
    assert (x.dtype, y.dtype, m.dtype) == (np.float64, np.int64, np.bool_)


def test_transform_output_dtype_rules() -> None:
    """D47 + D58: the transform sees the cast feature batch; its float64 output is kept."""
    seen = []
    loader = DataLoader(
        TensorDataset(np.ones((4, 2), np.float32), np.arange(4, dtype=np.int32)),
        batch_size=2,
        transform=lambda x: (seen.append(x.dtype), x.astype(np.float64))[1],
    )
    x, y = next(iter(loader))
    assert seen == [np.float32] and x.dtype == np.float64 and y.dtype == np.int64


def test_batches_do_not_alias_dataset() -> None:
    ds = _ds(4)
    x, _ = next(iter(DataLoader(ds, batch_size=4)))
    x.data[...] = -1.0
    assert ds.arrays[0].min() == 0.0


def test_transform_applies_to_features_only() -> None:
    loader = DataLoader(_ds(6), batch_size=3, transform=lambda x: x * 10.0)
    x, y = next(iter(loader))
    np.testing.assert_array_equal(x.data, np.arange(6, dtype=np.float32).reshape(3, 2) * 10)
    np.testing.assert_array_equal(y.data, [0, 1, 2])
    assert x.dtype == np.float32


def test_transform_may_return_a_tensor() -> None:
    loader = DataLoader(_ds(4), batch_size=2, transform=lambda x: dc.tensor(x).reshape(2, 2, 1))
    x, _ = next(iter(loader))
    assert x.shape == (2, 2, 1)


# ------------------------------------------------------------------ generic Dataset path
class Squares(Dataset):
    def __len__(self) -> int:
        return 7

    def __getitem__(self, index: int):
        return np.array([index, index**2], dtype=np.float64), index % 2


class Plain(Dataset):
    def __len__(self) -> int:
        return 5

    def __getitem__(self, index: int):
        return np.full(3, index)


def test_generic_dataset_is_collated() -> None:
    batches = list(DataLoader(Squares(), batch_size=3, shuffle=True, seed=0))
    assert [b[0].shape for b in batches] == [(3, 2), (3, 2), (1, 2)]
    for x, y in batches:
        assert x.dtype == np.float64 and y.dtype == np.int64  # D58: float64 samples stay float64
        np.testing.assert_array_equal(x.data[:, 1], x.data[:, 0] ** 2)
        np.testing.assert_array_equal(y.data, x.data[:, 0].astype(np.int64) % 2)


def test_generic_dataset_without_tuples() -> None:
    (x,) = next(iter(DataLoader(Plain(), batch_size=5)))
    assert x.shape == (5, 3) and x.dtype == np.int64


class Shifted(TensorDataset):
    """The review's subclass: every sample is transformed."""

    def __getitem__(self, index: int) -> tuple:
        x, y = super().__getitem__(index)
        return x + 1, y


class Named(TensorDataset):
    """Overrides nothing that matters for indexing."""

    name = "named"


def test_subclass_with_its_own_getitem_is_not_bypassed() -> None:
    """R17: the fast path used to read the base arrays, skipping the transformation."""
    ds = Shifted(np.arange(5), np.arange(5.0))
    for x, y in DataLoader(ds, batch_size=2, shuffle=True, seed=0):
        direct = [ds[int(i)] for i in y.data]
        np.testing.assert_array_equal(x.data, np.stack([d[0] for d in direct]))
        np.testing.assert_array_equal(x.data, y.data + 1)
        assert (x.dtype, y.dtype) == (np.int64, np.float64)


def test_fast_path_is_kept_for_plain_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = np.stack
    monkeypatch.setattr(np, "stack", lambda *a, **k: calls.append(1) or original(*a, **k))
    for ds in (_ds(4), Named(np.arange(4))):
        list(DataLoader(ds, batch_size=2))
    assert calls == []
    list(DataLoader(Shifted(np.arange(4), np.arange(4)), batch_size=2))
    assert calls


@pytest.mark.parametrize("wrap", [lambda ds: ds, lambda ds: _Generic(ds)], ids=["fast", "generic"])
def test_uint64_above_int64_max_raises(wrap) -> None:
    """R18: 2**64 - 1 used to become -1, a valid index of the last row."""
    top = 2**63 - 1
    ok = np.array([0, top], dtype=np.uint64)
    (x,) = next(iter(DataLoader(wrap(TensorDataset(ok)), batch_size=2)))
    assert x.dtype == np.int64 and x.data.tolist() == [0, top]
    for value in (top + 1, 2**64 - 1):
        bad = TensorDataset(np.array([0, value], dtype=np.uint64))
        with pytest.raises(OverflowError, match=f"{value} does not fit in int64"):
            list(DataLoader(wrap(bad), batch_size=2))


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize(
    ("kwargs", "exc", "match"),
    [
        ({"batch_size": 0}, ValueError, "positive"),
        ({"batch_size": 2.5}, TypeError, "int"),
    ],
)
def test_loader_validation(kwargs, exc, match: str) -> None:
    with pytest.raises(exc, match=match):
        DataLoader(_ds(), **kwargs)


def test_loader_needs_a_dataset() -> None:
    with pytest.raises(TypeError, match="must be a Dataset"):
        DataLoader(np.ones((3, 2)))  # type: ignore[arg-type]
