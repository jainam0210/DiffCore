"""Dataset and DataLoader contracts from D21 and D22."""

from copy import deepcopy

import numpy as np
import pytest

import diffcore as dc
from diffcore.data import DataLoader, Dataset, TensorDataset

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference


@pytest.mark.parametrize("use_tensors", [False, True], ids=["arrays", "tensors"])
def test_tensor_dataset_items_and_length(use_tensors):
    """D22: TensorDataset indexes paired arrays or tensors with a shared leading dimension."""
    x = np.arange(18, dtype=np.float32).reshape(6, 3)
    y = np.arange(6, dtype=np.int64) % 3
    actual = TensorDataset(*(map(dc.tensor, (x, y)) if use_tensors else (x, y)))
    reference = torch.utils.data.TensorDataset(
        torch.tensor(x, device="cpu"), torch.tensor(y, device="cpu")
    )
    assert len(actual) == len(reference) == 6
    for index in (0, 2, -1):
        for value, expected in zip(actual[index], reference[index], strict=True):
            value = value.data if isinstance(value, dc.Tensor) else value
            np.testing.assert_array_equal(value, expected.numpy(), strict=True)


def test_tensor_dataset_rejects_inconsistent_lengths():
    """D22: TensorDataset requires equal first dimensions."""
    with pytest.raises((ValueError, AssertionError)):
        TensorDataset(np.zeros((3, 2), dtype=np.float32), np.zeros(4, dtype=np.int64))


@pytest.mark.parametrize("drop_last", [False, True], ids=["keep-tail", "drop-tail"])
@pytest.mark.parametrize("size", [0, 2, 8], ids=["empty", "smaller-than-batch", "partial-tail"])
def test_unshuffled_batches_match_torch(drop_last, size, assert_close):
    """D22, D58: lengths, order, tails; float64 features stay float64, labels become int64."""
    x = np.arange(size * 2, dtype=np.float64).reshape(size, 2)
    y = np.arange(size, dtype=np.int32) % 3
    loader = DataLoader(TensorDataset(x, y), batch_size=3, drop_last=drop_last)
    expected_dataset = torch.utils.data.TensorDataset(
        torch.tensor(x, dtype=torch.float64, device="cpu"),
        torch.tensor(y, dtype=torch.int64, device="cpu"),
    )
    expected_loader = torch.utils.data.DataLoader(
        expected_dataset, batch_size=3, drop_last=drop_last
    )
    assert len(loader) == len(expected_loader)
    for (data, target), (ref_data, ref_target) in zip(loader, expected_loader, strict=True):
        assert isinstance(data, dc.Tensor) and isinstance(target, dc.Tensor)
        assert_close(data.data, ref_data.numpy())
        np.testing.assert_array_equal(target.data, ref_target.numpy(), strict=True)


def test_loader_seed_reproduces_each_epoch_and_preserves_pairing():
    """D21, D22: a loader's seed deterministically advances through fresh epoch permutations."""
    n_samples = 23
    y = np.arange(n_samples, dtype=np.int64)
    x = np.column_stack((y, 2 * y)).astype(np.float32)
    dataset = TensorDataset(x, y)
    first = DataLoader(dataset, batch_size=5, shuffle=True, seed=144)
    second = DataLoader(dataset, batch_size=5, shuffle=True, seed=144)

    def epoch(loader):
        batches = []
        for data, target in loader:
            np.testing.assert_array_equal(data.data, x[target.data], strict=True)
            batches.append(target.data.copy())
        assert [len(batch) for batch in batches] == [5, 5, 5, 5, 3]
        return np.concatenate(batches)

    previous = None
    for _ in range(3):
        order = epoch(first)
        np.testing.assert_array_equal(order, epoch(second), strict=True)
        np.testing.assert_array_equal(np.sort(order), y, strict=True)
        if previous is not None:
            assert not np.array_equal(order, previous)
        previous = order


def test_unseeded_loader_uses_global_generator():
    """D21, D22, D39: manual_seed controls shuffle for a loader without an explicit seed."""
    generator = dc.random.get_generator()
    original = deepcopy(generator.bit_generator.state)
    indices = np.arange(19, dtype=np.int64)
    dataset = TensorDataset(indices[:, None].astype(np.float32), indices)
    try:
        dc.manual_seed(612)
        first = np.concatenate([y.data for _, y in DataLoader(dataset, batch_size=4, shuffle=True)])
        dc.manual_seed(612)
        second = np.concatenate(
            [y.data for _, y in DataLoader(dataset, batch_size=4, shuffle=True)]
        )
    finally:
        generator.bit_generator.state = original
    np.testing.assert_array_equal(first, second, strict=True)
    assert not np.array_equal(first, indices)


def test_custom_dataset_and_feature_transform(assert_close):
    """D22, D47, D58: DataLoader batches a Dataset subclass (float64 samples stay float64) and
    applies the feature transform once per batch."""

    class Samples(Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, index):
            return np.array([index, index - 0.5], dtype=np.float64), np.int32(index % 2)

    values = np.array([[index, index - 0.5] for index in range(5)], dtype=np.float64)
    labels = np.arange(5, dtype=np.int64) % 2
    dataset = Samples()
    loader = DataLoader(dataset, batch_size=2, transform=lambda features: features * 2 + 0.25)
    expected_dataset = torch.utils.data.TensorDataset(
        torch.tensor(values, device="cpu") * 2 + 0.25, torch.tensor(labels, device="cpu")
    )
    expected_loader = torch.utils.data.DataLoader(expected_dataset, batch_size=2)
    assert len(dataset) == 5 and len(loader) == len(expected_loader)
    for (data, target), (ref_data, ref_target) in zip(loader, expected_loader, strict=True):
        assert_close(data.data, ref_data.numpy())
        np.testing.assert_array_equal(target.data, ref_target.numpy(), strict=True)
