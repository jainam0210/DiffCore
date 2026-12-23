"""Mini-batch iteration (D22)."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from diffcore import random as _random
from diffcore.data.dataset import Dataset, TensorDataset
from diffcore.tensor import Tensor, from_numpy

__all__ = ["DataLoader"]


class DataLoader:
    """Iterate a dataset in batches, yielding ``(x, y)`` Tensors (torch ``DataLoader`` without
    workers, D22). Floating arrays keep their dtype (float32 stays float32, float64 stays
    float64; float16, which Tensors do not hold, becomes float32), integer arrays become int64
    and bool stays bool (D58). With ``shuffle`` one ``np.random.Generator(seed)`` per loader
    draws a fresh permutation each epoch, so epoch k is deterministic for a given seed (D21
    global generator when ``seed`` is None).
    ``drop_last`` drops an incomplete final batch. ``transform`` runs once per batch on the
    feature array (the first field); targets are never transformed (D47)."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int | None = None,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        if not isinstance(dataset, Dataset):
            raise TypeError(f"dataset must be a Dataset, got {type(dataset).__name__}")
        try:
            batch_size = operator.index(batch_size)
        except TypeError:
            raise TypeError(f"batch_size must be an int, got {batch_size!r}") from None
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.transform = transform
        # One generator per loader: epoch k draws the k-th permutation of its stream (D22).
        self._generator = None if seed is None else np.random.Generator(np.random.PCG64(seed))

    def _order(self) -> np.ndarray:
        n = len(self.dataset)
        if not self.shuffle:
            return np.arange(n)
        gen = _random.get_generator() if self._generator is None else self._generator
        return gen.permutation(n)

    def _fetch(self, idx: np.ndarray) -> tuple[np.ndarray, ...]:
        # Fast path, one fancy index per array: only if samples really are plain rows. A subclass
        # with its own __getitem__ (e.g. an augmentation) goes through it sample by sample (D98).
        if getattr(type(self.dataset), "__getitem__", None) is TensorDataset.__getitem__:
            return tuple(a[idx] for a in self.dataset.arrays)
        samples = [self.dataset[int(i)] for i in idx]
        if not isinstance(samples[0], tuple | list):
            return (np.stack([np.asarray(s) for s in samples]),)
        return tuple(np.stack([np.asarray(s[k]) for s in samples]) for k in range(len(samples[0])))

    def __iter__(self) -> Iterator[tuple[Tensor, ...]]:
        """Yield one epoch of batches."""
        order = self._order()
        for b in range(len(self)):
            idx = order[b * self.batch_size : (b + 1) * self.batch_size]
            fields = [_cast(a) for a in self._fetch(idx)]
            if self.transform is not None:
                fields[0] = self.transform(fields[0])
            yield tuple(f if isinstance(f, Tensor) else from_numpy(_cast(f)) for f in fields)

    def __len__(self) -> int:
        """Number of batches per epoch."""
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)


def _cast(arr: Any) -> np.ndarray:
    """D58 batch dtypes: float32/float64 unchanged, float16 -> float32 (explicit, D39),
    integer -> int64, bool unchanged. A uint64 value above the int64 maximum raises
    ``OverflowError`` instead of wrapping around to a negative index (D98)."""
    arr = np.asarray(arr)
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    if arr.dtype.kind == "u" and arr.size and arr.max() > np.iinfo(np.int64).max:
        raise OverflowError(f"integer value {arr.max()} does not fit in int64")
    if arr.dtype.kind in "iu" and arr.dtype != np.int64:
        return arr.astype(np.int64)
    return arr
