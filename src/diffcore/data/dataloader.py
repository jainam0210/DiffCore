"""Mini-batch iteration (D22)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from diffcore.data.dataset import Dataset
from diffcore.tensor import Tensor

__all__ = ["DataLoader"]


class DataLoader:
    """Iterate a dataset in batches, yielding ``(x, y)`` Tensors: float features as float32,
    class targets as int64 (torch ``DataLoader`` without workers, D22). With ``shuffle`` one
    ``np.random.Generator(seed)`` per loader draws a fresh permutation each epoch, so epoch k
    is deterministic for a given seed (D21 global generator when ``seed`` is None).
    ``drop_last`` drops an incomplete final batch; ``transform`` maps each feature batch."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int | None = None,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        raise NotImplementedError("DataLoader: implemented in step 2/3")

    def __iter__(self) -> Iterator[tuple[Tensor, ...]]:
        """Yield one epoch of batches."""
        raise NotImplementedError("DataLoader.__iter__: implemented in step 2/3")

    def __len__(self) -> int:
        """Number of batches per epoch."""
        raise NotImplementedError("DataLoader.__len__: implemented in step 2/3")
