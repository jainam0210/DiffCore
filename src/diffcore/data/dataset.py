"""Datasets (D22)."""

from __future__ import annotations

from typing import Any

import numpy as np

from diffcore.tensor import Tensor

__all__ = ["Dataset", "TensorDataset"]


class Dataset:
    """Abstract map-style dataset: subclasses implement ``__len__`` and ``__getitem__`` (torch
    ``utils.data.Dataset``)."""

    def __len__(self) -> int:
        """Number of samples."""
        raise NotImplementedError(f"{type(self).__name__} must implement __len__")

    def __getitem__(self, index: int) -> Any:
        """The sample at ``index``."""
        raise NotImplementedError(f"{type(self).__name__} must implement __getitem__")


class TensorDataset(Dataset):
    """Samples are the ``index``-th rows of several arrays or tensors with equal first dims,
    which is checked (torch ``TensorDataset``). DataLoader batches it without a per-sample loop."""

    def __init__(self, *tensors: Tensor | np.ndarray) -> None:
        if not tensors:
            raise ValueError("TensorDataset needs at least one array or tensor")
        arrays = []
        for i, t in enumerate(tensors):
            arr = t.data if isinstance(t, Tensor) else t
            if not isinstance(arr, np.ndarray):
                raise TypeError(
                    f"TensorDataset argument {i} must be a Tensor or np.ndarray, "
                    f"got {type(t).__name__}"
                )
            if arr.ndim == 0:
                raise ValueError(f"TensorDataset argument {i} is 0-d; samples need a first dim")
            arrays.append(arr)
        if len({a.shape[0] for a in arrays}) != 1:
            shapes = ", ".join(str(a.shape) for a in arrays)
            raise ValueError(f"size mismatch between tensors: first dims differ in {shapes}")
        #: The underlying arrays (no copies; Tensors contribute their ``.data``).
        self.arrays: tuple[np.ndarray, ...] = tuple(arrays)

    def __len__(self) -> int:
        """The shared first dimension."""
        return self.arrays[0].shape[0]

    def __getitem__(self, index: int) -> tuple[np.ndarray, ...]:
        """Row ``index`` of every array."""
        return tuple(a[index] for a in self.arrays)
