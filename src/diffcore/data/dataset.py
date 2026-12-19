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
        raise NotImplementedError("Dataset.__len__: implemented in step 2/3")

    def __getitem__(self, index: int) -> Any:
        """The sample at ``index``."""
        raise NotImplementedError("Dataset.__getitem__: implemented in step 2/3")


class TensorDataset(Dataset):
    """Samples are the ``index``-th rows of several arrays or tensors with equal first dims,
    which is checked (torch ``TensorDataset``). DataLoader batches it without a per-sample loop."""

    def __init__(self, *tensors: Tensor | np.ndarray) -> None:
        raise NotImplementedError("TensorDataset: implemented in step 2/3")

    def __len__(self) -> int:
        """The shared first dimension."""
        raise NotImplementedError("TensorDataset.__len__: implemented in step 2/3")

    def __getitem__(self, index: int) -> tuple[np.ndarray, ...]:
        """Row ``index`` of every array."""
        raise NotImplementedError("TensorDataset.__getitem__: implemented in step 2/3")
