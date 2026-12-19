"""MNIST loading with mirrors, checksums and caching (D23, D33)."""

from __future__ import annotations

from os import PathLike

import numpy as np

__all__ = ["load_mnist"]


def load_mnist(
    split: str = "train",
    root: str | PathLike[str] | None = None,
    normalize: bool = True,
    flatten: bool = True,
    download: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(images, labels)`` for ``split`` in ``'train' | 'val' | 'test'``: float32 images
    scaled to [0, 1] and, when ``normalize``, standardised with mean 0.1307 and std 0.3081;
    shape ``(N, 784)`` when ``flatten`` else ``(N, 1, 28, 28)``; int64 labels. ``'val'`` is the
    last 5,000 training images, which ``'train'`` then excludes. Files are cached in ``root``,
    ``$DIFFCORE_DATA`` or ``~/.cache/diffcore/mnist``, downloaded from the primary or fallback
    mirror when ``download``, and verified against pinned SHA-256 checksums (D23).
    ``split`` comes first so ``load_mnist("train")`` works (D33)."""
    raise NotImplementedError("load_mnist: implemented in step 2/3")
