"""Indexing: basic slicing, integer arrays and boolean masks (D12)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from diffcore.tensor import Tensor

__all__ = ["getitem"]


def getitem(x: Tensor, index: Any) -> Tensor:
    """``x[index]`` with NumPy basic and advanced indexing (torch indexing). Backward scatters
    the gradient with ``np.add.at`` so repeated indices accumulate (D12)."""
    raise NotImplementedError("getitem: implemented in step 2/3")
