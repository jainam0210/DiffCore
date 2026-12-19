"""Evaluation metrics on Tensors or arrays (D26). Not differentiable; return plain numbers."""

from __future__ import annotations

import numpy as np

from diffcore.tensor import Tensor

__all__ = ["accuracy", "confusion_matrix", "mse", "mae", "r2"]

ArrayOrTensor = Tensor | np.ndarray


def accuracy(output: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Fraction of correct predictions. ``output`` is either predicted labels ``(N,)`` or
    scores/logits ``(N, C)`` (argmax taken); ``target`` holds int labels ``(N,)``."""
    raise NotImplementedError("accuracy: implemented in step 2/3")


def confusion_matrix(
    preds: ArrayOrTensor, target: ArrayOrTensor, num_classes: int | None = None
) -> np.ndarray:
    """int64 matrix ``C[true, pred]`` of counts, ``num_classes`` inferred when None."""
    raise NotImplementedError("confusion_matrix: implemented in step 2/3")


def mse(output: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Mean squared error."""
    raise NotImplementedError("mse: implemented in step 2/3")


def mae(output: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Mean absolute error."""
    raise NotImplementedError("mae: implemented in step 2/3")


def r2(output: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Coefficient of determination ``1 - SS_res / SS_tot``."""
    raise NotImplementedError("r2: implemented in step 2/3")
