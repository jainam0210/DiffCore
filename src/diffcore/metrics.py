"""Evaluation metrics on Tensors or arrays (D26). Not differentiable; return plain numbers."""

from __future__ import annotations

import numpy as np

from diffcore.tensor import Tensor

__all__ = ["accuracy", "confusion_matrix", "mse", "mae", "r2"]

ArrayOrTensor = Tensor | np.ndarray


def _arr(x: ArrayOrTensor) -> np.ndarray:
    return x.data if isinstance(x, Tensor) else np.asarray(x)


def _labels(output: ArrayOrTensor, target: ArrayOrTensor) -> tuple[np.ndarray, np.ndarray]:
    """Predicted labels (argmax of 2-D scores) and int targets, checked for matching length."""
    out, tgt = _arr(output), _arr(target)
    if tgt.ndim != 1:
        raise ValueError(f"target must hold labels of shape (N,), got shape {tgt.shape}")
    if out.ndim == 2:
        out = out.argmax(axis=1)
    elif out.ndim != 1:
        raise ValueError(f"output must be labels (N,) or scores (N, C), got shape {out.shape}")
    if out.shape != tgt.shape:
        raise ValueError(f"output has {out.shape[0]} predictions but target has {tgt.shape[0]}")
    if tgt.size == 0:
        raise ValueError("metrics need at least one sample")
    return out, tgt


def _pair(output: ArrayOrTensor, target: ArrayOrTensor) -> tuple[np.ndarray, np.ndarray]:
    out, tgt = _arr(output), _arr(target)
    if out.shape != tgt.shape:
        raise ValueError(f"output shape {out.shape} and target shape {tgt.shape} differ")
    if tgt.size == 0:
        raise ValueError("metrics need at least one sample")
    return out.astype(np.float64), tgt.astype(np.float64)


def accuracy(output: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Fraction of correct predictions. ``output`` is either predicted labels ``(N,)`` or
    scores/logits ``(N, C)`` (argmax taken); ``target`` holds int labels ``(N,)``."""
    out, tgt = _labels(output, target)
    return float(np.mean(out == tgt))


def confusion_matrix(
    preds: ArrayOrTensor, target: ArrayOrTensor, num_classes: int | None = None
) -> np.ndarray:
    """int64 matrix ``C[true, pred]`` of counts, ``num_classes`` inferred when None.

    ``preds`` may also be scores ``(N, C)`` (argmax taken). Negative labels or labels
    ``>= num_classes`` raise ``ValueError``."""
    pred, tgt = _labels(preds, target)
    if pred.dtype.kind not in "iu" or tgt.dtype.kind not in "iu":
        raise ValueError(f"labels must be integers, got {pred.dtype} and {tgt.dtype}")
    k = int(max(pred.max(), tgt.max())) + 1 if num_classes is None else num_classes
    low, high = min(pred.min(), tgt.min()), max(pred.max(), tgt.max())
    if low < 0 or high >= k:
        raise ValueError(f"labels must lie in [0, {k}), got values in [{low}, {high}]")
    counts = np.bincount(tgt.astype(np.int64) * k + pred.astype(np.int64), minlength=k * k)
    return counts.reshape(k, k).astype(np.int64)


def mse(output: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Mean squared error."""
    out, tgt = _pair(output, target)
    return float(np.mean((out - tgt) ** 2))


def mae(output: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Mean absolute error."""
    out, tgt = _pair(output, target)
    return float(np.mean(np.abs(out - tgt)))


def r2(output: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Coefficient of determination ``1 - SS_res / SS_tot``.

    Sums run over all elements (a multi-output target is pooled). A constant target has
    ``SS_tot = 0``; the result is then nan, reported rather than replaced by a convention. That is
    decided by comparing the targets, because their rounded mean can differ from all of them."""
    out, tgt = _pair(output, target)
    if np.all(tgt == tgt.flat[0]):
        return float("nan")
    ss_res = float(np.sum((tgt - out) ** 2))
    ss_tot = float(np.sum((tgt - tgt.mean()) ** 2))
    return float("nan") if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
