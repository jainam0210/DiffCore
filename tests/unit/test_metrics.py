"""Metrics (D26): plain numbers from Tensors or arrays."""

import math

import numpy as np
import pytest

import diffcore as dc
from diffcore import metrics


def test_accuracy_from_labels_and_scores() -> None:
    assert metrics.accuracy(np.array([0, 1, 2, 1]), np.array([0, 1, 1, 1])) == 0.75
    scores = dc.tensor([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    assert metrics.accuracy(scores, dc.tensor([0, 1, 1])) == pytest.approx(2 / 3)
    assert isinstance(metrics.accuracy(scores, dc.tensor([0, 1, 1])), float)


def test_accuracy_errors() -> None:
    with pytest.raises(ValueError, match="2 predictions but target has 3"):
        metrics.accuracy(np.array([0, 1]), np.array([0, 1, 1]))
    with pytest.raises(ValueError, match=r"target must hold labels of shape \(N,\)"):
        metrics.accuracy(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="labels \\(N,\\) or scores"):
        metrics.accuracy(np.zeros((2, 2, 2)), np.zeros(2))
    with pytest.raises(ValueError, match="at least one sample"):
        metrics.accuracy(np.zeros(0), np.zeros(0))


def test_confusion_matrix() -> None:
    target = np.array([0, 0, 1, 2, 2, 2])
    preds = np.array([0, 1, 1, 2, 0, 2])
    cm = metrics.confusion_matrix(preds, target)
    np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 1, 0], [1, 0, 2]])
    assert cm.dtype == np.int64
    assert cm.sum() == 6 and np.trace(cm) == 4
    wide = metrics.confusion_matrix(dc.tensor(preds), dc.tensor(target), num_classes=5)
    assert wide.shape == (5, 5) and wide[:3, :3].tolist() == cm.tolist()


def test_confusion_matrix_from_scores() -> None:
    scores = np.array([[2.0, 1.0], [0.0, 3.0], [5.0, 4.0]])
    np.testing.assert_array_equal(
        metrics.confusion_matrix(scores, np.array([0, 0, 1])), [[1, 1], [1, 0]]
    )


def test_confusion_matrix_errors() -> None:
    with pytest.raises(ValueError, match=r"labels must lie in \[0, 2\)"):
        metrics.confusion_matrix(np.array([0, 2]), np.array([0, 1]), num_classes=2)
    with pytest.raises(ValueError, match="must lie in"):
        metrics.confusion_matrix(np.array([0, -1]), np.array([0, 1]))
    with pytest.raises(ValueError, match="must be integers"):
        metrics.confusion_matrix(np.array([0.0, 1.0]), np.array([0, 1]))


def test_regression_metrics() -> None:
    out = dc.tensor([1.0, 2.0, 4.0])
    tgt = np.array([1.0, 3.0, 2.0])
    assert metrics.mse(out, tgt) == pytest.approx((0 + 1 + 4) / 3)
    assert metrics.mae(out, tgt) == pytest.approx((0 + 1 + 2) / 3)
    ss_res, ss_tot = 5.0, ((tgt - tgt.mean()) ** 2).sum()
    assert metrics.r2(out, tgt) == pytest.approx(1 - ss_res / ss_tot)
    assert metrics.r2(tgt, tgt) == 1.0
    for fn in (metrics.mse, metrics.mae, metrics.r2):
        assert isinstance(fn(out, tgt), float)


def test_regression_metrics_use_float64() -> None:
    a = np.full(10, 1e4, np.float32)
    b = a + np.float32(1.0)
    assert metrics.mse(a, b) == 1.0


def test_r2_constant_target_is_nan() -> None:
    assert math.isnan(metrics.r2(np.array([1.0, 2.0]), np.array([3.0, 3.0])))


@pytest.mark.parametrize("value", [0.1, -0.3, 1e30, 1e-200])
@pytest.mark.parametrize("n", [1, 3, 7])
def test_r2_constant_decimal_target_is_nan(value: float, n: int) -> None:
    """R15: the mean of three 0.1s is not 0.1, so SS_tot was about 1e-34 and r2 about -5e31."""
    assert math.isnan(metrics.r2(np.zeros(n), np.full(n, value)))
    assert math.isnan(metrics.r2(np.full(n, value), np.full(n, value)))


def test_r2_of_a_nearly_constant_target_is_finite() -> None:
    target = np.array([0.1, 0.1, np.nextafter(0.1, 1)])
    assert math.isfinite(metrics.r2(np.zeros(3), target))


def test_regression_metric_errors() -> None:
    with pytest.raises(ValueError, match=r"shape \(2, 1\) and target shape \(2,\) differ"):
        metrics.mse(np.zeros((2, 1)), np.zeros(2))
    with pytest.raises(ValueError, match="at least one sample"):
        metrics.mae(np.zeros(0), np.zeros(0))
