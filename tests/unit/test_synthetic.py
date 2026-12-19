"""Synthetic datasets (D23): deterministic, correctly typed, with the stated structure."""

import numpy as np
import pytest

from diffcore.data import synthetic


@pytest.mark.parametrize(
    "make",
    [
        synthetic.make_regression,
        synthetic.make_blobs,
        synthetic.make_spirals,
        synthetic.make_fake_digits,
    ],
)
def test_seed_determinism(make) -> None:
    a, b, c = make(seed=0), make(seed=0), make(seed=1)
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)
    assert not np.array_equal(a[0], c[0])


def test_regression_shapes_and_relation() -> None:
    x, y = synthetic.make_regression(n_samples=2000, weights=(3.0, -2.0, 1.0), bias=0.5, noise=0.1)
    assert x.shape == (2000, 3) and y.shape == (2000, 1)
    assert x.dtype == y.dtype == np.float32
    design = np.hstack([x, np.ones((2000, 1), np.float32)]).astype(np.float64)
    coef, *_ = np.linalg.lstsq(design, y[:, 0].astype(np.float64), rcond=None)
    np.testing.assert_allclose(coef, [3.0, -2.0, 1.0, 0.5], atol=0.01)
    residual = y[:, 0] - design @ coef
    assert residual.std() == pytest.approx(0.1, rel=0.1)


def test_regression_noise_free_is_exact() -> None:
    x, y = synthetic.make_regression(n_samples=10, noise=0.0)
    np.testing.assert_allclose(y[:, 0], x @ np.array([3.0, -2.0], np.float32) + 0.5, rtol=1e-6)


@pytest.mark.parametrize("centers", [2, 3, 5])
def test_blobs(centers: int) -> None:
    x, y = synthetic.make_blobs(n_samples=300, centers=centers, std=0.3)
    assert x.shape == (300, 2) and x.dtype == np.float32 and y.dtype == np.int64
    assert sorted(np.unique(y)) == list(range(centers))
    assert max(np.bincount(y)) - min(np.bincount(y)) <= 1  # balanced
    # nearest class mean recovers the label for well separated blobs
    means = np.stack([x[y == k].mean(axis=0) for k in range(centers)])
    pred = np.argmin(((x[:, None, :] - means[None]) ** 2).sum(-1), axis=1)
    assert (pred == y).mean() > 0.99


def test_blobs_validation() -> None:
    with pytest.raises(ValueError, match="centers"):
        synthetic.make_blobs(centers=0)


def test_xor() -> None:
    x, y = synthetic.make_xor()
    assert x.dtype == np.float32 and y.dtype == np.int64
    np.testing.assert_array_equal(y, np.logical_xor(x[:, 0], x[:, 1]).astype(np.int64))


@pytest.mark.parametrize("n_classes", [2, 3, 4])
def test_spirals(n_classes: int) -> None:
    x, y = synthetic.make_spirals(n_samples=301, n_classes=n_classes, noise=0.0)
    assert x.shape == (301, 2) and x.dtype == np.float32 and y.dtype == np.int64
    assert sorted(np.unique(y)) == list(range(n_classes))
    radius = np.linalg.norm(x, axis=1)
    assert radius.max() <= 1.0 + 1e-6
    # noise-free arms: angle = 4k + 4r, so each point lies on its own class's arm
    theta = np.arctan2(x[:, 0], x[:, 1])
    expected = 4.0 * y + 4.0 * radius
    diff = np.angle(np.exp(1j * (theta - expected)))
    assert np.all(np.abs(diff[radius > 1e-3]) < 1e-4)


def test_spirals_validation() -> None:
    with pytest.raises(ValueError, match="n_classes"):
        synthetic.make_spirals(n_classes=0)


def test_fake_digits_shape_range_and_learnable_structure() -> None:
    x_train, y_train = synthetic.make_fake_digits(n_samples=1000, seed=0)
    x_test, y_test = synthetic.make_fake_digits(n_samples=500, seed=1)
    assert x_train.shape == (1000, 784) and x_train.dtype == np.float32
    assert y_train.dtype == np.int64 and set(np.unique(y_train)) == set(range(10))
    assert x_train.min() >= 0.0 and x_train.max() <= 1.0
    # class means from the train seed classify the test seed: same prototypes across seeds
    means = np.stack([x_train[y_train == k].mean(axis=0) for k in range(10)])
    pred = np.argmin(((x_test[:, None, :] - means[None]) ** 2).sum(-1), axis=1)
    assert (pred == y_test).mean() > 0.95
