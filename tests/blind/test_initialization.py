"""Initialization contracts checked by moments and support."""

import numpy as np
import pytest

from diffcore import nn

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference


@pytest.mark.parametrize(
    ("name", "kwargs", "mean", "std", "bounds"),
    [
        ("uniform_", {"a": -3.0, "b": 2.0}, -0.5, 5.0 / np.sqrt(12), (-3.0, 2.0)),
        ("normal_", {"mean": 1.5, "std": 0.7}, 1.5, 0.7, None),
        ("xavier_uniform_", {"gain": 1.5}, 0.0, 1.5 * np.sqrt(2 / 800), "centered"),
        ("xavier_normal_", {"gain": 0.8}, 0.0, 0.8 * np.sqrt(2 / 800), None),
        (
            "kaiming_uniform_",
            {"a": 0.2, "mode": "fan_in", "nonlinearity": "leaky_relu"},
            0.0,
            np.sqrt(2 / (1.04 * 200)),
            "centered",
        ),
        (
            "kaiming_normal_",
            {"mode": "fan_out", "nonlinearity": "relu"},
            0.0,
            np.sqrt(2 / 600),
            None,
        ),
        (
            "kaiming_normal_",
            {"mode": "fan_in", "nonlinearity": "tanh"},
            0.0,
            (5 / 3) / np.sqrt(200),
            None,
        ),
    ],
    ids=[
        "uniform",
        "normal",
        "xavier-uniform",
        "xavier-normal",
        "kaiming-leaky-fan-in",
        "kaiming-relu-fan-out",
        "kaiming-tanh-fan-in",
    ],
)
def test_initializer_moments(name, kwargs, mean, std, bounds):
    """D18, D21, D27: verify torch's moment formulas without equating random draws."""
    parameter = nn.Parameter(np.empty((600, 200), dtype=np.float64))
    storage = parameter.data
    getattr(nn.init, name)(parameter, **kwargs, generator=np.random.default_rng(745))
    assert parameter.data is storage
    assert parameter.is_leaf and parameter.requires_grad and parameter.grad is None
    values = parameter.data
    # Sampling error for 120,000 draws, independent of the D27 deterministic tolerances.
    assert values.mean() == pytest.approx(mean, abs=0.02 * std)
    assert values.std() == pytest.approx(std, rel=0.02)
    if bounds is not None:
        lower, upper = (-np.sqrt(3) * std, np.sqrt(3) * std) if bounds == "centered" else bounds
        assert lower <= values.min() <= values.max() <= upper


@pytest.mark.parametrize(
    ("name", "args", "value"), [("constant_", (-1.75,), -1.75), ("zeros_", (), 0), ("ones_", (), 1)]
)
def test_constant_initializers(name, args, value, assert_close):
    """D18: constant initializers mutate data in place and preserve the trainable leaf."""
    p = nn.Parameter(np.empty((2, 3), dtype=np.float64))
    tp = torch.nn.Parameter(torch.empty((2, 3), dtype=torch.float64, device="cpu"))
    storage = p.data
    getattr(nn.init, name)(p, *args)
    getattr(torch.nn.init, name)(tp, *args)
    assert p.data is storage and p.is_leaf and p.requires_grad
    assert_close(p.data, tp.detach().numpy())
    assert np.all(p.data == value)


@pytest.mark.parametrize(
    ("nonlinearity", "param"),
    [
        ("linear", None),
        ("sigmoid", None),
        ("tanh", None),
        ("relu", None),
        ("leaky_relu", None),
        ("leaky_relu", 0.35),
    ],
)
def test_calculate_gain(nonlinearity, param):
    """D18, D27: gain agrees with torch for each documented nonlinearity."""
    assert nn.init.calculate_gain(nonlinearity, param) == pytest.approx(
        torch.nn.init.calculate_gain(nonlinearity, param), rel=1e-10, abs=1e-12
    )


def test_linear_default_init_statistics():
    """D16, D18: default weights and biases both follow the fan-in uniform law."""
    layer = nn.Linear(96, 8192)
    bound = 1 / np.sqrt(96)
    std = bound / np.sqrt(3)
    for parameter in (layer.weight, layer.bias):
        values = parameter.data
        assert values.min() >= -bound - np.finfo(values.dtype).eps
        assert values.max() <= bound + np.finfo(values.dtype).eps
        # Bias has 8,192 draws, so sample means and standard deviations need wider bounds.
        assert values.mean() == pytest.approx(0.0, abs=0.06 * std)
        assert values.std() == pytest.approx(std, rel=0.06)
