"""Blind tests for spatial pooling."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn

pytestmark = pytest.mark.reference


def _pool(x, entry, kind, kernel, **kwargs):
    if entry == "module":
        module = nn.MaxPool2d if kind == "max" else nn.AvgPool2d
        return module(kernel, **kwargs)(x)
    op = F.max_pool2d if kind == "max" else F.avg_pool2d
    return op(x, kernel, **kwargs)


@pytest.mark.parametrize("entry", ["functional", "module"])
@pytest.mark.parametrize("kind", ["max", "avg"])
@pytest.mark.parametrize(
    "kernel,kwargs",
    [
        pytest.param((2, 3), {}, id="default-stride"),
        pytest.param(3, {"stride": 1, "padding": 1}, id="overlapping-padded"),
        pytest.param((2, 3), {"stride": (2, 1), "padding": (0, 1)}, id="paired-stride-pad"),
    ],
)
def test_pooling_matches_torch(torch, dtype, assert_ref, entry, kind, kernel, kwargs):
    """D12, D16, D17, D27: max pads with -inf and avg counts padded cells."""
    rng = np.random.default_rng(123)
    inputs = -rng.uniform(0.5, 4.0, size=(2, 3, 5, 6)).astype(dtype)
    x = dc.tensor(inputs.copy(), requires_grad=True)
    x_ref = torch.tensor(inputs.copy(), device="cpu", requires_grad=True)
    out = _pool(x, entry, kind, kernel, **kwargs)
    if kind == "max":
        expected = torch.nn.functional.max_pool2d(x_ref, kernel, **kwargs)
    else:
        expected = torch.nn.functional.avg_pool2d(x_ref, kernel, count_include_pad=True, **kwargs)

    assert_ref(out.data, expected, "pool output")
    upstream = rng.normal(size=tuple(expected.shape)).astype(dtype)
    out.backward(upstream.copy())
    expected.backward(torch.from_numpy(upstream.copy()))
    assert_ref(x.grad, x_ref.grad, "pool input gradient")


@pytest.mark.parametrize("entry", ["functional", "module"])
def test_max_pooling_sends_each_window_gradient_to_one_argmax(torch, dtype, assert_ref, entry):
    """D12, D16, D27: CPU torch picks one tied maximum and accumulates overlapping windows."""
    inputs = np.array([[[[-7, -2, -2], [-2, -2, -5], [-3, -8, -6]]]], dtype=dtype)
    upstream = np.array([[[[1, 2], [4, 8]]]], dtype=dtype)
    x = dc.tensor(inputs.copy(), requires_grad=True)
    x_ref = torch.tensor(inputs.copy(), device="cpu", requires_grad=True)

    out = _pool(x, entry, "max", 2, stride=1)
    expected = torch.nn.functional.max_pool2d(x_ref, 2, stride=1)
    assert_ref(out.data, expected, "tied max output")
    out.backward(upstream.copy())
    expected.backward(torch.from_numpy(upstream.copy()))
    assert_ref(x.grad, x_ref.grad, "tied max input gradient")
