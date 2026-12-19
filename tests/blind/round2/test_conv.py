"""Blind tests for spatial convolution."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn

pytestmark = pytest.mark.reference


@pytest.mark.parametrize("entry", ["functional", "module"])
@pytest.mark.parametrize(
    "spatial,kernel,stride,padding",
    [
        pytest.param((5, 7), 3, 1, 0, id="odd-valid"),
        pytest.param((6, 8), (2, 3), 2, 1, id="even-padded-downsample"),
        pytest.param((5, 8), (3, 2), 1, (1, 1), id="mixed-pair-pad"),
        pytest.param((6, 7), (2, 3), 2, (0, 0), id="mixed-pair-valid"),
        pytest.param((7, 6), (2, 3), (2, 1), (1, 0), id="asymmetric-pair"),
    ],
)
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no-bias"])
def test_conv2d_matches_torch(
    torch, dtype, assert_ref, copy_parameters, entry, spatial, kernel, stride, padding, bias
):
    """D9, D16, D17, D21, D27: NCHW cross-correlation and all gradients match torch."""
    rng = np.random.default_rng(77)
    inputs = rng.normal(size=(2, 3, *spatial)).astype(dtype)
    x = dc.tensor(inputs.copy(), requires_grad=True)
    x_ref = torch.tensor(inputs.copy(), device="cpu", requires_grad=True)
    if entry == "functional":
        kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
        weights = rng.normal(size=(4, 3, kh, kw)).astype(dtype)
        w = dc.tensor(weights.copy(), requires_grad=True)
        w_ref = torch.tensor(weights.copy(), device="cpu", requires_grad=True)
        b = b_ref = None
        if bias:
            offsets = rng.normal(size=4).astype(dtype)
            b = dc.tensor(offsets.copy(), requires_grad=True)
            b_ref = torch.tensor(offsets.copy(), device="cpu", requires_grad=True)
        out = F.conv2d(x, w, b, stride=stride, padding=padding)
        expected = torch.nn.functional.conv2d(x_ref, w_ref, b_ref, stride=stride, padding=padding)
    else:
        layer = nn.Conv2d(3, 4, kernel, stride=stride, padding=padding, bias=bias)
        ref_layer = torch.nn.Conv2d(
            3, 4, kernel, stride=stride, padding=padding, bias=bias, device="cpu", dtype=x_ref.dtype
        )
        copy_parameters(layer, ref_layer, rng)
        w, b = layer.weight, getattr(layer, "bias", None)
        w_ref, b_ref = ref_layer.weight, ref_layer.bias
        out, expected = layer(x), ref_layer(x_ref)

    assert_ref(out.data, expected, "convolution output")
    upstream = rng.normal(size=tuple(expected.shape)).astype(dtype)
    out.backward(upstream.copy())
    expected.backward(torch.from_numpy(upstream.copy()))
    assert_ref(x.grad, x_ref.grad, "input gradient")
    assert_ref(w.grad, w_ref.grad, "weight gradient")
    if bias:
        assert_ref(b.grad, b_ref.grad, "bias gradient")


@pytest.mark.parametrize("option", ["dilation", "groups"])
@pytest.mark.parametrize("entry", ["functional", "module"])
def test_conv2d_rejects_unsupported_options(entry, option):
    """D16, D17: a non-default dilation or group count cannot be used."""
    x = dc.ones(2, 2, 7, 8)
    kwargs = {option: 2}
    if entry == "functional":
        weight_channels = 1 if option == "groups" else 2
        with pytest.raises(TypeError, match=option):
            F.conv2d(x, dc.ones(4, weight_channels, 3, 3), **kwargs)
    else:
        with pytest.raises((NotImplementedError, TypeError, ValueError)) as error:
            nn.Conv2d(2, 4, 3, **kwargs)(x)
        assert "implemented in step 2/3" not in str(error.value)
