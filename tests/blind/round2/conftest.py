"""Shared CPU reference setup for the round 2 blind tests."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn
from diffcore.testing import FLOAT32_TOL, FLOAT64_FUSED_TOL, FLOAT64_TOL


@pytest.fixture(scope="module")
def torch():
    return pytest.importorskip("torch")


@pytest.fixture(params=[np.float32, np.float64], ids=["float32", "float64"])
def dtype(request):
    return request.param


@pytest.fixture
def assert_ref():
    def compare(actual, expected, label, *, fused=False):
        expected = expected.detach().numpy()
        assert isinstance(actual, np.ndarray), f"{label}: expected an ndarray, got {type(actual)}"
        assert actual.shape == expected.shape, label
        assert actual.dtype == expected.dtype, label
        if expected.dtype == np.float32:
            tol = FLOAT32_TOL
        else:
            tol = FLOAT64_FUSED_TOL if fused else FLOAT64_TOL
        np.testing.assert_allclose(actual, expected, **tol, err_msg=label)

    return compare


@pytest.fixture
def copy_parameters(torch):
    def copy(layer, reference, rng):
        params = dict(layer.named_parameters())
        reference_params = dict(reference.named_parameters())
        assert params.keys() == reference_params.keys()

        with dc.no_grad(), torch.no_grad():
            for name, param in params.items():
                target = reference_params[name]
                assert param.shape == tuple(target.shape), name
                values = rng.uniform(-0.6, 0.6, param.shape).astype(target.detach().numpy().dtype)
                if param.dtype == values.dtype:
                    param.data[...] = values
                else:
                    # The module constructors have no dtype argument.
                    setattr(layer, name, nn.Parameter(values.copy()))
                target.copy_(torch.from_numpy(values.copy()))

    return copy
