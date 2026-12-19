"""Shared CPU reference fixtures for the specification-only suite."""

import numpy as np
import pytest


@pytest.fixture
def assert_close():
    """Use the D27 tolerances independently of DiffCore's assertion helper."""

    def check(actual, expected, *, fused=False):
        assert isinstance(actual, np.ndarray)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        if expected.dtype == np.float32:
            rtol, atol = 1e-5, 1e-6
        else:
            rtol, atol = (1e-7 if fused else 1e-10), 1e-12
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)

    return check


@pytest.fixture(params=[np.float64, np.float32], ids=["float64", "float32"])
def dtype(request):
    return request.param


@pytest.fixture
def compare_vjp(assert_close):
    """Compare a forward result and its VJP with a nonuniform upstream gradient."""

    def compare(actual, expected, pairs, *, fused=False):
        values = expected.detach().numpy()
        assert_close(actual.data, values, fused=fused)
        upstream = np.linspace(0.25, 1.75, values.size, dtype=values.dtype).reshape(values.shape)
        actual.backward(upstream.copy())
        expected.backward(expected.new_tensor(upstream))
        for dc_input, torch_input in pairs:
            if torch_input.grad is None:
                assert dc_input.grad is None
            else:
                assert_close(dc_input.grad, torch_input.grad.numpy(), fused=fused)

    return compare


@pytest.fixture
def tensor_pair():
    """Give each library independent storage for the same fixed input."""
    import diffcore as dc

    torch = pytest.importorskip("torch")

    def pair(values, *, requires_grad=True):
        values = np.asarray(values)
        return (
            dc.tensor(values.copy(), requires_grad=requires_grad),
            torch.tensor(values, device="cpu", requires_grad=requires_grad),
        )

    return pair
