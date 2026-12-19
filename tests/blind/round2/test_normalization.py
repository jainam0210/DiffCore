"""Blind tests for batch and layer normalization."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn
from diffcore.testing import FLOAT32_TOL

pytestmark = pytest.mark.reference


def test_batch_norm_training_running_stats_and_eval(torch, assert_ref, copy_parameters):
    """D11, D15, D16, D27: normalize with biased variance and track unbiased variance."""
    rng = np.random.default_rng(18)
    layer = nn.BatchNorm1d(3)
    reference = torch.nn.BatchNorm1d(3, device="cpu", dtype=torch.float32)
    copy_parameters(layer, reference, rng)
    mean = np.zeros(3, dtype=np.float32)
    variance = np.ones(3, dtype=np.float32)
    assert {"running_mean", "running_var"} <= dict(layer.named_buffers()).keys()

    for step in range(5):
        inputs = rng.normal(size=(6, 3)) * [0.7, 1.3, 0.002] + [0.4 * step, -0.3 * step, 0]
        inputs = inputs.astype(np.float32)
        x = dc.tensor(inputs.copy(), requires_grad=True)
        x_ref = torch.tensor(inputs.copy(), device="cpu", requires_grad=True)
        out, expected = layer(x), reference(x_ref)
        assert_ref(out.data, expected, f"training output at step {step + 1}")

        batch_mean = inputs.mean(axis=0)
        biased = inputs.var(axis=0)
        normalized = (inputs - batch_mean) / np.sqrt(biased + 1e-5)
        affine = normalized * layer.weight.data + layer.bias.data
        np.testing.assert_allclose(out.data, affine, **FLOAT32_TOL)

        mean = 0.9 * mean + 0.1 * batch_mean
        variance = 0.9 * variance + 0.1 * inputs.var(axis=0, ddof=1)
        state = layer.state_dict()
        assert_ref(state["running_mean"], reference.running_mean, f"mean at step {step + 1}")
        assert_ref(state["running_var"], reference.running_var, f"variance at step {step + 1}")
        np.testing.assert_allclose(state["running_mean"], mean, **FLOAT32_TOL)
        np.testing.assert_allclose(state["running_var"], variance, **FLOAT32_TOL)

        upstream = rng.normal(size=inputs.shape).astype(np.float32)
        layer.zero_grad()
        reference.zero_grad()
        out.backward(upstream.copy())
        expected.backward(torch.from_numpy(upstream.copy()))
        assert_ref(x.grad, x_ref.grad, f"input gradient at step {step + 1}")
        assert_ref(layer.weight.grad, reference.weight.grad, f"weight gradient at step {step + 1}")
        assert_ref(layer.bias.grad, reference.bias.grad, f"bias gradient at step {step + 1}")

    layer.eval()
    reference.eval()
    inputs = np.array([[2, -1, 4], [7, -3, 5], [9, -4, 2]], dtype=np.float32)
    x = dc.tensor(inputs.copy(), requires_grad=True)
    x_ref = torch.tensor(inputs.copy(), device="cpu", requires_grad=True)
    out, expected = layer(x), reference(x_ref)
    assert_ref(out.data, expected, "eval output")
    np.testing.assert_allclose(
        out.data,
        (inputs - mean) / np.sqrt(variance + 1e-5) * layer.weight.data + layer.bias.data,
        **FLOAT32_TOL,
    )
    np.testing.assert_array_equal(layer.state_dict()["running_mean"], state["running_mean"])
    np.testing.assert_array_equal(layer.state_dict()["running_var"], state["running_var"])

    upstream = rng.normal(size=inputs.shape).astype(np.float32)
    out.backward(upstream.copy())
    expected.backward(torch.from_numpy(upstream.copy()))
    assert_ref(x.grad, x_ref.grad, "eval input gradient")


@pytest.mark.parametrize(
    "affine,track",
    [
        pytest.param(False, True, id="no-affine"),
        pytest.param(True, False, id="no-tracking"),
        pytest.param(False, False, id="neither"),
    ],
)
def test_batch_norm_optional_affine_and_running_stats(
    torch, assert_ref, copy_parameters, affine, track
):
    """D15, D16, D27: disabled affine has no parameters, untracked eval uses batch stats."""
    rng = np.random.default_rng(19)
    layer = nn.BatchNorm1d(3, affine=affine, track_running_stats=track)
    reference = torch.nn.BatchNorm1d(
        3, affine=affine, track_running_stats=track, device="cpu", dtype=torch.float32
    )
    copy_parameters(layer, reference, rng)
    assert set(dict(layer.named_parameters())) == ({"weight", "bias"} if affine else set())

    for training, shift in [(True, -3.0), (False, 5.0)]:
        layer.train(training)
        reference.train(training)
        inputs = rng.normal(shift, 1.2, size=(4, 3)).astype(np.float32)
        x = dc.tensor(inputs.copy(), requires_grad=True)
        x_ref = torch.tensor(inputs.copy(), device="cpu", requires_grad=True)
        out, expected = layer(x), reference(x_ref)
        assert_ref(out.data, expected, f"training={training} output")

        upstream = rng.normal(size=inputs.shape).astype(np.float32)
        layer.zero_grad()
        reference.zero_grad()
        out.backward(upstream.copy())
        expected.backward(torch.from_numpy(upstream.copy()))
        assert_ref(x.grad, x_ref.grad, f"training={training} input gradient")
        if affine:
            assert_ref(layer.weight.grad, reference.weight.grad, "weight gradient")
            assert_ref(layer.bias.grad, reference.bias.grad, "bias gradient")
        if not track:
            assert not dict(layer.named_buffers())
            assert layer.state_dict().keys() == dict(layer.named_parameters()).keys()


def test_batch_norm_buffer_checkpoint_roundtrip(tmp_path):
    """D15, D16, D24, D49: updated running stats survive a module checkpoint."""
    source = nn.BatchNorm1d(3)
    restored = nn.BatchNorm1d(3)
    assert {"running_mean", "running_var"} <= dict(source.named_buffers()).keys()
    initial = restored.state_dict()
    inputs = dc.tensor([[1.0, 2.0, 4.0], [4.0, 8.0, 16.0], [8.0, 16.0, 2.0]])
    evaluation = dc.tensor([[-1.0, -2.0, 3.0], [9.0, 5.0, 10.0]])
    with dc.no_grad():
        source(inputs)
        source(inputs * 2.0)
        source.eval()
        expected = source(evaluation).data.copy()
    state = source.state_dict()
    for key in ("running_mean", "running_var"):
        assert not np.array_equal(state[key], initial[key]), key

    checkpoint = tmp_path / "batch_norm.npz"
    source.save(checkpoint)
    restored.load(checkpoint)
    loaded = restored.state_dict()
    assert loaded.keys() == state.keys()
    for key, saved in state.items():
        assert loaded[key].dtype == saved.dtype, key
        np.testing.assert_array_equal(loaded[key], saved, err_msg=key)
    restored.eval()
    with dc.no_grad():
        np.testing.assert_array_equal(restored(evaluation).data, expected)


@pytest.mark.parametrize("normalized_shape", [4, (3, 4)], ids=["one-axis", "two-axes"])
@pytest.mark.parametrize("affine", [True, False], ids=["affine", "no-affine"])
def test_layer_norm_matches_torch(
    torch, dtype, assert_ref, copy_parameters, normalized_shape, affine
):
    """D15, D16, D21, D27: trailing-dimension normalization and its gradients match torch."""
    rng = np.random.default_rng(94)
    inputs = rng.normal(size=(2, 3, 4)).astype(dtype)
    x = dc.tensor(inputs.copy(), requires_grad=True)
    x_ref = torch.tensor(inputs.copy(), device="cpu", requires_grad=True)
    layer = nn.LayerNorm(normalized_shape, elementwise_affine=affine)
    reference = torch.nn.LayerNorm(
        normalized_shape, elementwise_affine=affine, device="cpu", dtype=x_ref.dtype
    )
    copy_parameters(layer, reference, rng)

    out, expected = layer(x), reference(x_ref)
    assert_ref(out.data, expected, "layer norm output")
    upstream = rng.normal(size=inputs.shape).astype(dtype)
    out.backward(upstream.copy())
    expected.backward(torch.from_numpy(upstream.copy()))
    assert_ref(x.grad, x_ref.grad, "input gradient")
    if affine:
        assert_ref(layer.weight.grad, reference.weight.grad, "weight gradient")
        assert_ref(layer.bias.grad, reference.bias.grad, "bias gradient")
