"""Multi-step CPU reference trajectories and optimizer resumption."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn, optim

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference

OPTIMIZERS = [
    pytest.param("SGD", {"lr": 0.04}, id="sgd"),
    pytest.param("SGD", {"lr": 0.04, "momentum": 0.8}, id="momentum"),
    pytest.param(
        "SGD",
        {"lr": 0.04, "momentum": 0.8, "dampening": 0.3, "weight_decay": 0.2},
        id="dampening-decay",
    ),
    pytest.param(
        "SGD",
        {"lr": 0.04, "momentum": 0.7, "nesterov": True, "weight_decay": 0.2},
        id="nesterov-decay",
    ),
    pytest.param(
        "Adam", {"lr": 0.02, "betas": (0.7, 0.91), "eps": 0.01, "weight_decay": 0.2}, id="adam"
    ),
    pytest.param(
        "AdamW", {"lr": 0.02, "betas": (0.7, 0.91), "eps": 0.01, "weight_decay": 0.2}, id="adamw"
    ),
]


def make_parameters(dtype):
    return [np.array([0.005, -1.2, 3.0], dtype=dtype), np.array([[1.0], [-0.1]], dtype=dtype)]


def gradient_for_step(step, index, initial):
    # Differing magnitudes and alternating signs exercise both moment updates and epsilon.
    return np.cos(initial + 0.6 * step + index).astype(initial.dtype) * (0.02 + 0.017 * step)


@pytest.mark.parametrize(("name", "kwargs"), OPTIMIZERS)
def test_twenty_step_trajectory(name, kwargs, dtype, assert_close):
    """D13, D20, D27: match each update, skip grad=None, and retain the parameter's storage."""
    values = make_parameters(dtype)
    params = [nn.Parameter(val.copy()) for val in values]
    torch_params = [torch.nn.Parameter(torch.tensor(val, device="cpu")) for val in values]
    actual = getattr(optim, name)(params, **kwargs)
    expected = getattr(torch.optim, name)(torch_params, **kwargs)
    storage = [p.data for p in params]
    for step in range(20):
        actual.zero_grad()
        expected.zero_grad()
        for j, (p, tp, original) in enumerate(zip(params, torch_params, values, strict=True)):
            # Explicit zeros still apply decay and advance state, unlike absent gradients.
            if j == 1 and step % 4 == 0:
                assert p.grad is None
                continue
            g = (
                np.zeros_like(original)
                if j == 1 and step % 4 == 1
                else gradient_for_step(step, j, original)
            )
            p.grad = g.copy()
            tp.grad = torch.tensor(g, device="cpu")
        actual.step()
        expected.step()
        for p, tp, original_storage in zip(params, torch_params, storage, strict=True):
            assert p.data is original_storage and p.requires_grad and p.is_leaf
            assert_close(p.data, tp.detach().numpy(), fused=True)


@pytest.mark.parametrize("set_to_none", [True, False])
def test_optimizer_zero_grad(set_to_none):
    """D9, D20: clear allocated gradients on request and leave absent gradients absent."""
    values = make_parameters(np.float64)
    params = [nn.Parameter(val.copy()) for val in values]
    torch_params = [torch.nn.Parameter(torch.tensor(val, device="cpu")) for val in values]
    actual = optim.SGD(params, lr=0.05)
    expected = torch.optim.SGD(torch_params, lr=0.05)
    params[0].grad = np.ones_like(values[0])
    torch_params[0].grad = torch.ones_like(torch_params[0])
    actual.zero_grad(set_to_none=set_to_none)
    expected.zero_grad(set_to_none=set_to_none)
    for p, tp in zip(params, torch_params, strict=True):
        if tp.grad is None:
            assert p.grad is None
        else:
            np.testing.assert_array_equal(p.grad, tp.grad.numpy(), strict=True)


@pytest.mark.parametrize(("name", "kwargs"), OPTIMIZERS[2:])
@pytest.mark.parametrize("via_file", [False, True], ids=["state-dict", "npz"])
def test_optimizer_resume_is_bitwise(name, kwargs, via_file, tmp_path):
    """D20, D24: a fresh optimizer continues bitwise after restoring 10 steps of float64 state."""
    values = make_parameters(np.float64)
    params = [nn.Parameter(val.copy()) for val in values]
    optimizer = getattr(optim, name)(params, **kwargs)

    def advance(opt, leaves, start, stop):
        for step in range(start, stop):
            opt.zero_grad()
            for index, (param, val) in enumerate(zip(leaves, values, strict=True)):
                if index == 0 or step % 3 != 0:
                    param.grad = gradient_for_step(step, index, val)
            opt.step()

    advance(optimizer, params, 0, 10)
    checkpoint = optimizer.state_dict()
    if via_file:
        path = tmp_path / "optimizer.npz"
        dc.save(checkpoint, path, kind="optimizer")
        if name in ("Adam", "AdamW"):
            with np.load(path, allow_pickle=False) as saved:
                assert any(
                    saved[key].dtype == np.int64
                    and saved[key].size == 1
                    and saved[key].item() == 10
                    for key in saved.files
                )
        checkpoint = dc.load(path)

    resumed_params = [nn.Parameter(p.data.copy()) for p in params]
    resumed = getattr(optim, name)(resumed_params, **{**kwargs, "lr": 0.5})
    resumed.load_state_dict(checkpoint)
    advance(optimizer, params, 10, 20)
    advance(resumed, resumed_params, 10, 20)
    for p, restored in zip(params, resumed_params, strict=True):
        assert p.data.shape == restored.data.shape and p.data.dtype == restored.data.dtype
        assert p.data.tobytes() == restored.data.tobytes()
