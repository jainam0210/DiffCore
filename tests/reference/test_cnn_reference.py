"""A small CNN (Conv2d, ReLU, MaxPool2d, AvgPool2d, Flatten, BatchNorm1d, LayerNorm, Linear,
cross-entropy) vs torch with copied weights and identical inputs: loss, every parameter
gradient, the input gradient, running stats and three SGD-with-momentum steps (SPEC 5, D27).
Also Conv2d's default init distribution."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn
from diffcore.testing import FLOAT64_FUSED_TOL, assert_close

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

# A whole network is a fused multi-step computation: D27's FLOAT64_FUSED_TOL in float64.
# float32 is loosened from FLOAT32_TOL (rtol 1e-5, atol 1e-6) to rtol 1e-4, atol 1e-5. Through 12
# layers, BatchNorm and LayerNorm included, the float32 gradients of BOTH frameworks differ from
# the float64 truth by up to ~1.2e-6 absolute (measured per parameter over 3 seeds and 3 steps),
# so they differ from each other by up to ~2.5e-6, and entries whose true value is ~0 (the bias of
# the Linear feeding BatchNorm has gradient 0 in exact arithmetic) have no meaningful relative
# error. The float64 run is the tight correctness check.
TOL = {np.float64: FLOAT64_FUSED_TOL, np.float32: {"rtol": 1e-4, "atol": 1e-5}}
RNG = np.random.default_rng(53)


def build_pair(dtype: type):
    dc.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(4, 6, (3, 2), stride=(1, 2), padding=(1, 0)),
        nn.ReLU(),
        nn.AvgPool2d(2, stride=1),
        nn.Flatten(),
        nn.Linear(6 * 3 * 1, 16),
        nn.BatchNorm1d(16),
        nn.Tanh(),
        nn.LayerNorm(16),
        nn.Linear(16, 5),
    )
    t_model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(4, 6, (3, 2), stride=(1, 2), padding=(1, 0)),
        torch.nn.ReLU(),
        torch.nn.AvgPool2d(2, stride=1),
        torch.nn.Flatten(),
        torch.nn.Linear(6 * 3 * 1, 16),
        torch.nn.BatchNorm1d(16),
        torch.nn.Tanh(),
        torch.nn.LayerNorm(16),
        torch.nn.Linear(16, 5),
    ).to(torch.float64 if dtype is np.float64 else torch.float32)
    for mod in model.modules():  # cast DiffCore's float32 parameters and buffers
        for name, p in list(mod._parameters.items()):
            setattr(mod, name, nn.Parameter(p.data.astype(dtype)))
        for name, b in list(mod._buffers.items()):
            if b is not None and b.dtype.kind == "f":
                mod._buffers[name] = b.astype(dtype)
    with torch.no_grad():
        t_state = t_model.state_dict()
        # Identical names. The order differs: DiffCore lists all parameters, then all buffers;
        # torch interleaves them per module. Loading is by name, so only the set matters.
        assert sorted(model.state_dict()) == sorted(t_state)
        for name, value in model.state_dict().items():
            t_state[name].copy_(torch.from_numpy(value))
    return model, t_model


def test_cnn_forward_backward_and_sgd_step_match_torch(dtype) -> None:
    model, t_model = build_pair(dtype)
    tol = TOL[dtype]
    x_np = RNG.uniform(0, 1, (8, 1, 9, 8)).astype(dtype)
    y_np = RNG.integers(0, 5, 8)
    opt = dc.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    t_opt = torch.optim.SGD(t_model.parameters(), lr=0.1, momentum=0.9)
    for _ in range(3):
        x = dc.tensor(x_np, requires_grad=True)
        tx = torch.tensor(x_np, requires_grad=True)
        opt.zero_grad()
        t_opt.zero_grad()
        loss = F.cross_entropy(model(x), dc.tensor(y_np))
        t_loss = torch.nn.functional.cross_entropy(t_model(tx), torch.from_numpy(y_np))
        assert_close(loss, t_loss, **tol)
        loss.backward()
        t_loss.backward()
        assert_close(x.grad, tx.grad, **tol)
        t_params = dict(t_model.named_parameters())
        for name, p in model.named_parameters():
            assert_close(p.grad, t_params[name].grad, **tol)
        opt.step()
        t_opt.step()
    t_state = t_model.state_dict()
    for name, value in model.state_dict().items():  # weights after 3 steps and running stats
        assert_close(value, t_state[name], **tol)
    model.eval()
    t_model.eval()
    with dc.no_grad():
        out = model(dc.tensor(x_np))
    assert_close(out, t_model(torch.from_numpy(x_np)).detach(), **tol)


def test_conv2d_default_init_distribution_matches_torch() -> None:
    # Different random streams (D21): compare the distributions, not the values.
    dc.manual_seed(0)
    torch.manual_seed(0)
    conv, t_conv = nn.Conv2d(16, 32, 3), torch.nn.Conv2d(16, 32, 3)
    bound = 1 / np.sqrt(16 * 9)
    for ours, theirs in ((conv.weight.data, t_conv.weight), (conv.bias.data, t_conv.bias)):
        theirs = theirs.detach().numpy()
        assert ours.shape == theirs.shape and ours.dtype == theirs.dtype
        assert np.abs(ours).max() <= bound and np.abs(theirs).max() <= bound
    # U(-b, b) has std b / sqrt(3); 4608 weight samples pin it within a few percent.
    for w in (conv.weight.data, t_conv.weight.detach().numpy()):
        assert abs(w.std() - bound / np.sqrt(3)) < 0.03 * bound
