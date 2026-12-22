"""nn layers, activation modules, loss modules and a full training step vs PyTorch, with copied
weights and identical inputs (D27)."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn
from diffcore.testing import FLOAT32_TOL, FLOAT64_FUSED_TOL, FLOAT64_TOL, assert_close

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

TOL = {np.float64: FLOAT64_TOL, np.float32: FLOAT32_TOL}
RNG = np.random.default_rng(1234)


def as_dtype(module: nn.Module, dtype: type) -> nn.Module:
    """Replace every parameter by a ``dtype`` copy (DiffCore layers default to float32)."""
    for mod in module.modules():
        for name, p in list(mod._parameters.items()):
            setattr(mod, name, nn.Parameter(p.data.astype(dtype)))
    return module


def torch_copy(dc_module: nn.Module, t_module: "torch.nn.Module") -> None:
    """Copy DiffCore weights into the torch module (same state_dict names)."""
    with torch.no_grad():
        for name, value in dc_module.state_dict().items():
            t_module.state_dict()[name].copy_(torch.from_numpy(value))


def torch_dtype(dtype: type) -> "torch.dtype":
    return torch.float64 if dtype is np.float64 else torch.float32


# ------------------------------------------------------------------ Linear
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("x_shape", [(4,), (3, 4), (2, 3, 4)])
def test_linear_matches_torch(
    x_shape: tuple[int, ...], bias: bool, dtype: type, reduction_tol
) -> None:
    # The output and every gradient are sums of mixed-sign products (D65 in float32).
    lin = as_dtype(nn.Linear(4, 5, bias=bias), dtype)
    t_lin = torch.nn.Linear(4, 5, bias=bias).to(torch_dtype(dtype))
    torch_copy(lin, t_lin)
    x_np = RNG.standard_normal(x_shape).astype(dtype)
    x = dc.tensor(x_np, requires_grad=True)
    tx = torch.tensor(x_np, requires_grad=True)
    out, t_out = lin(x), t_lin(tx)
    assert_close(out, t_out, **reduction_tol(t_out, TOL[dtype]))
    up = RNG.standard_normal(out.shape).astype(dtype)
    out.backward(up)
    t_out.backward(torch.from_numpy(up))
    assert_close(x.grad, tx.grad, **reduction_tol(tx.grad, TOL[dtype]))
    w_grad = t_lin.weight.grad
    assert_close(lin.weight.grad, w_grad, **reduction_tol(w_grad, TOL[dtype]))
    if bias:
        assert_close(lin.bias.grad, t_lin.bias.grad, **reduction_tol(t_lin.bias.grad, TOL[dtype]))


def test_linear_default_init_distribution_matches_torch() -> None:
    # Different random streams (D21): compare the distributions, not the values.
    torch.manual_seed(0)
    dc.manual_seed(0)
    t_w = torch.nn.Linear(500, 400).weight.detach().numpy()
    d_w = nn.Linear(500, 400).weight.data
    assert np.abs(d_w).max() <= 1 / np.sqrt(500)
    np.testing.assert_allclose(d_w.std(), t_w.std(), rtol=0.01)
    np.testing.assert_allclose(np.abs(d_w).max(), np.abs(t_w).max(), rtol=0.01)


# ------------------------------------------------------------------ MLP and training step
def build_mlps(dtype: type) -> tuple[nn.Module, "torch.nn.Module"]:
    dc.manual_seed(0)
    model = as_dtype(nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3)), dtype)
    t_model = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)).to(
        torch_dtype(dtype)
    )
    torch_copy(model, t_model)
    return model, t_model


def test_state_dict_and_parameter_names_match_torch() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(np.ones(3))
            self.body = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 3, bias=False))
            self.heads = nn.ModuleList([nn.Linear(3, 1), nn.Linear(3, 2)])

    class TNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(3))
            self.body = torch.nn.Sequential(
                torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 3, bias=False)
            )
            self.heads = torch.nn.ModuleList([torch.nn.Linear(3, 1), torch.nn.Linear(3, 2)])

    net, t_net = Net(), TNet()
    assert [n for n, _ in net.named_parameters()] == [n for n, _ in t_net.named_parameters()]
    assert list(net.state_dict()) == list(t_net.state_dict())
    assert net.num_parameters() == sum(p.numel() for p in t_net.parameters())
    # D46: load_state_dict returns (missing_keys, unexpected_keys) in torch's order
    partial = {k: v for k, v in net.state_dict().items() if not k.startswith("heads.")}
    t_partial = {k: v for k, v in t_net.state_dict().items() if not k.startswith("heads.")}
    partial["extra"], t_partial["extra"] = np.zeros(1), torch.zeros(1)
    assert net.load_state_dict(partial, strict=False) == tuple(
        t_net.load_state_dict(t_partial, strict=False)
    )
    assert net.load_state_dict(net.state_dict()) == tuple(t_net.load_state_dict(t_net.state_dict()))


def test_mlp_forward_backward_matches_torch(dtype: type, reduction_tol) -> None:
    # Linear layers: the output and every gradient are sums of mixed-sign terms (D65 in float32).
    model, t_model = build_mlps(dtype)
    x_np = RNG.standard_normal((5, 6)).astype(dtype)
    out = model(dc.tensor(x_np))
    t_out = t_model(torch.from_numpy(x_np))
    assert_close(out, t_out, **reduction_tol(t_out, TOL[dtype]))
    up = RNG.standard_normal(out.shape).astype(dtype)
    out.backward(up)
    t_out.backward(torch.from_numpy(up))
    t_params = dict(t_model.named_parameters())
    for name, p in model.named_parameters():
        t_grad = t_params[name].grad
        assert_close(p.grad, t_grad, **reduction_tol(t_grad, TOL[dtype]))


def test_one_full_training_step_matches_torch(dtype: type) -> None:
    model, t_model = build_mlps(dtype)
    opt = dc.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    t_opt = torch.optim.SGD(t_model.parameters(), lr=0.1, momentum=0.9)
    x_np = RNG.standard_normal((5, 6)).astype(dtype)
    y_np = RNG.standard_normal((5, 3)).astype(dtype)
    for _ in range(2):  # two steps so the momentum buffer is exercised
        opt.zero_grad()
        loss = ((model(dc.tensor(x_np)) - dc.tensor(y_np)) ** 2).mean()
        loss.backward()
        opt.step()
        t_opt.zero_grad()
        t_loss = torch.nn.functional.mse_loss(
            t_model(torch.from_numpy(x_np)), torch.from_numpy(y_np)
        )
        t_loss.backward()
        t_opt.step()
        # mean((a-b)**2) vs torch's fused mse_loss: different summation, fused tolerance.
        tol = FLOAT64_FUSED_TOL if dtype is np.float64 else FLOAT32_TOL
        assert_close(loss, t_loss.detach(), **tol)
    t_params = dict(t_model.named_parameters())
    for name, p in model.named_parameters():
        assert_close(p, t_params[name].detach(), **tol)


# ------------------------------------------------------------------ activation modules
ACTIVATIONS = {
    "relu": (lambda: nn.ReLU(), lambda: torch.nn.ReLU()),
    "leaky_relu": (lambda: nn.LeakyReLU(0.1), lambda: torch.nn.LeakyReLU(0.1)),
    "sigmoid": (lambda: nn.Sigmoid(), lambda: torch.nn.Sigmoid()),
    "tanh": (lambda: nn.Tanh(), lambda: torch.nn.Tanh()),
    "softmax": (lambda: nn.Softmax(1), lambda: torch.nn.Softmax(1)),
    "log_softmax": (lambda: nn.LogSoftmax(0), lambda: torch.nn.LogSoftmax(0)),
}


@pytest.mark.parametrize(
    "name",
    sorted(ACTIVATIONS),
)
def test_activation_module_matches_torch(name: str, dtype: type, compare) -> None:
    make, t_make = ACTIVATIONS[name]
    # Inputs away from 0, the kink of relu/leaky_relu.
    x = RNG.uniform(0.1, 2.0, (3, 4)) * RNG.choice([-1.0, 1.0], (3, 4))
    # softmax and log_softmax backward JVPs contain a mixed-sign sum (D65).
    reduced = (0,) if "softmax" in name else ()
    compare(make(), t_make(), [x], dtype, reduced=reduced)


# ------------------------------------------------------------------ Flatten and Dropout
@pytest.mark.parametrize("args", [(), (0,), (1, 2), (2, -1), (-2,), (0, -1)], ids=str)
def test_flatten_module_matches_torch(args: tuple, dtype: type, compare) -> None:
    x = RNG.standard_normal((2, 3, 4, 5))
    compare(nn.Flatten(*args), torch.nn.Flatten(*args), [x], dtype)


@pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
def test_dropout_module_in_eval_mode_matches_torch(p: float, dtype: type, compare) -> None:
    """Eval mode is deterministic in both frameworks (identity), so values and gradients match."""
    x = RNG.standard_normal((4, 5))
    compare(nn.Dropout(p).eval(), torch.nn.Dropout(p).eval(), [x], dtype)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_dropout_module_deterministic_training_cases_match_torch(
    p: float, dtype: type, compare
) -> None:
    """In training only p = 0 (identity) and p = 1 (zeros) avoid the random mask (D21)."""
    x = RNG.standard_normal((4, 5))
    compare(nn.Dropout(p).train(), torch.nn.Dropout(p).train(), [x], dtype)


def test_flatten_linear_dropout_pipeline_eval_matches_torch(dtype: type, reduction_tol) -> None:
    """Flatten -> Linear -> Dropout (eval) with copied weights: values and every gradient, all
    sums of mixed-sign terms (D65 in float32)."""
    model = as_dtype(nn.Sequential(nn.Flatten(), nn.Linear(12, 3), nn.Dropout(0.5)), dtype).eval()
    t_model = torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(12, 3), torch.nn.Dropout(0.5)
    ).to(torch_dtype(dtype))
    t_model.eval()
    torch_copy(model, t_model)
    x_np = RNG.standard_normal((2, 3, 4)).astype(dtype)
    x, tx = dc.tensor(x_np, requires_grad=True), torch.tensor(x_np, requires_grad=True)
    out, t_out = model(x), t_model(tx)
    assert_close(out, t_out.detach(), **reduction_tol(t_out, TOL[dtype]))
    upstream = RNG.standard_normal(out.shape).astype(dtype)
    out.backward(upstream)
    t_out.backward(torch.from_numpy(upstream))
    assert_close(x.grad, tx.grad, **reduction_tol(tx.grad, TOL[dtype]))
    t_params = dict(t_model.named_parameters())
    for name, param in model.named_parameters():
        t_grad = t_params[name].grad
        assert_close(param.grad, t_grad, **reduction_tol(t_grad, TOL[dtype]))


# ------------------------------------------------------------------ loss modules
def _probs(shape: tuple[int, ...]) -> np.ndarray:
    return RNG.uniform(0.05, 0.95, shape)


def _onehot_soft(n: int, c: int) -> np.ndarray:
    p = RNG.uniform(0.0, 1.0, (n, c))
    return p / p.sum(axis=1, keepdims=True)


LOSSES = {
    "mse": (nn.MSELoss, torch.nn.MSELoss, {}),
    "l1": (nn.L1Loss, torch.nn.L1Loss, {}),
    "bce": (nn.BCELoss, torch.nn.BCELoss, {}),
    "bce_logits": (nn.BCEWithLogitsLoss, torch.nn.BCEWithLogitsLoss, {}),
    "bce_logits_pos_weight": (
        nn.BCEWithLogitsLoss,
        torch.nn.BCEWithLogitsLoss,
        {"pos_weight": [0.5, 2.0, 1.5]},
    ),
    "cross_entropy_index": (nn.CrossEntropyLoss, torch.nn.CrossEntropyLoss, {}),
    "cross_entropy_index_weight": (
        nn.CrossEntropyLoss,
        torch.nn.CrossEntropyLoss,
        {"weight": [0.2, 1.0, 3.0]},
    ),
    "cross_entropy_probs": (nn.CrossEntropyLoss, torch.nn.CrossEntropyLoss, {}),
    "nll": (nn.NLLLoss, torch.nn.NLLLoss, {}),
    "nll_weight": (nn.NLLLoss, torch.nn.NLLLoss, {"weight": [0.2, 1.0, 3.0]}),
}


def _loss_inputs(name: str, dtype: type) -> tuple[np.ndarray, np.ndarray]:
    n, c = 4, 3
    if name in ("mse", "l1"):
        return RNG.standard_normal((n, c)), RNG.standard_normal((n, c))
    if name == "bce":
        return _probs((n, c)), RNG.integers(0, 2, (n, c)).astype(float)
    if name.startswith("bce_logits"):
        return RNG.standard_normal((n, c)), _probs((n, c))
    if name == "cross_entropy_probs":
        return RNG.standard_normal((n, c)), _onehot_soft(n, c)
    if name.startswith("nll"):
        return np.log(_onehot_soft(n, c)), np.array([0, 2, 1, 2])
    return RNG.standard_normal((n, c)), np.array([0, 2, 1, 2])


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("name", sorted(LOSSES))
def test_loss_module_matches_torch(name: str, reduction: str, dtype: type) -> None:
    cls, t_cls, extra = LOSSES[name]
    x_np, y_np = _loss_inputs(name, dtype)
    x_np = x_np.astype(dtype)
    y_np = y_np if y_np.dtype.kind == "i" else y_np.astype(dtype)
    kw = {k: np.asarray(v, dtype=dtype) for k, v in extra.items()}
    loss_fn = cls(reduction=reduction, **{k: dc.tensor(v) for k, v in kw.items()})
    t_loss_fn = t_cls(reduction=reduction, **{k: torch.from_numpy(v) for k, v in kw.items()})
    x = dc.tensor(x_np, requires_grad=True)
    tx = torch.tensor(x_np, requires_grad=True)
    out = loss_fn(x, dc.tensor(y_np))
    t_out = t_loss_fn(tx, torch.from_numpy(y_np))
    # Fused multi-step losses: D27 allows the looser fused tolerance in float64.
    tol = FLOAT64_FUSED_TOL if dtype is np.float64 else FLOAT32_TOL
    assert_close(out, t_out.detach(), **tol)
    up = RNG.standard_normal(out.shape).astype(dtype)
    out.backward(up)
    t_out.backward(torch.from_numpy(up))
    assert_close(x.grad, tx.grad, **tol)
