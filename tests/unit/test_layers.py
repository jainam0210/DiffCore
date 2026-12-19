"""Linear, Dropout, Flatten and the activation modules (D16). Activation, Dropout and Flatten
modules are thin wrappers over ``functional``; numerics against torch are in tests/reference."""

import math

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn


def test_linear_shapes_dtype_and_registration() -> None:
    lin = nn.Linear(5, 3)
    assert lin.weight.shape == (3, 5) and lin.bias.shape == (3,)
    assert lin.weight.dtype == np.float32 and lin.bias.dtype == np.float32
    assert [n for n, _ in lin.named_parameters()] == ["weight", "bias"]
    assert lin.num_parameters() == 18
    assert repr(lin) == "Linear(in_features=5, out_features=3, bias=True)"


def test_linear_without_bias() -> None:
    lin = nn.Linear(4, 2, bias=False)
    assert lin.bias is None
    assert [n for n, _ in lin.named_parameters()] == ["weight"]
    x = dc.randn(3, 4)
    np.testing.assert_allclose(lin(x).data, x.data @ lin.weight.data.T, rtol=1e-6)
    assert "bias=False" in repr(lin)


def test_linear_init_bound_matches_torch_default() -> None:
    dc.manual_seed(0)
    lin = nn.Linear(400, 300)
    bound = 1 / math.sqrt(400)
    for p in (lin.weight, lin.bias):
        assert np.abs(p.data).max() <= bound
    assert np.abs(lin.weight.data).max() > 0.99 * bound  # fills the interval
    # U(-b, b) has std b / sqrt(3)
    assert abs(lin.weight.data.std() - bound / math.sqrt(3)) < 0.01 * bound


def test_linear_init_is_seeded() -> None:
    dc.manual_seed(3)
    a = nn.Linear(4, 4)
    dc.manual_seed(3)
    b = nn.Linear(4, 4)
    np.testing.assert_array_equal(a.weight.data, b.weight.data)


def test_linear_forward_values_and_gradients() -> None:
    lin = nn.Linear(3, 2)
    x = dc.tensor(np.arange(6.0).reshape(2, 3), dtype=dc.float32, requires_grad=True)
    out = lin(x)
    expected = x.data @ lin.weight.data.T + lin.bias.data
    np.testing.assert_allclose(out.data, expected, rtol=1e-6)
    out.sum().backward()
    np.testing.assert_allclose(lin.weight.grad, np.ones((2, 2)).T @ x.data, rtol=1e-6)
    np.testing.assert_allclose(lin.bias.grad, [2.0, 2.0])  # bias gradient unbroadcast (D10)
    np.testing.assert_allclose(x.grad, np.ones((2, 2)) @ lin.weight.data, rtol=1e-6)


@pytest.mark.parametrize("shape", [(3,), (2, 3), (4, 2, 3)])
def test_linear_accepts_any_leading_dims(shape: tuple[int, ...]) -> None:
    lin = nn.Linear(3, 5)
    assert lin(dc.randn(*shape)).shape == (*shape[:-1], 5)


def test_linear_rejects_negative_sizes() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        nn.Linear(-1, 2)


def test_linear_zero_inputs_is_allowed() -> None:
    lin = nn.Linear(0, 2)
    assert lin.weight.shape == (2, 0)
    np.testing.assert_array_equal(lin.bias.data, [0.0, 0.0])


def test_relu_module_forward() -> None:
    x = dc.tensor([-1.0, 0.0, 2.0])
    np.testing.assert_array_equal(nn.ReLU()(x).data, [0.0, 0.0, 2.0])
    assert repr(nn.ReLU()) == "ReLU()"


# Each activation module must forward to the functional of the same name with its arguments.
DELEGATION = [
    (lambda: nn.ReLU(), "relu", (), {}),
    (lambda: nn.LeakyReLU(), "leaky_relu", (0.01,), {}),
    (lambda: nn.LeakyReLU(0.2), "leaky_relu", (0.2,), {}),
    (lambda: nn.Sigmoid(), "sigmoid", (), {}),
    (lambda: nn.Tanh(), "tanh", (), {}),
    (lambda: nn.Softmax(1), "softmax", (), {"axis": 1}),
    (lambda: nn.LogSoftmax(0), "log_softmax", (), {"axis": 0}),
]


@pytest.mark.parametrize(("make", "fn", "args", "kwargs"), DELEGATION, ids=lambda v: str(v))
def test_activation_delegates_to_functional(
    monkeypatch: pytest.MonkeyPatch, make, fn: str, args: tuple, kwargs: dict
) -> None:
    calls = []
    sentinel = dc.zeros(1)

    def spy(*a, **k):
        calls.append((a, k))
        return sentinel

    monkeypatch.setattr(F, fn, spy)
    x = dc.ones(2, 2)
    assert make()(x) is sentinel
    assert calls == [((x, *args), kwargs)]


def test_activation_reprs() -> None:
    assert repr(nn.LeakyReLU(0.2)) == "LeakyReLU(negative_slope=0.2)"
    assert repr(nn.Softmax(1)) == "Softmax(dim=1)"
    assert repr(nn.LogSoftmax(-1)) == "LogSoftmax(dim=-1)"
    assert nn.Softmax(dim=2).dim == 2


def test_activations_have_no_parameters() -> None:
    for mod in (nn.ReLU(), nn.LeakyReLU(), nn.Sigmoid(), nn.Tanh(), nn.Softmax(1)):
        assert mod.num_parameters() == 0 and mod.state_dict() == {}


# ----------------------------------------------------------------------- Dropout (D16, D21)
def _dropout_grad(mod: nn.Dropout, x: dc.Tensor) -> tuple[np.ndarray, np.ndarray]:
    out = mod(x)
    out.backward(np.ones(out.shape, out.dtype))
    assert x.grad is not None
    return out.data, x.grad


@pytest.mark.parametrize("p", [0.2, 0.5, 0.9])
def test_dropout_train_mask_scaling(p: float) -> None:
    """Survivors are scaled by 1/(1-p), dropped entries are 0, and the gradient is the same
    mask times 1/(1-p) (inverted dropout)."""
    dc.manual_seed(0)
    x = dc.tensor(np.linspace(1.0, 2.0, 4000).reshape(40, 100), requires_grad=True)
    out, grad = _dropout_grad(nn.Dropout(p), x)
    kept = out != 0
    np.testing.assert_allclose(out[kept], x.data[kept] / (1 - p), rtol=1e-12)
    np.testing.assert_allclose(grad, kept / (1 - p), rtol=1e-12)
    assert abs(kept.mean() - (1 - p)) < 0.05  # 4000 Bernoulli draws: sd of the mean < 0.008


def test_dropout_mask_comes_from_the_global_generator() -> None:
    x = dc.ones(10, 10)
    dc.manual_seed(3)
    a = nn.Dropout(0.5)(x).data
    dc.manual_seed(3)
    b = nn.Dropout(0.5)(x).data
    np.testing.assert_array_equal(a, b)


def test_dropout_eval_is_identity() -> None:
    mod = nn.Dropout(0.7).eval()
    x = dc.randn(3, 4, requires_grad=True)
    assert mod(x) is x  # F.dropout returns x itself when not training (D48)
    mod.train()
    assert mod(x) is not x


def test_dropout_train_eval_follow_the_parent() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))
    model.eval()
    assert not model[1].training
    x = dc.randn(2, 4)
    np.testing.assert_array_equal(model(x).data, model[0](x).data)
    model.train()
    assert model[1].training


def test_dropout_p_zero_is_identity_in_training() -> None:
    x = dc.randn(3, 4, requires_grad=True)
    assert nn.Dropout(0.0)(x) is x


def test_dropout_p_one_gives_zeros_and_zero_gradient() -> None:
    x = dc.randn(3, 4, dtype=dc.float64, requires_grad=True)
    out, grad = _dropout_grad(nn.Dropout(1.0), x)
    np.testing.assert_array_equal(out, np.zeros((3, 4)))
    np.testing.assert_array_equal(grad, np.zeros((3, 4)))


@pytest.mark.parametrize("p", [-0.1, 1.5])
def test_dropout_rejects_bad_probability_at_construction(p: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        nn.Dropout(p)


def test_dropout_repr_and_no_parameters() -> None:
    mod = nn.Dropout(0.25)
    assert repr(mod) == "Dropout(p=0.25)" and mod.p == 0.25
    assert repr(nn.Dropout()) == "Dropout(p=0.5)"
    assert mod.num_parameters() == 0 and mod.state_dict() == {}


# ----------------------------------------------------------------------- Flatten (D16, D35)
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((), (2, 60)),
        ((0,), (120,)),
        ((1, 2), (2, 12, 5)),
        ((2, -1), (2, 3, 20)),
        ((-2,), (2, 3, 20)),
    ],
)
def test_flatten_shapes(args: tuple, expected: tuple[int, ...]) -> None:
    x = dc.randn(2, 3, 4, 5, requires_grad=True)
    out = nn.Flatten(*args)(x)
    assert out.shape == expected
    np.testing.assert_array_equal(out.data, x.data.reshape(expected))
    out.backward(np.arange(out.size, dtype=np.float32).reshape(expected))
    np.testing.assert_array_equal(x.grad, np.arange(x.size, dtype=np.float32).reshape(x.shape))


def test_flatten_repr_and_no_parameters() -> None:
    assert repr(nn.Flatten()) == "Flatten(start_dim=1, end_dim=-1)"
    assert repr(nn.Flatten(0, 2)) == "Flatten(start_dim=0, end_dim=2)"
    assert nn.Flatten().num_parameters() == 0
