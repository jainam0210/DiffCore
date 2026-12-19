"""Linear and the activation modules (D16). Activation modules are thin wrappers over
``functional``. A spy checks the delegation now; numerics are in tests/reference."""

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
