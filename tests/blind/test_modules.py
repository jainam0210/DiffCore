"""Module registration, containers and layer parity."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference


def test_parameter_is_leaf_and_plain_tensor_is_unregistered():
    """D15: Parameters become trainable leaves and plain tensors stay unregistered."""
    source = dc.tensor([1.0, 2.0], requires_grad=True)
    result = source * 3
    model = nn.Module()
    model.p = nn.Parameter(result)
    model.constant = dc.tensor([10.0, 20.0], requires_grad=True)
    assert isinstance(model.p, dc.Tensor)
    assert model.p.is_leaf and model.p.requires_grad
    np.testing.assert_array_equal(model.p.data, result.data, strict=True)
    assert [name for name, _ in model.named_parameters()] == ["p"]
    (model.p * 2).sum().backward()
    assert source.grad is None
    np.testing.assert_array_equal(model.p.grad, np.array([2.0, 2.0], dtype=np.float32))


def test_parameter_buffer_discovery_and_state_copies():
    """D15: recursive registration deduplicates parameters and snapshots dotted array names."""
    model = nn.Module()
    model.p = nn.Parameter(np.array([1.0, 2.0]))
    model.branch = nn.Module()
    model.branch.shared = model.p
    model.branch.q = nn.Parameter(np.array([[3.0], [4.0]]))
    model.branch.register_buffer("mean", np.array([5.0, 6.0]))
    model.register_buffer("count", np.array(7, dtype=np.int64))

    assert [name for name, _ in model.named_parameters()] == ["p", "branch.q"]
    assert [id(p) for p in model.parameters()] == [id(model.p), id(model.branch.q)]
    assert model.num_parameters() == 4
    assert {name for name, _ in model.named_buffers()} == {"count", "branch.mean"}
    assert len(list(model.buffers())) == 2
    assert [id(child) for child in model.children()] == [id(model.branch)]
    assert [id(child) for child in model.modules()] == [id(model), id(model.branch)]

    state = model.state_dict()
    expected = {
        "p": [1.0, 2.0],
        "branch.shared": [1.0, 2.0],
        "branch.q": [[3.0], [4.0]],
        "branch.mean": [5.0, 6.0],
        "count": 7,
    }
    assert state.keys() == expected.keys()
    for key, value in expected.items():
        assert isinstance(state[key], np.ndarray)
        np.testing.assert_array_equal(state[key], value)
        state[key][...] = -1
    for key, value in expected.items():
        np.testing.assert_array_equal(model.state_dict()[key], value)


def test_train_eval_propagation_and_zero_grad():
    """D9, D11, D15: mode changes recurse, eval still builds graphs, and zero_grad resets leaves."""
    model = nn.Sequential(nn.Linear(2, 3), nn.Sequential(nn.ReLU(), nn.Linear(3, 1)))
    assert all(module.training for module in model.modules())
    model.eval()
    assert all(not module.training for module in model.modules())
    result = model(dc.tensor([[0.25, -0.75]]))
    assert result.requires_grad
    result.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    model.zero_grad()
    assert all(p.grad is None for p in model.parameters())
    model.train()
    assert all(module.training for module in model.modules())


def test_containers_register_children_and_sequence_forward(tensor_pair, compare_vjp):
    """D15, D16: ModuleList appends registered children and Sequential applies layers in order."""
    layers = nn.ModuleList([nn.Tanh()])
    layers.append(nn.Sigmoid())
    assert len(layers) == 2
    assert layers[-1] is list(layers)[1]
    assert [id(layer) for layer in layers] == [id(layer) for layer in layers.children()]
    layers.eval()
    assert all(not layer.training for layer in layers)
    sequence = nn.Sequential(*layers)
    assert len(sequence) == 2
    assert sequence[0] is layers[0]
    assert list(map(id, sequence)) == list(map(id, layers))
    reference = torch.nn.Sequential(torch.nn.Tanh(), torch.nn.Sigmoid())
    x, tx = tensor_pair(np.array([[-2.0, -0.5], [0.3, 0.9]]))
    compare_vjp(sequence(x), reference(tx), [(x, tx)], fused=True)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("ReLU", ()),
        ("LeakyReLU", (0.2,)),
        ("Sigmoid", ()),
        ("Tanh", ()),
        ("Softmax", (1,)),
        ("LogSoftmax", (-1,)),
        ("Flatten", (1, -1)),
    ],
)
def test_activation_and_flatten_modules(name, arguments, dtype, tensor_pair, compare_vjp):
    """D12, D16, D35: activation and flatten modules use the requested axis or slope."""
    x, tx = tensor_pair(np.linspace(-1.5, 1.5, 15, dtype=dtype).reshape(3, 1, 5))
    compare_vjp(
        getattr(nn, name)(*arguments)(x), getattr(torch.nn, name)(*arguments)(tx), [(x, tx)]
    )


@pytest.mark.parametrize("api", ["function", "module"])
@pytest.mark.parametrize("bias", [False, True], ids=["no-bias", "bias"])
@pytest.mark.parametrize("input_shape", [(4,), (2, 4), (2, 3, 4)])
def test_linear(input_shape, bias, api, dtype, tensor_pair, compare_vjp):
    """D10, D16, D27: copied weights give matching Linear values and input, weight and bias VJPs."""
    values = np.linspace(0.7, -0.6, np.prod(input_shape), dtype=dtype).reshape(input_shape)
    weight = np.linspace(-0.5, 0.7, 12, dtype=dtype).reshape(3, 4)
    bias_values = np.array([0.4, -0.2, 0.7], dtype=dtype)
    x, tx = tensor_pair(values)
    if api == "module":
        layer = nn.Linear(4, 3, bias=bias)
        reference = torch.nn.Linear(4, 3, bias=bias, device="cpu")
        assert layer.weight.shape == (3, 4)
        layer.weight = nn.Parameter(weight.copy())
        reference.weight = torch.nn.Parameter(torch.tensor(weight, device="cpu"))
        if bias:
            assert layer.bias.shape == (3,)
            layer.bias = nn.Parameter(bias_values.copy())
            reference.bias = torch.nn.Parameter(torch.tensor(bias_values, device="cpu"))
        else:
            assert list(dict(layer.named_parameters())) == ["weight"]
        actual, expected = layer(x), reference(tx)
        pairs = [(x, tx), (layer.weight, reference.weight)]
        if bias:
            pairs.append((layer.bias, reference.bias))
    else:
        w, tw = tensor_pair(weight)
        b, tb = tensor_pair(bias_values) if bias else (None, None)
        actual, expected = F.linear(x, w, b), torch.nn.functional.linear(tx, tw, tb)
        pairs = [(x, tx), (w, tw)]
        if bias:
            pairs.append((b, tb))
    compare_vjp(actual, expected, pairs, fused=True)
