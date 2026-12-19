"""Module system (D15): registration, discovery, modes, state_dict and its error reporting."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 4)
        self.scale = nn.Parameter(np.ones(4))
        self.register_buffer("count", np.zeros(1, dtype=np.int64))

    def forward(self, x: dc.Tensor) -> dc.Tensor:
        return self.fc(x) * self.scale


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = Block()
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(4, 2))
        self.plain = dc.ones(3)  # a plain Tensor: not registered
        self.note = "hello"

    def forward(self, x: dc.Tensor) -> dc.Tensor:
        return self.head(self.block(x))


# ------------------------------------------------------------------ Parameter
def test_parameter_is_leaf_requiring_grad_and_copies() -> None:
    src = np.ones(3)
    p = nn.Parameter(src)
    assert isinstance(p, dc.Tensor) and p.requires_grad and p.is_leaf
    src[0] = 5.0
    assert p.data[0] == 1.0
    assert p.dtype == np.float64
    assert nn.Parameter([1.0, 2.0]).dtype == np.float32
    assert "Parameter containing" in repr(p)


def test_parameter_rejects_integer_data() -> None:
    with pytest.raises(TypeError, match="floating"):
        nn.Parameter(np.arange(3))


def test_ops_on_parameters_return_plain_tensors() -> None:
    p = nn.Parameter(np.ones(2))
    out = p * 2
    assert type(out) is dc.Tensor and not out.is_leaf


# ------------------------------------------------------------------ registration
def test_nested_discovery_and_dotted_names() -> None:
    net = Net()
    names = [n for n, _ in net.named_parameters()]
    # a module's own parameters come before its children's (torch order)
    assert names == [
        "block.scale",
        "block.fc.weight",
        "block.fc.bias",
        "head.1.weight",
        "head.1.bias",
    ]
    assert [n for n, _ in net.named_buffers()] == ["block.count"]
    assert [n for n, _ in net.named_parameters(prefix="net")][0] == "net.block.scale"
    assert len(list(net.parameters())) == 5
    assert net.num_parameters() == 3 * 4 + 4 + 4 + 4 * 2 + 2


def test_plain_tensor_and_other_attributes_not_registered() -> None:
    net = Net()
    assert all(p is not net.plain for p in net.parameters())
    assert "plain" not in net.state_dict()
    assert net.note == "hello"


def test_reassignment_unregisters() -> None:
    net = Net()
    net.block.scale = dc.ones(4)  # Parameter replaced by a plain tensor
    assert "block.scale" not in dict(net.named_parameters())
    net.block.scale = nn.Parameter(np.ones(4))
    assert "block.scale" in dict(net.named_parameters())
    del net.block.scale
    assert "block.scale" not in dict(net.named_parameters())
    with pytest.raises(AttributeError):
        _ = net.block.scale


def test_assign_before_super_init_raises() -> None:
    class Bad(nn.Module):
        def __init__(self) -> None:
            self.w = nn.Parameter(np.ones(1))

    with pytest.raises(AttributeError, match="super\\(\\).__init__"):
        Bad()


def test_missing_attribute_error_names_class() -> None:
    with pytest.raises(AttributeError, match="'Net' object has no attribute 'nope'"):
        _ = Net().nope


def test_shared_submodule_counted_once() -> None:
    shared = nn.Linear(2, 2)
    seq = nn.Sequential(shared, nn.ReLU(), shared)
    assert len(list(seq.parameters())) == 2
    assert seq.num_parameters() == 6
    assert len(list(seq.modules())) == 3  # seq, shared, relu
    assert len(list(seq.children())) == 2
    # state_dict lists every path, like torch
    assert set(seq.state_dict()) == {"0.weight", "0.bias", "2.weight", "2.bias"}


def test_shared_parameter_across_modules_counted_once() -> None:
    a, b = nn.Linear(2, 2), nn.Linear(2, 2)
    b.weight = a.weight
    seq = nn.Sequential(a, b)
    params = list(seq.parameters())
    assert len(params) == 3
    assert seq.num_parameters() == 4 + 2 + 2
    names = [n for n, _ in seq.named_parameters()]
    assert names == ["0.weight", "0.bias", "1.bias"]
    # gradients from both uses accumulate in the one parameter
    x = dc.tensor(np.ones((1, 2)))
    seq(x).sum().backward()
    assert a.weight.grad is not None and b.weight.grad is a.weight.grad


def test_children_and_modules_order() -> None:
    net = Net()
    assert [type(m).__name__ for m in net.children()] == ["Block", "Sequential"]
    assert [type(m).__name__ for m in net.modules()] == [
        "Net",
        "Block",
        "Linear",
        "Sequential",
        "ReLU",
        "Linear",
    ]


# ------------------------------------------------------------------ buffers
def test_buffers_registration_and_assignment() -> None:
    m = nn.Module()
    m.register_buffer("stats", np.zeros(3))
    m.register_buffer("empty", None)
    assert [n for n, _ in m.named_buffers()] == ["stats"]
    assert set(m.state_dict()) == {"stats"}
    m.stats = np.ones(3)
    assert np.array_equal(next(m.buffers()), np.ones(3))
    m.empty = np.zeros(1)
    assert set(m.state_dict()) == {"stats", "empty"}
    with pytest.raises(TypeError, match="np.ndarray or None"):
        m.stats = dc.ones(3)
    with pytest.raises(TypeError, match="np.ndarray or None"):
        m.register_buffer("bad", [1, 2])
    with pytest.raises(KeyError, match="already exists"):
        Net().register_buffer("block", np.zeros(1))
    with pytest.raises(KeyError, match="without '.'"):
        m.register_buffer("a.b", np.zeros(1))


# ------------------------------------------------------------------ modes and grads
def test_train_eval_propagate_and_return_self() -> None:
    net = Net()
    assert all(m.training for m in net.modules())
    assert net.eval() is net
    assert not any(m.training for m in net.modules())
    assert net.train() is net
    assert all(m.training for m in net.modules())
    net.train(False)
    assert not net.head[1].training


def test_eval_does_not_disable_grad() -> None:
    lin = nn.Linear(2, 1).eval()
    out = lin(dc.ones(1, 2))
    assert out.requires_grad


def test_zero_grad_sets_none() -> None:
    net = Net()
    net(dc.ones(2, 3)).sum().backward()
    assert all(p.grad is not None for p in net.parameters())
    net.zero_grad()
    assert all(p.grad is None for p in net.parameters())


def test_base_forward_raises() -> None:
    with pytest.raises(NotImplementedError, match="Module must implement forward"):
        nn.Module()(1)
    with pytest.raises(NotImplementedError, match="ModuleList must implement forward"):
        nn.ModuleList()(1)


def test_repr_tree() -> None:
    text = repr(Net())
    assert text.startswith("Net(\n  (block): Block(\n    (fc): Linear(in_features=3")
    assert "(head): Sequential(\n    (0): ReLU()\n    (1): Linear(in_features=4" in text
    assert repr(nn.Module()) == "Module()"


# ------------------------------------------------------------------ containers
def test_sequential_indexing_len_iter_and_forward() -> None:
    a, r, b = nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1)
    seq = nn.Sequential(a, r, b)
    assert len(seq) == 3 and seq[0] is a and seq[-1] is b
    assert list(seq) == [a, r, b]
    sub = seq[1:]
    assert isinstance(sub, nn.Sequential) and list(sub) == [r, b]
    assert [n for n, _ in sub.named_parameters()] == ["1.weight", "1.bias"]
    x = dc.randn(4, 2)
    np.testing.assert_array_equal(seq(x).data, b(r(a(x))).data)
    with pytest.raises(IndexError):
        seq[3]
    with pytest.raises(TypeError, match="not a Module"):
        nn.Sequential(a, "relu")  # type: ignore[arg-type]
    assert nn.Sequential()(x) is x


def test_module_list() -> None:
    layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])
    assert len(layers) == 3
    assert layers.append(nn.ReLU()) is layers
    assert len(layers) == 4 and isinstance(layers[-1], nn.ReLU)
    assert [type(m).__name__ for m in layers] == ["Linear"] * 3 + ["ReLU"]
    assert [n for n, _ in layers.named_parameters()][:2] == ["0.weight", "0.bias"]
    assert nn.ModuleList().num_parameters() == 0
    with pytest.raises(TypeError, match="expects a Module"):
        layers.append(3)  # type: ignore[arg-type]


def test_module_list_inside_module_is_discovered() -> None:
    class Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])

    assert [n for n, _ in Stack().named_parameters()] == [
        "layers.0.weight",
        "layers.0.bias",
        "layers.1.weight",
        "layers.1.bias",
    ]


# ------------------------------------------------------------------ state_dict
def test_state_dict_returns_copies() -> None:
    net = Net()
    sd = net.state_dict()
    assert set(sd) == {
        "block.fc.weight",
        "block.fc.bias",
        "block.scale",
        "block.count",
        "head.1.weight",
        "head.1.bias",
    }
    sd["block.fc.weight"][...] = 99.0
    assert not np.any(net.block.fc.weight.data == 99.0)


def test_state_dict_round_trip_preserves_identity() -> None:
    src, dst = Net(), Net()
    src.block.count[...] = 7
    weight = dst.block.fc.weight
    dst.load_state_dict(src.state_dict())
    assert dst.block.fc.weight is weight  # copied in place
    for (k, a), (_, b) in zip(src.state_dict().items(), dst.state_dict().items(), strict=True):
        np.testing.assert_array_equal(a, b, err_msg=k)
    x = dc.randn(2, 3)
    np.testing.assert_array_equal(src(x).data, dst(x).data)


def test_load_copies_source() -> None:
    src, dst = nn.Linear(2, 2), nn.Linear(2, 2)
    sd = src.state_dict()
    dst.load_state_dict(sd)
    sd["weight"][...] = 42.0
    assert not np.any(dst.weight.data == 42.0)


def test_load_accepts_tensors() -> None:
    dst = nn.Linear(2, 1)
    dst.load_state_dict({"weight": dc.ones(1, 2), "bias": dc.zeros(1)})
    np.testing.assert_array_equal(dst.weight.data, np.ones((1, 2), np.float32))


def _error(model: nn.Module, state: dict, strict: bool = True) -> str:
    with pytest.raises(RuntimeError) as info:
        model.load_state_dict(state, strict=strict)
    return str(info.value)


def test_load_missing_key() -> None:
    sd = nn.Linear(2, 2).state_dict()
    del sd["bias"]
    msg = _error(nn.Linear(2, 2), sd)
    assert "Error(s) in loading state_dict for Linear" in msg
    assert "Missing key(s): 'bias'" in msg


def test_load_unexpected_key() -> None:
    sd = nn.Linear(2, 2).state_dict()
    sd["extra"] = np.zeros(1)
    assert "Unexpected key(s): 'extra'" in _error(nn.Linear(2, 2), sd)


def test_load_shape_mismatch() -> None:
    msg = _error(nn.Linear(2, 2), nn.Linear(3, 2).state_dict())
    assert "size mismatch for 'weight': checkpoint shape (2, 3), model shape (2, 2)" in msg


def test_load_dtype_mismatch() -> None:
    sd = nn.Linear(2, 2).state_dict()
    sd["weight"] = sd["weight"].astype(np.float64)
    msg = _error(nn.Linear(2, 2), sd)
    assert "dtype mismatch for 'weight': checkpoint dtype float64, model dtype float32" in msg


def test_load_non_array_value() -> None:
    sd = nn.Linear(2, 2).state_dict()
    sd["bias"] = [0.0, 0.0]
    assert "must be an np.ndarray or Tensor, got list" in _error(nn.Linear(2, 2), sd)


def test_load_reports_all_problems_in_one_error_and_changes_nothing() -> None:
    model = Net()
    before = model.state_dict()
    sd = Net().state_dict()
    del sd["block.scale"]
    sd["ghost"] = np.zeros(1)
    sd["block.fc.weight"] = np.zeros((5, 5), np.float32)
    sd["head.1.bias"] = sd["head.1.bias"].astype(np.float64)
    msg = _error(model, sd)
    assert "Missing key(s): 'block.scale'" in msg
    assert "Unexpected key(s): 'ghost'" in msg
    assert "size mismatch for 'block.fc.weight'" in msg
    assert "dtype mismatch for 'head.1.bias'" in msg
    for k, v in model.state_dict().items():
        np.testing.assert_array_equal(v, before[k])  # all-or-nothing


def test_load_non_strict_tolerates_keys_only() -> None:
    model = nn.Linear(2, 2)
    sd = nn.Linear(2, 2).state_dict()
    del sd["bias"]
    sd["extra"] = np.zeros(1)
    assert model.load_state_dict(sd, strict=False) == (["bias"], ["extra"])  # D46
    np.testing.assert_array_equal(model.weight.data, sd["weight"])
    assert model.load_state_dict(nn.Linear(2, 2).state_dict()) == ([], [])
    sd["weight"] = np.zeros((3, 3), np.float32)
    assert "size mismatch" in _error(model, sd, strict=False)
