"""Stale-graph detection (REVIEW R3, D81, D82): version counters on tensor storage, snapshots of raw
ndarray operands and index parts, and gradients that own their memory (REVIEW R2)."""

import copy

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn, optim
from diffcore.autograd import Context, Function


def f64(data, requires_grad: bool = True, name: str | None = None) -> dc.Tensor:  # type: ignore[no-untyped-def]
    return dc.tensor(data, dtype=dc.float64, requires_grad=requires_grad, name=name)


# ------------------------------------------------------------------ REVIEW R3, the two scenarios
def test_optimizer_step_makes_a_retained_graph_stale() -> None:
    p = f64(2.0, name="p")
    y = p * p
    y.backward(retain_graph=True)
    opt = optim.SGD([p], lr=0.25)
    opt.step()
    opt.zero_grad()
    with pytest.raises(RuntimeError, match=r"Mul.*'p'.*version 0.*version 1"):
        y.backward()
    assert p.grad is None  # nothing was accumulated
    (p * p).backward()  # a fresh forward is fine
    assert p.grad == 2.0


@pytest.mark.parametrize("kind", ["list", "ndarray", "tensor", "tuple_of_lists"])
def test_index_is_snapshotted_at_forward(kind: str) -> None:
    index = {
        "list": lambda: [0, 0, -1],
        "ndarray": lambda: np.array([0, 0, -1]),
        "tensor": lambda: dc.tensor([0, 0, -1]),
        "tuple_of_lists": lambda: ([0, 0, -1],),
    }[kind]()
    x = f64([10.0, 20.0, 30.0])
    y = x[index].sum()
    assert y.item() == 50.0
    target = index[0] if kind == "tuple_of_lists" else index
    (target.data if kind == "tensor" else target)[1] = 1
    y.backward()
    np.testing.assert_array_equal(x.grad, [2.0, 0.0, 1.0])


def test_masks_are_snapshotted_at_forward() -> None:
    mask = np.array([True, False, True])
    x, z = f64([1.0, 2.0, 3.0]), f64([4.0, 5.0, 6.0])
    y = x[mask].sum() + dc.where(mask, x, z).sum()
    mask[:] = False
    y.backward()
    np.testing.assert_array_equal(x.grad, [2.0, 0.0, 2.0])
    np.testing.assert_array_equal(z.grad, [0.0, 1.0, 0.0])


# ------------------------------------------------------------------ versions
def test_every_data_assignment_bumps_the_version() -> None:
    x = f64([1.0, 2.0])
    assert x._version == 0
    x.data -= 1.0
    assert x._version == 1
    x.data = np.zeros(2)
    assert x._version == 2
    x.data[...] = 5.0  # a write through the raw array is invisible ...
    assert x._version == 2
    x._bump_version()  # ... so framework code reports it
    assert x._version == 3


def test_data_setter_keeps_an_ndarray_of_a_supported_dtype() -> None:
    p = f64(3.0)
    p.data = p.data - 1.0  # 0-d arithmetic yields a NumPy scalar
    assert isinstance(p.data, np.ndarray) and p.data == 2.0
    for bad in (np.array([1j]), np.array(["a"]), dc.tensor([1.0])):
        with pytest.raises(TypeError):
            p.data = bad  # type: ignore[assignment]
    assert p.data == 2.0 and p._version == 1


def test_storage_sharing_tensors_share_a_version() -> None:
    x = f64(np.arange(6.0).reshape(2, 3))
    views = [x.detach(), x.reshape(3, 2), x.T, x[0], x.broadcast_to((4, 2, 3)), x[:, 1:].T]
    copies = [x.clone(), x[[0, 1]], x + 0, dc.tensor(x), x.T.reshape(6), x[0][0]]
    with dc.no_grad():
        views.append(x.flatten())
    x.data += 1.0
    assert all(np.shares_memory(v.data, x.data) and v._version == 1 for v in views)
    assert not any(np.shares_memory(c.data, x.data) or c._version for c in copies)
    views[0].data *= 2.0  # a write through an alias counts for the original too
    assert x._version == 2


def test_rebinding_an_alias_does_not_invalidate_the_original() -> None:
    p = f64([1.0, 2.0])
    average = p.detach()
    y = (p * p).sum()
    average.data = 0.9 * average.data + 0.1  # a new array: p's storage is untouched
    assert (p._version, average._version) == (0, 1)
    y.backward()
    np.testing.assert_array_equal(p.grad, [2.0, 4.0])
    average.data += 1.0
    assert p._version == 0


def test_deepcopy_gives_an_independent_version() -> None:
    layer = nn.Linear(2, 1)
    clone = copy.deepcopy(layer)
    before = layer.weight._version, clone.weight._version  # not 0: initialising is a write
    clone.weight.data += 1.0
    assert (layer.weight._version, clone.weight._version) == (before[0], before[1] + 1)


def test_every_initialiser_bumps_the_version() -> None:
    x = f64(np.ones((2, 3)))
    inits = [
        nn.init.uniform_,
        nn.init.normal_,
        nn.init.zeros_,
        nn.init.ones_,
        nn.init.xavier_uniform_,
        nn.init.xavier_normal_,
        nn.init.kaiming_uniform_,
        nn.init.kaiming_normal_,
        lambda t: nn.init.constant_(t, 2.0),
    ]
    for k, init in enumerate(inits, start=1):
        init(x)
        assert x._version == k


def test_gradcheck_perturbations_bump_the_version_of_its_copies() -> None:
    seen = []

    def fn(a: dc.Tensor) -> dc.Tensor:
        seen.append(a._version)
        return a * a

    x = f64([3.0])
    dc.testing.gradcheck(fn, [x])
    assert seen == [0, 0, 1, 2]  # graph, output size, +eps, -eps
    assert x._version == 0  # the caller's tensor is never written (D97)


# ------------------------------------------------------------------ what makes a graph stale
@pytest.mark.parametrize(
    "make",
    [
        lambda ps: optim.SGD(ps, lr=0.1),
        lambda ps: optim.SGD(ps, lr=0.1, momentum=0.9, nesterov=True, weight_decay=0.1),
        lambda ps: optim.Adam(ps, lr=0.1),
        lambda ps: optim.AdamW(ps, lr=0.1),
    ],
    ids=["sgd", "sgd_momentum", "adam", "adamw"],
)
def test_every_optimizer_bumps_versions_through_a_weight_view(make) -> None:  # type: ignore[no-untyped-def]
    """Linear saves ``weight.T``, a view of the storage the optimizer writes to."""
    layer = nn.Linear(2, 1, bias=False)
    x = dc.tensor([[1.0, 1.0]], requires_grad=True)
    y = layer(x).sum()
    y.backward(retain_graph=True)
    make(list(layer.parameters())).step()
    x.grad = None
    with pytest.raises(RuntimeError, match=r"MatMul.*input 1.*modified"):
        y.backward()
    assert x.grad is None


@pytest.mark.parametrize("from_disk", [False, True], ids=["load_state_dict", "load"])
def test_loading_a_state_dict_between_forward_and_backward_is_rejected(from_disk, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """R3 end to end: loading writes through ``param.data[...]``, so it must report the write."""
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    other = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    x, target = dc.ones(5, 3), dc.tensor([0, 1, 0, 1, 1])
    loss = nn.CrossEntropyLoss()(model(x), target)
    if from_disk:
        other.save(tmp_path / "other.npz")
        model.load(tmp_path / "other.npz")
    else:
        model.load_state_dict(other.state_dict())
    with pytest.raises(RuntimeError, match=r"MatMul.*input 1.*modified"):
        loss.backward()
    assert all(p.grad is None for p in model.parameters())
    nn.CrossEntropyLoss()(model(x), target).backward()  # a fresh forward uses the loaded weights
    nn.CrossEntropyLoss()(other(x), target).backward()
    for p, q in zip(model.parameters(), other.parameters(), strict=True):
        np.testing.assert_array_equal(p.grad, q.grad)


def test_load_state_dict_bumps_only_what_it_writes() -> None:
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    before = {name: p._version for name, p in model.named_parameters()}
    model.load_state_dict({"1.bias": np.zeros(2, np.float32)}, strict=False)
    with pytest.raises(RuntimeError, match="size mismatch"):  # a rejected load writes nothing
        model.load_state_dict({"0.bias": np.zeros(3, np.float32)}, strict=False)
    after = {name: p._version for name, p in model.named_parameters()}
    assert after == before | {"1.bias": before["1.bias"] + 1}


def test_saved_output_is_tracked() -> None:
    x = f64([0.0, 1.0])
    y = x.exp()  # Exp saves its output
    y.data *= 2.0
    with pytest.raises(RuntimeError, match=r"Exp.*output.*modified"):
        y.sum().backward()
    s = x.std()  # Std saves its output with axes kept and returns a squeezed view of it
    s.data *= 2.0
    with pytest.raises(RuntimeError, match=r"Std.*output.*modified"):
        s.backward()


def test_saved_view_of_an_input_is_tracked() -> None:
    """conv2d without padding saves strided windows over x, not x itself."""
    x, w = f64(np.ones((1, 1, 3, 3))), f64(np.ones((1, 1, 2, 2)))
    y = dc.functional.conv2d(x, w).sum()
    x.data += 1.0
    with pytest.raises(RuntimeError, match=r"Conv2d.*input 0"):
        y.backward()


def test_unsaved_tensors_may_change() -> None:
    p, q = f64([1.0, 2.0]), f64([3.0, 4.0])
    y = (p + q).sum()  # Add saves only shapes
    p.data += 1.0
    y.backward()
    np.testing.assert_array_equal(p.grad, [1.0, 1.0])


def test_check_is_strict_about_saved_but_unread_operands() -> None:
    """Torch would allow this (the gradient 3 does not depend on p); D81 rejects it on purpose."""
    p = f64(2.0)
    y = p * 3.0
    p.data += 1.0
    with pytest.raises(RuntimeError, match="modified"):
        y.backward()


@pytest.mark.parametrize("stale_first", [True, False])
def test_stale_graph_is_rejected_before_any_change(stale_first: bool) -> None:
    p, q = f64(2.0), f64(3.0)
    stale, fresh = p * p, q * 4.0
    out = stale + fresh if stale_first else fresh + stale
    out.retain_grad()
    p.data += 1.0
    with pytest.raises(RuntimeError, match="modified"):
        out.backward()
    assert p.grad is None and q.grad is None and out.grad is None
    fresh.backward()  # its node was not freed
    assert q.grad == 4.0


def test_version_records_create_no_reference_cycle() -> None:
    import weakref

    x = f64([1.0])
    y = x.exp()
    ref = weakref.ref(y)
    del y
    assert ref() is None


# ------------------------------------------------------------------ raw ndarray operands
def test_ndarray_operand_is_snapshotted_when_recording() -> None:
    x, c = f64([1.0, 1.0]), np.array([2.0, 3.0])
    y = (x * c).sum()
    c[0] = 99.0
    y.backward()
    np.testing.assert_array_equal(x.grad, [2.0, 3.0])


def test_ndarray_operand_is_not_copied_without_a_graph() -> None:
    seen = []

    class Spy(Function):
        @staticmethod
        def forward(ctx: Context, a: np.ndarray, b: np.ndarray) -> np.ndarray:
            seen.append(b)
            return a + b

    x, c = f64([1.0]), np.array([2.0])
    with dc.no_grad():
        Spy.apply(x, c)
    Spy.apply(x.detach(), c)
    Spy.apply(x, c)
    assert [s is c for s in seen] == [True, True, False]


def test_gradient_used_as_an_operand_is_not_changed_by_backward() -> None:
    p, q = f64([1.0, 1.0]), f64([1.0, 1.0])
    p.grad = np.array([10.0, 10.0])
    ((p * 3.0).sum() + (q * p.grad).sum()).backward()
    np.testing.assert_array_equal(q.grad, [10.0, 10.0])
    np.testing.assert_array_equal(p.grad, [13.0, 13.0])


@pytest.mark.parametrize("swap", [False, True])
def test_gradient_used_as_upstream_gradient(swap: bool) -> None:
    p, q = f64([1.0, 1.0]), f64([1.0, 1.0])
    p.grad = np.array([1.0, 2.0])
    (q + p if swap else p + q).backward(p.grad)
    np.testing.assert_array_equal(q.grad, [1.0, 2.0])
    np.testing.assert_array_equal(p.grad, [2.0, 4.0])


# ------------------------------------------------------------------ REVIEW R2: owned gradients
@pytest.mark.parametrize("shape", [(), (1,), (2, 3)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_accumulated_gradient_stays_an_owned_writable_array(shape, dtype) -> None:  # type: ignore[no-untyped-def]
    p = dc.tensor(np.ones(shape, dtype), requires_grad=True)
    (p * 1.0).sum().backward()
    first = p.grad
    for _ in range(2):
        (p * 1.0).sum().backward()
    assert p.grad is first  # accumulated in place
    assert isinstance(p.grad, np.ndarray) and p.grad.shape == shape and p.grad.dtype == dtype
    assert p.grad.flags.writeable and p.grad.flags.owndata
    np.testing.assert_array_equal(p.grad, np.full(shape, 3.0))
    optim.SGD([p], lr=0.1).zero_grad(set_to_none=False)
    np.testing.assert_array_equal(p.grad, np.zeros(shape))


def test_accumulating_onto_a_user_assigned_gradient() -> None:
    p = f64(1.0)
    p.grad = np.float64(2.0)  # type: ignore[assignment]
    (p * 1.0).backward()
    assert isinstance(p.grad, np.ndarray) and p.grad == 3.0
    q = f64([1.0, 1.0])
    q.grad = np.broadcast_to(np.array(2.0), (2,))  # read-only
    (q * 1.0).sum().backward()
    np.testing.assert_array_equal(q.grad, [3.0, 3.0])
    assert q.grad.flags.writeable
