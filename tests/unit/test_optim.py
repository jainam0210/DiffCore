"""Optimizers (D20): construction, hand-computed updates, zero_grad and state_dict."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn, optim


def _p(values) -> dc.Tensor:
    return dc.tensor(np.asarray(values, dtype=np.float64), requires_grad=True)


# ------------------------------------------------------------------ construction
def test_groups_get_defaults_and_overrides() -> None:
    a, b = _p([1.0]), _p([2.0])
    opt = optim.SGD([{"params": [a]}, {"params": b, "lr": 0.5}], lr=0.1, momentum=0.9)
    assert [g["lr"] for g in opt.param_groups] == [0.1, 0.5]
    assert all(g["momentum"] == 0.9 for g in opt.param_groups)
    assert opt.param_groups[1]["params"] == [b]
    assert opt.defaults["lr"] == 0.1


def test_accepts_generators() -> None:
    model = nn.Linear(2, 2)
    opt = optim.Adam(model.parameters())
    assert len(opt.param_groups[0]["params"]) == 2


@pytest.mark.parametrize(
    ("params", "exc", "match"),
    [
        ([], ValueError, "empty parameter list"),
        (None, TypeError, "not iterable"),
        ([np.ones(2)], TypeError, "only optimize Tensors"),
        ([dc.ones(2, requires_grad=True) * 2], ValueError, "non-leaf"),
        ([dc.tensor([1, 2])], TypeError, "floating"),
    ],
)
def test_invalid_params(params, exc, match: str) -> None:
    with pytest.raises(exc, match=match):
        optim.SGD(params, lr=0.1)


def test_single_tensor_and_duplicates_rejected() -> None:
    p = _p([1.0])
    with pytest.raises(TypeError, match="single Tensor"):
        optim.SGD(p, lr=0.1)
    with pytest.raises(ValueError, match="more than one parameter group"):
        optim.SGD([{"params": [p]}, {"params": [p]}], lr=0.1)
    with pytest.raises(ValueError, match="more than one parameter group"):
        optim.SGD([p, p], lr=0.1)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda p: optim.SGD(p, lr=-1.0), "learning rate"),
        (lambda p: optim.SGD(p, lr=0.1, momentum=-0.1), "momentum"),
        (lambda p: optim.SGD(p, lr=0.1, weight_decay=-1.0), "weight_decay"),
        (lambda p: optim.SGD(p, lr=0.1, nesterov=True), "Nesterov"),
        (lambda p: optim.SGD(p, lr=0.1, momentum=0.9, dampening=0.1, nesterov=True), "Nesterov"),
        (lambda p: optim.Adam(p, lr=-1.0), "learning rate"),
        (lambda p: optim.Adam(p, eps=-1.0), "epsilon"),
        (lambda p: optim.Adam(p, betas=(1.0, 0.9)), "beta parameter at index 0"),
        (lambda p: optim.AdamW(p, betas=(0.9, -0.1)), "beta parameter at index 1"),
        (lambda p: optim.AdamW(p, weight_decay=-0.1), "weight_decay"),
    ],
)
def test_invalid_hyperparameters(make, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make([_p([1.0])])


def test_base_step_is_abstract() -> None:
    with pytest.raises(NotImplementedError, match="Optimizer must implement step"):
        optim.Optimizer([_p([1.0])], {}).step()


# ------------------------------------------------------------------ zero_grad and skipping
def test_zero_grad_both_modes() -> None:
    a, b = _p([1.0, 2.0]), _p([3.0])
    opt = optim.SGD([a, b], lr=0.1)
    a.grad = np.array([5.0, 6.0])
    grad = a.grad
    opt.zero_grad(set_to_none=False)
    assert a.grad is grad and np.all(a.grad == 0) and b.grad is None
    opt.zero_grad()
    assert a.grad is None


@pytest.mark.parametrize(
    "make",
    [
        lambda ps: optim.SGD(ps, lr=0.1, momentum=0.9),
        lambda ps: optim.Adam(ps),
        lambda ps: optim.AdamW(ps),
    ],
)
def test_params_without_grad_are_skipped(make) -> None:
    a, b = _p([1.0]), _p([2.0])
    opt = make([a, b])
    a.grad = np.array([1.0])
    opt.step()
    assert b.data[0] == 2.0 and 1 not in opt.state
    assert a.data[0] != 1.0


def test_step_builds_no_graph_and_keeps_identity() -> None:
    p = _p([1.0, 2.0])
    data = p.data
    p.grad = np.ones(2)
    optim.Adam([p]).step()
    assert p.data is data and p.is_leaf


# ------------------------------------------------------------------ hand-computed updates
def test_sgd_plain_and_weight_decay() -> None:
    p = _p([1.0, -2.0])
    p.grad = np.array([0.5, 0.5])
    optim.SGD([p], lr=0.1, weight_decay=0.2).step()
    # g = 0.5 + 0.2 * p
    np.testing.assert_allclose(p.data, [1.0 - 0.1 * 0.7, -2.0 - 0.1 * 0.1])


def test_sgd_momentum_dampening_and_nesterov() -> None:
    g1, g2 = np.array([1.0]), np.array([3.0])
    # plain momentum with dampening: buf1 = g1 (no dampening on the first step)
    p = _p([0.0])
    opt = optim.SGD([p], lr=0.1, momentum=0.9, dampening=0.5)
    p.grad = g1
    opt.step()
    np.testing.assert_allclose(p.data, [-0.1])
    p.grad = g2
    opt.step()
    buf2 = 0.9 * 1.0 + 0.5 * 3.0
    np.testing.assert_allclose(p.data, [-0.1 - 0.1 * buf2])
    np.testing.assert_allclose(opt.state[0]["momentum_buffer"], [buf2])
    # nesterov: step uses g + mu * buf
    q = _p([0.0])
    opt = optim.SGD([q], lr=0.1, momentum=0.9, nesterov=True)
    q.grad = g1
    opt.step()
    np.testing.assert_allclose(q.data, [-0.1 * (1.0 + 0.9 * 1.0)])
    q.grad = g2
    opt.step()
    buf2 = 0.9 * 1.0 + 3.0
    np.testing.assert_allclose(q.data, [-0.19 - 0.1 * (3.0 + 0.9 * buf2)])


def test_sgd_momentum_buffer_does_not_alias_grad() -> None:
    p = _p([0.0])
    opt = optim.SGD([p], lr=0.1, momentum=0.9)
    p.grad = np.array([1.0])
    opt.step()
    opt.state[0]["momentum_buffer"][0] = 99.0
    assert p.grad[0] == 1.0


def _adam_reference(p0, grads, lr, b1, b2, eps, wd, decoupled):
    p, m, v = np.array(p0, dtype=float), 0.0, 0.0
    for t, g in enumerate(grads, start=1):
        if decoupled:
            p = p * (1 - lr * wd)
        else:
            g = g + wd * p
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
    return p


@pytest.mark.parametrize("decoupled", [False, True])
def test_adam_and_adamw_follow_d20_equations(decoupled: bool) -> None:
    grads = [np.array([0.3, -1.2]), np.array([0.5, 0.4]), np.array([-2.0, 0.1])]
    p = _p([1.0, -0.5])
    cls = optim.AdamW if decoupled else optim.Adam
    opt = cls([p], lr=0.01, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.1)
    for g in grads:
        p.grad = g.copy()
        opt.step()
    expected = _adam_reference([1.0, -0.5], grads, 0.01, 0.8, 0.95, 1e-6, 0.1, decoupled)
    np.testing.assert_allclose(p.data, expected, rtol=1e-12)
    assert opt.state[0]["step"] == 3


def test_adam_first_step_is_lr_times_sign() -> None:
    # m_hat = g and v_hat = g**2 at t=1, so the first step is lr * g / (|g| + eps).
    p = _p([0.0, 0.0])
    p.grad = np.array([4.0, -0.25])
    optim.Adam([p], lr=0.1, eps=0.0).step()
    np.testing.assert_allclose(p.data, [-0.1, 0.1], rtol=1e-14)


def test_adam_weight_decay_differs_from_adamw() -> None:
    results = []
    for cls in (optim.Adam, optim.AdamW):
        p = _p([2.0, -3.0])
        opt = cls([p], lr=0.1, weight_decay=0.5)
        for _ in range(5):
            p.grad = np.array([0.1, 0.1])
            opt.step()
        results.append(p.data.copy())
    assert not np.allclose(results[0], results[1])


def test_adamw_decay_is_applied_even_when_adam_moments_cancel() -> None:
    # With lr*wd = 0.05, decoupled decay alone shrinks p by 5% before the Adam step.
    p = _p([10.0])
    p.grad = np.array([1.0])
    optim.AdamW([p], lr=0.1, weight_decay=0.5, eps=0.0).step()
    np.testing.assert_allclose(p.data, [10.0 * 0.95 - 0.1])


def test_float32_updates_stay_float32() -> None:
    p = dc.tensor([1.0, 2.0], requires_grad=True)
    for opt in (optim.SGD([p], lr=0.1, momentum=0.9), optim.Adam([p]), optim.AdamW([p])):
        p.grad = np.ones(2, dtype=np.float32)
        opt.step()
        assert p.dtype == np.float32
        arrays = [v for s in opt.state.values() for v in s.values() if isinstance(v, np.ndarray)]
        assert all(a.dtype == np.float32 for a in arrays)


# ------------------------------------------------------------------ state_dict
def _trained(make):
    a, b = _p([1.0, 2.0]), _p([[3.0]])
    opt = make([{"params": [a]}, {"params": [b], "lr": 0.02}])
    for _ in range(3):
        a.grad, b.grad = np.array([0.1, -0.2]), np.array([[0.3]])
        opt.step()
    return opt


def test_state_dict_structure() -> None:
    sd = _trained(lambda g: optim.Adam(g, lr=0.01)).state_dict()
    assert set(sd) == {"state", "param_groups"}
    assert sorted(sd["state"]) == [0, 1]
    entry = sd["state"][1]
    assert set(entry) == {"step", "exp_avg", "exp_avg_sq"}
    assert entry["step"].dtype == np.int64 and entry["step"] == 3
    assert all(isinstance(v, np.ndarray) for v in entry.values())
    assert sd["param_groups"][0]["params"] == [0]
    assert sd["param_groups"][1]["params"] == [1]
    assert sd["param_groups"][1]["lr"] == 0.02
    assert sd["param_groups"][0]["betas"] == (0.9, 0.999)


def test_state_dict_is_a_copy() -> None:
    opt = _trained(lambda g: optim.SGD(g, lr=0.1, momentum=0.9))
    sd = opt.state_dict()
    sd["state"][0]["momentum_buffer"][...] = 123.0
    sd["param_groups"][0]["lr"] = 9.0
    assert not np.any(opt.state[0]["momentum_buffer"] == 123.0)
    assert opt.param_groups[0]["lr"] == 0.1


@pytest.mark.parametrize(
    "make",
    [
        lambda g: optim.SGD(g, lr=0.1, momentum=0.9, nesterov=True, weight_decay=0.01),
        lambda g: optim.Adam(g, lr=0.01, weight_decay=0.1),
        lambda g: optim.AdamW(g, lr=0.01),
    ],
)
def test_state_dict_round_trip_continues_identically(make) -> None:
    src = _trained(make)
    sd = src.state_dict()
    dst = make(
        [
            {"params": [_p(src.param_groups[0]["params"][0].data)]},
            {"params": [_p(src.param_groups[1]["params"][0].data)], "lr": 0.5},
        ]
    )
    dst.load_state_dict(sd)
    assert dst.param_groups[1]["lr"] == 0.02  # restored from the checkpoint
    sd["state"][0][next(iter(sd["state"][0]))][...] = 77.0  # loading copied the arrays
    for opt in (src, dst):
        for p in opt._indexed():
            p[2].grad = np.full(p[2].shape, 0.4)
        opt.step()
    for (_, _, a), (_, _, b) in zip(src._indexed(), dst._indexed(), strict=True):
        np.testing.assert_array_equal(a.data, b.data)


def test_load_restores_python_types_from_arrays() -> None:
    src = _trained(lambda g: optim.Adam(g, lr=0.01))
    sd = src.state_dict()
    for g in sd["param_groups"]:  # what a file round trip produces
        for k, v in list(g.items()):
            g[k] = np.asarray(v)
    sd["state"] = {str(k): v for k, v in sd["state"].items()}
    dst = _trained(lambda g: optim.Adam(g, lr=0.5))
    dst.load_state_dict(sd)
    g0 = dst.param_groups[0]
    assert g0["betas"] == (0.9, 0.999) and type(g0["betas"]) is tuple
    assert type(g0["lr"]) is float and g0["lr"] == 0.01
    assert type(dst.state[0]["step"]) is int and dst.state[0]["step"] == 3


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda sd: sd["param_groups"].pop(), "parameter groups"),
        (lambda sd: sd["param_groups"][0].update(params=[0, 5]), "group 0 has 2 parameters"),
        (lambda sd: sd["state"][0].update(exp_avg=np.zeros(3)), "shape"),
        (lambda sd: sd["state"][0].update(exp_avg=np.zeros(2, np.float32)), "dtype"),
        (lambda sd: sd["state"].update({7: {"step": np.array(1)}}), "unknown parameter index"),
        (lambda sd: sd.pop("state"), "'state' and 'param_groups'"),
    ],
)
def test_load_state_dict_errors_change_nothing(mutate, match: str) -> None:
    opt = _trained(lambda g: optim.Adam(g, lr=0.01))
    before = opt.state_dict()
    sd = opt.state_dict()
    mutate(sd)
    with pytest.raises(ValueError, match=match):
        opt.load_state_dict(sd)
    after = opt.state_dict()
    np.testing.assert_array_equal(after["state"][0]["exp_avg"], before["state"][0]["exp_avg"])
    assert after["param_groups"] == before["param_groups"]
