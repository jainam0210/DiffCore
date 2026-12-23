"""Optimizer trajectories vs torch (D20, D27): identical start values and identical injected
gradients for 20 steps, compared after every step.

Four parameters of different shapes, one of them 0-d, sit in two param groups with different
learning rates. The third parameter gets ``grad=None`` on every third step, which both frameworks
must skip.
"""

import itertools

import numpy as np
import pytest

import diffcore as dc
from diffcore import optim
from diffcore.testing import FLOAT32_TOL, FLOAT64_FUSED_TOL, assert_close

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

STEPS = 20
SHAPES = [(3, 4), (4,), (2, 3, 2), ()]
# 20-step trajectories are fused multi-step computations: D27's looser float64 tolerance.
TOL = {np.float64: FLOAT64_FUSED_TOL, np.float32: FLOAT32_TOL}


def _sgd_cases() -> list[dict]:
    cases = []
    for mu, damp, wd, nest in itertools.product([0.0, 0.9], [0.0, 0.5], [0.0, 0.1], [False, True]):
        if nest and (mu == 0 or damp != 0):
            continue  # invalid in both frameworks
        cases.append({"momentum": mu, "dampening": damp, "weight_decay": wd, "nesterov": nest})
    return cases


def _adam_cases() -> list[dict]:
    return [
        {"weight_decay": wd, "betas": betas, "eps": eps}
        for wd, betas, eps in itertools.product(
            [0.0, 0.1], [(0.9, 0.999), (0.5, 0.9)], [1e-8, 1e-3]
        )
    ]


def _adamw_cases() -> list[dict]:
    return [
        {"weight_decay": wd, "betas": betas}
        for wd, betas in itertools.product([0.0, 0.01, 0.1], [(0.9, 0.999), (0.5, 0.9)])
    ]


CASES = (
    [("SGD", kw) for kw in _sgd_cases()]
    + [("Adam", kw) for kw in _adam_cases()]
    + [("AdamW", kw) for kw in _adamw_cases()]
)


def _run(name: str, kwargs: dict, dtype: type, lr: float = 0.05) -> None:
    rng = np.random.default_rng(0)
    starts = [np.asarray(rng.standard_normal(s), dtype) for s in SHAPES]
    grads = [[np.asarray(rng.standard_normal(s), dtype) for s in SHAPES] for _ in range(STEPS)]

    d_params = [dc.tensor(a, requires_grad=True) for a in starts]
    t_params = [torch.tensor(a, requires_grad=True) for a in starts]
    groups = lambda ps: [{"params": ps[:2]}, {"params": ps[2:], "lr": lr * 3}]  # noqa: E731
    d_opt = getattr(optim, name)(groups(d_params), lr=lr, **kwargs)
    t_opt = getattr(torch.optim, name)(groups(t_params), lr=lr, **kwargs)

    for step in range(STEPS):
        for i, (dp, tp) in enumerate(zip(d_params, t_params, strict=True)):
            if i == 2 and step % 3 == 2:
                dp.grad, tp.grad = None, None
            else:
                dp.grad = grads[step][i].copy()
                tp.grad = torch.from_numpy(grads[step][i].copy())
        d_opt.step()
        t_opt.step()
        for i, (dp, tp) in enumerate(zip(d_params, t_params, strict=True)):
            try:
                assert_close(dp, tp.detach(), **TOL[dtype])
            except AssertionError as exc:
                raise AssertionError(f"step {step + 1}, param {i}: {exc}") from None


@pytest.mark.parametrize(("name", "kwargs"), CASES, ids=[f"{n}-{kw}" for n, kw in CASES])
def test_trajectory_matches_torch(name: str, kwargs: dict, dtype: type) -> None:
    _run(name, kwargs, dtype)


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW"])
def test_default_hyperparameters_match_torch(name: str) -> None:
    kwargs = {"lr": 0.01} if name == "SGD" else {}
    d = getattr(optim, name)([dc.zeros(1, requires_grad=True)], **kwargs).param_groups[0]
    t = getattr(torch.optim, name)([torch.zeros(1, requires_grad=True)], **kwargs).param_groups[0]
    for key, value in d.items():
        if key != "params":
            assert t[key] == value, key


def test_momentum_state_matches_torch() -> None:
    rng = np.random.default_rng(1)
    start, grad = rng.standard_normal(5), rng.standard_normal(5)
    d = dc.tensor(start, requires_grad=True)
    t = torch.tensor(start, requires_grad=True)
    d_opt = optim.SGD([d], lr=0.1, momentum=0.9, dampening=0.3)
    t_opt = torch.optim.SGD([t], lr=0.1, momentum=0.9, dampening=0.3)
    for _ in range(3):
        d.grad, t.grad = grad.copy(), torch.from_numpy(grad.copy())
        d_opt.step()
        t_opt.step()
    assert_close(
        d_opt.state[0]["momentum_buffer"], t_opt.state[t]["momentum_buffer"], **TOL[np.float64]
    )


def test_adam_state_matches_torch() -> None:
    rng = np.random.default_rng(2)
    start = rng.standard_normal(5)
    d = dc.tensor(start, requires_grad=True)
    t = torch.tensor(start, requires_grad=True)
    d_opt, t_opt = optim.Adam([d], lr=0.1), torch.optim.Adam([t], lr=0.1)
    for _ in range(4):
        g = rng.standard_normal(5)
        d.grad, t.grad = g.copy(), torch.from_numpy(g.copy())
        d_opt.step()
        t_opt.step()
    st, tst = d_opt.state[0], t_opt.state[t]
    assert st["step"] == int(tst["step"]) == 4
    assert_close(st["exp_avg"], tst["exp_avg"], **TOL[np.float64])
    assert_close(st["exp_avg_sq"], tst["exp_avg_sq"], **TOL[np.float64])
