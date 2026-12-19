"""Learning-rate schedulers (D20): closed forms, torch's construction step and state_dict."""

import math

import numpy as np
import pytest

import diffcore as dc
from diffcore import optim
from diffcore.optim import lr_scheduler as sched


def _opt(lrs=(0.1,)) -> optim.SGD:
    groups = [{"params": [dc.zeros(1, requires_grad=True)], "lr": lr} for lr in lrs]
    return optim.SGD(groups, lr=lrs[0])


def _sequence(scheduler: sched.LRScheduler, n: int) -> list[list[float]]:
    out = [scheduler.get_last_lr()]
    for _ in range(n):
        scheduler.step()
        out.append(scheduler.get_last_lr())
    return out


def test_step_lr() -> None:
    seq = _sequence(sched.StepLR(_opt(), step_size=2, gamma=0.5), 5)
    expected = [0.1, 0.1, 0.05, 0.05, 0.025, 0.025]
    np.testing.assert_allclose([s[0] for s in seq], expected, rtol=1e-15)


def test_exponential_lr() -> None:
    seq = _sequence(sched.ExponentialLR(_opt(), gamma=0.9), 4)
    np.testing.assert_allclose([s[0] for s in seq], [0.1 * 0.9**e for e in range(5)], rtol=1e-15)


@pytest.mark.parametrize("eta_min", [0.0, 0.02])
def test_cosine_closed_form(eta_min: float) -> None:
    seq = _sequence(sched.CosineAnnealingLR(_opt(), T_max=4, eta_min=eta_min), 8)
    expected = [eta_min + (0.1 - eta_min) * (1 + math.cos(math.pi * e / 4)) / 2 for e in range(9)]
    np.testing.assert_allclose([s[0] for s in seq], expected, rtol=1e-15, atol=1e-18)
    assert seq[4][0] == pytest.approx(eta_min, abs=1e-17)  # minimum at T_max
    assert seq[8][0] == pytest.approx(0.1)  # periodic past T_max, like torch


def test_construction_sets_initial_lr_and_performs_first_step() -> None:
    opt = _opt((0.1, 0.4))
    s = sched.StepLR(opt, step_size=1, gamma=0.5)
    assert s.last_epoch == 0
    assert [g["initial_lr"] for g in opt.param_groups] == [0.1, 0.4]
    assert s.base_lrs == [0.1, 0.4]
    s.step()
    assert [g["lr"] for g in opt.param_groups] == [0.05, 0.2]
    assert s.get_last_lr() == [0.05, 0.2]


def test_get_last_lr_returns_a_copy() -> None:
    s = sched.ExponentialLR(_opt(), gamma=0.5)
    s.get_last_lr().append(1.0)
    assert s.get_last_lr() == [0.1]


def test_resume_with_last_epoch() -> None:
    opt = _opt()
    with pytest.raises(KeyError, match="initial_lr"):
        sched.StepLR(opt, step_size=2, last_epoch=3)
    opt.param_groups[0]["initial_lr"] = 0.1
    s = sched.StepLR(opt, step_size=2, gamma=0.5, last_epoch=3)
    assert s.last_epoch == 4 and s.get_last_lr() == [0.1 * 0.25]


def test_state_dict_round_trip() -> None:
    a = sched.CosineAnnealingLR(_opt(), T_max=10)
    for _ in range(3):
        a.step()
    sd = a.state_dict()
    assert "optimizer" not in sd and sd["last_epoch"] == 3
    b = sched.CosineAnnealingLR(_opt(), T_max=10)
    b.load_state_dict(sd)
    a.step()
    b.step()
    assert a.get_last_lr() == b.get_last_lr()
    sd["base_lrs"].append(5.0)  # the state is a copy
    assert len(a.base_lrs) == 1


def test_validation() -> None:
    with pytest.raises(ValueError, match="step_size"):
        sched.StepLR(_opt(), step_size=0)
    with pytest.raises(ValueError, match="T_max"):
        sched.CosineAnnealingLR(_opt(), T_max=0)
    with pytest.raises(TypeError, match="not an Optimizer"):
        sched.ExponentialLR(None, 0.9)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="LRScheduler must implement _lr_at"):
        sched.LRScheduler(_opt())


def test_scheduler_drives_optimizer_updates() -> None:
    p = dc.tensor([0.0], dtype=dc.float64, requires_grad=True)
    opt = optim.SGD([p], lr=1.0)
    s = sched.StepLR(opt, step_size=1, gamma=0.5)
    for _ in range(3):
        p.grad = np.array([1.0])
        opt.step()
        s.step()
    np.testing.assert_allclose(p.data, [-(1.0 + 0.5 + 0.25)])
