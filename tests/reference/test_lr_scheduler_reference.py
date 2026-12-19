"""Scheduler lr sequences vs torch (D20). DiffCore uses the closed forms; torch's ``step()``
applies the recursive forms. They agree mathematically but round differently, so after up to 30
multiplications the float64 sequences are compared at D27's fused tolerance."""

import warnings

import numpy as np
import pytest

import diffcore as dc
from diffcore import optim
from diffcore.optim import lr_scheduler as dsched
from diffcore.testing import FLOAT64_FUSED_TOL

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

EPOCHS = 30
CASES = {
    "step": ("StepLR", {"step_size": 3, "gamma": 0.5}),
    "step_default_gamma": ("StepLR", {"step_size": 7}),
    "exponential": ("ExponentialLR", {"gamma": 0.9}),
    "cosine": ("CosineAnnealingLR", {"T_max": 10}),  # 30 epochs: past T_max, back up, down again
    "cosine_eta_min": ("CosineAnnealingLR", {"T_max": 7, "eta_min": 0.01}),
}


def _optimizers() -> tuple[optim.Optimizer, "torch.optim.Optimizer"]:
    d = [dc.zeros(2, requires_grad=True), dc.zeros(3, requires_grad=True)]
    t = [torch.zeros(2, requires_grad=True), torch.zeros(3, requires_grad=True)]
    groups = lambda ps: [{"params": ps[:1]}, {"params": ps[1:], "lr": 0.3}]  # noqa: E731
    return optim.SGD(groups(d), lr=0.1, momentum=0.9), torch.optim.SGD(
        groups(t), lr=0.1, momentum=0.9
    )


@pytest.mark.parametrize("case", sorted(CASES))
def test_lr_sequence_matches_torch(case: str) -> None:
    name, kwargs = CASES[case]
    d_opt, t_opt = _optimizers()
    d_sched = getattr(dsched, name)(d_opt, **kwargs)
    t_sched = getattr(torch.optim.lr_scheduler, name)(t_opt, **kwargs)
    d_seq, t_seq = [d_sched.get_last_lr()], [t_sched.get_last_lr()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch warns when step() order looks unusual
        for _ in range(EPOCHS):
            d_opt.step()
            t_opt.step()
            d_sched.step()
            t_sched.step()
            d_seq.append(d_sched.get_last_lr())
            t_seq.append(t_sched.get_last_lr())
    np.testing.assert_allclose(np.array(d_seq), np.array(t_seq), **FLOAT64_FUSED_TOL)
    assert [g["lr"] for g in d_opt.param_groups] == d_seq[-1]
    assert [g["initial_lr"] for g in d_opt.param_groups] == [
        g["initial_lr"] for g in t_opt.param_groups
    ]
    assert d_sched.last_epoch == t_sched.last_epoch == EPOCHS
