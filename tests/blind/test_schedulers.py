"""CPU reference cases for the learning-rate scheduler API."""

import numpy as np
import pytest

from diffcore import nn, optim

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference

SCHEDULES = [
    ("StepLR", {"step_size": 3, "gamma": 0.4}),
    ("ExponentialLR", {"gamma": 0.8}),
    ("CosineAnnealingLR", {"T_max": 4, "eta_min": 0.005}),
]


@pytest.mark.parametrize(("name", "kwargs"), SCHEDULES, ids=[name for name, _ in SCHEDULES])
def test_schedule_and_resume(name, kwargs):
    """D20, D27: match torch at initialization, step boundaries, and after a saved epoch."""
    initial_rates = [0.06, 0.18]

    def make_pair():
        values = [np.array([1.0]), np.array([-1.0, 2.0])]
        params = [nn.Parameter(value.copy()) for value in values]
        torch_params = [torch.nn.Parameter(torch.tensor(value, device="cpu")) for value in values]
        groups = [{"params": [p], "lr": lr} for p, lr in zip(params, initial_rates, strict=True)]
        torch_groups = [
            {"params": [p], "lr": lr} for p, lr in zip(torch_params, initial_rates, strict=True)
        ]
        optimizer = optim.SGD(groups, lr=0.2)
        reference_optimizer = torch.optim.SGD(torch_groups, lr=0.2)
        scheduler = getattr(optim.lr_scheduler, name)(optimizer, **kwargs)
        reference = getattr(torch.optim.lr_scheduler, name)(reference_optimizer, **kwargs)
        return optimizer, scheduler, reference_optimizer, reference

    def check(opt, scheduler, torch_opt, reference):
        lrs = [group["lr"] for group in opt.param_groups]
        ref_lrs = [group["lr"] for group in torch_opt.param_groups]
        np.testing.assert_allclose(lrs, ref_lrs, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            scheduler.get_last_lr(), reference.get_last_lr(), rtol=1e-10, atol=1e-12
        )
        assert list(scheduler.get_last_lr()) == lrs

    opt, schedule, torch_opt, reference = make_pair()
    check(opt, schedule, torch_opt, reference)
    for epoch in range(1, 12):
        opt.step()
        torch_opt.step()
        schedule.step()
        reference.step()
        check(opt, schedule, torch_opt, reference)
        if epoch == 5:
            new_opt, new_schedule, new_torch_opt, new_reference = make_pair()
            new_opt.load_state_dict(opt.state_dict())
            new_torch_opt.load_state_dict(torch_opt.state_dict())
            new_schedule.load_state_dict(schedule.state_dict())
            new_reference.load_state_dict(reference.state_dict())
            opt, schedule, torch_opt, reference = (
                new_opt,
                new_schedule,
                new_torch_opt,
                new_reference,
            )
            check(opt, schedule, torch_opt, reference)
