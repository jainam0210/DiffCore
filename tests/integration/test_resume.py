"""SPEC 3.5: optimizer state_dict save/load allows exact resumption. Train 10 steps, save the
model and optimizer to disk, load both into freshly built objects, train 10 more. The result
must be bitwise equal, in float64, to 20 uninterrupted steps (parameters and optimizer state).
The scheduler's state rides along in memory (D20 gives it a state_dict; D24 files hold module
and optimizer state only)."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn, optim

STEPS = 10
RNG = np.random.default_rng(0)
BATCHES = [(RNG.standard_normal((8, 4)), RNG.standard_normal((8, 2))) for _ in range(2 * STEPS)]

OPTIMIZERS: dict[str, Callable[[list], optim.Optimizer]] = {
    "sgd_nesterov_wd": lambda groups: optim.SGD(
        groups, lr=0.05, momentum=0.9, nesterov=True, weight_decay=0.01
    ),
    "sgd_dampening": lambda groups: optim.SGD(groups, lr=0.05, momentum=0.8, dampening=0.3),
    "adam_wd": lambda groups: optim.Adam(groups, lr=0.01, weight_decay=0.1),
    "adamw": lambda groups: optim.AdamW(groups, lr=0.01, betas=(0.8, 0.99)),
}


def build(make_opt, seed: int = 0) -> tuple[nn.Module, optim.Optimizer, optim.StepLR]:
    dc.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
    for mod in model.modules():  # float64 copies of every parameter
        for name, p in list(mod._parameters.items()):
            setattr(mod, name, nn.Parameter(p.data.astype(np.float64)))
    ps = list(model.parameters())
    opt = make_opt([{"params": ps[:2]}, {"params": ps[2:], "lr": 0.02}])
    return model, opt, optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.5)


def train(model, opt, sched, batches) -> None:
    for x, y in batches:
        opt.zero_grad()
        loss = ((model(dc.tensor(x)) - dc.tensor(y)) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_resume_is_bitwise_identical(name: str, tmp_path: Path) -> None:
    make = OPTIMIZERS[name]
    straight = build(make)
    train(*straight, BATCHES)

    first = build(make)
    train(*first, BATCHES[:STEPS])
    first[0].save(tmp_path / "model.npz")
    dc.save(first[1].state_dict(), tmp_path / "optim.npz", kind="optimizer")
    sched_state = first[2].state_dict()
    del first

    # A different init: everything must come from the checkpoint.
    model, opt, sched = build(make, seed=123)
    initial = build(make)[0].state_dict()
    assert all(not np.array_equal(v, initial[k]) for k, v in model.state_dict().items())
    model.load(tmp_path / "model.npz")
    opt.load_state_dict(dc.load(tmp_path / "optim.npz"))
    sched.load_state_dict(sched_state)
    train(model, opt, sched, BATCHES[STEPS:])

    ref_model, ref_opt, ref_sched = straight
    for (k, a), (_, b) in zip(
        model.state_dict().items(), ref_model.state_dict().items(), strict=True
    ):
        assert a.dtype == np.float64
        assert np.array_equal(a, b), f"parameter {k} differs after resuming"
    assert opt.state.keys() == ref_opt.state.keys()
    for idx, entries in ref_opt.state.items():
        for key, value in entries.items():
            got = opt.state[idx][key]
            assert np.array_equal(got, value), f"optimizer state {idx}.{key} differs"
    assert [g["lr"] for g in opt.param_groups] == [g["lr"] for g in ref_opt.param_groups]
    assert sched.get_last_lr() == ref_sched.get_last_lr()


def test_resume_without_optimizer_state_differs(tmp_path: Path) -> None:
    """Control: reloading only the model (fresh optimizer state) must not match, which shows the
    bitwise test above actually depends on the optimizer checkpoint."""
    make = OPTIMIZERS["adam_wd"]
    straight = build(make)
    train(*straight, BATCHES)
    first = build(make)
    train(*first, BATCHES[:STEPS])
    first[0].save(tmp_path / "model.npz")
    model, opt, sched = build(make, seed=123)
    model.load(tmp_path / "model.npz")
    sched.load_state_dict(first[2].state_dict())
    train(model, opt, sched, BATCHES[STEPS:])
    a = model.state_dict()["0.weight"]
    assert not np.array_equal(a, straight[0].state_dict()["0.weight"])
