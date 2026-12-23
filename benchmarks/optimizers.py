"""Optimizer convergence (SPEC 6.4): SGD, SGD with momentum, Adam and AdamW on three
problems, each optimizer starting from the identical initial parameters.

Problems (float64, full batch, deterministic):

* ``quadratic``: ``f(w) = 0.5 * sum(d_i * (w_i - t_i)**2)`` in 10 dimensions with curvatures
  ``d`` log-spaced from 1 to 100 (condition number 100); minimum 0. Threshold ``1e-4``.
* ``linear_regression``: ``nn.Linear(2, 1)`` with MSE on ``synthetic.make_regression(200)``.
  Threshold: 1.05 times the least-squares optimum (computed with ``np.linalg.lstsq``).
* ``xor_mlp``: ``Linear(2, 4) -> Tanh -> Linear(4, 1)`` with BCE-with-logits on the 4 XOR points
  (the ``examples/xor.py`` model). Threshold ``0.05``.

Learning rates are fixed per problem and optimizer in ``LR`` (common textbook settings, not
tuned per optimizer; SGD's quadratic rate stays below the stability limit ``2 / 100``).
Reported per run: the full loss curve, the first step whose loss is below the threshold (null
if never), the final loss and the wall time of all steps. ``loss_curve[k]`` is the loss after ``k``
updates: entry 0 is the initial loss, and entry ``steps`` is the loss of the final model,
evaluated once after the timer stops. The threshold search covers all ``steps + 1`` entries.

Run: ``python benchmarks/optimizers.py [--quick] [--threads 1|default|both]``
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from _bench import main

import diffcore as dc
from diffcore import nn, optim
from diffcore.data import synthetic

OPTIMIZERS: dict[str, Callable[..., optim.Optimizer]] = {
    "SGD": lambda p, lr: optim.SGD(p, lr=lr),
    "SGD+momentum": lambda p, lr: optim.SGD(p, lr=lr, momentum=0.9),
    "Adam": lambda p, lr: optim.Adam(p, lr=lr),
    "AdamW": lambda p, lr: optim.AdamW(p, lr=lr, weight_decay=1e-2),
}
LR = {
    "quadratic": {"SGD": 0.015, "SGD+momentum": 0.01, "Adam": 0.05, "AdamW": 0.05},
    "linear_regression": {"SGD": 0.1, "SGD+momentum": 0.05, "Adam": 0.05, "AdamW": 0.05},
    "xor_mlp": {"SGD": 0.5, "SGD+momentum": 0.1, "Adam": 0.05, "AdamW": 0.05},
}
STEPS = {"quadratic": 300, "linear_regression": 300, "xor_mlp": 1000}
CURVE_CONVENTION = "loss_curve[k] is the loss after k updates; loss_curve[0] is the initial loss"
QUICK_STEPS = {"quadratic": 50, "linear_regression": 50, "xor_mlp": 100}


class Quadratic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        rng = np.random.default_rng(0)
        self.w = nn.Parameter(rng.standard_normal(10))
        self.curvature = np.logspace(0, 2, 10)
        self.target = rng.standard_normal(10)

    def forward(self) -> dc.Tensor:
        return 0.5 * (self.curvature * (self.w - self.target) ** 2).sum()


def problem(name: str) -> tuple[nn.Module, Callable[[nn.Module], dc.Tensor], float]:
    """A freshly initialised model (seed 0, float64), its loss closure and the threshold."""
    dc.manual_seed(0)
    if name == "quadratic":
        return Quadratic(), lambda m: m(), 1e-4
    if name == "linear_regression":
        x, y = synthetic.make_regression(200, seed=0)
        x, y = x.astype(np.float64), y.astype(np.float64)
        design = np.hstack([x, np.ones((len(x), 1))])
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        optimum = float(np.mean((design @ coef - y) ** 2))
        model = _float64(nn.Linear(2, 1))
        xt, yt = dc.tensor(x), dc.tensor(y)
        return model, lambda m: nn.MSELoss()(m(xt), yt), 1.05 * optimum
    if name == "xor_mlp":
        x, y = synthetic.make_xor()
        xt = dc.tensor(x.astype(np.float64))
        yt = dc.tensor(y.astype(np.float64).reshape(-1, 1))
        model = _float64(nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1)))
        return model, lambda m: nn.BCEWithLogitsLoss()(m(xt), yt), 0.05
    raise ValueError(name)


def _float64(model: nn.Module) -> nn.Module:
    """Replace every parameter by a float64 copy (``load_state_dict`` never casts, D49)."""
    for module in model.modules():
        for name, param in list(module._parameters.items()):
            setattr(module, name, nn.Parameter(param.data.astype(np.float64)))
    return model


def train(name: str, opt_name: str, steps: int) -> dict[str, Any]:
    model, loss_fn, threshold = problem(name)  # identical start for every optimizer
    initial = {k: v.copy() for k, v in model.state_dict().items()}
    optimizer = OPTIMIZERS[opt_name](model.parameters(), LR[name][opt_name])
    losses = []  # losses[k]: the loss after k updates
    start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_fn(model)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    elapsed = time.perf_counter() - start
    with dc.no_grad():  # the loop only saw the loss before each update: add the final model's
        losses.append(loss_fn(model).item())
    hit = next((i for i, v in enumerate(losses) if v < threshold), None)
    return {
        "lr": LR[name][opt_name],
        "threshold": threshold,
        "steps": steps,
        "steps_to_threshold": hit,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "runtime_s": elapsed,
        "loss_curve": losses,
        "initial_parameters": initial,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    steps = QUICK_STEPS if args.quick else STEPS
    results: dict[str, Any] = {
        "dtype": "float64",
        "loss_curve_convention": CURVE_CONVENTION,
        "problems": {},
    }
    for name in STEPS:
        results["problems"][name] = {}
        starts = []
        for opt_name in OPTIMIZERS:
            row = train(name, opt_name, steps[name])
            starts.append(row.pop("initial_parameters"))
            results["problems"][name][opt_name] = row
            print(
                f"{name:>17} {opt_name:>12}: final loss {row['final_loss']:.3e}, steps to "
                f"{row['threshold']:.3g}: {row['steps_to_threshold']}, {row['runtime_s']:.3f}s",
                flush=True,
            )
        same = all(
            np.array_equal(starts[0][k], s[k]) for s in starts[1:] for k in starts[0]
        )  # every optimizer must start from the same parameters
        if not same:
            raise RuntimeError(f"{name}: optimizers did not start from identical parameters")
        results["problems"][name]["identical_start"] = same
    return results


if __name__ == "__main__":
    main("optimizers", __doc__.splitlines()[0], run)
