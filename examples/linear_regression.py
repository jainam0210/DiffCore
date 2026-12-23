"""Linear regression on y = 3*x1 - 2*x2 + 0.5 + noise, trained twice by full-batch gradient
descent (SPEC 4):

1. by hand: raw tensors ``w`` and ``b``, the MSE written with tensor ops, ``loss.backward()`` and
   a manual update of ``.data`` under ``no_grad``;
2. with the library: ``nn.Linear``, ``nn.MSELoss`` and ``optim.SGD``.

Acceptance: both learn parameters within 0.05 of the truth. The learning rate and step count
were set by checking the validation set only (a second draw with another seed): at LR = 0.1 and
100 steps its MSE sits at the noise floor (noise std 0.1, so MSE about 0.01). Writes
``linear_regression_loss.png`` and a run record to ``runs/linear_regression/<UTC timestamp>/``;
``--docs`` also copies the plot into ``docs/images/``.

Run: ``python examples/linear_regression.py [--seed 0] [--docs]``
"""

from __future__ import annotations

import argparse

import numpy as np
from _common import add_docs_flag, pyplot, run_dir, save_figure

import diffcore as dc
from diffcore import nn, optim, training
from diffcore.data import synthetic

TRUE_W, TRUE_B = (3.0, -2.0), 0.5
LR, STEPS = 0.1, 100
NOISE = 0.1
TOLERANCE = 0.05


def make_data(seed: int) -> dict[str, np.ndarray]:
    x, y = synthetic.make_regression(500, weights=TRUE_W, bias=TRUE_B, noise=NOISE, seed=seed)
    x_val, y_val = synthetic.make_regression(
        200, weights=TRUE_W, bias=TRUE_B, noise=NOISE, seed=seed + 1
    )
    return {"x": x, "y": y, "x_val": x_val, "y_val": y_val}


def train_by_hand(data: dict[str, np.ndarray], seed: int) -> tuple[np.ndarray, float, list]:
    """Gradient descent with raw tensor ops; returns ``(w, b, losses)``."""
    dc.manual_seed(seed)
    x, y = dc.tensor(data["x"]), dc.tensor(data["y"])
    w = dc.randn(2, 1, requires_grad=True)
    b = dc.zeros(1, requires_grad=True)
    losses = []
    for _ in range(STEPS):
        loss = ((x @ w + b - y) ** 2).mean()  # the graph: matmul, add, sub, pow, mean
        loss.backward()
        with dc.no_grad():  # D13: parameters change outside the graph
            w.data -= LR * w.grad
            b.data -= LR * b.grad
        w.grad = b.grad = None
        losses.append(loss.item())
    return w.data.ravel().copy(), float(b.data[0]), losses


def train_with_optimizer(data: dict[str, np.ndarray], seed: int) -> tuple[nn.Linear, list]:
    """The same descent with ``nn.Linear``, ``nn.MSELoss`` and ``optim.SGD``."""
    dc.manual_seed(seed)
    model = nn.Linear(2, 1)
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=LR)
    x, y = dc.tensor(data["x"]), dc.tensor(data["y"])
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses


def val_mse(w: np.ndarray, b: float, data: dict[str, np.ndarray]) -> float:
    pred = data["x_val"] @ w.reshape(-1, 1) + b
    return float(np.mean((pred - data["y_val"]) ** 2))


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    add_docs_flag(parser)
    args = parser.parse_args(argv)
    data = make_data(args.seed)

    w_hand, b_hand, loss_hand = train_by_hand(data, args.seed)
    model, loss_opt = train_with_optimizer(data, args.seed)
    w_opt, b_opt = model.weight.data.ravel().copy(), float(model.bias.data[0])

    results = {}
    for label, w, b in [("by hand", w_hand, b_hand), ("nn + optim", w_opt, b_opt)]:
        err = max(np.max(np.abs(w - TRUE_W)), abs(b - TRUE_B))
        ok = err <= TOLERANCE
        results[label] = {"w": w.tolist(), "b": b, "max_abs_error": float(err), "pass": ok}
        print(
            f"{label:>10}: w = [{w[0]:.4f}, {w[1]:.4f}], b = {b:.4f} "
            f"(truth [3, -2], 0.5; max error {err:.4f}: {'PASS' if ok else 'FAIL'} "
            f"at {TOLERANCE}); val MSE {val_mse(w, b, data):.5f}"
        )

    out = run_dir("linear_regression")
    plt = pyplot()
    if plt is not None:
        worst = max(r["max_abs_error"] for r in results.values())
        verdict = "recover" if worst <= TOLERANCE else "do not both recover"
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(loss_hand, label="raw tensor ops + manual update")
        ax.plot(loss_opt, "--", label="nn.Linear + optim.SGD")
        ax.axhline(NOISE**2, color="0.4", ls=":", label=f"noise variance ({NOISE**2:g})")
        ax.set(
            xlabel="step",
            ylabel="training MSE",
            yscale="log",
            title=f"Both training loops {verdict} the true weights and bias\n"
            f"(largest parameter error {worst:.3f})",
        )
        ax.legend()
        save_figure(fig, "linear_regression_loss.png", out, args.docs)

    history = training.History(train_loss=loss_opt)
    training.run_record(
        out / "record.json",
        model=model,
        hyperparameters={"lr": LR, "steps": STEPS, "batch": "full (500)", "optimizer": "SGD"},
        seed=args.seed,
        init_scheme="by hand: w ~ N(0, 1), b = 0; nn.Linear: torch default",
        history=history,
        extra={"results": results, "loss_by_hand": loss_hand},
    )
    print(f"run record: {out / 'record.json'}")
    return results


if __name__ == "__main__":
    main()
