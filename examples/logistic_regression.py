"""Logistic regression on two Gaussian blobs: ``nn.Linear(2, 1)`` trained with
``nn.BCEWithLogitsLoss`` (SPEC 4).

Acceptance: more than 95% training accuracy. The learning rate and epoch count were checked on
the validation blobs (a second draw with another seed) only. Writes
``docs/images/logistic_regression_boundary.png`` (the learned boundary over the data and the
predicted probability) and a run record under ``runs/logistic_regression/``.

Run: ``python examples/logistic_regression.py [--seed 0]``
"""

from __future__ import annotations

import argparse

import numpy as np
from _common import grid_over, pyplot, run_dir, save_figure

import diffcore as dc
from diffcore import nn, optim, training
from diffcore.data import DataLoader, TensorDataset, synthetic

LR, EPOCHS, BATCH = 0.1, 20, 32


def make_data(seed: int) -> dict[str, np.ndarray]:
    x, y = synthetic.make_blobs(400, centers=2, std=1.0, seed=seed)
    x_val, y_val = synthetic.make_blobs(200, centers=2, std=1.0, seed=seed + 1)
    # BCE wants float targets shaped like the (N, 1) logits
    return {
        "x": x,
        "y": y.astype(np.float32).reshape(-1, 1),
        "x_val": x_val,
        "y_val": y_val.astype(np.float32).reshape(-1, 1),
    }


def binary_accuracy(logits: dc.Tensor, target: dc.Tensor) -> float:
    """Fraction of samples whose logit sign matches the 0/1 target (sigmoid > 0.5)."""
    return float(np.mean((logits.data > 0) == (target.data > 0.5)))


def train(data: dict[str, np.ndarray], seed: int) -> tuple[nn.Linear, training.History]:
    dc.manual_seed(seed)
    model = nn.Linear(2, 1)
    train_loader = DataLoader(
        TensorDataset(data["x"], data["y"]), batch_size=BATCH, shuffle=True, seed=seed
    )
    val_loader = DataLoader(TensorDataset(data["x_val"], data["y_val"]), batch_size=200)
    history = training.fit(
        model,
        train_loader,
        nn.BCEWithLogitsLoss(),
        optim.SGD(model.parameters(), lr=LR),
        epochs=EPOCHS,
        val_loader=val_loader,
        metrics=[binary_accuracy],
    )
    return model, history


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    data = make_data(args.seed)
    model, history = train(data, args.seed)

    with dc.no_grad():
        train_acc = binary_accuracy(model(dc.tensor(data["x"])), dc.tensor(data["y"]))
    val_acc = history.metrics["val_binary_accuracy"][-1]
    w, b = model.weight.data.ravel(), float(model.bias.data[0])
    ok = train_acc > 0.95
    print(f"weights [{w[0]:.4f}, {w[1]:.4f}], bias {b:.4f}")
    print(f"train accuracy {train_acc:.4f} ({'PASS' if ok else 'FAIL'}: > 0.95), val {val_acc:.4f}")

    plt = pyplot()
    if plt is not None:
        xx, yy, flat = grid_over(data["x"], margin=1.0)
        with dc.no_grad():
            prob = dc.sigmoid(model(dc.tensor(flat))).data.reshape(xx.shape)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        cs = ax.contourf(xx, yy, prob, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.6)
        ax.contour(xx, yy, prob, levels=[0.5], colors="k", linewidths=1.5)
        labels = data["y"].ravel()
        for cls, marker in [(0, "o"), (1, "s")]:
            pts = data["x"][labels == cls]
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                marker=marker,
                s=14,
                edgecolor="k",
                lw=0.4,
                label=f"class {cls}",
            )
        fig.colorbar(cs, ax=ax, label="P(class 1)")
        ax.set(xlabel="x1", ylabel="x2", title=f"Logistic regression (train acc {train_acc:.3f})")
        ax.legend(loc="upper left")
        save_figure(fig, "logistic_regression_boundary.png")

    out = run_dir("logistic_regression")
    results = {"train_accuracy": train_acc, "val_accuracy": val_acc, "pass": ok}
    training.run_record(
        out / "record.json",
        model=model,
        hyperparameters={"lr": LR, "epochs": EPOCHS, "batch_size": BATCH, "optimizer": "SGD"},
        seed=args.seed,
        init_scheme="torch default U(-1/sqrt(in), 1/sqrt(in))",
        history=history,
        extra=results,
    )
    print(f"run record: {out / 'record.json'}")
    return results


if __name__ == "__main__":
    main()
