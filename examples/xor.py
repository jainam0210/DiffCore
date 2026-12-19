"""XOR: a linear model cannot separate the four points; one hidden layer with a nonlinearity
can (SPEC 4).

Both models train on the same 4 points with ``nn.BCEWithLogitsLoss`` and Adam, full batch:

* ``linear``: ``Linear(2, 1)``. Its decision boundary is a line, and no line puts (0,1), (1,0)
  on one side and (0,0), (1,1) on the other, so it can classify at most 3 of the 4 points.
* ``mlp``: ``Linear(2, 4) -> Tanh -> Linear(4, 1)``.

Acceptance: the MLP reaches 100% accuracy under the documented seed ``SEED = 0`` (asserted by
``tests/integration/test_examples.py``). XOR has only four points, so there is no held-out
split: the accuracy reported is on those four points. ``--seeds N`` additionally reports how
many of seeds 0..N-1 reach 100%, so the seed is not cherry-picked silently. Writes
``docs/images/xor_boundaries.png`` and a run record under ``runs/xor/``.

Run: ``python examples/xor.py [--seed 0] [--seeds 20]``
"""

from __future__ import annotations

import argparse

import numpy as np
from _common import grid_over, pyplot, run_dir, save_figure

import diffcore as dc
from diffcore import nn, optim, training
from diffcore.data import synthetic

SEED = 0
HIDDEN, LR, STEPS = 4, 0.05, 500


def build(kind: str) -> nn.Module:
    if kind == "linear":
        return nn.Linear(2, 1)
    return nn.Sequential(nn.Linear(2, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))


def train(kind: str, seed: int = SEED) -> tuple[nn.Module, list[float], float]:
    """Train ``'linear'`` or ``'mlp'`` on XOR; returns ``(model, losses, accuracy)``."""
    dc.manual_seed(seed)
    x_np, y_np = synthetic.make_xor()
    x, y = dc.tensor(x_np), dc.tensor(y_np.astype(np.float32).reshape(-1, 1))
    model = build(kind)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    with dc.no_grad():
        pred = (model(x).data > 0).ravel().astype(np.int64)
    return model, losses, float(np.mean(pred == y_np))


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--seeds", type=int, default=20, help="robustness check over 0..N-1")
    args = parser.parse_args(argv)

    runs = {kind: train(kind, args.seed) for kind in ("linear", "mlp")}
    x_np, y_np = synthetic.make_xor()
    spread = {}  # how far each model's probabilities move away from 0.5 on the 4 points
    for kind, (model, losses, acc) in runs.items():
        with dc.no_grad():
            spread[kind] = float(np.abs(dc.sigmoid(model(dc.tensor(x_np))).data - 0.5).max())
        print(
            f"{kind:>6}: final loss {losses[-1]:.4f}, accuracy {acc:.2f} on the 4 XOR points, "
            f"max |p - 0.5| = {spread[kind]:.1e}"
        )
    print(
        "The linear model ends at loss ln 2 = 0.6931 with p = 0.5 everywhere: its accuracy "
        "comes from the rounding of near-zero logits, not from a learned boundary."
    )
    mlp_ok = runs["mlp"][2] == 1.0
    print(f"MLP at seed {args.seed}: {'PASS' if mlp_ok else 'FAIL'} (100% required)")
    solved = [s for s in range(args.seeds) if train("mlp", s)[2] == 1.0]
    print(f"MLP reaches 100% for {len(solved)} of {args.seeds} seeds (0..{args.seeds - 1})")

    plt = pyplot()
    if plt is not None:
        xx, yy, flat = grid_over(x_np, margin=0.5)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        for ax, (kind, (model, _, acc)) in zip(axes, runs.items(), strict=True):
            with dc.no_grad():
                prob = dc.sigmoid(model(dc.tensor(flat))).data.reshape(xx.shape)
            ax.contourf(xx, yy, prob, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.6)
            ax.contour(xx, yy, prob, levels=[0.5], colors="k", linewidths=1.5)
            for cls, marker in [(0, "o"), (1, "s")]:
                pts = x_np[y_np == cls]
                ax.scatter(
                    pts[:, 0],
                    pts[:, 1],
                    marker=marker,
                    s=120,
                    edgecolor="k",
                    c="tab:blue" if cls == 0 else "tab:red",
                    label=f"label {cls}",
                )
            name = "Linear(2, 1)" if kind == "linear" else f"Linear-Tanh-Linear ({HIDDEN} hidden)"
            title = f"{name}: accuracy {acc:.2f}\nmax |p - 0.5| on the points = {spread[kind]:.0e}"
            ax.set(title=title, xlabel="x1", ylabel="x2")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
        save_figure(fig, "xor_boundaries.png")

    out = run_dir("xor")
    results = {
        kind: {"accuracy": acc, "final_loss": losses[-1]} for kind, (_, losses, acc) in runs.items()
    }
    results["seeds_solved"] = {"solved": solved, "of": args.seeds}
    training.run_record(
        out / "record.json",
        model=runs["mlp"][0],
        hyperparameters={"hidden": HIDDEN, "lr": LR, "steps": STEPS, "optimizer": "Adam"},
        seed=args.seed,
        init_scheme="torch default U(-1/sqrt(in), 1/sqrt(in))",
        history=training.History(train_loss=runs["mlp"][1]),
        extra=results,
    )
    print(f"run record: {out / 'record.json'}")
    return results


if __name__ == "__main__":
    main()
