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
``xor_boundaries.png`` and a run record to ``runs/xor/<UTC timestamp>/``; ``--docs`` also copies
the plot into ``docs/images/``.

Run: ``python examples/xor.py [--seed 0] [--seeds 20] [--docs]``
"""

from __future__ import annotations

import argparse

import numpy as np
from _common import (
    BINARY_COLORS,
    add_docs_flag,
    grid_over,
    probability_colorbar,
    pyplot,
    run_dir,
    save_figure,
    scatter_labels,
    shade_probability,
    style_plane,
)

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
    """Train ``'linear'`` or ``'mlp'`` on XOR; returns ``(model, losses, accuracy)``. ``losses[k]``
    is the loss after ``k`` updates, so ``losses[0]`` is the initial loss and ``losses[-1]``
    belongs to the returned model, as ``accuracy`` does."""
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
    with dc.no_grad():  # one forward of the final model gives both its loss and its accuracy
        logits = model(x)
        losses.append(criterion(logits, y).item())
    pred = (logits.data > 0).ravel().astype(np.int64)
    return model, losses, float(np.mean(pred == y_np))


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--seeds", type=int, default=20, help="robustness check over 0..N-1")
    add_docs_flag(parser)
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

    out = run_dir("xor")
    plt = pyplot()
    if plt is not None:
        xx, yy, flat = grid_over(x_np, margin=0.5)
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), layout="constrained")
        for ax, (kind, (model, _, acc)) in zip(axes, runs.items(), strict=True):
            with dc.no_grad():
                prob = dc.sigmoid(model(dc.tensor(flat))).data.reshape(xx.shape)
            shading = shade_probability(ax, xx, yy, prob)
            if np.abs(prob - 0.5).max() < 1e-3:  # flat: a 0.5 contour would only trace rounding
                takeaway = "p = 0.5 everywhere: no boundary learned"
            else:
                ax.contour(xx, yy, prob, levels=[0.5], colors="k", linewidths=1.5)
                takeaway = f"the learned boundary classifies {round(4 * acc)} of 4 points"
            scatter_labels(ax, x_np, y_np, BINARY_COLORS, size=120)
            style_plane(ax, tick_step=0.5)
            name = "Linear(2, 1)" if kind == "linear" else f"Linear-Tanh-Linear ({HIDDEN} hidden)"
            ax.set_title(f"{name}\n{takeaway}")
        probability_colorbar(fig, shading, list(axes))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=2)
        if mlp_ok and runs["linear"][2] < 1.0:
            fig.suptitle(
                "XOR needs a hidden layer: no straight line separates the labels", fontsize=14
            )
            fig.get_layout_engine().set(h_pad=0.12)
        save_figure(fig, "xor_boundaries.png", out, args.docs)

    results = {
        kind: {"accuracy": acc, "final_loss": losses[-1]} for kind, (_, losses, acc) in runs.items()
    }
    results["seeds_solved"] = {"solved": solved, "of": args.seeds}
    results["train_loss_convention"] = "train_loss[k] is the loss after k updates (0 = initial)"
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
