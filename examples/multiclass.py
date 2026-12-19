"""Three-class spirals: an MLP trained with ``nn.CrossEntropyLoss`` on shuffled mini-batches
through ``training.fit`` (SPEC 4).

Training and validation sets are independent draws of the same spirals (seeds ``seed`` and
``seed + 1``). Hyperparameters were chosen on the validation set; SPEC 4 asks for the validation
accuracy, so this example has no test split. Reports validation accuracy and the validation
confusion matrix. Writes ``docs/images/multiclass_confusion.png``,
``docs/images/multiclass_regions.png`` and ``docs/images/multiclass_loss.png``, and a run record
under ``runs/multiclass/``.

Run: ``python examples/multiclass.py [--seed 0] [--epochs 50]``
"""

from __future__ import annotations

import argparse

import numpy as np
from _common import grid_over, pyplot, run_dir, save_figure

import diffcore as dc
from diffcore import metrics, nn, optim, training
from diffcore.data import DataLoader, TensorDataset, synthetic

CLASSES, HIDDEN = 3, 64
# EPOCHS: a 60-epoch run (seed 0) had its minimum validation loss at epoch 49.
LR, EPOCHS, BATCH = 1e-2, 50, 32
N_TRAIN, N_EVAL, NOISE = 900, 300, 0.2


def make_data(seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "train": synthetic.make_spirals(N_TRAIN, CLASSES, noise=NOISE, seed=seed),
        "val": synthetic.make_spirals(N_EVAL, CLASSES, noise=NOISE, seed=seed + 1),
    }


def build() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(2, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, CLASSES),
    )


def train(
    data: dict[str, tuple[np.ndarray, np.ndarray]], seed: int, epochs: int = EPOCHS
) -> tuple[nn.Sequential, training.History]:
    dc.manual_seed(seed)
    model = build()
    train_loader = DataLoader(
        TensorDataset(*data["train"]), batch_size=BATCH, shuffle=True, seed=seed
    )
    val_loader = DataLoader(TensorDataset(*data["val"]), batch_size=N_EVAL)
    history = training.fit(
        model,
        train_loader,
        nn.CrossEntropyLoss(),
        optim.Adam(model.parameters(), lr=LR),
        epochs=epochs,
        val_loader=val_loader,
        metrics=["accuracy"],
    )
    return model, history


def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    with dc.no_grad():
        return model(dc.tensor(x)).argmax(axis=1).data


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args(argv)
    data = make_data(args.seed)
    model, history = train(data, args.seed, args.epochs)

    x_val, y_val = data["val"]
    val_pred = predict(model, x_val)
    val_acc = metrics.accuracy(val_pred, y_val)
    cm = metrics.confusion_matrix(val_pred, y_val, num_classes=CLASSES)
    print(f"validation accuracy {val_acc:.4f}")
    print("validation confusion matrix (rows true, columns predicted):")
    print(cm)

    plt = pyplot()
    if plt is not None:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(cm, cmap="Blues")
        for i in range(CLASSES):
            for j in range(CLASSES):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
        ax.set(
            xticks=range(CLASSES),
            yticks=range(CLASSES),
            xlabel="predicted class",
            ylabel="true class",
            title=f"Spirals, validation (acc {val_acc:.3f})",
        )
        fig.colorbar(im, ax=ax)
        save_figure(fig, "multiclass_confusion.png")

        x_tr, y_tr = data["train"]
        xx, yy, flat = grid_over(x_tr, margin=0.2)
        regions = predict(model, flat).reshape(xx.shape)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.contourf(xx, yy, regions, levels=np.arange(CLASSES + 1) - 0.5, cmap="Set2", alpha=0.5)
        ax.scatter(x_tr[:, 0], x_tr[:, 1], c=y_tr, cmap="Set2", s=10, edgecolor="k", lw=0.3)
        ax.set(xlabel="x1", ylabel="x2", title="Spirals: training points and decision regions")
        save_figure(fig, "multiclass_regions.png")

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(history.train_loss, label="train loss")
        ax.plot(history.val_loss, label="val loss")
        ax.set(xlabel="epoch", ylabel="cross-entropy", yscale="log", title="Spirals training")
        ax.legend()
        save_figure(fig, "multiclass_loss.png")

    out = run_dir("multiclass")
    results = {"val_accuracy": val_acc, "confusion_matrix": cm}
    training.run_record(
        out / "record.json",
        model=model,
        hyperparameters={
            "lr": LR,
            "epochs": args.epochs,
            "batch_size": BATCH,
            "hidden": HIDDEN,
            "optimizer": "Adam",
            "noise": NOISE,
            "n_train": N_TRAIN,
        },
        seed=args.seed,
        init_scheme="torch default U(-1/sqrt(in), 1/sqrt(in))",
        history=history,
        extra=results,
    )
    print(f"run record: {out / 'record.json'}")
    return results


if __name__ == "__main__":
    main()
