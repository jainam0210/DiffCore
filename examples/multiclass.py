"""Three-class spirals: an MLP trained with ``nn.CrossEntropyLoss`` on shuffled mini-batches
through ``training.fit``, with a cosine learning-rate schedule (SPEC 4).

Training and validation sets are independent draws of the same spirals (seeds ``seed`` and
``seed + 1``). SPEC 4 asks for the validation accuracy, so this example has no test split.
Reports validation accuracy and the validation confusion matrix.

Why a scheduler: at a constant learning rate Adam keeps taking full-size steps after the loss has
flattened, so the validation loss jumps around and the final epoch is a matter of luck.
``CosineAnnealingLR`` shrinks the steps towards 0 over the run, so the model settles.

Hyperparameters come from ``--sweep``: every combination of schedule, base learning rate and epoch
count in ``SWEEP_*``, each trained with the seeds in ``SWEEP_SEEDS`` (new data, initialisation and
batch order per seed). The choice is the cosine setting with the lowest validation loss after its
final epoch, averaged over the seeds; the best epoch of a single run is never picked. Only base
rates up to ``MAX_LR`` are eligible: the sweep also measures 3e-2, whose mean loss is slightly
lower (by less than the spread between seeds) but whose runs spike again.

Writes ``multiclass_confusion.png``, ``multiclass_regions.png``, ``multiclass_loss.png`` and a run
record to ``runs/multiclass/<UTC timestamp>/``; ``--docs`` also copies the plots into
``docs/images/``. ``--sweep`` writes ``runs/multiclass_sweep/<UTC timestamp>/sweep.json`` instead.

Run: ``python examples/multiclass.py [--seed 0] [--epochs N] [--docs] [--sweep]``
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import multiprocessing
import os

import numpy as np
from _common import (
    CLASS_COLORS,
    add_docs_flag,
    grid_over,
    pyplot,
    run_dir,
    save_figure,
    scatter_labels,
    style_plane,
)

import diffcore as dc
from diffcore import metrics, nn, optim, training
from diffcore.data import DataLoader, TensorDataset, synthetic
from diffcore.optim.lr_scheduler import CosineAnnealingLR

CLASSES, HIDDEN = 3, 64
# Chosen by `--sweep` on the validation sets of seeds 0-4: cosine schedule, lr 1e-2, 60 epochs has
# the lowest mean final validation loss, 0.0346, among base rates up to MAX_LR
# (docs/results/sweeps/multiclass_20261223T070720Z.json). The differences between 30
# and 80 epochs are within the seed spread.
LR, EPOCHS, BATCH = 1e-2, 60, 32
SWEEP_SCHEDULES = ("constant", "cosine")
SWEEP_LRS = (1e-3, 3e-3, 1e-2, 3e-2)
MAX_LR = 1e-2  # larger base rates are measured but not eligible: they bring the spikes back
SWEEP_EPOCHS = (10, 20, 30, 40, 60, 80)
SWEEP_SEEDS = (0, 1, 2, 3, 4)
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
    data: dict[str, tuple[np.ndarray, np.ndarray]],
    seed: int,
    epochs: int = EPOCHS,
    lr: float = LR,
    schedule: str = "cosine",
) -> tuple[nn.Sequential, training.History]:
    """Train with Adam; ``schedule='cosine'`` anneals the learning rate from ``lr`` towards 0 over
    ``epochs`` epochs, ``'constant'`` keeps it at ``lr`` (the sweep's baseline)."""
    dc.manual_seed(seed)
    model = build()
    train_loader = DataLoader(
        TensorDataset(*data["train"]), batch_size=BATCH, shuffle=True, seed=seed
    )
    val_loader = DataLoader(TensorDataset(*data["val"]), batch_size=N_EVAL)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs) if schedule == "cosine" else None
    history = training.fit(
        model,
        train_loader,
        nn.CrossEntropyLoss(),
        optimizer,
        epochs=epochs,
        val_loader=val_loader,
        metrics=["accuracy"],
        scheduler=scheduler,  # stepped once per epoch, after validation
    )
    return model, history


def sweep_run(setting: tuple[str, float, int, int]) -> tuple[float, float, float]:
    """Train one ``(schedule, lr, epochs, seed)``: final validation loss, final validation accuracy
    and the late rise (see ``sweep``)."""
    schedule, lr, epochs, seed = setting
    with contextlib.redirect_stdout(io.StringIO()):  # fit prints one line per epoch
        _, history = train(make_data(seed), seed, epochs, lr, schedule)
    val = np.asarray(history.val_loss)
    rise = (val - np.minimum.accumulate(val))[epochs // 2 :].max()
    return float(val[-1]), history.metrics["val_accuracy"][-1], float(rise)


def sweep(lrs=SWEEP_LRS, epoch_counts=SWEEP_EPOCHS, seeds=SWEEP_SEEDS) -> dict:
    """Final-epoch validation loss and accuracy of every setting, averaged over ``seeds``.
    ``late_rise`` measures the noise: the largest amount by which the validation loss climbs above
    its running minimum during the second half of a run (mean over the seeds). The runs are
    independent, so they are spread over worker processes with one BLAS thread each."""
    settings = list(itertools.product(SWEEP_SCHEDULES, lrs, epoch_counts))
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"  # read by the spawned workers when they import NumPy
    workers = max(1, min(8, (os.cpu_count() or 1) // 2))
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        runs = pool.map(sweep_run, [(*s, seed) for s in settings for seed in seeds], chunksize=1)
    rows = []
    print("schedule      lr  epochs  val loss (mean +- std)  val acc  late rise")
    for i, (schedule, lr, epochs) in enumerate(settings):
        losses, accs, rises = zip(*runs[i * len(seeds) : (i + 1) * len(seeds)], strict=True)
        row = {
            "schedule": schedule,
            "lr": lr,
            "epochs": epochs,
            "val_loss_mean": float(np.mean(losses)),
            "val_loss_std": float(np.std(losses)),
            "val_accuracy_mean": float(np.mean(accs)),
            "late_rise_mean": float(np.mean(rises)),
            "val_loss": losses,
            "val_accuracy": accs,
        }
        rows.append(row)
        print(
            f"{schedule:>8} {lr:>7g} {epochs:>7} {row['val_loss_mean']:>12.4f} +- "
            f"{row['val_loss_std']:.4f} {row['val_accuracy_mean']:>10.4f} "
            f"{row['late_rise_mean']:>10.4f}"
        )
    eligible = [r for r in rows if r["schedule"] == "cosine" and r["lr"] <= MAX_LR]
    best = min(eligible, key=lambda r: r["val_loss_mean"])
    print(f"best cosine setting with lr <= {MAX_LR:g}: lr {best['lr']:g}, {best['epochs']} epochs")
    return {
        "selection": "lowest mean final-epoch validation loss among cosine settings with "
        f"lr <= {MAX_LR:g}",
        "best": {k: best[k] for k in ("lr", "epochs", "val_loss_mean", "val_accuracy_mean")},
        "seeds": list(seeds),
        "batch_size": BATCH,
        "rows": rows,
    }


def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    with dc.no_grad():
        return model(dc.tensor(x)).argmax(axis=1).data


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    add_docs_flag(parser)
    parser.add_argument("--sweep", action="store_true", help="choose lr and epochs on val")
    args = parser.parse_args(argv)
    if args.sweep:
        if args.docs:
            parser.error("--sweep makes no plots, so --docs does not apply")
        result = sweep()
        out = run_dir("multiclass_sweep")
        (out / "sweep.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"sweep record: {out / 'sweep.json'}")
        return result

    print(
        f"scheduler: CosineAnnealingLR(T_max={args.epochs}), Adam's lr goes from {LR:g} towards 0. "
        "Why: at a constant lr the validation loss keeps spiking after it flattens; shrinking "
        "steps let the model settle, so the final epoch is not a lucky or unlucky one."
    )
    data = make_data(args.seed)
    model, history = train(data, args.seed, args.epochs)

    x_val, y_val = data["val"]
    val_pred = predict(model, x_val)
    val_acc = metrics.accuracy(val_pred, y_val)
    cm = metrics.confusion_matrix(val_pred, y_val, num_classes=CLASSES)
    print(f"validation accuracy {val_acc:.4f}")
    print("validation confusion matrix (rows true, columns predicted):")
    print(cm)

    out = run_dir("multiclass")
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
            title=f"{np.trace(cm)} of {cm.sum()} validation points\nclassified correctly",
        )
        fig.colorbar(im, ax=ax, label="validation points")
        save_figure(fig, "multiclass_confusion.png", out, args.docs)

        x_tr, y_tr = data["train"]
        xx, yy, flat = grid_over(x_tr, margin=0.2)
        regions = predict(model, flat).reshape(xx.shape)
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        levels = np.arange(CLASSES + 1) - 0.5
        ax.contourf(xx, yy, regions, levels=levels, colors=CLASS_COLORS, alpha=0.3)
        scatter_labels(ax, x_tr, y_tr, CLASS_COLORS, size=14)
        style_plane(ax, tick_step=0.5)
        verdict = "follow the spiral arms" if val_acc > 0.9 else "do not fit the spirals yet"
        ax.set_title(f"The MLP's decision regions {verdict}\n(points: training set)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=CLASSES)
        save_figure(fig, "multiclass_regions.png", out, args.docs)

        epochs = np.arange(1, args.epochs + 1)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(epochs, history.train_loss, label="train loss")
        ax.plot(epochs, history.val_loss, label="val loss")
        last = history.val_loss[-10:]
        settled = len(last) == 10 and max(last) - min(last) < 0.1 * last[-1]
        verdict = "settles" if settled else "has not settled"
        ax.set(
            xlabel="epoch",
            ylabel="cross-entropy",
            yscale="log",
            title=f"With cosine annealing the val loss {verdict}\n"
            f"(final {last[-1]:.3f}, minimum {min(history.val_loss):.3f})",
        )
        ax.legend()
        save_figure(fig, "multiclass_loss.png", out, args.docs)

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
            "scheduler": f"CosineAnnealingLR(T_max={args.epochs}, eta_min=0)",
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
