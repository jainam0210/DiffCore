"""MNIST with a multilayer perceptron: the full pipeline of SPEC 2 and SPEC 4.

Model ``784 -> 128 -> 64 -> 10`` with ReLU, ``nn.CrossEntropyLoss``, Adam, mini-batches of 128
from a shuffled ``DataLoader``. The training loop is written out by hand (``training.fit`` would
do the same, see ``multiclass.py``). Each epoch it evaluates on the validation split (the last
5,000 training images, D23). After training it:

1. evaluates the test split exactly once;
2. saves the model (``.npz``, D24), loads it into a freshly built model and checks that the
   predictions on the test split are identical;
3. predicts single images one at a time and prints the class probabilities.

Hyperparameters come from ``--sweep``, which trains every learning rate in ``SWEEP_LRS`` for
``--epochs`` epochs (default ``SWEEP_EPOCHS``) and reports validation accuracy per epoch; it never
loads the test split. The defaults below are its choice (see ``LR`` and ``EPOCHS``, which name
the sweep record).
``--skip-test`` trains and validates without touching the test split; the save/reload check and
the single-image demo then use the validation split. ``--limit N`` trains on the first N
training images only (development runs; validation always uses all 5,000 images).

``--synthetic`` replaces MNIST with ``synthetic.make_fake_digits`` for offline use; the loader
never substitutes fake data on its own (D59).

Writes ``runs/mnist_mlp/<UTC timestamp>/`` (``record.json``, ``model.npz`` and ``logits.npy``,
the logits the save/reload check compared, so a fresh process can repeat it, and the plots
``mnist_mlp_loss.png`` and ``mnist_mlp_predictions.png``). ``--docs`` also copies the plots into
``docs/images/``; it is refused for development runs (``--limit``, ``--skip-test``,
``--synthetic``) and for ``--sweep``, so only full runs produce the figures the docs quote.

Run: ``python examples/mnist_mlp.py [--epochs N] [--lr LR] [--limit N] [--sweep] [--skip-test]
[--docs]``
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from _common import CLASS_COLORS, add_docs_flag, pyplot, run_dir, save_figure

import diffcore as dc
from diffcore import nn, optim, training
from diffcore.data import DataLoader, TensorDataset, load_mnist, synthetic
from diffcore.data.mnist import MEAN, STD

# Chosen by `--sweep` (10 epochs) on the validation split (seed 0, batch 128): the highest
# validation accuracy, 0.9786, was lr 1e-3 after epoch 7
# (docs/results/sweeps/mnist_mlp_20261223T070637Z.json).
LR, EPOCHS, BATCH = 1e-3, 7, 128
SWEEP_LRS, SWEEP_EPOCHS = (3e-4, 1e-3, 3e-3), 10
EPOCHS_HELP = f"default {EPOCHS}, or {SWEEP_EPOCHS} with --sweep"
N_SHOWN = 8  # single-image predictions


def build() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)
    )


def load_split(
    split: str, use_synthetic: bool, root: str | None, flatten: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised float32 images, ``(N, 784)`` or ``(N, 1, 28, 28)``, and int64 labels."""
    if use_synthetic:
        sizes, seeds = {"train": 6000, "val": 1000, "test": 1000}, {"train": 0, "val": 1, "test": 2}
        x, y = synthetic.make_fake_digits(sizes[split], seed=seeds[split])
        x = (x - np.float32(MEAN)) / np.float32(STD)
        return (x if flatten else x.reshape(-1, 1, 28, 28)), y
    return load_mnist(split, root=root, flatten=flatten)


def limit_train(data: dict, limit: int | None) -> dict:
    """Keep only the first ``limit`` training images (``None`` keeps all)."""
    if limit is None:
        return data
    if limit < 1:
        raise SystemExit(f"--limit must be positive, got {limit}")
    x, y = data["train"]
    return {**data, "train": (x[:limit], y[:limit])}


def train(
    data: dict[str, tuple[np.ndarray, np.ndarray]],
    lr: float,
    epochs: int,
    seed: int,
    build_fn: Callable[[], nn.Module] = build,
    batch_size: int = BATCH,
) -> tuple[nn.Module, training.History]:
    """The SPEC 2 loop plus a validation pass per epoch; returns the model and its history.
    ``epoch_time`` holds the training time of each epoch, validation excluded."""
    dc.manual_seed(seed)
    model = build_fn()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(*data["train"]), batch_size=batch_size, shuffle=True, seed=seed
    )
    val_loader = DataLoader(TensorDataset(*data["val"]), batch_size=1000)
    history = training.History(metrics={"val_accuracy": []})
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(inputs)
            count += len(inputs)
        elapsed = time.perf_counter() - start  # training time only, validation excluded
        val = training.evaluate(model, val_loader, criterion, metrics=["accuracy"])
        history.train_loss.append(total / count)
        history.val_loss.append(val["loss"])
        history.metrics["val_accuracy"].append(val["accuracy"])
        history.epoch_time.append(elapsed)
        print(
            f"epoch {epoch}/{epochs}: train_loss {total / count:.4f}, val_loss {val['loss']:.4f}, "
            f"val_accuracy {val['accuracy']:.4f} ({elapsed:.2f}s)"
        )
    return model, history


def refuse_docs_for_dev_runs(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit with a usage error when ``--docs`` is combined with a development run or a sweep."""
    if args.docs and (args.limit is not None or args.skip_test or args.synthetic or args.sweep):
        parser.error("--docs needs a full run: drop --limit, --skip-test, --synthetic and --sweep")


def plot_loss_and_accuracy(plt: Any, curves: dict[str, training.History], title: str) -> Any:
    """One figure, two panels: loss (train solid, validation dashed) and validation accuracy per
    epoch, one colour per model in ``curves``."""
    from matplotlib.ticker import MaxNLocator

    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for (name, history), color in zip(curves.items(), CLASS_COLORS, strict=False):
        epochs = np.arange(1, len(history.train_loss) + 1)
        loss_ax.plot(epochs, history.train_loss, "o-", color=color, label=f"{name} train")
        loss_ax.plot(epochs, history.val_loss, "s--", color=color, label=f"{name} validation")
        acc_ax.plot(epochs, history.metrics["val_accuracy"], "s--", color=color, label=name)
    loss_ax.set(ylabel="cross-entropy", title="Loss")
    acc_ax.set(ylabel="accuracy", title="Validation accuracy")
    loss_ax.legend()
    if len(curves) > 1:
        acc_ax.legend()
    for ax in (loss_ax, acc_ax):
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(title)
    return fig


def logits(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    with dc.no_grad():
        return model(dc.tensor(x)).data


def sweep(
    data: dict,
    epochs: int,
    seed: int,
    build_fn: Callable[[], nn.Module] = build,
    lrs: tuple[float, ...] = SWEEP_LRS,
    batch_size: int = BATCH,
) -> dict:
    """Validation accuracy per epoch for every learning rate in ``lrs``; the test split is never
    loaded. The best (lr, epochs) pair is the highest validation accuracy over all epochs."""
    table = {}
    for lr in lrs:
        print(f"--- lr {lr:g}")
        _, history = train(data, lr, epochs, seed, build_fn, batch_size)
        table[f"{lr:g}"] = history.metrics["val_accuracy"]
    best_lr, best_epoch, best_acc = max(
        ((lr, e + 1, acc) for lr, accs in table.items() for e, acc in enumerate(accs)),
        key=lambda item: item[2],
    )
    print("validation accuracy by epoch:")
    for lr, accs in table.items():
        print(f"  lr {lr:>6}: " + " ".join(f"{a:.4f}" for a in accs))
    print(f"best: lr {best_lr}, {best_epoch} epochs, val accuracy {best_acc:.4f}")
    return {
        "val_accuracy": table,
        "best": {"lr": best_lr, "epochs": best_epoch, "acc": best_acc},
        "batch_size": batch_size,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=None, help=EPOCHS_HELP)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--root",
        default=None,
        help="MNIST cache directory (default: $DIFFCORE_DATA or ~/.cache/diffcore/mnist)",
    )
    parser.add_argument("--synthetic", action="store_true", help="fake digits, no download")
    parser.add_argument("--limit", type=int, default=None, help="first N training images only")
    parser.add_argument("--sweep", action="store_true", help="choose lr/epochs on val only")
    parser.add_argument("--skip-test", action="store_true", help="never touch the test split")
    add_docs_flag(parser)
    args = parser.parse_args(argv)
    refuse_docs_for_dev_runs(parser, args)
    if args.epochs is None:
        args.epochs = SWEEP_EPOCHS if args.sweep else EPOCHS

    data = limit_train(
        {s: load_split(s, args.synthetic, args.root) for s in ("train", "val")}, args.limit
    )
    source = "synthetic fake digits" if args.synthetic else "MNIST"
    print(f"{source}: train {data['train'][0].shape}, val {data['val'][0].shape}")
    if args.sweep:
        result = sweep(data, args.epochs, args.seed)
        out = run_dir("mnist_mlp_sweep")
        result.update(epochs=args.epochs, seed=args.seed, data=source, limit=args.limit)
        (out / "sweep.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"sweep record: {out / 'sweep.json'}")
        return result

    start = time.perf_counter()
    model, history = train(data, args.lr, args.epochs, args.seed)
    total_time = time.perf_counter() - start
    results: dict = {
        "data": source,
        "limit": args.limit,
        "val_accuracy": history.metrics["val_accuracy"][-1],
        "mean_epoch_time_s": float(np.mean(history.epoch_time)),
        "total_time_s": total_time,
        "num_parameters": model.num_parameters(),
    }
    out = run_dir("mnist_mlp")

    # Save, reload into a fresh model, and compare predictions. The test split is used for the
    # comparison and the single-image demo only after training and model selection are over.
    split = "val" if args.skip_test else "test"
    x_eval, y_eval = (
        data["val"] if args.skip_test else load_split("test", args.synthetic, args.root)
    )
    if not args.skip_test:
        results["test_accuracy"] = float(np.mean(logits(model, x_eval).argmax(axis=1) == y_eval))
        print(f"test accuracy (evaluated once): {results['test_accuracy']:.4f}")
    model.save(out / "model.npz")
    restored = build()
    restored.load(out / "model.npz")
    reference = logits(model, x_eval)
    np.save(out / "logits.npy", reference, allow_pickle=False)
    same = bool(np.array_equal(reference, logits(restored, x_eval)))
    results["identical_predictions_after_load"] = same
    results["logits_split"] = split
    print(f"saved {out / 'model.npz'}; reloaded model gives identical {split} logits: {same}")

    shown = []
    for i in range(N_SHOWN):  # one image at a time, as a deployed model would see them
        with dc.no_grad():
            probs = dc.softmax(restored(dc.tensor(x_eval[i : i + 1])), axis=1).data[0]
        pred = int(probs.argmax())
        shown.append(
            {"index": i, "label": int(y_eval[i]), "pred": pred, "prob": float(probs[pred])}
        )
        print(f"{split} image {i}: predicted {pred} (p = {probs[pred]:.3f}), label {y_eval[i]}")
    results["single_predictions"] = shown

    plt = pyplot()
    if plt is not None:
        title = f"MLP on {source}: {results['val_accuracy']:.2%} validation accuracy"
        title += f" after {args.epochs} epochs"
        fig = plot_loss_and_accuracy(plt, {"MLP": history}, title)
        save_figure(fig, "mnist_mlp_loss.png", out, args.docs)

        fig, axes = plt.subplots(1, N_SHOWN, figsize=(1.6 * N_SHOWN, 2.5))
        for ax, item in zip(axes, shown, strict=True):
            image = x_eval[item["index"]].reshape(28, 28) * STD + MEAN
            ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
            ok = item["pred"] == item["label"]
            ax.set_title(
                f"pred {item['pred']} ({item['prob']:.2f})\nlabel {item['label']}",
                fontsize=9,
                color="black" if ok else "red",
            )
            ax.axis("off")
        correct = sum(item["pred"] == item["label"] for item in shown)
        fig.suptitle(
            f"{correct} of the first {N_SHOWN} {split} images predicted correctly (probability "
            "in brackets)"
        )
        fig.subplots_adjust(top=0.78)
        save_figure(fig, "mnist_mlp_predictions.png", out, args.docs)

    training.run_record(
        out / "record.json",
        model=model,
        hyperparameters={
            "lr": args.lr,
            "epochs": args.epochs,
            "batch_size": BATCH,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "limit": args.limit,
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
