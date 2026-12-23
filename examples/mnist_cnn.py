"""MNIST with a small convolutional network: ``Conv2d``, ``MaxPool2d`` and ``Flatten`` (SPEC 4).

Model::

    Conv2d(1, 8, 3, padding=1) -> ReLU -> MaxPool2d(2)     # (N, 8, 14, 14)
    Conv2d(8, 16, 3, padding=1) -> ReLU -> MaxPool2d(2)    # (N, 16, 7, 7)
    Flatten -> Linear(784, 64) -> ReLU -> Linear(64, 10)

It uses the training loop, validation pass, sweep and data loading of ``mnist_mlp.py``, with
images kept as ``(N, 1, 28, 28)``. To compare against the MLP on the same machine, the script
then trains the ``mnist_mlp.py`` model on the same data with the same epochs, learning rate and
batch size, and reports, for both, the parameter count, mean training time per epoch and final
validation accuracy. The test split is evaluated once, for the CNN, at the end. The model is then
saved, reloaded into a freshly built model and checked for identical predictions, as in
``mnist_mlp.py``.

Hyperparameters: ``--sweep`` trains every learning rate in ``SWEEP_LRS`` with batch ``BATCH``
for ``--epochs`` epochs (default ``SWEEP_EPOCHS``) and reports validation accuracy per epoch; it
never loads the test split.
The defaults below are its choice (see ``LR`` and ``EPOCHS``, which name the sweep record).

``--limit N`` trains on the first N training images only (development runs). ``--skip-test``
never touches the test split. ``--synthetic`` uses ``synthetic.make_fake_digits`` instead of
MNIST (D59).

Writes ``runs/mnist_cnn/<UTC timestamp>/`` (``record.json``, ``model.npz``, ``logits.npy`` and
``mnist_cnn_loss.png``). ``--docs`` also copies the plot into ``docs/images/``; it is refused for
development runs (``--limit``, ``--skip-test``, ``--synthetic``) and for ``--sweep``.

Run: ``python examples/mnist_cnn.py [--epochs N] [--lr LR] [--limit N] [--sweep] [--skip-test]
[--docs]``
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from _common import add_docs_flag, pyplot, run_dir, save_figure
from mnist_mlp import build as build_mlp
from mnist_mlp import (
    limit_train,
    load_split,
    logits,
    plot_loss_and_accuracy,
    refuse_docs_for_dev_runs,
    sweep,
    train,
)

from diffcore import nn, training

# Chosen by `--sweep` (5 epochs) on the validation split (seed 0, batch 64, lr in SWEEP_LRS): the
# highest validation accuracy, 0.9886, was lr 3e-3 after epoch 5
# (docs/results/sweeps/mnist_cnn_20261219T200529Z.json). Epoch 5 is the sweep's upper
# bound, so longer training was not explored.
LR, EPOCHS, BATCH = 3e-3, 5, 64
SWEEP_LRS, SWEEP_EPOCHS = (1e-3, 3e-3), 5
EPOCHS_HELP = f"default {EPOCHS}, or {SWEEP_EPOCHS} with --sweep"


def build() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )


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
    parser.add_argument("--no-mlp", action="store_true", help="skip the MLP comparison run")
    add_docs_flag(parser)
    args = parser.parse_args(argv)
    refuse_docs_for_dev_runs(parser, args)
    if args.epochs is None:
        args.epochs = SWEEP_EPOCHS if args.sweep else EPOCHS

    images = limit_train(
        {s: load_split(s, args.synthetic, args.root, flatten=False) for s in ("train", "val")},
        args.limit,
    )
    source = "synthetic fake digits" if args.synthetic else "MNIST"
    print(f"{source}: train {images['train'][0].shape}, val {images['val'][0].shape}")

    if args.sweep:
        result = sweep(images, args.epochs, args.seed, build, SWEEP_LRS, BATCH)
        out = run_dir("mnist_cnn_sweep")
        result.update(epochs=args.epochs, seed=args.seed, data=source, limit=args.limit)
        (out / "sweep.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"sweep record: {out / 'sweep.json'}")
        return result

    print("--- CNN")
    start = time.perf_counter()
    model, history = train(images, args.lr, args.epochs, args.seed, build, BATCH)
    total_time = time.perf_counter() - start
    results: dict = {
        "data": source,
        "limit": args.limit,
        "cnn": {
            "num_parameters": model.num_parameters(),
            "mean_epoch_time_s": float(np.mean(history.epoch_time)),
            "total_time_s": total_time,
            "val_accuracy": history.metrics["val_accuracy"][-1],
        },
    }

    if not args.no_mlp:
        print("--- MLP from mnist_mlp.py, same data, epochs, learning rate and batch size")
        flat = {s: (x.reshape(len(x), -1), y) for s, (x, y) in images.items()}
        mlp, mlp_history = train(flat, args.lr, args.epochs, args.seed, build_mlp, BATCH)
        results["mlp"] = {
            "num_parameters": mlp.num_parameters(),
            "mean_epoch_time_s": float(np.mean(mlp_history.epoch_time)),
            "val_accuracy": mlp_history.metrics["val_accuracy"][-1],
        }

    print(f"{'model':>5} {'params':>8} {'s/epoch':>8} {'val acc':>8}")
    for name in ("cnn", "mlp"):
        if name in results:
            r = results[name]
            print(
                f"{name:>5} {r['num_parameters']:>8} {r['mean_epoch_time_s']:>8.2f} "
                f"{r['val_accuracy']:>8.4f}"
            )

    out = run_dir("mnist_cnn")
    split = "val" if args.skip_test else "test"
    x_eval, y_eval = (
        images["val"]
        if args.skip_test
        else load_split("test", args.synthetic, args.root, flatten=False)
    )
    reference = logits(model, x_eval)
    if not args.skip_test:
        acc = float(np.mean(reference.argmax(axis=1) == y_eval))
        results["cnn"]["test_accuracy"] = acc
        print(f"CNN test accuracy (evaluated once): {acc:.4f}")
    model.save(out / "model.npz")
    np.save(out / "logits.npy", reference, allow_pickle=False)
    restored = build()
    restored.load(out / "model.npz")
    same = bool(np.array_equal(reference, logits(restored, x_eval)))
    results["identical_predictions_after_load"] = same
    results["logits_split"] = split
    print(f"saved {out / 'model.npz'}; reloaded model gives identical {split} logits: {same}")

    plt = pyplot()
    if plt is not None:
        curves = {"CNN": history}
        title = f"CNN on {source}: {results['cnn']['val_accuracy']:.2%} validation accuracy"
        if "mlp" in results:
            curves["MLP"] = mlp_history
            title += f", against {results['mlp']['val_accuracy']:.2%} for the MLP"
        fig = plot_loss_and_accuracy(plt, curves, title)
        save_figure(fig, "mnist_cnn_loss.png", out, args.docs)

    training.run_record(
        out / "record.json",
        model=model,
        hyperparameters={
            "lr": args.lr,
            "epochs": args.epochs,
            "batch_size": BATCH,
            "optimizer": "Adam",
            "limit": args.limit,
        },
        seed=args.seed,
        init_scheme="torch default (Conv2d and Linear)",
        history=history,
        extra=results,
    )
    print(f"run record: {out / 'record.json'}")
    return results


if __name__ == "__main__":
    main()
