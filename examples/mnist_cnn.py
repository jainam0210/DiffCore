"""MNIST with a small convolutional network: ``Conv2d``, ``MaxPool2d`` and ``Flatten`` (SPEC 4).

Model::

    Conv2d(1, 8, 3, padding=1) -> ReLU -> MaxPool2d(2)     # (N, 8, 14, 14)
    Conv2d(8, 16, 3, padding=1) -> ReLU -> MaxPool2d(2)    # (N, 16, 7, 7)
    Flatten -> Linear(784, 64) -> ReLU -> Linear(64, 10)

It uses the training loop, validation pass, sweep and data loading of ``mnist_mlp.py``, with
images kept as ``(N, 1, 28, 28)``. To compare against the MLP on the same machine, the script
then trains the ``mnist_mlp.py`` model for the same number of epochs on the same data and
reports, for both, the parameter count, mean training time per epoch and final validation
accuracy. The test split is evaluated once, for the CNN, at the end.

Hyperparameters: ``--sweep`` chooses them on the validation split exactly as in
``mnist_mlp.py``. The defaults below are provisional (the MLP's learning rate and a short run)
until that sweep has been run with the merged convolution layers.

``--train-subset N`` trains on the first N training images only (quick checks). ``--synthetic``
uses ``synthetic.make_fake_digits`` instead of MNIST.

Writes ``docs/images/mnist_cnn_loss.png`` and ``runs/mnist_cnn/<UTC timestamp>/``
(``record.json``, ``model.npz``).

Run: ``python examples/mnist_cnn.py [--epochs N] [--lr LR] [--sweep] [--skip-test]``
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from _common import pyplot, run_dir, save_figure
from mnist_mlp import BATCH, load_split, logits, sweep, train
from mnist_mlp import build as build_mlp

from diffcore import nn, training

LR, EPOCHS = 1e-3, 3  # provisional: rerun --sweep on the validation split after lane A merges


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
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", default=None, help="MNIST cache directory (default: D23)")
    parser.add_argument("--synthetic", action="store_true", help="fake digits, no download")
    parser.add_argument("--train-subset", type=int, default=None, help="first N train images")
    parser.add_argument("--sweep", action="store_true", help="choose lr/epochs on val only")
    parser.add_argument("--skip-test", action="store_true", help="never touch the test split")
    parser.add_argument("--no-mlp", action="store_true", help="skip the MLP comparison run")
    args = parser.parse_args(argv)

    images = {s: load_split(s, args.synthetic, args.root, flatten=False) for s in ("train", "val")}
    if args.train_subset is not None:
        x, y = images["train"]
        images["train"] = (x[: args.train_subset], y[: args.train_subset])
    source = "synthetic fake digits" if args.synthetic else "MNIST"
    print(f"{source}: train {images['train'][0].shape}, val {images['val'][0].shape}")

    if args.sweep:
        result = sweep(images, args.epochs, args.seed, build_fn=build)
        out = run_dir("mnist_cnn_sweep")
        result.update(epochs=args.epochs, seed=args.seed, data=source, subset=args.train_subset)
        (out / "sweep.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"sweep record: {out / 'sweep.json'}")
        return result

    print("--- CNN")
    start = time.perf_counter()
    model, history = train(images, args.lr, args.epochs, args.seed, build_fn=build)
    total_time = time.perf_counter() - start
    results: dict = {
        "data": source,
        "train_subset": args.train_subset,
        "cnn": {
            "num_parameters": model.num_parameters(),
            "mean_epoch_time_s": float(np.mean(history.epoch_time)),
            "total_time_s": total_time,
            "val_accuracy": history.metrics["val_accuracy"][-1],
        },
    }

    if not args.no_mlp:
        print("--- MLP from mnist_mlp.py, same data, epochs and learning rate")
        flat = {s: (x.reshape(len(x), -1), y) for s, (x, y) in images.items()}
        mlp, mlp_history = train(flat, args.lr, args.epochs, args.seed, build_fn=build_mlp)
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
    if not args.skip_test:
        x_test, y_test = load_split("test", args.synthetic, args.root, flatten=False)
        acc = float(np.mean(logits(model, x_test).argmax(axis=1) == y_test))
        results["cnn"]["test_accuracy"] = acc
        print(f"CNN test accuracy (evaluated once): {acc:.4f}")
    model.save(out / "model.npz")

    plt = pyplot()
    if plt is not None:
        epochs = np.arange(1, len(history.train_loss) + 1)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(epochs, history.train_loss, marker="o", label="CNN train loss")
        ax.plot(epochs, history.val_loss, marker="o", label="CNN val loss")
        if "mlp" in results:
            ax.plot(epochs, mlp_history.val_loss, "--", marker="o", label="MLP val loss")
        ax.set(xlabel="epoch", ylabel="cross-entropy", title=f"CNN on {source}", xticks=epochs)
        ax.legend()
        save_figure(fig, "mnist_cnn_loss.png")

    training.run_record(
        out / "record.json",
        model=model,
        hyperparameters={
            "lr": args.lr,
            "epochs": args.epochs,
            "batch_size": BATCH,
            "optimizer": "Adam",
            "train_subset": args.train_subset,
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
