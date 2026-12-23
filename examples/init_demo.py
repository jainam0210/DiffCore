"""Why initialisation matters: activation and gradient scale through a 10-layer ReLU MLP
(SPEC 3.4, D18).

Each scheme initialises the weights of ten ``Linear(256, 256)`` layers (each followed by ReLU,
biases zero); one batch of 512 standard-normal inputs is pushed through, and the standard
deviation of every layer's ReLU output is recorded. Then ``out.sum()`` is backpropagated and the
standard deviation of every weight gradient is recorded too. The absolute gradient scale
depends on that arbitrary loss; what matters is how it changes from layer to layer and between
schemes.

* ``zero``: all weights 0. Every activation is exactly 0 and so is every weight gradient: the
  network never moves (and with nonzero biases all units of a layer would stay identical).
* ``too small``: ``N(0, 0.01**2)``. Each layer multiplies the scale by about
  ``0.01 * sqrt(256 / 2) = 0.11``, so the signal vanishes geometrically with depth.
* ``Xavier``: ``xavier_normal_`` (gain 1), variance ``2 / (fan_in + fan_out)`` = ``1 / 256``.
  Designed for linear or tanh units; ReLU zeroes half of its input, so the scale still shrinks
  by about ``1 / sqrt(2)`` per layer.
* ``He``: ``kaiming_normal_(nonlinearity='relu')``, variance ``2 / fan_in``. The factor 2
  compensates for ReLU, so the activation scale stays roughly constant with depth.

Writes ``init_activation_std.png`` and a run record (all measured values) to
``runs/init_demo/<UTC timestamp>/``; ``--docs`` also copies the plot into ``docs/images/``.
Nothing is trained, so there is no hyperparameter to choose.

Run: ``python examples/init_demo.py [--seed 0] [--docs]``
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np
from _common import add_docs_flag, pyplot, run_dir, save_figure

import diffcore as dc
from diffcore import nn, training

DEPTH, WIDTH, BATCH = 10, 256, 512

SCHEMES: dict[str, Callable[[dc.Tensor], object]] = {
    "zero": nn.init.zeros_,
    "too small": lambda w: nn.init.normal_(w, 0.0, 0.01),
    "Xavier": nn.init.xavier_normal_,
    "He": lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"),
}


def build(scheme: str) -> nn.Sequential:
    """``DEPTH`` pairs of ``Linear(WIDTH, WIDTH)`` and ``ReLU``, weights initialised by ``scheme``
    and biases zero."""
    modules: list[nn.Module] = []
    for _ in range(DEPTH):
        layer = nn.Linear(WIDTH, WIDTH)
        SCHEMES[scheme](layer.weight)
        nn.init.zeros_(layer.bias)
        modules += [layer, nn.ReLU()]
    return nn.Sequential(*modules)


def measure(scheme: str, seed: int) -> dict[str, list[float]]:
    """Per-layer std of the ReLU outputs and of the weight gradients under ``scheme``."""
    dc.manual_seed(seed)
    model = build(scheme)
    x = dc.randn(BATCH, WIDTH)
    h, activations = x, []
    for module in model:
        h = module(h)
        if isinstance(module, nn.ReLU):
            activations.append(h)
    activations[-1].sum().backward()
    layers = [m for m in model if isinstance(m, nn.Linear)]
    return {
        "input_std": float(np.std(x.data)),
        "activation_std": [float(np.std(a.data)) for a in activations],
        "weight_grad_std": [float(np.std(layer.weight.grad)) for layer in layers],
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    add_docs_flag(parser)
    args = parser.parse_args(argv)
    results = {scheme: measure(scheme, args.seed) for scheme in SCHEMES}

    print("std of the ReLU output after each layer (input std is 1):")
    print("layer " + "".join(f"{s:>12}" for s in SCHEMES))
    for i in range(DEPTH):
        row = "".join(f"{results[s]['activation_std'][i]:12.3e}" for s in SCHEMES)
        print(f"{i + 1:>5} {row}")
    print("std of each layer's weight gradient (backward of out.sum()):")
    for i in range(DEPTH):
        row = "".join(f"{results[s]['weight_grad_std'][i]:12.3e}" for s in SCHEMES)
        print(f"{i + 1:>5} {row}")

    out = run_dir("init_demo")
    plt = pyplot()
    if plt is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
        fig.get_layout_engine().set(h_pad=0.1)
        layers = np.arange(1, DEPTH + 1)
        for scheme, res in results.items():
            for ax, key in zip(axes, ["activation_std", "weight_grad_std"], strict=True):
                values = np.asarray(res[key])
                if np.all(values == 0):  # a log axis cannot show 0: say so in the legend
                    ax.plot([], [], "k:", label=f"{scheme} (exactly 0 everywhere)")
                else:
                    ax.plot(layers, values, marker="o", label=scheme)
        he = results["He"]["activation_std"]
        if 0.5 < he[-1] / he[0] < 2:
            fig.suptitle(f"He keeps the signal alive through {DEPTH} ReLU layers", fontsize=14)
        axes[0].set(title="Forward: activations", ylabel="std of ReLU output")
        axes[1].set(title="Backward: weight gradients", ylabel="std of dL/dW")
        for ax in axes:
            ax.set(xlabel="layer", yscale="log", xticks=layers)
            ax.legend()
        save_figure(fig, "init_activation_std.png", out, args.docs)

    training.run_record(
        out / "record.json",
        model=build("He"),
        hyperparameters={"depth": DEPTH, "width": WIDTH, "batch": BATCH, "bias": 0.0},
        seed=args.seed,
        init_scheme="four schemes compared, see extra.schemes",
        extra={
            "schemes": {
                "zero": "nn.init.zeros_",
                "too small": "nn.init.normal_(std=0.01)",
                "Xavier": "nn.init.xavier_normal_(gain=1)",
                "He": "nn.init.kaiming_normal_(nonlinearity='relu', mode='fan_in')",
            },
            "results": results,
        },
    )
    print(f"run record: {out / 'record.json'}")
    return results


if __name__ == "__main__":
    main()
