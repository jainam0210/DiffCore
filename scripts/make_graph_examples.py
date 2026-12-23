"""Write the three example computational graphs (SPEC 3.6, D25) to docs/images/graphs/ as SVG.

    PYTHONPATH=src python scripts/make_graph_examples.py

Needs the Graphviz ``dot`` binary (see ``diffcore.viz.render``). Every graph is built from fixed
seeds and drawn after ``backward()``, so the labels show the gradients that backward produced:

1. ``scalar_expression.svg``: ``z = x * y + x ** 2`` at x = 2, y = 3 (the SPEC 2 example), with
   values and gradients (dz/dx = y + 2x = 7, dz/dy = x = 2).
2. ``mlp_cross_entropy.svg``: a 2-layer MLP ``Linear(4, 8) -> ReLU -> Linear(8, 3)`` on a batch
   of 5 with cross-entropy loss.
3. ``shared_branching.svg``: one Linear layer applied twice (shared weight and bias) plus a skip
   connection that reuses the first hidden state. The nodes marked ``grad sums N paths`` are where
   gradient paths merge during backward.

Parameters are labelled with their dotted names through ``names=dict(model.named_parameters())``,
and values are shown for the tensors small enough to fit (the default ``show_data=None``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import diffcore as dc
from diffcore import functional as F
from diffcore import nn

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "images" / "graphs"

Graph = tuple[dc.Tensor, dict[str, nn.Parameter]]  # the root and the names of its parameters


def scalar_graph() -> Graph:
    """``z = x * y + x ** 2`` at x = 2, y = 3, after ``z.backward()``."""
    x = dc.tensor(2.0, dtype=dc.float64, requires_grad=True, name="x")
    y = dc.tensor(3.0, dtype=dc.float64, requires_grad=True, name="y")
    xy = x * y
    x2 = x**2
    xy.name, x2.name = "x * y", "x ** 2"
    z = xy + x2
    z.name = "z"
    z.backward()
    return z, {}


def mlp_graph() -> Graph:
    """Cross-entropy loss of ``Linear(4, 8) -> ReLU -> Linear(8, 3)`` on 5 samples, after
    ``loss.backward()``."""
    dc.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    x = dc.randn(5, 4)
    x.name = "x (batch)"
    target = dc.tensor(np.array([0, 2, 1, 0, 1]))
    hidden = model[1](model[0](x))
    hidden.name = "hidden"
    logits = model[2](hidden)
    logits.name = "logits"
    loss = F.cross_entropy(logits, target)
    loss.name = "loss"
    loss.backward()
    return loss, dict(model.named_parameters())


def shared_graph() -> Graph:
    """``loss = mean(head(h1 + h2) ** 2)`` with ``h1 = tanh(shared(x))`` and
    ``h2 = tanh(shared(h1))``: the shared layer's weight and bias, and ``h1``, each feed two
    consumers, so their gradients sum two paths. After ``loss.backward()``."""
    dc.manual_seed(1)
    shared, head = nn.Linear(3, 3), nn.Linear(3, 1)
    x = dc.randn(2, 3)
    x.name = "x (batch)"
    h1 = dc.tanh(shared(x))
    h1.name = "h1"
    h2 = dc.tanh(shared(h1))
    h2.name = "h2"
    skip = h1 + h2
    skip.name = "h1 + h2 (skip)"
    loss = (head(skip) ** 2).mean()
    loss.name = "loss"
    loss.backward()
    return loss, dict([*shared.named_parameters("shared"), *head.named_parameters("head")])


GRAPHS = {
    "scalar_expression": (scalar_graph, {}),
    "mlp_cross_entropy": (mlp_graph, {"max_elems": 3}),
    "shared_branching": (shared_graph, {"max_elems": 3}),
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (build, options) in GRAPHS.items():
        root, names = build()
        path = dc.viz.render(root, OUT_DIR / f"{name}.svg", format="svg", names=names, **options)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
