"""Computational-graph visualisation as DOT / SVG (D25). Pure Python; ``dot`` binary optional."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

from diffcore.tensor import Tensor

__all__ = ["to_dot", "render"]


def to_dot(
    tensor: Tensor, show_data: bool = False, show_grad: bool = True, max_elems: int = 6
) -> str:
    """Return a DOT graph of everything ``tensor`` depends on: parameter leaves, input leaves,
    intermediate tensors and op nodes styled differently; labels carry name, shape, dtype and,
    optionally, up to ``max_elems`` values and gradients. Works after ``backward()`` because
    parent links survive graph freeing (D9, D25)."""
    raise NotImplementedError("to_dot: implemented in step 2/3")


def render(
    tensor: Tensor,
    path: str | PathLike[str],
    format: str = "svg",
    show_data: bool = False,
    show_grad: bool = True,
    max_elems: int = 6,
) -> Path:
    """Write the graph to ``path`` using the Graphviz ``dot`` binary and return the output
    path. Without ``dot`` it writes the ``.dot`` source and raises ``RuntimeError`` naming the
    install command (D25)."""
    raise NotImplementedError("render: implemented in step 2/3")
