"""Computational-graph visualisation as DOT / SVG (D25). Pure Python; ``dot`` binary optional.

The graph is drawn in the forward direction: leaves at the top, the visualised tensor at the
bottom. There are four node kinds, each with its own style:

* **parameter** leaves (:class:`diffcore.nn.Parameter`): blue boxes;
* **input** leaves (any other tensor not produced by a recorded op): green boxes, dashed and
  grey when they do not require grad (data, targets, constants such as an ndarray operand);
* **intermediate** tensors (produced by an op): rounded yellow boxes; the visualised tensor itself
  is labelled ``output`` and drawn with a thick border;
* **op** nodes (one per :class:`diffcore.autograd.Function` node): red ellipses named after the op.

Edges run tensor -> op -> result. A grad-requiring tensor consumed by more than one op input is
where gradient paths merge in backward (its gradient is the sum over those paths); it gets a dark
red border and a ``grad sums N paths`` line. Python scalar operands have no node of their own: they
are written on the op, as in ``Pow (^2)`` or ``Mul (×0.5)`` (D74).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from diffcore.tensor import Tensor

__all__ = ["to_dot", "render"]

_STYLE = {
    "parameter": 'shape=box, style="filled", fillcolor="#cfe2f3"',
    "input": 'shape=box, style="filled", fillcolor="#d9ead3"',
    "constant": 'shape=box, style="filled,dashed", fillcolor="#f3f3f3", fontcolor="#555555"',
    "intermediate": 'shape=box, style="rounded,filled", fillcolor="#fff2cc"',
    "op": 'shape=ellipse, style="filled", fillcolor="#f4cccc"',
}
_MERGE_STYLE = 'color="#990000", penwidth=2'
_ROOT_STYLE = "penwidth=2.5"
# How a scalar operand reads next to its op: the symbol goes between the operands, and "…" stands
# for the tensor when the scalar comes first and the order matters (``2 ** x`` is ``2^…``).
_SYMBOLS = {"Add": "+", "Sub": "−", "Mul": "×", "Div": "÷", "Pow": "^"}
_COMMUTATIVE = {"Add", "Mul"}
_INSTALL_HINT = (
    "install Graphviz (Debian/Ubuntu: 'sudo apt install graphviz', macOS: 'brew install "
    "graphviz', conda: 'conda install -c conda-forge graphviz')"
)


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _values(arr: np.ndarray, max_elems: int) -> str:
    """Up to ``max_elems`` values in row-major order, ``...`` when truncated."""
    flat = np.asarray(arr).ravel()

    def fmt(v: Any) -> str:
        return f"{float(v):.4g}" if flat.dtype.kind == "f" else str(v.item())

    if np.ndim(arr) == 0:
        return fmt(flat[0])
    items = [fmt(v) for v in flat[:max_elems]]
    if flat.size > max_elems:
        items.append("...")
    return "[" + ", ".join(items) + "]"


def _shape_text(t: Tensor) -> str:
    return str(t.shape) if t.ndim else "scalar"


def _op_label(op: Any) -> str:
    """The op name plus its scalar operands, if any: ``Add``, ``Pow (^2)``, ``Div (1÷…)``."""
    if not op._scalars:
        return op.name
    texts = []
    for position, value in op._scalars:
        value = value.item() if isinstance(value, np.generic) else value
        text = f"{value:.6g}" if isinstance(value, float) else str(value)
        if op.name == "Where":  # where(cond, a, b): say which branch the scalar is
            text = f"{'true' if position == 1 else 'false'}: {text}"
        texts.append(text)
    symbol = _SYMBOLS.get(op.name)
    if symbol is None or len(texts) != 1:
        return f"{op.name} ({', '.join(texts)})"
    if position == 0 and op.name not in _COMMUTATIVE:
        return f"{op.name} ({text}{symbol}…)"
    return f"{op.name} ({symbol}{f'({text})' if text.startswith('-') else text})"


def _names_by_id(names: Mapping[str, Tensor] | None) -> dict[int, str]:
    """``{id(tensor): name}``; the first name wins when a tensor is listed twice."""
    if names is None:
        return {}
    if not isinstance(names, Mapping) or not all(
        isinstance(k, str) and isinstance(t, Tensor) for k, t in names.items()
    ):
        raise TypeError(
            "names must map names to tensors, e.g. names=dict(model.named_parameters())"
        )
    by_id: dict[int, str] = {}
    for name, t in names.items():
        by_id.setdefault(id(t), name)
    return by_id


def _kind(t: Tensor) -> str:
    from diffcore.nn.module import Parameter

    if t._ctx is not None:
        return "intermediate"
    if isinstance(t, Parameter):
        return "parameter"
    return "input" if t.requires_grad else "constant"


def _collect(root: Tensor) -> tuple[list[Tensor], list[Any], list[tuple[int, int, int, int]]]:
    """Tensors and op nodes reachable from ``root`` in discovery order (iterative DFS, so deep
    graphs work), plus edges as ``(kind_from, index_from, kind_to, index_to)`` with kind 0 for a
    tensor and 1 for an op."""
    tensors: list[Tensor] = []
    ops: list[Any] = []
    t_index: dict[int, int] = {}
    edges: list[tuple[int, int, int, int]] = []

    def tensor_id(t: Tensor) -> int:
        if id(t) not in t_index:
            t_index[id(t)] = len(tensors)
            tensors.append(t)
        return t_index[id(t)]

    tensor_id(root)
    stack = [root]
    expanded: set[int] = set()
    while stack:
        t = stack.pop()
        if id(t) in expanded:
            continue
        expanded.add(id(t))
        ctx = t._ctx
        if ctx is None:
            continue
        op = len(ops)
        ops.append(ctx)
        edges.append((1, op, 0, t_index[id(t)]))
        parents = [p for p in ctx.inputs if p is not None]
        for p in parents:
            edges.append((0, tensor_id(p), 1, op))
        stack.extend(p for p in reversed(parents) if id(p) not in expanded)
    return tensors, ops, edges


def to_dot(
    tensor: Tensor,
    show_data: bool | None = None,
    show_grad: bool = True,
    max_elems: int = 6,
    *,
    names: Mapping[str, Tensor] | None = None,
) -> str:
    """Return a DOT graph of everything ``tensor`` depends on: parameter leaves, input leaves,
    intermediate tensors and op nodes styled differently; labels carry name, shape, dtype and,
    optionally, up to ``max_elems`` values and gradients. Works after ``backward()`` because
    parent links survive graph freeing (D9, D25).

    Each tensor label holds its name (if it has one), its kind, shape (``scalar`` for 0-d) and
    dtype, its values, and with ``show_grad`` its ``.grad`` when one exists (leaves, or tensors
    that called ``retain_grad``). Values are shown for tensors with at most ``max_elems``
    elements by default (``show_data=None``); True shows them for every tensor, truncated to
    ``max_elems``, and False for none (D75). The name is ``Tensor.name``, unless ``names`` maps
    another one to the tensor: ``names=dict(model.named_parameters())`` labels parameters with
    their dotted names (D73). Entries of ``names`` that are not in the graph are ignored.
    Op labels include Python scalar operands (D74). Tensors whose gradient sums several backward
    paths are marked ``grad sums N paths``. The output is deterministic for a given graph (nodes
    are numbered in discovery order), so it can be diffed and tested. ``max_elems`` must be at
    least 1.
    """
    if not isinstance(tensor, Tensor):
        raise TypeError(f"to_dot expects a Tensor, got {type(tensor).__name__}")
    if not isinstance(max_elems, int) or max_elems < 1:
        raise ValueError(f"to_dot: max_elems must be a positive int, got {max_elems!r}")
    by_id = _names_by_id(names)
    tensors, ops, edges = _collect(tensor)
    uses = [0] * len(tensors)
    for kind_from, i, _, _ in edges:
        if kind_from == 0:
            uses[i] += 1

    lines = [
        "digraph diffcore {",
        '  graph [rankdir=TB, fontname="Helvetica", nodesep=0.3, ranksep=0.35];',
        '  node [fontname="Helvetica", fontsize=10];',
        '  edge [color="#555555", arrowsize=0.7];',
    ]
    for i, t in enumerate(tensors):
        kind = _kind(t)
        role = "output" if i == 0 and kind == "intermediate" else kind
        if kind == "constant":
            role = "input (no grad)"
        name = by_id.get(id(t), t.name)
        label = [name] if name is not None else []
        label.append(f"{role} {_shape_text(t)} {t.dtype}")
        if t.size <= max_elems if show_data is None else show_data:
            label.append("data " + _values(t.data, max_elems))
        if show_grad and t.grad is not None:
            label.append("grad " + _values(t.grad, max_elems))
        merges = t.requires_grad and uses[i] > 1
        if merges:
            label.append(f"grad sums {uses[i]} paths")
        attrs = [f'label="{_escape(chr(10).join(label))}"', _STYLE[kind]]
        if merges:
            attrs.append(_MERGE_STYLE)
        if i == 0:
            attrs.append(_ROOT_STYLE)
        lines.append(f"  t{i} [{', '.join(attrs)}];")
    for j, op in enumerate(ops):
        lines.append(f'  op{j} [label="{_escape(_op_label(op))}", {_STYLE["op"]}];')
    for kind_from, a, _, b in edges:
        src, dst = (f"t{a}", f"op{b}") if kind_from == 0 else (f"op{a}", f"t{b}")
        lines.append(f"  {src} -> {dst};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def render(
    tensor: Tensor,
    path: str | PathLike[str],
    format: str = "svg",
    show_data: bool | None = None,
    show_grad: bool = True,
    max_elems: int = 6,
    *,
    names: Mapping[str, Tensor] | None = None,
) -> Path:
    """Write the graph to ``path`` using the Graphviz ``dot`` binary and return the output
    path. Without ``dot`` it writes the ``.dot`` source and raises ``RuntimeError`` naming the
    install command (D25). ``show_data``, ``show_grad``, ``max_elems`` and ``names`` are those of
    :func:`to_dot`.

    ``format`` is passed to ``dot -T`` (``svg``, ``png``, ``pdf``, ...) and must be alphanumeric
    (``ValueError``). The ``.dot`` fallback goes next to ``path`` with its suffix replaced. A
    failing ``dot`` run raises ``RuntimeError`` with its error output.
    """
    if not isinstance(format, str) or not format.isalnum():
        raise ValueError(f"render: format must be an alphanumeric dot format, got {format!r}")
    source = to_dot(
        tensor, show_data=show_data, show_grad=show_grad, max_elems=max_elems, names=names
    )
    path = Path(path)
    dot = shutil.which("dot")
    if dot is None:
        dot_path = path.with_suffix(".dot")
        dot_path.write_text(source, encoding="utf-8")
        raise RuntimeError(
            f"render: the Graphviz 'dot' binary was not found on PATH. The DOT source was "
            f"written to {dot_path}; {_INSTALL_HINT}, or convert it elsewhere with "
            f"'dot -T{format} {dot_path} -o {path}'"
        )
    result = subprocess.run(
        [dot, f"-T{format}", "-o", str(path)],
        input=source,
        capture_output=True,
        encoding="utf-8",  # labels hold non-ASCII symbols; the locale's encoding may not
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"render: dot exited with code {result.returncode}: {result.stderr}")
    return path
