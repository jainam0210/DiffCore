"""Blind tests for DOT graph exports."""

import re
from collections import Counter

import pytest

import diffcore as dc
from diffcore import nn, viz

pytestmark = pytest.mark.reference

_QUOTED = r'"(?:\\.|[^"\\])*"'
_ID = rf"(?:{_QUOTED}|[A-Za-z_]\w*|-?\d+(?:\.\d+)?)"
_NODE = re.compile(rf'(?:^|[;{{\n])\s*({_ID})\s*\[((?:{_QUOTED}|[^"\]])*)\]')
_ATTR = re.compile(rf"(\w+)\s*=\s*({_ID})")
_EDGE = re.compile(rf"(?:^|[;{{\n])\s*({_ID})\s*->\s*({_ID})")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _nodes(dot):
    assert isinstance(dot, str)
    assert re.match(r"\s*(?:strict\s+)?digraph\b", dot)
    return {
        node.strip('"'): {key: value.strip('"') for key, value in _ATTR.findall(attrs)}
        for node, attrs in _NODE.findall(dot)
        if node not in {"node", "edge", "graph"}
    }


def _named_node(nodes, name):
    matches = [node for node, attrs in nodes.items() if name in attrs.get("label", "")]
    assert len(matches) == 1, f"expected one DOT node for {name!r}, got {matches}"
    return matches[0]


def _style(attrs):
    keys = (
        "shape",
        "color",
        "fillcolor",
        "style",
        "penwidth",
        "fontcolor",
        "fontname",
        "peripheries",
    )
    return tuple(attrs.get(key) for key in keys)


@pytest.mark.parametrize("after_backward", [False, True], ids=["before-backward", "after-backward"])
def test_dot_preserves_operations_links_and_tensor_styles(after_backward):
    """D4, D8, D9, D25: show each op, each parent link, labels and distinct node styles."""
    x = dc.ones(2, 3, requires_grad=True)
    x.name = "input_batch"
    weight = nn.Parameter(dc.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).data)
    weight.name = "learned_weight"
    product = x * weight
    product.name = "weighted_input"
    combined = product + product
    combined.name = "combined_branches"
    loss = combined.sum()
    loss.name = "scalar_loss"
    if after_backward:
        loss.backward()

    dot = viz.to_dot(loss, show_grad=False)
    nodes = _nodes(dot)
    tensors = [_named_node(nodes, t.name) for t in (x, weight, product, combined, loss)]
    input_id, weight_id, product_id, combined_id, loss_id = tensors
    ops = set(nodes) - set(tensors)
    assert len(ops) == 3
    edges = Counter((tail.strip('"'), head.strip('"')) for tail, head in _EDGE.findall(dot))

    # Parent-to-output and output-to-parent are both valid DOT orientations.
    candidates = (edges, Counter({(head, tail): count for (tail, head), count in edges.items()}))
    for links in candidates:
        producers = [[op for op in ops if links[op, t] == 1] for t in tensors[2:]]
        if all(len(found) == 1 for found in producers):
            break
    else:
        pytest.fail(f"expected one producing op per intermediate and output: {dot}")
    (mul,), (add,), (total,) = producers
    assert {mul, add, total} == ops
    assert all(nodes[op].get("label") for op in ops)
    expected = Counter(
        [
            (input_id, mul),
            (weight_id, mul),
            (mul, product_id),
            (product_id, add),
            (product_id, add),
            (add, combined_id),
            (combined_id, total),
            (total, loss_id),
        ]
    )
    assert links == expected

    styles = {_style(nodes[node]) for node in (input_id, weight_id, product_id)}
    assert len(styles) == 3
    assert all(_style(nodes[op]) not in styles for op in ops)
    for node in tensors[:-1]:
        label = nodes[node]["label"]
        assert re.search(r"\b2\s*(?:,|[x×])\s*3\b", label), label
        assert "float32" in label
    scalar_label = nodes[loss_id]["label"]
    assert re.search(r"\(\s*,?\s*\)|\[\s*\]|\bscalar\b", scalar_label, re.IGNORECASE)


@pytest.mark.parametrize("show_data", [False, True], ids=["hide-data", "show-data"])
@pytest.mark.parametrize("show_grad", [False, True], ids=["hide-grad", "show-grad"])
def test_dot_data_and_grad_previews_are_independent(show_data, show_grad):
    """D4, D9, D25: a leaf's values and gradients appear under separate flags."""
    x = dc.tensor([17.0], requires_grad=True)
    x.name = "preview_leaf"
    root = (x * dc.tensor([23.0])).sum()
    root.backward()

    nodes = _nodes(viz.to_dot(root, show_data=show_data, show_grad=show_grad))
    label = nodes[_named_node(nodes, x.name)]["label"]
    values = {float(token) for token in _NUMBER.findall(label)}
    assert (17.0 in values) == show_data, label
    assert (23.0 in values) == show_grad, label


def test_render_missing_dot_saves_source_and_names_install_command(tmp_path, monkeypatch):
    """D2, D25: use a DOT fallback and identify how to install the missing executable."""
    monkeypatch.setenv("PATH", str(tmp_path))
    out = tmp_path / "graph.svg"
    x = dc.tensor(2.0, requires_grad=True)
    install = (
        r"(?i)\b(?:(?:apt(?:-get)?|brew|dnf|yum|winget|choco|conda)\s+install|pacman\s+-S)"
        r"\b[^\n]*\bgraphviz\b"
    )
    with pytest.raises((RuntimeError, OSError, ImportError, ValueError), match=install):
        viz.render(x * x, out)

    dot_files = list(tmp_path.glob("*.dot"))
    assert len(dot_files) == 1
    assert _nodes(dot_files[0].read_text(encoding="utf-8"))
