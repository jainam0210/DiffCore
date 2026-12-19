"""DOT/SVG graph visualisation (D25): node kinds and styles, edges, labels, gradient-merge marks,
behaviour after backward, render with and without Graphviz, and the committed example graphs
written by scripts/make_graph_examples.py."""

import importlib.util
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn, viz

ROOT = Path(__file__).resolve().parents[2]
NODE = re.compile(r'^  (t\d+|op\d+) \[label="((?:[^"\\]|\\.)*)", (.*)\];$')
EDGE = re.compile(r"^  (t\d+|op\d+) -> (t\d+|op\d+);$")
HAS_DOT = shutil.which("dot") is not None


def parse(dot: str) -> tuple[dict[str, tuple[str, str]], list[tuple[str, str]]]:
    """``{node_id: (label with real newlines, attributes)}`` and the edge list, asserting that
    every body line is a node, an edge or a known header line."""
    lines = dot.splitlines()
    assert lines[0] == "digraph diffcore {" and lines[-1] == "}"
    nodes, edges = {}, []
    for line in lines[1:-1]:
        if m := NODE.match(line):
            label = m.group(2).replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\")
            nodes[m.group(1)] = (label, m.group(3))
        elif m := EDGE.match(line):
            edges.append((m.group(1), m.group(2)))
        else:
            assert line.strip().startswith(("graph [", "node [", "edge [")), line
    for a, b in edges:
        assert a in nodes and b in nodes
    return nodes, edges


def by_label(nodes, first_line: str) -> tuple[str, tuple[str, str]]:
    matches = [(k, v) for k, v in nodes.items() if v[0].split("\n")[0] == first_line]
    assert len(matches) == 1, (first_line, nodes)
    return matches[0]


def example() -> tuple[dc.Tensor, dict[str, dc.Tensor]]:
    """``out = sum(relu(x @ w.T + b) * c)`` with a Parameter, an input that requires grad, a
    constant ndarray operand and named intermediates."""
    w = nn.Parameter(np.array([[1.0, -2.0], [0.5, 1.0], [-1.0, 1.0]]))
    w.name = "w"
    x = dc.tensor(np.array([[1.0, 2.0]]), dtype=dc.float64, requires_grad=True)
    x.name = "x"
    b = dc.tensor(np.array([0.1, 0.2, 0.3]), dtype=dc.float64)  # input without grad
    b.name = "b"
    h = dc.relu(x @ w.T + b)
    h.name = "h"
    out = (h * np.array([1.0, 2.0, 3.0])).sum()
    out.name = "out"
    return out, {"w": w, "x": x, "b": b, "h": h}


def test_node_kinds_styles_and_edges() -> None:
    out, _ = example()
    nodes, edges = parse(viz.to_dot(out))
    ops = sorted(v[0] for k, v in nodes.items() if k.startswith("op"))
    assert ops == ["Add", "MatMul", "Mul", "ReLU", "Sum", "Transpose"]
    assert all(
        "shape=ellipse" in v[1] and "#f4cccc" in v[1]
        for k, v in nodes.items()
        if k.startswith("op")
    )
    _, (label, attrs) = by_label(nodes, "w")
    assert "parameter (3, 2) float64" in label and "#cfe2f3" in attrs
    _, (label, attrs) = by_label(nodes, "x")
    assert "input (1, 2) float64" in label and "#d9ead3" in attrs and "dashed" not in attrs
    _, (label, attrs) = by_label(nodes, "b")
    assert "input (no grad) (3,) float64" in label and "dashed" in attrs
    h_id, (label, attrs) = by_label(nodes, "h")
    assert "intermediate (1, 3) float64" in label and "rounded" in attrs
    root_id, (label, attrs) = by_label(nodes, "out")
    assert root_id == "t0" and "output () float64" in label and "penwidth=2.5" in attrs
    # the constant multiplier (an ndarray operand) appears as an unnamed no-grad input
    consts = [v for v in nodes.values() if v[0].startswith("input (no grad) (3,)")]
    assert len(consts) == 1
    # 6 ops, each with one output edge; inputs: Transpose 1, MatMul 2, Add 2, ReLU 1, Mul 2, Sum 1
    assert len(edges) == 6 + 9
    # 6 ops and 10 tensors: w, x, b, the constant, w.T, x @ w.T, + b, h, h * c, out
    assert len(nodes) == 6 + 10
    producer = {b: a for a, b in edges if a.startswith("op")}
    assert nodes[producer[h_id]][0] == "ReLU" and nodes[producer[root_id]][0] == "Sum"
    assert all(t not in producer for t in (by_label(nodes, n)[0] for n in ("w", "x", "b")))


def test_labels_values_gradients_and_max_elems_after_backward() -> None:
    out, ts = example()
    out.backward()  # frees the graph; parent links survive (D9)
    assert out._ctx.freed
    nodes, _ = parse(viz.to_dot(out, show_data=True, max_elems=2))
    w_label = by_label(nodes, "w")[1][0]
    assert "data [1, -2, ...]" in w_label
    assert f"grad [{ts['w'].grad.ravel()[0]:.4g}, {ts['w'].grad.ravel()[1]:.4g}, ...]" in w_label
    x_label = by_label(nodes, "x")[1][0]
    assert (
        f"grad [{ts['x'].grad[0, 0]:.4g}, {ts['x'].grad[0, 1]:.4g}]" in x_label
    )  # 2 values, no ...
    assert "grad [" not in by_label(nodes, "h")[1][0]  # non-leaf without retain_grad: no .grad
    assert f"data {out.item():.4g}" in by_label(nodes, "out")[1][0]  # 0-d: a bare number
    hidden, _ = parse(viz.to_dot(out, show_data=False, show_grad=False))
    for label, _ in hidden.values():
        assert not any(line.startswith(("grad ", "data ")) for line in label.split("\n"))


def test_retained_gradient_of_an_intermediate_is_shown() -> None:
    out, ts = example()
    ts["h"].retain_grad()
    out.backward()
    label = by_label(parse(viz.to_dot(out))[0], "h")[1][0]
    assert "grad [1, 2, 3]" in label  # d out / d h is the constant multiplier


def test_merge_points_are_marked() -> None:
    x = dc.tensor(2.0, dtype=dc.float64, requires_grad=True)
    x.name = "x"
    y = x * x + x  # x feeds Mul twice and Add once: three backward paths
    nodes, _ = parse(viz.to_dot(y))
    label, attrs = by_label(nodes, "x")[1]
    assert "grad sums 3 paths" in label and 'color="#990000"' in attrs
    assert sum("grad sums" in v[0] for v in nodes.values()) == 1


def test_shared_parameter_across_layers_is_one_node() -> None:
    lin = nn.Linear(2, 2)
    lin.weight.name = "W"
    out = lin(lin(dc.randn(1, 2))).sum()
    nodes, _ = parse(viz.to_dot(out))
    assert "grad sums 2 paths" in by_label(nodes, "W")[1][0]


def test_no_grad_tensor_is_a_single_node() -> None:
    t = dc.tensor([1.0, 2.0])
    nodes, edges = parse(viz.to_dot(t, show_data=True))
    assert list(nodes) == ["t0"] and edges == []
    assert nodes["t0"][0] == "input (no grad) (2,) float32\ndata [1, 2]"


def test_names_are_escaped_and_output_is_deterministic() -> None:
    x = dc.tensor(1.0, requires_grad=True)
    x.name = 'say "hi" \\ bye\nnext'
    y = dc.exp(x)
    dot = viz.to_dot(y)
    assert dot == viz.to_dot(y)
    nodes, _ = parse(dot)
    assert any(v[0].startswith('say "hi" \\ bye\nnext\n') for v in nodes.values())


def test_integer_and_bool_values_format() -> None:
    nodes, _ = parse(viz.to_dot(dc.tensor([1, 2, 3]), show_data=True))
    assert "data [1, 2, 3]" in nodes["t0"][0] and "int64" in nodes["t0"][0]
    nodes, _ = parse(viz.to_dot(dc.tensor([True, False]), show_data=True))
    assert "data [True, False]" in nodes["t0"][0]


def test_deep_graph_does_not_recurse() -> None:
    x = dc.tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0
    nodes, edges = parse(viz.to_dot(y, show_grad=False))
    assert len(nodes) == 5001 + 5000 and len(edges) == 2 * 5000


def test_to_dot_validation() -> None:
    with pytest.raises(TypeError, match="expects a Tensor"):
        viz.to_dot(np.ones(2))
    with pytest.raises(ValueError, match="max_elems"):
        viz.to_dot(dc.ones(2), max_elems=0)


def test_render_without_dot_writes_source_and_names_install_command(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(viz.shutil, "which", lambda name: None)
    out, _ = example()
    with pytest.raises(
        RuntimeError, match=r"Graphviz 'dot' binary was not found.*apt install graphviz"
    ):
        viz.render(out, tmp_path / "graph.svg")
    source = (tmp_path / "graph.dot").read_text()
    assert source == viz.to_dot(out)
    assert not (tmp_path / "graph.svg").exists()


def test_render_rejects_bad_format(tmp_path) -> None:
    with pytest.raises(ValueError, match="alphanumeric"):
        viz.render(dc.ones(1), tmp_path / "g.svg", format="svg; rm -rf")


@pytest.mark.skipif(not HAS_DOT, reason="Graphviz dot binary not installed")
def test_render_svg_with_dot(tmp_path) -> None:
    out, _ = example()
    out.backward()
    path = viz.render(out, tmp_path / "graph.svg", show_data=True)
    assert path == tmp_path / "graph.svg"
    svg = ET.parse(path).getroot()
    assert svg.tag.endswith("svg")
    texts = " ".join(t.text or "" for t in svg.iter() if t.tag.endswith("text"))
    for word in ("MatMul", "ReLU", "parameter (3, 2) float64", "out"):
        assert word in texts


@pytest.mark.skipif(not HAS_DOT, reason="Graphviz dot binary not installed")
def test_render_reports_dot_failure(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="dot exited with code"):
        viz.render(dc.ones(1), tmp_path / "g.out", format="nosuchformat")


# ------------------------------------------------------------------ example graphs (SPEC 3.6)
def load_script():
    spec = importlib.util.spec_from_file_location(
        "make_graph_examples", ROOT / "scripts" / "make_graph_examples.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_scalar_graph() -> None:
    script = load_script()
    z = script.scalar_graph()
    nodes, edges = parse(viz.to_dot(z, show_data=True))
    assert sorted(v[0] for k, v in nodes.items() if k.startswith("op")) == ["Add", "Mul", "Pow"]
    x_label = by_label(nodes, "x")[1][0]
    assert "data 2" in x_label and "grad 7" in x_label and "grad sums 2 paths" in x_label
    assert "grad 2" in by_label(nodes, "y")[1][0]
    assert "data 10" in by_label(nodes, "z")[1][0]


def test_example_mlp_graph() -> None:
    script = load_script()
    nodes, _ = parse(viz.to_dot(script.mlp_graph()))
    params = sorted(v[0].split("\n")[0] for v in nodes.values() if "parameter" in v[0])
    assert params == ["0.bias", "0.weight", "2.bias", "2.weight"]
    ops = [v[0] for k, v in nodes.items() if k.startswith("op")]
    assert {"CrossEntropy", "Mean", "ReLU", "MatMul", "Add"} <= set(ops)
    assert all("grad [" in v[0] for v in nodes.values() if "parameter" in v[0])


def test_example_shared_graph_marks_merges() -> None:
    script = load_script()
    nodes, _ = parse(viz.to_dot(script.shared_graph()))
    merged = sorted(v[0].split("\n")[0] for v in nodes.values() if "grad sums 2 paths" in v[0])
    assert merged == ["h1", "shared.bias", "shared.weight"]


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("scalar_expression", ["x * y", "x ** 2", "grad 7", "grad sums 2 paths"]),
        ("mlp_cross_entropy", ["CrossEntropy", "0.weight", "2.bias", "loss"]),
        ("shared_branching", ["shared.weight", "h1 + h2 (skip)", "grad sums 2 paths"]),
    ],
)
def test_committed_example_svgs(name: str, words: list[str]) -> None:
    """The three SVGs from scripts/make_graph_examples.py are committed and contain the graph
    (pixel output depends on the Graphviz version, so text content is checked, not bytes)."""
    path = ROOT / "docs" / "images" / "graphs" / f"{name}.svg"
    root = ET.parse(path).getroot()
    assert root.tag.endswith("svg")
    texts = " ".join(t.text or "" for t in root.iter() if t.tag.endswith("text"))
    for word in words:
        assert word in texts, (name, word)
