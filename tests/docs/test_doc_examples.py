"""Keep the hand-written docs (``DOCS`` below) in step with the code.

Every ```python block is executed exactly as written, in its own empty namespace, so each one can be
pasted into a fresh interpreter. A ```text block that directly follows a python block (only blank
lines between) is that block's expected output and must match its stdout. A block that prints must
have one, and a block that prints nothing must contain an ``assert``. NumPy warnings are errors.

The remaining tests check what the prose points at: relative links with their anchors, repository
paths in backticks, the functions named next to a link to a source file, and
``tests/...::test_name`` references. SPEC.md may tick a box only if it names existing test files.
No torch, no network."""

import ast
import contextlib
import io
import re
import warnings
from pathlib import Path
from typing import NamedTuple

import pytest

import diffcore as dc

ROOT = Path(__file__).resolve().parents[2]
MATH = ROOT / "docs" / "MATHEMATICAL_FOUNDATIONS.md"
GUIDE = ROOT / "docs" / "LEARNING_GUIDE.md"
DOCS = [MATH, GUIDE] + [
    ROOT / "docs" / name
    for name in ("ARCHITECTURE.md", "HANDS_ON_ISSUES.md", "LIMITATIONS.md", "TECHNICAL_QA.md")
]


class Block(NamedTuple):
    doc: Path
    line: int  # 1-based line of the first line of code
    code: str
    expected: str | None  # contents of the ```text block that follows, if any


def _fences(doc: Path) -> list[tuple[int, int, str, str]]:
    """``(first_line, last_line, language, body)`` of every fenced block, 1-based and including
    the fences themselves."""
    fences, start, language = [], None, ""
    lines = doc.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.lstrip().startswith("```"):
            continue
        if start is None:
            start, language = number, line.lstrip()[3:].strip()
            runs = language != "python" or line.startswith("```")
            assert runs, f"{doc.name}:{number}: indented python blocks are not run"
        else:
            fences.append((start, number, language, "\n".join(lines[start : number - 1]) + "\n"))
            start = None
    assert start is None, f"{doc.name}:{start}: fence is never closed"
    return fences


def _python_blocks(doc: Path) -> list[Block]:
    lines = doc.read_text(encoding="utf-8").splitlines()
    fences = _fences(doc)
    blocks = []
    for i, (first, last, language, body) in enumerate(fences):
        if language != "python":
            continue
        expected = None
        if i + 1 < len(fences) and fences[i + 1][2] == "text":
            if not "".join(lines[last : fences[i + 1][0] - 1]).strip():
                expected = fences[i + 1][3]
        blocks.append(Block(doc, first + 1, body, expected))
    return blocks


BLOCKS = [block for doc in DOCS for block in _python_blocks(doc)]


@pytest.mark.parametrize("block", BLOCKS, ids=lambda b: f"{b.doc.stem}-line{b.line}")
def test_python_block_runs_as_written(
    block: Block, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # blocks may write files
    generator = dc.random.get_generator()
    state = generator.bit_generator.state
    # Leading newlines make traceback line numbers those of the Markdown file.
    code = compile("\n" * (block.line - 1) + block.code, str(block.doc), "exec")
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout), warnings.catch_warnings():
            warnings.simplefilter("error")
            exec(code, {"__name__": "__main__"})
        assert dc.is_grad_enabled(), "the block left grad mode disabled"
    finally:
        dc.set_grad_enabled(True)
        generator.bit_generator.state = state
    printed = stdout.getvalue()
    if block.expected is None:
        assert not printed, f"add a ```text block with the expected output:\n{printed}"
        assert re.search(r"^\s*assert ", block.code, re.M), "the block checks nothing"
    else:
        assert printed == block.expected


def _anchors(doc: Path) -> set[str]:
    """GitHub's anchor of every heading of a Markdown file."""
    titles = re.findall(r"^#+ (.+)$", doc.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"[^\w\- ]", "", t.lower()).strip().replace(" ", "-") for t in titles}


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.stem)
def test_relative_links_resolve(doc: Path) -> None:
    text = doc.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        path, _, anchor = target.partition("#")
        if path.startswith("http"):
            continue
        linked = doc.parent / path if path else doc
        assert linked.exists(), f"broken link {target}"
        assert not anchor or anchor in _anchors(linked), f"no heading for {target}"
    for path in re.findall(r"`((?:src|tests|docs|examples|benchmarks|scripts)/[^`\s:]*)", text):
        assert (ROOT / path).exists(), f"`{path}` does not exist"


def _definitions(path: Path) -> set[str]:
    """Module-level names of a source file, plus ``Class.member`` for class bodies."""

    def names(body: list[ast.stmt]) -> set[str]:
        found: set[str] = set()
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                found.add(node.name)
            elif isinstance(node, ast.Assign):
                found |= {t.id for t in node.targets if isinstance(t, ast.Name)}
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                found.add(node.target.id)
        return found

    tree = ast.parse(path.read_text(encoding="utf-8"))
    members = {
        f"{node.name}.{name}"
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for name in names(node.body)
    }
    return names(tree.body) | members


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.stem)
def test_named_functions_exist(doc: Path) -> None:
    """Every name in ``[`path.py`](../path.py): `name`, `Class.method``` and in
    ```name` in [`path.py`](../path.py)`` is defined in that file."""
    text = doc.read_text(encoding="utf-8")
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    pattern = r"\]\(\.\./([\w/]+\.py)\):((?: `[^`]+`,?)+)"
    found = [match for p in paragraphs for match in re.findall(pattern, p)]
    pattern = r"((?:`[^`]+`(?: and |, )?)+) in \[`[^`]+`\]\(\.\./([\w/]+\.py)\)"
    found += [(path, names) for p in paragraphs for names, path in re.findall(pattern, p)]
    assert found or doc.stem in ("HANDS_ON_ISSUES", "LIMITATIONS")  # these cite whole files
    for path, listed in found:
        names = {name.partition("(")[0] for name in re.findall(r"`([^`]+)`", listed)}
        missing = names - _definitions(ROOT / path)
        assert not missing, f"{path} does not define {sorted(missing)}"
    for path, name in re.findall(r"`(tests/[\w/]+\.py)::(\w+)", text):
        assert name in _definitions(ROOT / path), f"{path}::{name} does not exist"


def test_every_ticked_spec_item_names_its_tests() -> None:
    scope = (ROOT / "SPEC.md").read_text(encoding="utf-8")
    scope = scope.split("\n## 3. ")[1].split("\n## 4. ")[0]
    items = re.findall(r"^- \[([ x])\] (.*?)(?=^- \[|^#|\Z)", scope, re.M | re.S)
    assert len(items) == 24
    for mark, text in items:
        files = re.findall(r"`(tests/[\w/]+\.py)`", text)
        assert files if mark == "x" else not files, text
        assert all((ROOT / f).is_file() for f in files), text


def test_every_derivation_names_its_code_and_has_an_example() -> None:
    sections = re.split(r"^## (?=\d+\. )", MATH.read_text(encoding="utf-8"), flags=re.M)[1:]
    assert len(sections) == 23
    for section in sections:
        title = section.splitlines()[0]
        assert "**In the code:** [`" in section, title
        assert "```python\n" in section, title


def test_guide_has_fifteen_complete_stages() -> None:
    parts = re.split(r"^## ", GUIDE.read_text(encoding="utf-8"), flags=re.M)
    stages = [p for p in parts if p.startswith("Stage ")]
    assert [int(re.match(r"Stage (\d+)", s)[1]) for s in stages] == list(range(1, 16))
    for stage in stages:
        for heading in ("Why it exists", "Read, in order", "Worked example", "Exercises"):
            assert f"**{heading}" in stage, f"{stage.splitlines()[0]}: {heading}"
        assert "<details>" in stage and "**Common mistakes" in stage, stage.splitlines()[0]
    assert len(re.findall(r"^### Walkthrough", "".join(parts), re.M)) == 3
