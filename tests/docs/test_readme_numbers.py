"""Keep README.md honest: its numbers, its links (and those of docs/ARCHITECTURE.md) and its
quick start.

A *claim* is a table row, list item or paragraph of the README that links to one of the documents
in ``EVIDENCE``. Every number in a claim must appear verbatim in the section (or document) it links
to, and the results and ratio tables may only hold such rows. Every relative link must resolve,
anchors included. The Python blocks run as written and print the text block below them.
No torch, no network."""

import contextlib
import io
import re
from pathlib import Path

import pytest

import diffcore as dc

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS = "docs/BENCHMARK_RESULTS.md"
EVIDENCE = {RESULTS, "docs/MUTATION_AUDIT.md", "REVIEW.md"}

# Written on another branch (step 9, lane B). Lane B also adds docs/HANDS_ON_ISSUES.md, so once
# that file is here the branches are merged and the link has to resolve like any other.
FROM_LANE_B = {"docs/TECHNICAL_QA.md"}
LANE_B_MERGED = (ROOT / "docs" / "HANDS_ON_ISSUES.md").exists()

FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.M | re.S)
LINK = re.compile(r"\]\(([^)\s]+)\)")
# Not part of a word, so the digits of float32, D105 and test_x2 are not numbers.
NUMBER = re.compile(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]?\d+)?(?![\w]|[.,]\d)")
PROSE = FENCE.sub("", README)
LINKED_DOCS = ("README.md", "docs/ARCHITECTURE.md")


def _headings(text: str) -> list[tuple[int, str, int]]:
    """``(level, GitHub anchor, offset)`` of every heading outside code blocks."""
    text = FENCE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)
    return [
        (len(m[1]), re.sub(r"[^\w\- ]", "", m[2].lower()).strip().replace(" ", "-"), m.start())
        for m in re.finditer(r"^(#+) (.+)$", text, re.M)
    ]


def _evidence(target: str) -> str:
    """The text a link points at: one section with its subsections, or the whole document."""
    path, _, anchor = target.partition("#")
    text = (ROOT / path).read_text(encoding="utf-8")
    if not anchor:
        return text
    headings = _headings(text)
    level, start = next((lv, at) for lv, slug, at in headings if slug == anchor)
    return text[start : next((at for lv, _, at in headings if at > start and lv <= level), None)]


def _numbers(text: str) -> set[str]:
    return set(NUMBER.findall(LINK.sub("]", text)))


def _tables() -> list[list[str]]:
    """Body rows of every README table (header and separator dropped)."""
    return [m[0].splitlines()[2:] for m in re.finditer(r"(?:^\|.*\n)+", PROSE, re.M)]


def _claims() -> list[str]:
    rows = [row for table in _tables() for row in table]
    text = re.sub(r"^\|.*\n", "\n", PROSE, flags=re.M)
    blocks = [b.strip() for b in re.split(r"\n\s*\n|\n(?=- )", text)]
    return [
        b for b in rows + blocks if any(t.partition("#")[0] in EVIDENCE for t in LINK.findall(b))
    ]


@pytest.mark.parametrize("claim", _claims(), ids=lambda c: re.sub(r"\W+", "-", c)[:50])
def test_numbers_are_copied_from_the_linked_section(claim: str) -> None:
    linked = [t for t in LINK.findall(claim) if t.startswith(("docs/", "REVIEW.md"))]
    found = set().union(*(_numbers(_evidence(t)) for t in linked))
    missing = _numbers(claim) - found
    assert not missing, f"{sorted(missing)} not in {linked}"


def test_result_tables_cite_their_section() -> None:
    """Between "## Results" and the next chapter, each row holds a number and links to a section."""
    chapter = re.search(r"^## Results\n(.*?)^## ", PROSE, re.M | re.S)
    assert chapter
    rows = [row for table in _tables() for row in table if row in chapter[1]]
    assert len(rows) >= 15
    for row in rows:
        assert _numbers(row), row
        assert any(t.startswith(RESULTS + "#") for t in LINK.findall(row)), row


def test_a_changed_number_is_noticed() -> None:
    """Guards the check itself: neighbours of a real number do not count as that number."""
    time = _numbers(_evidence(f"{RESULTS}#time"))
    assert {"1.34", "2.94"} <= time
    assert not {"1.3", "2.9", "1.35", ".94"} & time
    assert _numbers("float32, D105, 55,000 and 5.6e-14.") == {"55,000", "5.6e-14"}


def _local_links(doc: str) -> list[str]:
    text = FENCE.sub("", (ROOT / doc).read_text(encoding="utf-8"))
    targets = LINK.findall(text) + re.findall(r'src="([^"]+)"', text)
    return sorted({t for t in targets if not t.startswith(("http://", "https://"))})


@pytest.mark.parametrize(
    ("doc", "target"), [(doc, target) for doc in LINKED_DOCS for target in _local_links(doc)]
)
def test_relative_link_resolves(doc: str, target: str) -> None:
    path, _, anchor = target.partition("#")
    linked = (ROOT / doc).parent / path if path else ROOT / doc
    if path in FROM_LANE_B and not LANE_B_MERGED and not linked.exists():
        pytest.xfail(f"{path} comes from lane B and must exist after the merge")
    assert linked.exists(), f"broken link {target}"
    if anchor:
        text = linked.read_text(encoding="utf-8")
        assert anchor in {slug for _, slug, _ in _headings(text)}, f"no heading for {target}"


def _quick_start() -> list[tuple[str, str]]:
    fences = FENCE.findall(README)
    pairs = zip(fences, fences[1:], strict=False)
    return [(code, out) for (a, code), (b, out) in pairs if (a, b) == ("python", "text")]


def test_quick_start_prints_what_it_shows() -> None:
    examples = _quick_start()
    assert len(examples) == len(re.findall(r"^```python$", README, re.M)) == 2
    generator = dc.random.get_generator()
    state = generator.bit_generator.state
    try:
        for code, expected in examples:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exec(compile(code, "README.md", "exec"), {"__name__": "__main__"})
            assert stdout.getvalue() == expected
    finally:
        generator.bit_generator.state = state
