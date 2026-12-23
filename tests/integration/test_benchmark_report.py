"""docs/BENCHMARK_RESULTS.md is exactly what ``scripts/make_benchmark_report.py`` makes of the
committed raw files, and the script refuses files other than those that were committed. No torch,
no measurement; only the chart test needs matplotlib."""

import importlib
import json
import re
import shutil
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs" / "BENCHMARK_RESULTS.md"
IMAGES = ROOT / "docs" / "images" / "bench"


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("make_benchmark_report")


@pytest.fixture
def results(report: ModuleType, tmp_path: Path) -> Path:
    """A copy of the final run that a test may damage."""
    source = report.latest_results()
    return Path(shutil.copytree(source, tmp_path / source.name))


def _refused(report: ModuleType, tmp_path: Path, *options: str) -> str:
    """Run the script, which must fail without writing anything; returns its message."""
    out, images = tmp_path / "report.md", tmp_path / "images"
    with pytest.raises(SystemExit) as error:
        report.main(["--out", str(out), "--images", str(images), *options])
    assert not out.exists() and not images.exists()
    return str(error.value)


def test_report_is_reproduced_byte_for_byte(report: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "report.md"
    report.main(["--no-charts", "--out", str(out)])
    assert out.read_bytes() == REPORT.read_bytes(), (
        "docs/BENCHMARK_RESULTS.md is not what the script writes: "
        "run python scripts/make_benchmark_report.py"
    )


@pytest.mark.parametrize(
    "name", ["mnist_compare_mlp/mnist_compare_threads-1.json", "mnist_mlp/model.npz"]
)
def test_changed_raw_file_is_refused(
    report: ModuleType, results: Path, tmp_path: Path, name: str
) -> None:
    """Also a file that the report takes no number from: the run is accepted whole or not at all."""
    path = results / name
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    path.write_bytes(content)
    message = _refused(report, tmp_path, "--results", str(results))
    assert "checksum mismatch" in message and name in message


def test_missing_raw_file_is_refused(report: ModuleType, results: Path, tmp_path: Path) -> None:
    (results / "ops" / "output.txt").unlink()
    message = _refused(report, tmp_path, "--results", str(results))
    assert "cannot read" in message and "ops/output.txt" in message


def test_changed_thread_diagnosis_is_refused(report: ModuleType, tmp_path: Path) -> None:
    changed = tmp_path / "threads.json"
    changed.write_bytes(report.THREADS.read_bytes() + b"\n")
    message = _refused(report, tmp_path, "--threads-file", str(changed))
    assert "checksum mismatch" in message and "threads.json" in message


def test_incomplete_run_is_refused(report: ModuleType, results: Path, tmp_path: Path) -> None:
    path = results / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) | {"status": "failed"}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert "not complete" in _refused(report, tmp_path, "--results", str(results))


def test_unsupported_claim_is_refused(report: ModuleType) -> None:
    assert report.claim(True, "text") == "text"
    with pytest.raises(report.ReportError, match="do not support"):
        report.claim(False, "text")


def test_report_shows_every_chart(report: ModuleType) -> None:
    shown = re.findall(r"\(images/bench/([^)]+)\)", REPORT.read_text(encoding="utf-8"))
    assert sorted(shown) == sorted(report.CHARTS) == sorted(p.name for p in IMAGES.iterdir())


def test_charts_are_drawn_from_the_raw_files(report: ModuleType, tmp_path: Path) -> None:
    """Drawn, not compared: the bytes of a PNG depend on the matplotlib version."""
    pytest.importorskip("matplotlib")
    report.write_charts(report.Raw(report.latest_results()), tmp_path)
    for name in report.CHARTS:
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")
