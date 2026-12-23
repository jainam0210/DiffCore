"""docs/BENCHMARK_RESULTS.md is exactly what ``scripts/make_benchmark_report.py`` makes of the
committed raw files, and the script refuses files other than those that were committed. No torch,
no measurement; only the chart test needs matplotlib."""

import hashlib
import importlib
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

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
    source = report.final_run()
    return Path(shutil.copytree(source, tmp_path / source.name))


def _refused(report: ModuleType, tmp_path: Path, *options: str) -> str:
    """Run the script, which must fail without writing anything; returns its message."""
    out, images = tmp_path / "report.md", tmp_path / "images"
    with pytest.raises(SystemExit) as error:
        report.main(["--out", str(out), "--images", str(images), *options])
    assert not out.exists() and not images.exists()
    return str(error.value)


def _edit(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    content = json.loads(path.read_text(encoding="utf-8"))
    change(content)
    path.write_text(json.dumps(content), encoding="utf-8")


ACCURACY = {  # per seed, invented
    "diffcore": [0.9700, 0.9730, 0.9710],
    "torch": [0.9705, 0.9726, 0.9712],
}


def _as_step_7c_run(folder: Path, slowdown: bool = True) -> None:
    """Turn a copy of the first final run into one in the format since D108: three seeds, AC power,
    recorded thread counts, constants and temperatures. Without ``slowdown``, the default thread
    setting is as fast as 1 thread and no epoch gets slower."""

    def comparison(record: dict[str, Any]) -> None:
        result = record["results"]
        result["seeds"] = [0, 1, 2]
        for row in result["timing_runs"] + result["memory_runs"]:
            i, torch = row["run_index"], row["framework"] == "torch"
            counts = record["environment"]["threads"]
            row["seed"] = i
            row["threads"] = {
                "openblas_num_threads": counts["openblas_num_threads"],
                "torch_num_threads": counts["torch_num_threads"] if torch else None,
            }
            if "test_accuracy" in row:
                row["test_accuracy"] = ACCURACY[row["framework"]][i]
                if not slowdown:
                    row["epoch_time_s"] = [1.0] * len(row["epoch_time_s"])
        for framework, summary in result["summary"].items():
            summary["test_accuracy"]["samples"] = sorted(ACCURACY[framework])
            if not slowdown:
                median = 1.0 if framework == "torch" else {"mlp": 1.4, "cnn": 3.0}[result["model"]]
                summary["time_per_epoch_s"] |= {"median": median, "q1": median, "q3": median}

    for path in folder.glob("*/*_threads-*.json"):
        count = 1 if path.stem.endswith("-1") else 22
        _edit(path, lambda r, n=count: r["environment"]["threads"].update(openblas_num_threads=n))
        if path.stem.startswith("mnist_compare"):
            _edit(path, comparison)

    def manifest(content: dict[str, Any]) -> None:
        content["timing_constants"] = {"WARMUP": 7}
        content["starts"][0]["machine"]["ac_power_online"] = True
        for step in content["steps"]:
            for key, celsius, mhz in (("cpu_start", 50.0, 800.0), ("cpu_end", 91.0, 3100.0)):
                speeds = {"min": 400.0, "median": mhz, "max": 4800.0}
                step[key] = {"temperature_c": {"x86_pkg_temp": celsius}, "mhz": speeds}
        for name in content["raw_files_sha256"]:
            digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
            content["raw_files_sha256"][name] = digest

    _edit(folder / "manifest.json", manifest)


def _rendered(report: ModuleType, results: Path) -> str:
    """The report with its line breaks removed, so that a sentence can be searched for."""
    return re.sub(r"\s+", " ", report.render(report.Raw(results)))


def test_report_follows_a_run_with_three_seeds(report: ModuleType, results: Path) -> None:
    _as_step_7c_run(results)
    text = _rendered(report, results)
    assert "| 1 thread | seed 1 | 0.9730 | 0.9726 | 0.9730 | 0.9726 |" in text
    assert "| 1 thread | mean (range) | 0.9713 (0.9700–0.9730) |" in text
    assert "varies by 21 to 30 of 10,000 test images" in text
    assert "With the same seed they differ by 2 to 5 images" in text
    assert "The means over the seeds differ by at most 1, which is within" in text
    assert "Each run has its own seed (0, 1 and 2)" in text and "**3 seeds.**" in text
    assert "same seed, and both" not in text and "**One seed.**" not in text
    assert "Both counts were read from the libraries in every run." in text
    assert "**Warm-up.** 7 untimed runs" in text  # the manifest's count, not today's code
    assert "battery" not in text.lower()
    assert "| `ops` | 50 | 800 | 91 | 3,100 |" in text
    assert "the CPU was at 91 °C (MLP) and 91 °C (CNN) when the comparisons ended" in text


def test_report_does_not_claim_a_slowdown_that_did_not_happen(
    report: ModuleType, results: Path
) -> None:
    assert "**Epochs get slower within a run.**" in _rendered(report, results)
    _as_step_7c_run(results, slowdown=False)
    text = _rendered(report, results)
    assert "**Epoch times within a run.**" in text and "**Epochs get slower" not in text
    assert "**Epoch times drift**" not in text
    assert "shows the slowdown for neither model" in text
    assert "does not slow DiffCore down in this run" in text


def test_worker_with_other_thread_counts_is_refused(report: ModuleType, results: Path) -> None:
    _as_step_7c_run(results)
    raw = report.Raw(results)
    raw.mnist("cnn", "default")["memory_runs"][0]["threads"]["openblas_num_threads"] = 4
    with pytest.raises(report.ReportError, match="thread counts"):
        report.render(raw)


def test_both_kinds_of_accuracy_have_their_own_table(report: ModuleType) -> None:
    """The comparison (every run) and the examples (one run each) must not be mixed up."""
    raw = report.Raw(report.final_run())
    text = REPORT.read_text(encoding="utf-8")
    sections = dict(part.split("\n", 1) for part in re.split(r"^#+ ", text, flags=re.M)[1:])
    parity = sections["Parity check (comparison with torch)"]
    examples = sections["Final example runs (tuned settings)"]
    for model in report.MODELS:
        assert f"| `mnist_{model}` |" in examples and f"mnist_{model}" not in parity
        assert f"| {raw.example(model)['test_accuracy']:.4f} |" in examples
        for framework in report.FRAMEWORKS:
            for accuracy in report.run_accuracies(raw, model, "1", framework):
                assert f"| {accuracy:.4f} |" in parity


def test_development_run_of_an_example_is_refused(report: ModuleType, results: Path) -> None:
    raw = report.Raw(results)
    step = next(s for s in raw.manifest["steps"] if s["name"] == "mnist_cnn")
    step["command"] += " --limit 100"
    with pytest.raises(report.ReportError, match="not a full --docs run"):
        raw.example("cnn")


def test_pointer_file_names_the_newest_run(report: ModuleType, tmp_path: Path) -> None:
    pointer = tmp_path / "final_run.txt"
    pointer.write_text("# comment\n\n20270102T000000Z-final\n20261223T175220Z-final\n")
    assert report.final_run(pointer, tmp_path) == tmp_path / "20270102T000000Z-final"
    for wrong in ("# nothing\n", "20270102T000000Z-quick\n", "../20270102T000000Z-final\n"):
        pointer.write_text(wrong)
        with pytest.raises(report.ReportError, match="must list"):
            report.final_run(pointer, tmp_path)
    with pytest.raises(report.ReportError, match="cannot read"):
        report.final_run(tmp_path / "missing", tmp_path)
    assert report.final_run().is_dir()  # the committed one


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
    report.write_charts(report.Raw(report.final_run()), tmp_path)
    for name in report.CHARTS:
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")
