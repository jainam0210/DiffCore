"""The benchmark harness (D30) and quick in-process runs of the benchmark workers that need
neither torch nor MNIST. torch is forced off here (tests/integration is torch-free), so only the
DiffCore, NumPy and finite-difference columns are exercised; ``ops.py`` (about 20 s even with
``--quick``) and ``mnist_compare.py`` (needs torch) are covered by the import smoke test in
``test_examples.py`` and by their ``--quick`` runs."""

import argparse
import importlib
import json
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    module = importlib.import_module("_bench")
    monkeypatch.setattr(module, "optional_torch", lambda: None)
    for var in module.THREAD_VARS:  # already pinned: main() must not re-execute the process
        monkeypatch.setenv(var, "1")
    return module


def _quick() -> argparse.Namespace:
    return argparse.Namespace(quick=True, threads="1", out=None)


def test_strip_options(bench: ModuleType) -> None:
    argv = ["--quick", "--threads", "1", "--out=x", "--runs", "2", "--out", "y"]
    assert bench._strip_options(argv, ("--threads", "--out")) == ["--quick", "--runs", "2"]


def test_thread_env(bench: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    pinned = bench.thread_env("1")
    assert all(pinned[v] == "1" for v in bench.THREAD_VARS)
    free = bench.thread_env("default")
    assert not any(v in free for v in bench.THREAD_VARS)


def test_summarize_and_time_call(bench: ModuleType) -> None:
    s = bench.summarize([4.0, 1.0, 3.0, 2.0, 5.0])
    assert (s["median"], s["q1"], s["q3"], s["iqr"]) == (3.0, 2.0, 4.0, 2.0)
    assert bench.summarize([7.0])["iqr"] == 0.0
    calls = []
    t = bench.time_call(lambda: calls.append(1), repeat=3, min_time=0.001)
    assert len(t["samples"]) == 3 and t["median"] > 0 and t["number"] >= 1
    # warm-up calls, the calibration of ``number``, then 3 repeats of ``number`` calls each
    assert len(calls) >= bench.WARMUP + 1 + 3 * t["number"]


def test_main_writes_raw_json_with_environment(bench: ModuleType, tmp_path: Path) -> None:
    out = bench.main(
        "demo",
        "demo",
        lambda args: {"value": 1.5},
        argv=["--quick", "--threads", "1", "--out", str(tmp_path)],
    )
    assert out == tmp_path
    record = json.loads((tmp_path / "demo_threads-1.json").read_text())
    assert record["quick"] is True and record["threads"] == "1"
    assert record["results"] == {"value": 1.5}
    env = record["environment"]
    for key in ("cpu", "os", "python", "numpy", "diffcore", "torch", "blas", "threads", "git"):
        assert key in env
    assert env["threads"]["env"] == dict.fromkeys(bench.THREAD_VARS, "1")


def test_new_results_dir_marks_quick_runs(bench: ModuleType) -> None:
    assert bench.new_results_dir(True).name.endswith("-quick")
    assert bench.new_results_dir(False).parent == ROOT / "benchmarks" / "results"


def test_optimizers_quick(bench: ModuleType) -> None:
    optimizers = importlib.import_module("optimizers")
    result = optimizers.run(_quick())
    for name, rows in result["problems"].items():
        assert rows.pop("identical_start") is True
        assert set(rows) == {"SGD", "SGD+momentum", "Adam", "AdamW"}
        for row in rows.values():
            assert len(row["loss_curve"]) == optimizers.QUICK_STEPS[name]
            assert row["final_loss"] < row["loss_curve"][0]


def test_autograd_overhead_quick(bench: ModuleType) -> None:
    overhead = importlib.import_module("autograd_overhead")
    result = overhead.run(_quick())
    depth = result["depth"]
    assert [row["nodes"] for row in depth.values()] == [10, 100, 1000]
    # memory grows with the number of nodes kept alive until backward
    peaks = [row["tracemalloc_peak_bytes"] for row in depth.values()]
    assert peaks == sorted(peaks)


def test_grad_accuracy_quick_matches_finite_differences(
    bench: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    grad_accuracy = importlib.import_module("grad_accuracy")
    monkeypatch.setattr(grad_accuracy, "optional_torch", lambda: None)
    result = grad_accuracy.run(_quick())
    assert len(result["ops"]) >= 40
    for name, rows in result["ops"].items():
        row = rows["float64"]
        assert row["dc_vs_torch"] is None
        err = row["dc_vs_fd"]  # float64 analytic vs central differences: D27's rtol 1e-4
        assert err["max_rel"] < 1e-4, (name, err)
