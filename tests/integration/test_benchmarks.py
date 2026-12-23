"""The benchmark harness (D30) and quick in-process runs of the benchmark workers that need
neither torch nor MNIST. torch is forced off here (tests/integration is torch-free), so only the
DiffCore, NumPy and finite-difference columns are exercised. ``mnist_compare.py`` is tested on
synthetic digits with a DiffCore stand-in for the torch model; its real torch side and ``ops.py``
(about 20 s even with ``--quick``) are covered by the import smoke test in ``test_examples.py``
and by their ``--quick`` runs."""

import argparse
import importlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import diffcore as dc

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
    assert {"torch_num_threads", "openblas_num_threads"} <= set(env["threads"])


@pytest.mark.parametrize("threads", ["1", "2"])
def test_openblas_threads_follow_the_environment(bench: ModuleType, threads: str) -> None:
    if bench.openblas_threads() is None:
        pytest.skip("NumPy does not bundle OpenBLAS")
    if threads == "2" and (os.cpu_count() or 1) < 2:
        pytest.skip("needs 2 CPUs")
    env = {**os.environ, **dict.fromkeys(bench.THREAD_VARS, threads)}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "benchmarks"), str(ROOT / "src")])
    code = "import _bench; print(_bench.openblas_threads())"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.stdout.strip() == threads, done.stderr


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
            assert len(row["loss_curve"]) == optimizers.QUICK_STEPS[name] + 1
            assert row["initial_loss"] == row["loss_curve"][0]
            assert row["final_loss"] == row["loss_curve"][-1] < row["initial_loss"]


def test_optimizers_final_loss_is_the_updated_models(bench: ModuleType) -> None:
    """R20: a one-step run against the same update and forward written in NumPy."""
    optimizers = importlib.import_module("optimizers")
    row = optimizers.train("quadratic", "SGD", 1)
    rng = np.random.default_rng(0)
    w, d, target = rng.standard_normal(10), np.logspace(0, 2, 10), rng.standard_normal(10)

    def f(w: np.ndarray) -> float:
        return 0.5 * float(np.sum(d * (w - target) ** 2))

    updated = w - optimizers.LR["quadratic"]["SGD"] * d * (w - target)
    assert row["loss_curve"] == pytest.approx([f(w), f(updated)], rel=1e-12)
    assert row["final_loss"] == pytest.approx(f(updated), rel=1e-12)


def test_optimizers_threshold_reached_by_the_last_update_counts(bench: ModuleType) -> None:
    optimizers = importlib.import_module("optimizers")
    hit = optimizers.train("linear_regression", "SGD", 100)["steps_to_threshold"]
    assert 1 < hit < 100
    assert optimizers.train("linear_regression", "SGD", hit)["steps_to_threshold"] == hit
    assert optimizers.train("linear_regression", "SGD", hit - 1)["steps_to_threshold"] is None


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


# float32 ops whose backward only copies or moves the cotangent, so it is exact
@pytest.mark.parametrize("name", ["add", "neg", "reshape", "transpose", "where", "split"])
def test_grad_accuracy_float32_identity_derivative_control(bench: ModuleType, name: str) -> None:
    """R23: all paths start from the same float32 values, so an exact float32 gradient shows only
    the noise of central differences (about 1e-10). Rounding the inputs or the cotangent for the
    analytic path alone adds about 3e-8."""
    grad_accuracy = importlib.import_module("grad_accuracy")
    (case,) = [c for c in grad_accuracy.CASES if c.name == name]
    row = grad_accuracy.measure(case, "float32", None, seed=0)
    assert row["dc_vs_fd"]["max_abs"] < 2e-9


# D12's list of differentiable ops -> the benchmark cases that measure each one
D12_CASES = {
    "add": ["add"],
    "sub": ["sub"],
    "mul": ["mul", "broadcast_mul"],
    "div": ["div"],
    "neg": ["neg"],
    "pow": ["pow_scalar", "pow_scalar_base", "pow_tensor"],
    "matmul": ["matmul", "matmul_batched"],
    "getitem": ["getitem_repeated"],
    **{
        op: [op]
        for op in (
            "exp log sqrt abs clip maximum minimum where sum mean max min var std logsumexp dot "
            "transpose reshape broadcast_to cat stack split relu leaky_relu sigmoid tanh softmax "
            "log_softmax conv2d max_pool2d avg_pool2d"
        ).split()
    },
}
D12_WITHOUT_CASE = {"swapaxes", "flatten", "squeeze", "unsqueeze", "dropout"}


def test_grad_accuracy_covers_d12_or_says_why_not(
    bench: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    grad_accuracy = importlib.import_module("grad_accuracy")
    names = [c.name for c in grad_accuracy.CASES]
    assert len(names) == len(set(names))
    assert {c for cases in D12_CASES.values() for c in cases} <= set(names)
    assert set(grad_accuracy.NOT_MEASURED) == D12_WITHOUT_CASE
    # the output states the coverage too
    monkeypatch.setattr(grad_accuracy, "optional_torch", lambda: None)
    keep = [c for c in grad_accuracy.CASES if c.name in ("add", "conv2d")]
    monkeypatch.setattr(grad_accuracy, "CASES", keep)
    result = grad_accuracy.run(_quick())
    assert result["not_measured"] == grad_accuracy.NOT_MEASURED
    assert set(result["ops"]) == {"add"} and result["omitted_by_quick"] == ["conv2d"]


# --------------------------------------------------------------------------- memory monitor
def test_monitor_samples_only_inside_the_window(bench: ModuleType) -> None:
    """The readings are scripted: 900 before and after the window, 100 at its start, a rise to
    500 that is over before the window closes."""
    ours, theirs = multiprocessing.Pipe()
    rss, seen = {"now": 900}, threading.Event()

    def read() -> int:
        if rss["now"] == 500:
            seen.set()
        return rss["now"]

    def monitored() -> None:
        rss["now"] = 100
        with bench.monitored_window(theirs):
            rss["now"] = 500
            seen.wait(10)
            rss["now"] = 200
        rss["now"] = 900

    thread = threading.Thread(target=monitored)
    thread.start()
    result = bench.monitor_rss(ours, read, interval=0.001)
    thread.join(10)
    assert not thread.is_alive()
    assert result["rss_baseline_bytes"] == 100 and result["rss_sampled_max_bytes"] == 500
    assert result["rss_increase_bytes"] == 400 and result["rss_interval_s"] == 0.001
    assert result["rss_samples"] >= 2
    assert 0 < result["rss_largest_gap_s"] <= result["rss_window_s"]


CHILD = """
import sys, time
from multiprocessing.connection import Connection
import numpy as np
from _bench import monitored_window, process_lifetime_peak_rss

def touch(mib):
    block = np.ones(mib * 2**17)  # float64: 2**17 values per MiB
    time.sleep(0.05)              # freed on return, before the caller goes on

touch(200)
with monitored_window(Connection(int(sys.argv[1]))):
    touch(40)
touch(200)
print(process_lifetime_peak_rss()[0])
"""


def test_monitor_sees_memory_freed_within_a_step(bench: ModuleType) -> None:
    """R22: 40 MiB that exist only inside a step are seen; 200 MiB outside the window are not,
    but do count in the process-lifetime peak."""
    psutil = pytest.importorskip("psutil")
    ours, theirs = multiprocessing.Pipe()
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'benchmarks'}"}
    fd = theirs.fileno()
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(fd)], pass_fds=[fd], env=env, stdout=subprocess.PIPE
    )
    with child:
        theirs.close()
        with ours:
            process = psutil.Process(child.pid)
            result = bench.monitor_rss(ours, lambda: process.memory_info().rss)
        lifetime = int(child.stdout.read())
    mib = 2**20
    assert child.returncode == 0
    assert 35 * mib < result["rss_increase_bytes"] < 80 * mib
    assert lifetime - result["rss_baseline_bytes"] > 180 * mib


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="VmHWM is Linux only")
def test_lifetime_peak_is_not_inherited_from_the_parent(bench: ModuleType) -> None:
    """``ru_maxrss`` survives exec: a small child of a large parent would report the parent."""
    ballast = np.ones(300 * 2**17)  # 300 MiB in this process while the child starts
    code = "from _bench import process_lifetime_peak_rss as p; print(*p())"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "benchmarks")}
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    peak, source = done.stdout.split()
    assert source == "VmHWM" and int(peak) < ballast.nbytes


# --------------------------------------------------------------------------- mnist_compare
def _worker_args(framework: str, mode: str = "timing", **changes: Any) -> argparse.Namespace:
    args = {"framework": framework, "mode": mode, "run_index": 0, "epochs": 1, "seed": 0}
    args |= {"model": "mlp", "threads": "1", "synthetic": True}
    args |= {"train_subset": 256, "root": None}
    return argparse.Namespace(**(args | changes))


def _stand_in(mnist_compare: ModuleType, corrupt: bool) -> Any:
    """A replacement for ``_torch_fns``: a separate model loaded from the initial state, with its
    first weight matrix zeroed after loading if ``corrupt`` (the review's scenario)."""

    def torch_fns(initial: dict[str, np.ndarray], threads: str, name: str) -> Any:
        model = mnist_compare.build(name)
        model.load_state_dict(initial)
        if corrupt:
            next(iter(model.parameters())).data[...] = 0
        return mnist_compare._diffcore_fns(model, mnist_compare.LR[name])

    return torch_fns


def test_parameters_sha256_covers_names_shapes_dtypes_and_values(bench: ModuleType) -> None:
    sha = importlib.import_module("mnist_compare").parameters_sha256
    w, b = np.arange(6, dtype=np.float32).reshape(2, 3), np.zeros(2, dtype=np.float32)
    changed = w.copy()
    changed[1, 2] = np.nextafter(changed[1, 2], np.float32(9))
    base = sha([("w", w), ("b", b)])
    assert base == sha([("b", b.copy()), ("w", w.copy())])  # the order given does not matter
    variants = [
        [("w", changed), ("b", b)],
        [("w", w.reshape(3, 2)), ("b", b)],
        [("w", w), ("b", b.view(np.int32))],  # the same bytes
        [("v", w), ("b", b)],
        [("w", w)],
    ]
    assert len({base, *map(sha, variants)}) == 6


def test_mnist_worker_hashes_the_model_it_trains(
    bench: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R21: a bad weight transfer changes the hash although the source state is the same."""
    mnist_compare = importlib.import_module("mnist_compare")
    ours = mnist_compare.worker(_worker_args("diffcore"))
    assert ours["params"] == 784 * 128 + 128 + 128 * 64 + 64 + 64 * 10 + 10
    dc.manual_seed(0)
    fresh = mnist_compare.build()  # the hash is of the values before the first update
    assert ours["initial_parameters_sha256"] == mnist_compare.parameters_sha256(
        [(name, p.data) for name, p in fresh.named_parameters()]
    )
    monkeypatch.setattr(mnist_compare, "_torch_fns", _stand_in(mnist_compare, corrupt=False))
    good = mnist_compare.worker(_worker_args("torch"))
    mnist_compare.check_identical(good, ours)
    assert good["final_train_loss"] == ours["final_train_loss"]
    monkeypatch.setattr(mnist_compare, "_torch_fns", _stand_in(mnist_compare, corrupt=True))
    bad = mnist_compare.worker(_worker_args("torch"))
    with pytest.raises(RuntimeError, match="initial_parameters_sha256 differs: diffcore.*torch"):
        mnist_compare.check_identical(bad, ours)


def test_mnist_cnn_worker(bench: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    mnist_compare = importlib.import_module("mnist_compare")
    monkeypatch.setattr(mnist_compare, "_torch_fns", _stand_in(mnist_compare, corrupt=False))
    ours = mnist_compare.worker(_worker_args("diffcore", model="cnn"))
    other = mnist_compare.worker(_worker_args("torch", model="cnn"))
    assert ours["params"] == (8 * 9 + 8) + (16 * 8 * 9 + 16) + (784 * 64 + 64) + (64 * 10 + 10)
    mnist_compare.check_identical(other, ours)
    assert other["final_train_loss"] == ours["final_train_loss"]


@pytest.mark.parametrize("name", ["mlp", "cnn"])
def test_mnist_compare_trains_the_example_with_its_settings(
    bench: ModuleType, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    mnist_compare = importlib.import_module("mnist_compare")
    example = importlib.import_module(f"mnist_{name}")
    assert repr(mnist_compare.build(name)) == repr(example.build())
    assert (mnist_compare.LR[name], mnist_compare.BATCH[name]) == (example.LR, example.BATCH)


def _driver_args(**changes: Any) -> argparse.Namespace:
    args = {"quick": True, "runs": 2, "epochs": None, "seed": 0, "train_subset": 256}
    args |= {"model": "mlp", "threads": "1", "root": None, "synthetic": True}
    return argparse.Namespace(**(args | changes))


def _fake_row(framework: str, mode: str, run_index: int, passthrough: list[str]) -> dict[str, Any]:
    seed = int(passthrough[passthrough.index("--seed") + 1])
    row = {"framework": framework, "mode": mode, "run_index": run_index, "params": 5, "seed": seed}
    row |= {"initial_parameters_sha256": f"a{seed}", "batch_order_sha256": f"b{seed}"}
    if mode == "timing":
        return row | {
            "epoch_time_s": [1.0],
            "total_train_time_s": 1.0,
            "final_train_loss": 0.5,
            "test_accuracy": 0.9,
        }
    return row | {
        "rss_baseline_bytes": 100,
        "rss_sampled_max_bytes": 300,
        "rss_increase_bytes": 200,
        "rss_samples": 9,
        "process_lifetime_peak_rss_bytes": 400,
    }


@pytest.fixture
def mnist_driver(bench: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """``mnist_compare`` believing that torch and psutil are installed."""
    mnist_compare = importlib.import_module("mnist_compare")
    monkeypatch.setattr(mnist_compare, "optional_torch", lambda: object())
    monkeypatch.setattr(mnist_compare.importlib.util, "find_spec", lambda name: object())
    return mnist_compare


def test_mnist_driver_gives_run_i_seed_i(mnist_driver: ModuleType, monkeypatch) -> None:
    """In both modes, for both frameworks, from ``--seed`` upwards."""
    monkeypatch.setattr(mnist_driver, "spawn_worker", _fake_row)
    for first in (0, 7):
        result = mnist_driver.run(_driver_args(runs=3, seed=first))
        assert result["seeds"] == [first, first + 1, first + 2]
        for rows in (result["timing_runs"], result["memory_runs"]):
            used = [(r["run_index"], r["framework"], r["seed"]) for r in rows]
            expected = [(i, f, first + i) for i in range(3) for f in ("diffcore", "torch")]
            assert used == expected


@pytest.mark.parametrize("key", ["initial_parameters_sha256", "batch_order_sha256"])
def test_mnist_driver_fails_when_the_seed_has_no_effect(
    mnist_driver: ModuleType, monkeypatch, key: str
) -> None:
    monkeypatch.setattr(mnist_driver, "spawn_worker", lambda *a: _fake_row(*a) | {key: "same"})
    with pytest.raises(RuntimeError, match=f"different seeds have the same {key}"):
        mnist_driver.run(_driver_args())
    mnist_driver.run(_driver_args(runs=1))  # nothing to compare


def test_mnist_worker_depends_on_its_seed(bench: ModuleType) -> None:
    mnist_compare = importlib.import_module("mnist_compare")
    rows = [mnist_compare.worker(_worker_args("diffcore", seed=seed)) for seed in (0, 1)]
    assert [r["seed"] for r in rows] == [0, 1]
    mnist_compare.check_seeds_differ(rows)
    assert set(rows[0]["threads"]) == {"openblas_num_threads", "torch_num_threads"}
    assert rows[0]["threads"]["torch_num_threads"] is None  # it never imported torch


def test_mnist_driver_separates_timing_and_memory(mnist_driver: ModuleType, monkeypatch) -> None:
    calls = []

    def spawn(framework: str, mode: str, run_index: int, passthrough: list[str]) -> dict:
        calls.append((mode, run_index, framework))
        return _fake_row(framework, mode, run_index, passthrough)

    monkeypatch.setattr(mnist_driver, "spawn_worker", spawn)
    result = mnist_driver.run(_driver_args())
    assert len(calls) == 8 and [c[0] for c in calls] == ["timing"] * 4 + ["memory"] * 4
    assert len(result["timing_runs"]) == len(result["memory_runs"]) == 4
    for framework in ("diffcore", "torch"):
        summary = result["summary"][framework]
        assert summary["rss_baseline_bytes"]["median"] == 100
        assert summary["rss_sampled_max_bytes"]["median"] == 300
        assert summary["process_lifetime_peak_rss_bytes"]["median"] == 400
        assert len(summary["time_per_epoch_s"]["samples"]) == 2  # timing runs only


@pytest.mark.parametrize("key", ["initial_parameters_sha256", "params", "batch_order_sha256"])
@pytest.mark.parametrize("mode", ["timing", "memory"])
def test_mnist_driver_fails_when_workers_differ(
    mnist_driver: ModuleType, monkeypatch, key: str, mode: str
) -> None:
    def spawn(framework: str, row_mode: str, run_index: int, passthrough: list[str]) -> dict:
        row = _fake_row(framework, row_mode, run_index, passthrough)
        return row | {key: "other"} if (framework, row_mode) == ("torch", mode) else row

    monkeypatch.setattr(mnist_driver, "spawn_worker", spawn)
    with pytest.raises(RuntimeError, match=f"{key} differs: .* torch {mode} run 0 has other"):
        mnist_driver.run(_driver_args())


def test_mnist_worker_processes_measure_time_or_memory_never_both(
    bench: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real DiffCore subprocesses; the memory one is monitored from this process."""
    pytest.importorskip("psutil")
    mnist_compare = importlib.import_module("mnist_compare")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    argv = "--model mlp --epochs 1 --seed 0 --threads 1 --train-subset 1000 --synthetic".split()
    timing = mnist_compare.spawn_worker("diffcore", "timing", 0, argv)
    memory = mnist_compare.spawn_worker("diffcore", "memory", 0, argv)
    mnist_compare.check_identical(memory, timing)
    assert not [k for k in timing if "rss" in k or "tracemalloc" in k]
    assert not [k for k in memory if "time" in k.split("_") or "loss" in k or "accuracy" in k]
    assert memory["rss_interval_s"] == bench.RSS_INTERVAL_S and memory["rss_samples"] >= 1
    assert 0 < memory["rss_baseline_bytes"] <= memory["rss_sampled_max_bytes"]
    assert memory["tracemalloc_peak_bytes_20_steps"] > 0
    with pytest.raises(subprocess.CalledProcessError):  # a worker that dies must not hang us
        mnist_compare.spawn_worker("diffcore", "memory", 0, [*argv, "--epochs", "none"])


def test_mnist_driver_prefetches_from_root_before_any_worker(
    mnist_driver: ModuleType, monkeypatch, tmp_path: Path
) -> None:
    events: list[Any] = []

    def load(split: str, root: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        events.append((split, root))
        return np.zeros((2, 784), np.float32), np.zeros(2, np.int64)

    def spawn(framework: str, mode: str, run_index: int, passthrough: list[str]) -> dict:
        events.append(passthrough[passthrough.index("--root") + 1])
        return _fake_row(framework, mode, run_index, passthrough)

    monkeypatch.setattr(mnist_driver, "load_mnist", load)
    monkeypatch.setattr(mnist_driver, "spawn_worker", spawn)
    root = str(tmp_path)
    mnist_driver.run(_driver_args(runs=1, synthetic=False, root=root))
    assert events == [("train", root), ("test", root), *[root] * 4]


@pytest.mark.parametrize("extra", [["--root", "some dir"], ["--root=some dir"], ["--synthetic"]])
def test_mnist_script_leaves_the_prefetch_to_the_driver(tmp_path: Path, extra: list[str]) -> None:
    """A stub interpreter records its calls: only the import check and the driver itself, which
    gets ``--root`` unchanged. A prefetch in the script would use the default cache."""
    if shutil.which("bash") is None:
        pytest.skip("needs bash")
    stub, log = tmp_path / "python", tmp_path / "calls"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s|" "$@" >> "$LOG"\necho >> "$LOG"\n')
    stub.chmod(0o755)
    env = {**os.environ, "PYTHON": str(stub), "LOG": str(log)}
    script = ROOT / "scripts" / "run_mnist_comparison.sh"
    subprocess.run(["bash", str(script), "--quick", *extra], env=env, check=True)
    calls = [line.split("|")[:-1] for line in log.read_text().splitlines()]
    assert calls == [
        ["-c", "import torch, psutil"],
        ["benchmarks/mnist_compare.py", "--threads", "both", "--quick", *extra],
    ]
