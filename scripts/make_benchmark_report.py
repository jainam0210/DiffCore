"""Write docs/BENCHMARK_RESULTS.md and its charts from the committed raw results (SPEC 6, D30).

    python scripts/make_benchmark_report.py [--results DIR] [--out FILE] [--images DIR]
        [--no-charts]

It measures nothing. It reads one complete ``benchmarks/results/<stamp>-final/`` and the thread
diagnosis of D105. ``--results`` names the folder; the default is the newest one listed in
``docs/results/final_run.txt``. Before any file is used, all of them are checked:

* every raw file must have the SHA-256 that ``manifest.json`` records, and none may be missing;
* the thread diagnosis is older than the final run and not in its manifest, so its SHA-256 is
  pinned here (``THREADS_SHA256``);
* every benchmark file must come from the manifest's commit, a clean tree and a full-size run.

If a check fails, the script exits with an error and writes nothing.

No result is typed into the text: numbers are formatted from the raw data. A sentence that states a
direction or a pattern goes through :func:`claim`, which stops the script when the data do not
support it. Where two outcomes are both plausible, such as epochs that slow down on a hot or
battery-powered laptop, the text follows the data. Runs from before D108 used one seed and
recorded no OpenBLAS thread count, timing constants or temperatures; the report then says so.

The same raw files always give the same report, byte for byte (tests/integration/
test_benchmark_report.py). The charts need matplotlib (the ``viz`` extra); ``--no-charts`` writes
only the text. The bytes of a PNG also depend on the matplotlib version.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
import sys
import textwrap
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from _bench import WARMUP  # noqa: E402  (the warm-up count is code, not a result)

RESULTS = ROOT / "benchmarks" / "results"
FINAL_RUN = ROOT / "docs" / "results" / "final_run.txt"
FIRST_RUN = "20261223T175220Z-final"  # superseded: see D108
REPORT = ROOT / "docs" / "BENCHMARK_RESULTS.md"
IMAGES = ROOT / "docs" / "images" / "bench"
THREADS = ROOT / "docs" / "results" / "threads" / "20261223T132044Z.json"
THREADS_SHA256 = "8613caba6277bf7dae78b9ad8a905aa68c72a33b46bbe02b3ced10d848219a7f"
MODES = ("1", "default")
FRAMEWORKS = ("diffcore", "torch")
NAMES = {"diffcore": "DiffCore", "torch": "torch"}
MODELS = ("mlp", "cnn")
OPS_COLUMNS = {
    "numpy": "NumPy",
    "dc_no_grad": "DiffCore `no_grad`",
    "dc_forward": "DiffCore forward + graph",
    "dc_forward_backward": "DiffCore forward + backward",
    "torch_forward": "torch forward",
    "torch_forward_backward": "torch forward + backward",
}
CPU_ZONES = ("x86_pkg_temp", "TCPU", "k10temp", "acpitz")  # thermal zones, best first


class ReportError(Exception):
    """The raw files are damaged, incomplete or do not support the text."""


def claim(supported: bool, text: str) -> str:
    """``text``, if the data support it."""
    if not supported:
        raise ReportError(f"the raw data do not support this sentence, rewrite it: {text}")
    return text


# --------------------------------------------------------------------------- raw files
def final_run(pointer: Path = FINAL_RUN, folder: Path = RESULTS) -> Path:
    """The newest run that ``pointer`` lists: one folder name per line, ``#`` starts a comment."""
    try:
        lines = pointer.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ReportError(f"cannot read {pointer}: {exc.strerror}") from exc
    names = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    wrong = [name for name in names if not name.endswith("-final") or "/" in name]
    if wrong or not names:
        raise ReportError(f"{pointer} must list <stamp>-final folders, one per line, got {wrong}")
    return folder / max(names)  # the names start with a UTC time stamp


class Raw:
    """The checked bytes of one final run and of the thread diagnosis."""

    def __init__(self, folder: Path, threads: Path = THREADS) -> None:
        self.name = folder.name
        manifest = self._read(folder / "manifest.json")
        self.manifest_sha256 = hashlib.sha256(manifest).hexdigest()
        self.manifest = json.loads(manifest)
        if self.manifest["status"] != "complete":
            raise ReportError(f"{folder.name} is not complete: {self.manifest['status']}")
        self.sha256: dict[str, str] = self.manifest["raw_files_sha256"]
        self._bytes = {
            name: self._checked(folder / name, digest) for name, digest in self.sha256.items()
        }
        self.threads = json.loads(self._checked(threads, THREADS_SHA256))
        self.threads_name = threads.name
        self.used: set[str] = set()
        self._records: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _read(path: Path) -> bytes:
        try:
            return path.read_bytes()
        except OSError as exc:
            raise ReportError(f"cannot read {path}: {exc.strerror}") from exc

    @classmethod
    def _checked(cls, path: Path, expected: str) -> bytes:
        content = cls._read(path)
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            raise ReportError(f"checksum mismatch: {path} has {actual}, expected {expected}")
        return content

    def _use(self, name: str) -> bytes:
        if name not in self._bytes:
            raise ReportError(f"{name} is not in the manifest of {self.name}")
        self.used.add(name)
        return self._bytes[name]

    def _record(self, name: str) -> dict[str, Any]:
        if name not in self._records:
            self._records[name] = json.loads(self._use(name))
        return self._records[name]

    def benchmark(self, step: str, mode: str) -> dict[str, Any]:
        """The ``results`` of one benchmark at one thread setting."""
        script = "mnist_compare" if step.startswith("mnist_compare") else step
        name = f"{step}/{script}_threads-{mode}.json"
        record = self._record(name)
        git = record["environment"]["git"]
        if record["quick"] or git["dirty"] or git["commit"] != self.manifest["commit"]:
            raise ReportError(f"{name} is a quick run, or not from the manifest's clean commit")
        if record["threads"] != mode:
            raise ReportError(f"{name} was run with threads={record['threads']}")
        return record["results"]

    def threads_recorded(self) -> bool:
        """Whether the run recorded its OpenBLAS thread count (since step 7c)."""
        environment = self._record("ops/ops_threads-1.json")["environment"]
        return environment["threads"].get("openblas_num_threads") is not None

    def torch_threads(self, mode: str) -> int:
        name = f"ops/ops_threads-{mode}.json"
        return self._record(name)["environment"]["threads"]["torch_num_threads"]

    def openblas_threads(self, mode: str) -> int:
        """As recorded, or else what the thread diagnosis measured on this machine."""
        if self.threads_recorded():
            name = f"ops/ops_threads-{mode}.json"
            return self._record(name)["environment"]["threads"]["openblas_num_threads"]
        return 1 if mode == "1" else thread_rows(self, "mlp")[-1]["openblas_threads"]

    def mnist(self, model: str, mode: str) -> dict[str, Any]:
        return self.benchmark(f"mnist_compare_{model}", mode)

    def test_images(self) -> int:
        """Size of the MNIST test split: one row of saved logits per image."""
        content = io.BytesIO(self._use("mnist_mlp/logits.npy"))
        return len(np.load(content, allow_pickle=False))

    def example(self, model: str) -> dict[str, Any]:
        """Settings and accuracies of the final ``examples/mnist_<model>.py --docs`` run."""
        name = f"mnist_{model}"
        step = next(s for s in self.manifest["steps"] if s["name"] == name)
        if not step["command"].endswith(f"examples/{name}.py --docs"):
            raise ReportError(f"{name} was not a full --docs run: {step['command']}")
        record = json.loads(self._use(f"{name}/record.json"))
        extra = record["extra"]
        if (
            extra["data"] != "MNIST"
            or extra["limit"] is not None
            or extra["logits_split"] != "test"
        ):
            raise ReportError(f"{name}/record.json is a development run")
        result = extra["cnn"] if model == "cnn" else extra
        accuracies = {key: result[key] for key in ("val_accuracy", "test_accuracy")}
        settings = record["hyperparameters"]
        return settings | accuracies | {"seed": record["seed"], "threads": step["threads"]}

    @property
    def default_label(self) -> str:
        counts = self.openblas_threads("default"), self.torch_threads("default")
        return "default (OpenBLAS {}, torch {} threads)".format(*counts)

    def mode_label(self, mode: str) -> str:
        return "1 thread" if mode == "1" else self.default_label


# --------------------------------------------------------------------------- formatting
def para(*sentences: str) -> list[str]:
    text = " ".join(sentences)
    return [*textwrap.wrap(text, 116, break_long_words=False, break_on_hyphens=False), ""]


def bullets(items: Iterable[str]) -> list[str]:
    lines: list[str] = []
    for item in items:
        lines += textwrap.wrap(
            item,
            116,
            initial_indent="- ",
            subsequent_indent="  ",
            break_long_words=False,
            break_on_hyphens=False,
        )
    return [*lines, ""]


def table(header: Sequence[str], rows: Iterable[Sequence[str]], left: int = 1) -> list[str]:
    """A Markdown table whose first ``left`` columns are left-aligned, the others right-aligned."""
    align = ["---"] * left + ["---:"] * (len(header) - left)
    return [f"| {' | '.join(cells)} |" for cells in (header, align, *rows)] + [""]


def joined(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def sig(x: float, digits: int = 3) -> str:
    """``x`` to about ``digits`` significant digits, without an exponent."""
    if x == 0:
        return "0"
    decimals = max(0, digits - 1 - int(np.floor(np.log10(abs(x)))))
    return f"{x:,.{decimals}f}"


def sci(x: float) -> str:
    return "0" if x == 0 else f"{x:.1e}"


def us(cell: dict[str, Any]) -> str:
    """Median and IQR width in microseconds."""
    digits = 2 if cell["median"] < 1e-5 else 1
    return f"{cell['median'] * 1e6:,.{digits}f} ({cell['iqr'] * 1e6:,.{digits}f})"


def ms(cell: dict[str, Any]) -> str:
    return f"{cell['median'] * 1e3:,.3f} ({cell['iqr'] * 1e3:,.3f})"


def mib(x: float) -> str:
    return f"{x / 2**20:,.1f}"


def quartiles(cell: dict[str, Any], digits: int = 3) -> str:
    return f"{sig(cell['median'], digits)} ({sig(cell['q1'], digits)}–{sig(cell['q3'], digits)})"


def mean_range(samples: Sequence[float], fmt: Callable[[float], str]) -> str:
    return f"{fmt(statistics.mean(samples))} ({fmt(min(samples))}–{fmt(max(samples))})"


def span(values: Sequence[float], fmt: Callable[[float], str] = sig) -> str:
    return f"{fmt(min(values))} to {fmt(max(values))}"


def image(name: str, alt: str) -> list[str]:
    return [f"![{alt}](images/bench/{name})", ""]


def source(raw: Raw, *names: str) -> list[str]:
    base = f"../benchmarks/results/{raw.name}"
    return para("Source:", joined([f"[`{n}`]({base}/{n})" for n in names]) + ".")


def both(step: str, script: str | None = None) -> list[str]:
    return [f"{step}/{script or step}_threads-{mode}.json" for mode in MODES]


# --------------------------------------------------------------------------- derived values
def medians(row: dict[str, Any]) -> dict[str, float]:
    return {column: row[column]["median"] for column in OPS_COLUMNS}


def op_cells(results: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """``("add small", row)`` for every op and size, in file order."""
    return [
        (f"{op} {size}", row) for op, sizes in results["ops"].items() for size, row in sizes.items()
    ]


def epoch_ratio(raw: Raw, model: str, mode: str) -> float:
    """Median epoch time of DiffCore over torch's."""
    summary = raw.mnist(model, mode)["summary"]
    dc, torch = (summary[f]["time_per_epoch_s"]["median"] for f in FRAMEWORKS)
    return dc / torch


def default_ratio(raw: Raw, model: str, framework: str) -> float:
    """Median epoch time at the default thread count over the one at 1 thread."""
    one, default = (
        raw.mnist(model, mode)["summary"][framework]["time_per_epoch_s"]["median"] for mode in MODES
    )
    return default / one


def accuracy(raw: Raw, model: str, mode: str, framework: str) -> float:
    return statistics.mean(raw.mnist(model, mode)["summary"][framework]["test_accuracy"]["samples"])


def seeds(raw: Raw) -> list[int] | None:
    """The seed of each comparison run, or None for a run from when all of them shared one."""
    found = {tuple(raw.mnist(m, mode).get("seeds", ())) for m in MODELS for mode in MODES}
    claim(len(found) == 1, "every comparison uses the same seeds")
    return list(found.pop()) or None


def run_accuracies(raw: Raw, model: str, mode: str, framework: str) -> list[float]:
    """Test accuracy of each comparison run, in run order."""
    rows = [r for r in raw.mnist(model, mode)["timing_runs"] if r["framework"] == framework]
    return [r["test_accuracy"] for r in sorted(rows, key=lambda r: r["run_index"])]


def seed_spread(raw: Raw, mode: str) -> float:
    """The largest accuracy range over the runs of one model and framework."""
    ranges = [run_accuracies(raw, m, mode, f) for m in MODELS for f in FRAMEWORKS]
    return max(max(a) - min(a) for a in ranges)


def epoch_drift(raw: Raw, mode: str) -> list[float]:
    """Time of the last epoch over the first, for every timing run."""
    return [
        r["epoch_time_s"][-1] / r["epoch_time_s"][0]
        for m in MODELS
        for r in raw.mnist(m, mode)["timing_runs"]
    ]


def cpu_zone(raw: Raw) -> str | None:
    """The best CPU temperature that every step of the run recorded."""
    states = [s.get(k) or {} for s in raw.manifest["steps"] for k in ("cpu_start", "cpu_end")]
    zones = [set(state.get("temperature_c") or {}) for state in states]
    return next((z for z in CPU_ZONES if all(z in zone for zone in zones)), None)


def worst(ops: dict[str, Any], dtype: str, pair: str, key: str = "max_rel") -> tuple[str, float]:
    name = max(ops, key=lambda op: ops[op][dtype][pair][key])
    return name, ops[name][dtype][pair][key]


def exact_matches(ops: dict[str, Any], dtype: str) -> int:
    """Ops whose DiffCore and torch gradients are equal in every element."""
    return sum(row[dtype]["dc_vs_torch"]["max_abs"] == 0 for row in ops.values())


def per_node_us(row: dict[str, Any], key: str) -> float:
    return row[key]["median"] * 1e6 / row["nodes"]


def optimizer_rows(problem: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {name: row for name, row in problem.items() if isinstance(row, dict)}


def thread_rows(raw: Raw, model: str) -> list[dict[str, Any]]:
    """The main configurations of the thread diagnosis: 1, 2, 4, 8 and unset, no control."""
    return [
        row
        for row in raw.threads["summary"]
        if row["model"] == model
        and row["control"] == "none"
        and row["threads"] in ("1", "2", "4", "8", "unset")
    ]


# --------------------------------------------------------------------------- sections
def headline(raw: Raw) -> list[str]:
    lines = ["## Headline", ""]
    lines += para(
        "MNIST training at 1 thread, the setting that is most comparable between frameworks and",
        "machines (D105). Details and the other thread setting are under [MNIST](#mnist).",
    )
    used = seeds(raw)
    rows = []
    for model in MODELS:
        summary = raw.mnist(model, "1")["summary"]
        dc, torch = (summary[f] for f in FRAMEWORKS)
        name = model.upper()
        for framework in FRAMEWORKS:
            s = summary[framework]
            samples = run_accuracies(raw, model, "1", framework)
            rows.append(
                (
                    f"{name}, {NAMES[framework]}",
                    mean_range(samples, "{:.4f}".format) if used else f"{samples[0]:.4f}",
                    sig(s["time_per_epoch_s"]["median"]),
                    f"{s['params']:,}",
                    mib(s["rss_sampled_max_bytes"]["median"]),
                )
            )
        claim(dc["params"] == torch["params"], "both frameworks train the same parameters")
    lines += table(
        (
            "Model",
            "Comparison test accuracy" + (", mean (range over seeds)" if used else ""),
            "Time per epoch, s",
            "Parameters",
            "Peak training RSS, MiB",
        ),
        rows,
    )
    mlp, cnn = (epoch_ratio(raw, model, "1") for model in MODELS)
    before = [
        mib(raw.mnist("mlp", "1")["summary"][f]["rss_baseline_bytes"]["median"]) for f in FRAMEWORKS
    ]
    lines += para(
        f"A DiffCore epoch takes {sig(mlp)} times as long as a torch epoch for the MLP and",
        f"{sig(cnn)} times as long for the CNN. Peak RSS is mostly the interpreter, the libraries",
        f"and the data set, not training: the MLP processes hold {before[0]} MiB (DiffCore) and",
        f"{before[1]} MiB (torch) before the first step. See [memory](#memory).",
    )
    lines += para(
        "The accuracies above come from the comparison with torch, which trains every model for",
        f"{raw.mnist('mlp', '1')['epochs']} epochs"
        + (f" with each of the seeds {joined([str(v) for v in used])}." if used else "."),
        "The final example runs, whose number of epochs is tuned too, reach a test accuracy of",
        joined([f"{raw.example(m)['test_accuracy']:.4f} ({m.upper()})" for m in MODELS])
        + ": see [final example runs](#final-example-runs-tuned-settings).",
    )
    return lines


def objectives() -> list[str]:
    return [
        "## Objectives",
        "",
        *para("The benchmarks of SPEC section 6 answer five questions:"),
        *bullets(
            [
                "What does DiffCore add to the cost of a NumPy operation, and how does it compare "
                "with torch on the CPU?",
                "What does the autograd engine cost per graph node, as graphs get deeper, tensors "
                "larger and branches more numerous?",
                "How accurate are the gradients in float32 and float64?",
                "Do the optimizers converge, and how fast, from identical starts?",
                "Does DiffCore train MNIST models to the same result as torch, and at what cost in "
                "time and memory?",
            ]
        ),
        *para(
            "DiffCore is an educational framework. The aim is to measure its cost honestly, not to",
            "compete with torch.",
        ),
    ]


def environment(raw: Raw) -> list[str]:
    env = raw.manifest["environment"]
    if len(raw.manifest["starts"]) != 1:
        raise ReportError("the run was resumed: describe every start in the report")
    start = raw.manifest["starts"][0]
    machine, blas = start["machine"], env["blas"]["blas"]
    cpus = env["cpu_count"]
    power = {True: "mains", False: "**battery**", None: "not reported"}[machine["ac_power_online"]]
    lines = ["## Environment", ""]
    lines += table(
        ("Item", "Value"),
        [
            ("CPU", f"{env['cpu']}, {cpus['physical']} cores, {cpus['logical']} logical CPUs"),
            ("Memory", f"{env['memory_gb']} GiB"),
            ("OS", env["os"]),
            ("Python", env["python"]),
            ("NumPy", env["numpy"]),
            ("BLAS (NumPy)", f"{blas['name']} {blas['version']}"),
            ("torch", env["torch"]),
            ("DiffCore", f"{env['diffcore']}, commit `{raw.manifest['commit']}`, clean tree"),
            ("Started (UTC)", start["utc"]),
            ("Load average at the start", ", ".join(map(str, machine["load_average"]))),
            ("Power source at the start", power),
            (
                "Power profile, CPU governor",
                f"{machine['power_profile']}, {joined(machine['cpu_governor'])}",
            ),
            ("Checks overridden (`--force`)", "; ".join(start["overridden"]) or "none"),
        ],
        left=2,
    )
    if machine["ac_power_online"] is False:
        lines += para(
            "**The run started on battery.**",
            "`scripts/run_final_measurements.sh` refuses that, and `--force` overrode it."
            if start["overridden"]
            else "`scripts/run_final_measurements.sh` only printed a warning at the time; it now "
            "refuses to start without AC power.",
            "The results are reported as measured. Battery power can limit the clock speed, so",
            "absolute times may differ on AC power. Both frameworks ran under the same conditions.",
        )
    lines += cpu_states(raw)
    base = f"../benchmarks/results/{raw.name}"
    lines += para(
        f"Source: [`manifest.json`]({base}/manifest.json) (SHA-256 `{raw.manifest_sha256}`)."
    )
    return lines


def cpu_states(raw: Raw) -> list[str]:
    """Temperature and clock speed around each step, if the run recorded them."""
    steps, zone = raw.manifest["steps"], cpu_zone(raw)
    speeds = all((s.get(k) or {}).get("mhz") for s in steps for k in ("cpu_start", "cpu_end"))
    if zone is None and not speeds:
        return para("CPU temperature and clock speed during the run were not recorded.")
    columns: dict[str, Callable[[dict[str, Any]], str]] = {}
    for key, moment in (("cpu_start", "before"), ("cpu_end", "after")):
        if zone is not None:
            columns[f"°C {moment}"] = lambda s, k=key: f"{s[k]['temperature_c'][zone]:.0f}"
        if speeds:
            columns[f"Median MHz {moment}"] = lambda s, k=key: f"{s[k]['mhz']['median']:,.0f}"
    lines = para(
        "The CPU before and after each step"
        + (f" (thermal zone `{zone}`)" if zone else "")
        + ". No step runs at these moments, so the clock speeds are not those during a step.",
    )
    rows = [(f"`{s['name']}`", *(cell(s) for cell in columns.values())) for s in steps]
    return lines + table(("Step", *columns), rows)


def methodology(raw: Raw) -> list[str]:
    ops = raw.benchmark("ops", "1")
    overhead = raw.benchmark("autograd_overhead", "1")
    mnist = raw.mnist("mlp", "1")
    rows = [r for m in MODELS for mode in MODES for r in raw.mnist(m, mode)["memory_runs"]]
    intervals = {r["rss_interval_s"] for r in rows}
    claim(len(intervals) == 1, "every memory run used the same sampling interval")
    claim(
        all(raw.mnist(m, mode)["runs"] == mnist["runs"] for m in MODELS for mode in MODES),
        "every comparison has the same number of runs",
    )
    manifest = raw.manifest
    warmup = manifest.get("timing_constants", {}).get("WARMUP", WARMUP)
    used = seeds(raw)
    for mode in MODES:
        settings = {
            (t["openblas_num_threads"], t["torch_num_threads"])
            for m in MODELS
            for r in (*raw.mnist(m, mode)["timing_runs"], *raw.mnist(m, mode)["memory_runs"])
            if (t := r.get("threads")) is not None
        }
        allowed = {(raw.openblas_threads(mode), t) for t in (raw.torch_threads(mode), None)}
        claim(settings <= allowed, f"every worker ran with the thread counts of {mode}")
    untouched = len(manifest["starts"]) == 1 and not any(
        "earlier_attempts" in step for step in manifest["steps"]
    )
    lines = ["## Methodology", ""]
    lines += bullets(
        [
            "**Threads.** Every benchmark runs in two fresh processes: one with `OMP_NUM_THREADS`, "
            "`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `torch.set_num_threads` at 1, and one "
            "with none of them set. The 1-thread numbers are the headline. The other setting is "
            f'labelled "{raw.default_label}": OpenBLAS serves NumPy and DiffCore, and each library '
            "chooses its own default. "
            + (
                "Both counts were read from the libraries in every run."
                if raw.threads_recorded()
                else "The torch count was recorded in the run. The OpenBLAS count was not: it is "
                "the one that the [thread diagnosis](#blas-threads) measured on this machine."
            ),
            f"**Warm-up.** {warmup} untimed runs come before every timed cell of the op and "
            "autograd benchmarks (`WARMUP` in `benchmarks/_bench.py`). MNIST training has no "
            "warm-up: the first epoch counts.",
            f"**Repeats.** Op cells are the median of {ops['repeat']} `timeit` repeats, each with "
            f"enough calls to be timed reliably. Autograd cells are the median of "
            f"{overhead['repeat']} runs. The MNIST comparison trains {mnist['runs']} times per "
            "framework and thread setting, each time in a fresh process, alternating between the "
            "frameworks.",
            "**Median and IQR.** Tables give the median with the interquartile range, either its "
            "width or its two ends (Q1–Q3), as the caption says. Values with one sample per run "
            "give the mean with the smallest and largest run.",
            "**Separate memory runs.** Memory is never measured while the clock runs. The MNIST "
            "comparison repeats all its training runs for memory alone (D102), and the autograd "
            "benchmark traces allocations in a separate pass.",
            f"**Sampling interval.** The driver reads the training process's RSS from outside, "
            f"pausing {sig(intervals.pop() * 1e3, 1)} ms between samples, from just before the "
            "first training step to the end of the last. The largest gap between two samples in "
            f"any run was {max(r['rss_largest_gap_s'] for r in rows) * 1e3:.1f} ms. Shorter peaks "
            "can be missed, so the sampled maximum is a lower bound.",
            "**Equal conditions.** In the MNIST comparison both frameworks start from the same "
            "weights and see the same batches in the same order. The driver compares SHA-256 "
            "hashes of both in every process and stops on a difference (D101). "
            + (
                f"Each run has its own seed ({joined([str(v) for v in used])}), the same for both "
                "frameworks, for the weights and the batch order (D108)."
                if used
                else "All runs used one seed."
            ),
            claim(
                untouched,
                "**No selection.** The run was started once and no step was repeated. Every "
                "benchmark run is in this report, also where the result is surprising.",
            ),
        ]
    )
    return lines


def ops_section(raw: Raw) -> list[str]:
    results = {mode: raw.benchmark("ops", mode) for mode in MODES}
    lines = ["## Op microbenchmarks", ""]
    lines += para(
        "Time per call in microseconds, float32: median (IQR width).",
        f"`small` is {shape_of(results['1'], 'small')} and `large` is",
        f"{shape_of(results['1'], 'large')}; `broadcast_add` adds a row vector to such a matrix.",
        "The backward pass starts from a gradient of ones.",
    )
    for mode in MODES:
        lines += [f"### Ops, {raw.mode_label(mode)}", ""]
        lines += table(
            ("Op", *OPS_COLUMNS.values()),
            [
                (f"`{name}`", *(us(row[column]) for column in OPS_COLUMNS))
                for name, row in op_cells(results[mode])
            ],
        )
    lines += image(
        "ops_vs_torch.png",
        "DiffCore time divided by torch time for each op at 1 thread, forward and forward plus "
        "backward",
    )
    cells = {name: medians(row) for name, row in op_cells(results["1"])}
    ratio = {n: c["dc_forward_backward"] / c["torch_forward_backward"] for n, c in cells.items()}
    faster = [n for n, r in ratio.items() if r < 1]
    slowest = sorted(ratio, key=ratio.__getitem__, reverse=True)[:3]
    small = [n for n in cells if n.endswith(" small")]
    extra = [(cells[n]["dc_no_grad"] - cells[n]["numpy"]) * 1e6 for n in small]
    large = {n: c["dc_no_grad"] / c["numpy"] for n, c in cells.items() if n.endswith(" large")}
    most = max(large, key=large.__getitem__)
    matmul = [ratio[n] for n in cells if n.startswith("matmul ")]
    by_backward = {
        n: (c["dc_forward_backward"] - c["dc_forward"]) / c["numpy"] for n, c in cells.items()
    }
    odd = [n for n in cells if n.endswith(" large") and by_backward[n] > 10]
    noisy = [
        f"`{name}` at {raw.mode_label(mode)}"
        for mode in MODES
        for name, row in op_cells(results[mode])
        if row["dc_no_grad"]["q3"] < row["numpy"]["q1"]
    ]
    lines += para("At 1 thread:")
    lines += bullets(
        [
            f"Without a graph, DiffCore adds {span(extra)} µs to a NumPy call on a small tensor. "
            f"On large tensors it takes {span(list(large.values()))} times as long as the NumPy "
            f"call; the largest ratio is that of `{most}`.",
            f"Forward plus backward takes {span(list(ratio.values()))} times as long as in torch. "
            f"DiffCore is faster in {len(faster)} of {len(ratio)} cells "
            f"({joined([f'`{n}`' for n in faster])}).",
            f"For matrix products the ratio is {span(matmul)}: the time is spent in BLAS.",
            "The largest ratios are " + joined([f"`{n}` ({sig(ratio[n])})" for n in slowest]) + ".",
            *slow_backward(odd, by_backward),
            no_grad_cost(*(dict(op_cells(results[mode])) for mode in MODES)),
        ]
    )
    if noisy:
        lines += para(
            f"In {joined(noisy)} DiffCore appears faster than the NumPy call it wraps, with IQRs",
            "that do not overlap. DiffCore cannot be faster than its own NumPy call, so",
            "differences of that size at this setting are noise that the IQR does not capture.",
        )
    return lines + source(raw, *both("ops"))


def no_grad_cost(one: dict[str, Any], default: dict[str, Any]) -> str:
    """Why `no_grad` is the slower column on small tensors, and the ops where it is not."""

    def exceptions(rows: dict[str, Any]) -> list[str]:
        cells = {n: medians(row) for n, row in rows.items() if n.endswith(" small")}
        return [n for n, c in cells.items() if c["dc_forward"] >= c["dc_no_grad"]]

    small, odd = [n for n in one if n.endswith(" small")], exceptions(one)
    where = f"for {len(small) - len(odd)} of the {len(small)} ops" if odd else "for every op"
    text = claim(
        2 * len(odd) < len(small),
        f"On small tensors the `no_grad` column is slower than the forward pass that records a "
        f"graph {where}. That is not an error: the timed call enters and leaves `no_grad` each "
        "time, which usually costs more than recording one node.",
    )
    if odd:
        times = [
            f"`{n}` ({medians(one[n])['dc_no_grad'] * 1e6:.2f} µs with `no_grad`, "
            f"{medians(one[n])['dc_forward'] * 1e6:.2f} µs with a graph)"
            for n in odd
        ]
        text += f" It is the other way round for {joined(times)}. The cause was not measured."
        if not set(odd) & set(exceptions(default)):
            text += " It does not happen at the default setting."
    return text


def slow_backward(odd: list[str], by_backward: dict[str, float]) -> list[str]:
    """The large ops whose backward costs over 10 times the NumPy forward operation."""
    if not odd:
        return []
    return [
        claim(
            set(odd) <= {"mul large", "relu large"},  # what scripts/backward_profile.py measured
            f"The backward pass of {joined([f'`{n}`' for n in odd])} costs "
            f"{joined([sig(by_backward[n]) for n in odd])} times the NumPy forward operation. A "
            "separate profile looked into this. `mul` spends much of its time on page faults, "
            "because the freed arrays go back to the system after every call, and `relu` on "
            "mispredicted branches in `np.where`. See [LIMITATIONS.md]"
            "(LIMITATIONS.md#backward-of-large-element-wise-operations).",
        )
    ]


def shape_of(results: dict[str, Any], size: str) -> str:
    """The first operand's shape at ``size``, which every op with that size must share."""
    shapes = {tuple(s[size]["shapes"][0]) for s in results["ops"].values() if size in s}
    claim(len(shapes) == 1, f"every op uses the same {size} size")
    return " x ".join(map(str, shapes.pop()))


def autograd_section(raw: Raw) -> list[str]:
    one, default = (raw.benchmark("autograd_overhead", mode) for mode in MODES)
    lines = ["## Autograd overhead", ""]
    chain = one["size"]["1"]["nodes"]
    fixed = one["depth"]["10"]["size"]
    lines += para(
        "Time to build a graph and to run backward through it, against the same arithmetic on",
        "plain arrays, at 1 thread: median (IQR width) in milliseconds. The depth and size graphs",
        "are chains of multiplications by a constant. The branching graphs have",
        f"{one['branching']['1']['levels']} levels, each with b multiplications that are summed.",
        "Peak memory is the `tracemalloc` peak of build plus backward, measured in a separate "
        "pass.",
    )
    parts = {
        "depth": ("Depth", f"### Depth (chain, {fixed} elements per tensor)"),
        "size": ("Elements", f"### Tensor size (chain of {chain} ops)"),
        "branching": (
            "Branches b",
            f"### Branching ({one['branching']['1']['size']} elements per tensor)",
        ),
    }
    for kind, (label, heading) in parts.items():
        lines += [heading, ""]
        lines += table(
            (label, "Nodes", "Build", "Backward", "NumPy", "Peak memory, KiB", "KiB per node"),
            [
                (
                    f"{int(key):,}",
                    f"{row['nodes']:,}",
                    ms(row["build_s"]),
                    ms(row["backward_s"]),
                    ms(row["numpy_s"]),
                    f"{row['tracemalloc_peak_bytes'] / 1024:,.1f}",
                    f"{row['peak_bytes_per_node'] / 1024:,.2f}",
                )
                for key, row in one[kind].items()
            ],
            left=0,
        )
    lines += image(
        "autograd_overhead.png",
        "Build, backward and NumPy time per graph node against depth, tensor size and branching",
    )
    depth = list(one["depth"].values())
    build, back, plain = (
        [per_node_us(row, key) for row in depth] for key in ("build_s", "backward_s", "numpy_s")
    )
    branch = [
        per_node_us(row, key)
        for row in one["branching"].values()
        for key in ("build_s", "backward_s")
    ]
    deepest = depth[-1]["build_s"]
    largest = one["size"][max(one["size"], key=int)]
    steps = [
        per_node_us(d, key) / per_node_us(o, key)
        for kind in parts
        for o, d in zip(one[kind].values(), default[kind].values(), strict=True)
        for key in ("build_s", "backward_s")
    ]
    lines += bullets(
        [
            claim(
                max(build) < 1.2 * min(build) and max(back) < 1.2 * min(back),
                f"**Depth.** The cost per node hardly changes with depth: {span(build)} µs to "
                f"build and {span(back)} µs to run backward, against {span(plain)} µs for the "
                "NumPy operation. Time grows linearly up to the deepest graph. The build times of "
                f"that graph scatter most: their IQR is {deepest['iqr'] / deepest['median']:.0%} "
                "of the median.",
            ),
            claim(
                max(branch) < 1.25 * min(branch),
                f"**Branching.** Nodes cost about the same in branched graphs: {span(branch)} µs "
                "for build or backward. Summing gradients where branches meet adds little.",
            ),
            f"**Size.** The overhead per node is fixed, so it matters less as tensors grow. At "
            f"{largest['size']:,} elements, backward takes "
            f"{sig(largest['backward_s']['median'] / largest['numpy_s']['median'])} times as long "
            "as the NumPy chain.",
            f"**Building at the largest size** takes "
            f"{sig(largest['build_s']['median'] / largest['numpy_s']['median'])} times as long as "
            "the NumPy chain. The graph keeps every intermediate array "
            f"({mib(largest['tracemalloc_peak_bytes'])} MiB at the peak), while the NumPy chain "
            "frees each one. New memory for every node is a plausible cause, but this benchmark "
            "does not separate it.",
            "**Threads.** These graphs contain no matrix products. At the default setting, build "
            f"and backward times are {span(steps)} times the 1-thread values.",
        ]
    )
    return lines + source(raw, *both("autograd_overhead"))


def accuracy_section(raw: Raw) -> list[str]:
    one, default = (raw.benchmark("grad_accuracy", mode) for mode in MODES)
    ops = one["ops"]
    lines = ["## Gradient accuracy", ""]
    lines += para(
        "Each op's gradient is computed by DiffCore, by torch and by central differences (FD),",
        f"from the same inputs. FD always runs in float64, with eps = {one['eps']:.0e}, and is the "
        "reference.",
        f"Relative errors are |a − b| / max(|b|, {one['rel_floor']:.0e}). Inputs stay away from",
        f"kinks and ties. The tables cover {len(ops)} cases at 1 thread; 0 means equal in every "
        "element.",
    )
    for dtype in ("float64", "float32"):
        lines += [f"### {dtype}", ""]
        lines += table(
            (
                "Op",
                "DiffCore–FD max abs",
                "mean abs",
                "max rel",
                "mean rel",
                "torch–FD max abs",
                "max rel",
                "DiffCore–torch max abs",
                "max rel",
            ),
            [
                (
                    f"`{name}`",
                    *(
                        sci(row[dtype]["dc_vs_fd"][k])
                        for k in ("max_abs", "mean_abs", "max_rel", "mean_rel")
                    ),
                    *(sci(row[dtype]["torch_vs_fd"][k]) for k in ("max_abs", "max_rel")),
                    *(sci(row[dtype]["dc_vs_torch"][k]) for k in ("max_abs", "max_rel")),
                )
                for name, row in ops.items()
            ],
        )
    lines += image(
        "grad_accuracy.png",
        "Largest relative error of each DiffCore gradient against finite differences, both dtypes",
    )
    fd64, fd32 = (worst(ops, d, "dc_vs_fd") for d in ("float64", "float32"))
    torch_fd32 = worst(ops, "float32", "torch_vs_fd")
    t64, t32 = (worst(ops, d, "dc_vs_torch") for d in ("float64", "float32"))
    maxima = ("max_abs", "max_rel")
    same = all(
        ops[o][d][p][k] == default["ops"][o][d][p][k]
        for o in ops
        for d in ops[o]
        for p in ("dc_vs_fd", "torch_vs_fd", "dc_vs_torch")
        for k in maxima
    )
    lines += bullets(
        [
            f"**float64.** The largest relative error against FD is {sci(fd64[1])} (`{fd64[0]}`). "
            + claim(
                t64[1] < fd64[1] / 1e3,
                f"Against torch it is only {sci(t64[1])} (`{t64[0]}`), so the first number is "
                "mostly the error of the finite differences.",
            ),
            f"**float32.** The largest relative error against FD is {sci(fd32[1])} (`{fd32[0]}`), "
            f"from float32 rounding. torch's own largest error is {sci(torch_fd32[1])} "
            f"(`{torch_fd32[0]}`). DiffCore and torch differ by at most {sci(t32[1])} "
            f"(`{t32[0]}`).",
            f"**Exact agreement.** DiffCore and torch give identical gradients in "
            f"{exact_matches(ops, 'float64')} of {len(ops)} cases in float64 and "
            f"{exact_matches(ops, 'float32')} in float32.",
            "**Threads.** "
            + claim(same, "Every maximum in the tables is the same at the default setting."),
            "**Not measured:** "
            + "; ".join(f"`{name}` ({why})" for name, why in one["not_measured"].items())
            + ".",
        ]
    )
    lines += para(
        "The mean errors of torch–FD and DiffCore–torch are in the raw files.",
    )
    return lines + source(raw, *both("grad_accuracy"))


PROBLEMS = {
    "quadratic": "Convex quadratic",
    "linear_regression": "Linear regression",
    "xor_mlp": "XOR MLP",
}


def optimizer_section(raw: Raw) -> list[str]:
    one, default = (raw.benchmark("optimizers", mode)["problems"] for mode in MODES)
    lines = ["## Optimizer convergence", ""]
    lines += para(
        "Full-batch training in float64. On each problem every optimizer starts from the same",
        "parameters. The threshold of linear regression is just above the least-squares optimum.",
        "The learning rates are common settings, not tuned, so this is a check that the optimizers",
        "converge and not a ranking. Each run is timed once, at 1 thread, without repeats.",
    )
    rows = []
    for name, title in PROBLEMS.items():
        for optimizer, row in optimizer_rows(one[name]).items():
            hit = row["steps_to_threshold"]
            rows.append(
                (
                    title,
                    optimizer,
                    f"{row['lr']:g}",
                    f"{row['initial_loss']:.3g}",
                    f"{row['final_loss']:.2e}",
                    f"{row['threshold']:.3g}",
                    f"never in {row['steps']:,}" if hit is None else f"{hit:,} of {row['steps']:,}",
                    f"{row['runtime_s'] * 1e3:.0f}",
                )
            )
    lines += table(
        (
            "Problem",
            "Optimizer",
            "Learning rate",
            "Initial loss",
            "Final loss",
            "Threshold",
            "Updates to threshold",
            "Runtime, ms",
        ),
        rows,
        left=2,
    )
    lines += image(
        "optimizers.png", "Loss against updates for four optimizers on the three problems"
    )
    missed = [
        (name, optimizer)
        for name in PROBLEMS
        for optimizer, row in optimizer_rows(one[name]).items()
        if row["steps_to_threshold"] is None
    ]
    total = len(rows)
    adamw = one["quadratic"]["AdamW"]
    same = all(
        row["loss_curve"] == default[name][optimizer]["loss_curve"]
        for name in PROBLEMS
        for optimizer, row in optimizer_rows(one[name]).items()
    )
    lines += bullets(
        [
            claim(
                missed == [("quadratic", "AdamW")],
                f"{total - len(missed)} of {total} runs reach the threshold. The exception is "
                f"AdamW on the quadratic, which ends at {adamw['final_loss']:.2e}. That is "
                "expected: weight decay pulls the parameters towards zero, and the minimum of this "
                "problem is not at zero.",
            ),
            claim(
                same,
                "The loss curves at the default thread setting are identical, value for value.",
            ),
        ]
    )
    return lines + source(raw, *both("optimizers"))


def mnist_section(raw: Raw) -> list[str]:
    settings = {model: raw.mnist(model, "1") for model in MODELS}
    runs, epochs = settings["mlp"]["runs"], settings["mlp"]["epochs"]
    claim(all(s["epochs"] == epochs for s in settings.values()), "both models train equally long")
    n_train = settings["mlp"]["timing_runs"][0]["train_samples"]
    n_test = raw.test_images()
    lines = ["## MNIST", ""]
    lines += para(
        f"Both models train for {epochs} epochs on {n_train:,} images with Adam and cross-entropy,",
        f"and are tested once on the {n_test:,} test images. The MLP is the model of",
        f"`examples/mnist_mlp.py` (learning rate {settings['mlp']['lr']:g}, batch",
        f"{settings['mlp']['batch_size']}) and the CNN that of `examples/mnist_cnn.py` (learning",
        f"rate {settings['cnn']['lr']:g}, batch {settings['cnn']['batch_size']}). Test accuracies",
        "are in two tables of their own: [parity check](#parity-check-comparison-with-torch) and",
        "[final example runs](#final-example-runs-tuned-settings).",
    )
    lines += para(
        f"Loss and total time are the mean of {runs} runs (smallest–largest). Time per",
        f"epoch is the median of all {runs * epochs} epochs (Q1–Q3). Memory is the median of "
        f"{runs} separate runs.",
    )
    for mode in MODES:
        title = raw.mode_label(mode) + (" (headline)" if mode == "1" else "")
        lines += [f"### MNIST, {title}", ""]
        columns = [
            raw.mnist(model, mode)["summary"][framework]
            for model in MODELS
            for framework in FRAMEWORKS
        ]
        traced = [
            [
                r["tracemalloc_peak_bytes_20_steps"]
                for r in raw.mnist(model, mode)["memory_runs"]
                if r["framework"] == framework
            ]
            for model in MODELS
            for framework in FRAMEWORKS
        ]
        rows = [
            ("Parameters", *(f"{c['params']:,}" for c in columns)),
            (
                "Final training loss",
                *(mean_range(c["final_train_loss"]["samples"], "{:.5f}".format) for c in columns),
            ),
            ("Time per epoch, s", *(quartiles(c["time_per_epoch_s"]) for c in columns)),
            (
                "Total training time, s",
                *(mean_range(c["total_train_time_s"]["samples"], sig) for c in columns),
            ),
            (
                "RSS before training, MiB",
                *(mib(c["rss_baseline_bytes"]["median"]) for c in columns),
            ),
            (
                "Peak training memory (sampled RSS), MiB",
                *(mib(c["rss_sampled_max_bytes"]["median"]) for c in columns),
            ),
            (
                "Increase during training, MiB",
                *(mib(c["rss_increase_bytes"]["median"]) for c in columns),
            ),
            (
                "`tracemalloc` peak, MiB",
                *("n/a" if t[0] is None else mib(statistics.median(t)) for t in traced),
            ),
        ]
        header = [f"{model.upper()}, {NAMES[f]}" for model in MODELS for f in FRAMEWORKS]
        lines += table(("Metric", *header), rows)
    lines += image(
        "mnist_epoch_time.png",
        "Median time per epoch of DiffCore and torch for both models and both thread settings",
    )
    lines += parity_check(raw, n_test) + example_runs(raw)
    lines += ["### Time", ""]
    lines += bullets(
        [
            "At 1 thread a DiffCore epoch takes "
            + joined([f"{sig(epoch_ratio(raw, m, '1'))} times ({m.upper()})" for m in MODELS])
            + " as long as a torch epoch. At the default setting it takes "
            + joined([f"{sig(epoch_ratio(raw, m, 'default'))} times ({m.upper()})" for m in MODELS])
            + " as long.",
            "Going from 1 thread to the default multiplies the epoch time by "
            + joined(
                [
                    f"{sig(default_ratio(raw, m, f))} ({NAMES[f]}, {m.upper()})"
                    for f in FRAMEWORKS
                    for m in MODELS
                ]
            )
            + ". See [threads](#blas-threads).",
            drift_text(raw),
        ]
    )
    lines += ["### Memory", ""]
    dc, torch = (settings["mlp"]["summary"][f] for f in FRAMEWORKS)
    baseline_share = [
        raw.mnist(m, mode)["summary"][f]["rss_baseline_bytes"]["median"]
        / raw.mnist(m, mode)["summary"][f]["rss_sampled_max_bytes"]["median"]
        for m in MODELS
        for mode in MODES
        for f in FRAMEWORKS
    ]
    traced_mlp = statistics.median(
        r["tracemalloc_peak_bytes_20_steps"]
        for r in settings["mlp"]["memory_runs"]
        if r["framework"] == "diffcore"
    )
    windows = {
        (m, mode, f): [
            r["rss_window_s"] for r in raw.mnist(m, mode)["memory_runs"] if r["framework"] == f
        ]
        for m in MODELS
        for mode in MODES
        for f in FRAMEWORKS
    }
    slow = [
        f"{NAMES[f]} {m.upper()} at {raw.mode_label(mode)} (one took {sig(max(w))} s, the median "
        f"is {sig(statistics.median(w))} s)"
        for (m, mode, f), w in windows.items()
        if max(w) > 1.5 * statistics.median(w)
    ]
    gap = {
        key: torch[key]["median"] - dc[key]["median"]
        for key in ("rss_baseline_bytes", "rss_sampled_max_bytes")
    }
    items = [
        f"RSS before the first step is {min(baseline_share):.0%} to {max(baseline_share):.0%} of "
        "the peak. It holds the interpreter, the libraries and the data set. For the MLP at 1 "
        f"thread, {mib(gap['rss_baseline_bytes'])} MiB of the {mib(gap['rss_sampled_max_bytes'])} "
        "MiB between the two frameworks' peaks is there before training starts: the torch process "
        "also loads torch.",
        claim(
            dc["rss_increase_bytes"]["median"] < traced_mlp,
            "The increase during training understates what training uses. For the MLP, DiffCore's "
            f"RSS grows by {mib(dc['rss_increase_bytes']['median'])} MiB, while `tracemalloc` sees "
            f"{mib(traced_mlp)} MiB allocated at the peak of a few training steps. Memory "
            "that was freed during setup and is used again does not raise RSS (D102). torch's "
            f"increase ({mib(torch['rss_increase_bytes']['median'])} MiB) can hide memory in the "
            "same way, so the two increases should not be compared closely.",
        ),
        "`tracemalloc` cannot see torch's allocations, so that row has no torch value.",
    ]
    if slow:
        items.append(
            "The training window of one memory run was much longer than the others: "
            f"{joined(slow)}. The cause is unknown. Memory runs are not used for any time in this "
            "report, and the run is kept."
        )
    lines += bullets(items)
    names = [n for m in MODELS for n in both(f"mnist_compare_{m}", "mnist_compare")]
    names += [f"mnist_{m}/record.json" for m in MODELS]
    return lines + source(raw, *names, "mnist_mlp/logits.npy")


def parity_check(raw: Raw, n_test: int) -> list[str]:
    """Test accuracy of every comparison run, DiffCore against torch."""
    used = seeds(raw)
    pairs = [(m, f) for m in MODELS for f in FRAMEWORKS]
    acc = {(m, mode, f): run_accuracies(raw, m, mode, f) for m, f in pairs for mode in MODES}
    runs = len(acc["mlp", "1", "diffcore"])
    lines = ["### Parity check (comparison with torch)", ""]
    lines += para(
        "Test accuracy of every comparison run. The question is whether DiffCore and torch reach",
        "the same result from the same start, not how good the model can get.",
        "Within a row both frameworks share the seed, the initial weights and the batch order."
        if used
        else "All rows use one seed, so within a thread setting they repeat one experiment.",
    )
    rows = []
    for mode in MODES:
        for i in range(runs):
            run = f"seed {used[i]}" if used else f"run {i}"
            cells = (f"{acc[m, mode, f][i]:.4f}" for m, f in pairs)
            rows.append((raw.mode_label(mode), run, *cells))
        cells = (mean_range(acc[m, mode, f], "{:.4f}".format) for m, f in pairs)
        rows.append((raw.mode_label(mode), "mean (range)", *cells))
    header = [f"{m.upper()}, {NAMES[f]}" for m, f in pairs]
    lines += table(("Threads", "Seed" if used else "Run", *header), rows, left=2)

    def images(a: float, b: float) -> int:
        return round(abs(a - b) * n_test)

    mean = {key: statistics.mean(values) for key, values in acc.items()}
    between = [images(mean[m, k, "diffcore"], mean[m, k, "torch"]) for m in MODELS for k in MODES]
    by_threads = [
        images(a, b)
        for m, f in pairs
        for a, b in zip(acc[m, "1", f], acc[m, "default", f], strict=True)
    ]
    rounding = "most likely because sums are then rounded in another order"
    if used:
        spread = [images(max(a), min(a)) for a in acc.values()]
        by_seed = [
            images(a, b)
            for m in MODELS
            for k in MODES
            for a, b in zip(acc[m, k, "diffcore"], acc[m, k, "torch"], strict=True)
        ]
        inside = max(between) <= max(spread)
        items = [
            f"**Between seeds.** Over the {runs} seeds, the accuracy of one model in one framework "
            f"varies by {min(spread)} to {max(spread)} of {n_test:,} test images. {runs} seeds "
            "give a rough range, not a confidence interval.",
            f"**Between frameworks.** With the same seed they differ by {min(by_seed)} to "
            f"{max(by_seed)} images. The means over the seeds differ by at most {max(between)}, "
            + ("which is within" if inside else "which is more than")
            + " the largest range between seeds.",
            "**Between thread settings.** Changing only the number of threads moves one framework "
            f"by up to {max(by_threads)} images at the same seed, {rounding}.",
            *equal_seeds(raw, used),
        ]
    else:
        items = [
            claim(
                all(len(set(a)) == 1 for a in acc.values()),
                f"**The spread over the {runs} runs is exactly zero.** All runs use the same seed, "
                "and both frameworks repeat themselves exactly at a fixed thread setting. The "
                "spread therefore shows determinism. It says nothing about how accuracy varies "
                "between seeds, which was not measured.",
            ),
            claim(
                max(between) < max(by_threads),
                "At the same thread setting the two frameworks differ by at most "
                f"{max(between)} of {n_test:,} test images. Changing only the number of threads "
                f"moves one framework by up to {max(by_threads)} images, {rounding}. The accuracy "
                "differences between the frameworks are within that noise.",
            ),
        ]
    losses = {
        m: [
            statistics.mean(raw.mnist(m, "1")["summary"][f]["final_train_loss"]["samples"])
            for f in FRAMEWORKS
        ]
        for m in MODELS
    }
    items.append(
        "At 1 thread the final training losses are "
        + joined([f"{a:.5f} and {b:.5f} for the {m.upper()}" for m, (a, b) in losses.items()])
        + f" (DiffCore and torch{', means over the seeds' if used else ''})."
    )
    return lines + bullets(items)


def equal_seeds(raw: Raw, used: list[int]) -> list[str]:
    """Different seeds that reach the same accuracy, which could look like a seed without effect."""
    found = []
    for model in MODELS:
        for mode in MODES:
            for framework in FRAMEWORKS:
                rows = [
                    r for r in raw.mnist(model, mode)["timing_runs"] if r["framework"] == framework
                ]
                by_accuracy: dict[float, list[dict[str, Any]]] = {}
                for row in rows:
                    by_accuracy.setdefault(row["test_accuracy"], []).append(row)
                for same in by_accuracy.values():
                    if len(same) == 1:
                        continue
                    for key in ("initial_parameters_sha256", "batch_order_sha256"):
                        distinct = len({r[key] for r in same}) == len(same)
                        claim(distinct, f"runs with different seeds differ in {key}")
                    names = joined([str(used[r["run_index"]]) for r in same])
                    losses = joined([f"{r['final_train_loss']:.5f}" for r in same])
                    found.append(
                        f"{model.upper()}, {NAMES[framework]}, {raw.mode_label(mode)}: seeds "
                        f"{names}, with final training losses {losses}"
                    )
    if not found:
        return []
    return [
        "**Equal accuracies.** Some different seeds reach exactly the same test accuracy "
        f"({'; '.join(found)}). The seed did take effect: the hashes of the initial weights and of "
        "the batch order differ between these runs."
    ]


def example_runs(raw: Raw) -> list[str]:
    """Accuracy of the two MNIST examples, which run after the benchmarks."""
    lines = ["### Final example runs (tuned settings)", ""]
    lines += para(
        "`examples/mnist_mlp.py --docs` and `examples/mnist_cnn.py --docs`, DiffCore only. A sweep",
        "on the validation split chose the learning rate and the number of epochs. Each example",
        "trains once and evaluates the test split once, after training. These are the accuracies",
        "to quote for the examples. They come from one run each, so they have no spread.",
    )
    rows = []
    for model in MODELS:
        run = raw.example(model)
        rows.append(
            (
                f"`mnist_{model}`",
                f"{run['lr']:g}",
                str(run["batch_size"]),
                str(run["epochs"]),
                str(run["seed"]),
                run["threads"],
                f"{run['val_accuracy']:.4f}",
                f"{run['test_accuracy']:.4f}",
            )
        )
    header = ("Example", "Learning rate", "Batch", "Epochs", "Seed", "Threads")
    return lines + table((*header, "Validation accuracy", "Test accuracy"), rows)


def drift_text(raw: Raw) -> str:
    """Whether epochs get slower within a run, and what is known about the cause."""
    drift, zone = {mode: epoch_drift(raw, mode) for mode in MODES}, cpu_zone(raw)
    ranges = f"{span(drift['default'])} times as long as the first"
    if min(drift["default"]) <= 1:
        return (
            f"**Epoch times within a run.** At the default setting the last epoch took {ranges}, "
            f"at 1 thread {span(drift['1'])} times. No slowdown is common to all "
            f"{len(drift['default'])} default runs."
        )
    if zone is None:
        cause = "Heat or the battery's power limit could cause this, but neither was recorded."
    else:
        steps = {s["name"]: s for s in raw.manifest["steps"]}
        ends = [
            f"{steps[f'mnist_compare_{m}']['cpu_end']['temperature_c'][zone]:.0f} °C ({m.upper()})"
            for m in MODELS
        ]
        cause = (
            f"Heat is a possible cause: the CPU was at {joined(ends)} when the comparisons ended. "
            "Nothing was measured during the epochs, so this is not established."
        )
    return (
        f"**Epochs get slower within a run.** At the default setting the last epoch took {ranges}, "
        f"in all {len(drift['default'])} runs of both frameworks. At 1 thread the range is "
        f"{span(drift['1'])}. {cause} The default-setting times therefore depend on how long the "
        "run is."
    )


def threads_section(raw: Raw) -> list[str]:
    diagnosis = raw.threads
    logical = raw.manifest["environment"]["cpu_count"]["logical"]
    rows = {m: thread_rows(raw, m) for m in MODELS}
    unset = {m: rows[m][-1] for m in MODELS}
    single = {m: rows[m][0] for m in MODELS}
    claim(
        all(r["openblas_threads"] == logical for r in unset.values()),
        "with no thread variable set, OpenBLAS starts one thread per logical CPU",
    )
    samples, rounds = diagnosis["settings"]["samples"], diagnosis["settings"]["rounds"]
    load = diagnosis["load_average_before"]
    final_load = raw.manifest["starts"][0]["machine"]["load_average"]
    lines = ["## BLAS threads", ""]
    lines += para(
        f"With no thread variable set, OpenBLAS starts one thread per logical CPU, {logical} here,",
        "and DiffCore can then train more slowly than with one thread.",
        "`scripts/thread_scaling.py` looked into this before the final run (D105).",
    )
    lines += para(
        claim(
            load[0] > 1 and diagnosis["environment"]["git"]["dirty"],
            "**This was a diagnostic run on a busy machine**, not part of the final measurement: "
            f"the load average before it was {', '.join(f'{v:.2f}' for v in load)}, against "
            f"{', '.join(f'{v:.2f}' for v in final_load)} before the final run, and the git tree "
            "had uncommitted changes. Use it for the pattern, not for absolute times.",
        )
    )
    lines += table(
        ("OpenBLAS threads", "MLP epoch, ms", "CNN epoch, ms", "CPU seconds per second (MLP)"),
        [
            (
                f"unset ({mlp['openblas_threads']})"
                if mlp["threads"] == "unset"
                else mlp["threads"],
                *(
                    f"{r['epoch_median_s'] * 1e3:,.0f} "
                    f"({r['epoch_q1_s'] * 1e3:,.0f}–{r['epoch_q3_s'] * 1e3:,.0f})"
                    for r in (mlp, cnn)
                ),
                f"{mlp['cpu_per_wall']:.1f}",
            )
            for mlp, cnn in zip(rows["mlp"], rows["cnn"], strict=True)
        ],
        left=0,
    )
    lines += para(
        f"Median (Q1–Q3) over {rounds} rounds in fresh processes. Epochs are short here:",
        f"{samples['mlp']:,} images for the MLP and {samples['cnn']:,} for the CNN.",
    )
    lines += image(
        "threads.png", "Epoch time of the MLP and the CNN against the number of OpenBLAS threads"
    )
    switches = {
        control: [
            r["involuntary_context_switches"]
            for r in diagnosis["rows"]
            if r["model"] == "mlp" and r["threads"] == "unset" and r["control"] == control
        ]
        for control in ("none", "pcores")
    }
    pcores = next(r for r in diagnosis["summary"] if r["control"] == "pcores")
    lines += bullets(
        [
            claim(
                all(max(rows[m], key=lambda r: r["epoch_median_s"]) is unset[m] for m in MODELS),
                "The unset setting has the slowest median for both models: "
                + joined(
                    [
                        f"{sig(unset[m]['epoch_median_s'] / single[m]['epoch_median_s'])} times "
                        f"the 1-thread epoch ({m.upper()})"
                        for m in MODELS
                    ]
                )
                + ".",
            ),
            f"There is little to gain. In a traced MLP epoch at 1 thread, BLAS takes "
            f"{single['mlp']['blas_s'] * 1e3:.0f} ms and everything else "
            f"{single['mlp']['outside_blas_s'] * 1e3:.0f} ms.",
            claim(
                unset["mlp"]["blas_s"] > single["mlp"]["blas_s"]
                and min(switches["none"]) > 10 * max(switches["pcores"]),
                f"With {logical} threads the BLAS time of that epoch rises to "
                f"{unset['mlp']['blas_s'] * 1e3:.0f} ms. OpenBLAS waits for its slowest thread, "
                "and with a thread on every CPU any other process delays one. These runs had "
                f"{min(switches['none']):,} to {max(switches['none']):,} involuntary context "
                f"switches. Restricted to the performance cores ({pcores['openblas_threads']} "
                f"threads) they had {min(switches['pcores'])} to {max(switches['pcores'])}, and "
                f"the median epoch took {pcores['epoch_median_s'] * 1e3:.0f} ms.",
            ),
            threads_in_final_run(raw),
        ]
    )
    return lines + para(
        f"Source: [`docs/results/threads/{raw.threads_name}`](results/threads/{raw.threads_name})",
        f"(SHA-256 `{THREADS_SHA256}`). The advice for users is in",
        "[LIMITATIONS.md](LIMITATIONS.md#more-blas-threads-can-make-training-slower).",
    )


def threads_in_final_run(raw: Raw) -> str:
    """Whether the final run repeats the slowdown of the diagnosis."""
    ratios = {m: default_ratio(raw, m, "diffcore") for m in MODELS}
    slower = [m.upper() for m in MODELS if ratios[m] > 1]
    numbers = joined([f"{sig(ratios[m])} times ({m.upper()})" for m in MODELS])
    text = f"There the default setting takes {numbers} as long as 1 thread in DiffCore."
    if len(slower) == len(MODELS):
        return (
            f"**The final run shows the same direction on a quiet machine.** {text} So the "
            "slowdown does not need a machine as busy as in the diagnostic run. The final run did "
            "not measure its cause."
        )
    repeated = f"only for the {slower[0]}" if slower else "for neither model"
    return f"**The final run shows the slowdown {repeated}.** {text}"


def limitations(raw: Raw) -> list[str]:
    machine, used = raw.manifest["starts"][0]["machine"], seeds(raw)
    items = [
        "**One machine.** All numbers come from one laptop with a hybrid CPU. Ratios may differ on "
        "other hardware, BLAS libraries and torch versions.",
        f"**{len(used)} seeds.** The MNIST comparison shows a range over few seeds, not a "
        "distribution, and the final example runs use one seed each."
        if used
        else "**One seed.** Every MNIST run uses the same seed, so the report has no estimate of "
        "how accuracy varies between seeds.",
        "**The default setting is not equal for both frameworks.** torch starts "
        f"{raw.torch_threads('default')} threads and OpenBLAS "
        f"{raw.openblas_threads('default')}. Compare the frameworks at 1 "
        "thread.",
        "**RSS is a lower bound** on the peak, and most of it is not training memory.",
        "**Microbenchmarks are narrow.** They use one or two sizes per op, float32 and C-ordered "
        "inputs, and the IQR shows only the noise within one process.",
        "**Gradient accuracy** is measured on small random inputs from one seed, away from "
        "non-differentiable points. The tests in `tests/gradcheck` and `tests/reference` cover "
        "more.",
        "**Optimizer runtimes** are single measurements.",
    ]
    if machine["ac_power_online"] is False:
        items.insert(1, "**Battery power.** The run started on battery, not on AC power.")
    if min(epoch_drift(raw, "default")) > 1:
        items.insert(
            -4,
            "**Epoch times drift** at the default setting, so its medians depend on the length of "
            "the run.",
        )
    lines = ["## Limitations", "", *bullets(items)]
    return lines + para("What DiffCore itself cannot do is in [LIMITATIONS.md](LIMITATIONS.md).")


def reproduction(raw: Raw) -> list[str]:
    steps = [s for s in raw.manifest["steps"] if "benchmarks/" in s["command"]]
    claim(all(s["status"] == "ok" for s in steps), "every step finished without an error")
    lines = ["## Reproduction", ""]
    lines += para("The whole measurement, after a reboot, on AC power and with nothing else open:")
    lines += [
        "```bash",
        'pip install -e ".[dev,viz,bench,ref]"',
        "scripts/run_final_measurements.sh",
        "```",
        "",
    ]
    lines += para(
        "This report, from the committed raw files, without measuring anything. It reads the",
        "newest run listed in `docs/results/final_run.txt`; `--results DIR` names another one:",
    )
    lines += ["```bash", "python scripts/make_benchmark_report.py", "```", ""]
    lines += para("The benchmark steps of the final run, as recorded in the manifest:")
    lines += table(
        ("Step", "Command", "Duration, s"),
        [
            (
                f"`{s['name']}`",
                f"`{s['command'].replace(raw.name, '<stamp>-final')}`",
                f"{s['duration_s']:,.1f}",
            )
            for s in steps
        ],
        left=2,
    )
    lines += para(
        "The run also ran every example, which regenerated their plots. Of those, this report uses",
        "only the settings and accuracies of the two",
        "[MNIST examples](#final-example-runs-tuned-settings).",
    )
    return lines


def default_threads_conclusion(raw: Raw) -> str:
    ratios = {m: default_ratio(raw, m, "diffcore") for m in MODELS}
    numbers = joined([f"{sig(r)} ({m.upper()})" for m, r in ratios.items()])
    if max(ratios.values()) <= 1.05:
        return (
            "**Leaving the thread count unset does not slow DiffCore down in this run**: an epoch "
            f"takes {numbers} times as long as at 1 thread."
        )
    return (
        "**Leaving the thread count unset can hurt DiffCore**: an epoch takes "
        f"{numbers} times as long as at 1 thread. Set `OPENBLAS_NUM_THREADS` before starting "
        "Python."
    )


def conclusions(raw: Raw) -> list[str]:
    ops = raw.benchmark("grad_accuracy", "1")["ops"]
    depth = raw.benchmark("autograd_overhead", "1")["depth"].values()
    node = [per_node_us(r, "build_s") + per_node_us(r, "backward_s") for r in depth]
    cells = [medians(row) for _, row in op_cells(raw.benchmark("ops", "1"))]
    faster = sum(c["dc_forward_backward"] < c["torch_forward_backward"] for c in cells)
    problems = raw.benchmark("optimizers", "1")["problems"]
    hits = [
        row["steps_to_threshold"] is not None
        for name in PROBLEMS
        for row in optimizer_rows(problems[name]).values()
    ]
    gaps = [abs(accuracy(raw, m, "1", "diffcore") - accuracy(raw, m, "1", "torch")) for m in MODELS]
    ratios = {m: epoch_ratio(raw, m, "1") for m in MODELS}
    return [
        "## Conclusions",
        "",
        *bullets(
            [
                "**The gradients are correct** for every op measured: within "
                f"{sci(worst(ops, 'float64', 'dc_vs_fd')[1])} of finite differences and "
                f"{sci(worst(ops, 'float64', 'dc_vs_torch')[1])} of torch in float64 (largest "
                "relative errors).",
                claim(
                    max(gaps) < max(1e-3, seed_spread(raw, "1")),
                    "**DiffCore trains to the same result as torch** from the same start: at 1 "
                    f"thread the {'mean ' if seeds(raw) else ''}test accuracies differ by at most "
                    f"{max(gaps) * 100:.2f} percentage points.",
                ),
                claim(
                    ratios["cnn"] > ratios["mlp"] > 1,
                    f"**It is slower than torch in training**, by a factor of {sig(ratios['mlp'])} "
                    f"for the MLP and {sig(ratios['cnn'])} for the CNN at 1 thread.",
                ),
                f"**The engine costs about {span(node)} µs per graph node** for build plus "
                "backward, at any depth measured. That dominates for small tensors. Even so, "
                f"DiffCore's forward plus backward is faster than torch's in {faster} of "
                f"{len(cells)} op cells at 1 thread.",
                default_threads_conclusion(raw),
                f"**The optimizers converge.** {sum(hits)} of {len(hits)} runs reach their "
                "threshold, and the exception is the expected effect of weight decay.",
            ]
        ),
    ]


def used_files(raw: Raw) -> list[str]:
    lines = ["## Raw files", ""]
    lines += para(
        f"The generator checked all {len(raw.sha256)} files in the manifest and the thread",
        "diagnosis against their SHA-256 before using any. These are the ones it read numbers",
        "from, besides `manifest.json`:",
    )
    rows = [(f"`{name}`", f"`{raw.sha256[name]}`") for name in sorted(raw.used)]
    rows.append((f"`docs/results/threads/{raw.threads_name}`", f"`{THREADS_SHA256}`"))
    return lines + table(("File", "SHA-256"), rows, left=2)


def superseded(raw: Raw) -> list[str]:
    """One sentence on the first final run, which stays in the repository. No number of it is used,
    but its files are checked like those of the reported run."""
    if raw.name == FIRST_RUN:
        return []
    first = Raw(RESULTS / FIRST_RUN)
    battery = first.manifest["starts"][0]["machine"]["ac_power_online"] is False
    return para(
        claim(
            battery and seeds(first) is None,
            f"An earlier run, [`{FIRST_RUN}`](../benchmarks/results/{FIRST_RUN}/), started on "
            "battery power and used a single seed; it is kept in the repository but superseded, "
            "and no number on this page comes from it.",
        )
    )


def render(raw: Raw) -> str:
    """The whole report."""
    lines = [
        "# Benchmark results",
        "",
        "<!-- Generated by scripts/make_benchmark_report.py. Do not edit: change the script. -->",
        "",
        *para(
            "Every number on this page is computed from the committed raw files of the final run,",
            f"[`benchmarks/results/{raw.name}/`](../benchmarks/results/{raw.name}/), or, in the",
            "section on [BLAS threads](#blas-threads), from an earlier diagnostic run.",
            "`scripts/make_benchmark_report.py` writes the page.",
        ),
        *superseded(raw),
        *headline(raw),
        *objectives(),
        *environment(raw),
        *methodology(raw),
        *ops_section(raw),
        *autograd_section(raw),
        *accuracy_section(raw),
        *optimizer_section(raw),
        *mnist_section(raw),
        *threads_section(raw),
        *limitations(raw),
        *conclusions(raw),
        *reproduction(raw),
        *used_files(raw),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


# --------------------------------------------------------------------------- charts
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"  # colour-blind safe order
COLORS = {"diffcore": BLUE, "torch": ORANGE}


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": MUTED,
            "ytick.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "lines.linewidth": 1.8,
            "lines.markersize": 6,
            "legend.frameon": False,
        }
    )
    return plt


def chart_ops(raw: Raw, plt: Any) -> Any:
    cells = [(n, medians(row)) for n, row in op_cells(raw.benchmark("ops", "1"))]
    fig, ax = plt.subplots(figsize=(8, 5.6), layout="constrained")
    y = np.arange(len(cells))
    pairs = (
        ("dc_forward", "torch_forward", "Forward", AQUA, "D"),
        ("dc_forward_backward", "torch_forward_backward", "Forward + backward", BLUE, "o"),
    )
    for dc, torch, label, color, marker in pairs:
        x = [c[dc] / c[torch] for _, c in cells]
        shift = -0.15 if dc == "dc_forward" else 0.15  # so that equal values stay visible
        ax.scatter(
            x,
            y + shift,
            s=48,
            color=color,
            marker=marker,
            label=label,
            edgecolors="white",
            zorder=3,
        )
    ax.axvline(1, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(y, [n for n, _ in cells])
    ax.invert_yaxis()
    ax.set_xlabel("DiffCore time / torch time (log scale; left of 1: DiffCore is faster)")
    ax.set_title("Op time relative to torch, 1 thread")
    fig.legend(loc="outside lower center", ncols=2)
    return fig


def chart_autograd(raw: Raw, plt: Any) -> Any:
    results = raw.benchmark("autograd_overhead", "1")
    panels = {
        "depth": "Depth (ops in the chain)",
        "size": "Elements per tensor",
        "branching": "Branches per level",
    }
    series = (
        ("build_s", "Build", BLUE, "o"),
        ("backward_s", "Backward", ORANGE, "s"),
        ("numpy_s", "NumPy", AQUA, "D"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, layout="constrained")
    for ax, (kind, label) in zip(axes, panels.items(), strict=True):
        x = [int(key) for key in results[kind]]
        for key, name, color, marker in series:
            values = [per_node_us(row, key) for row in results[kind].values()]
            ax.plot(x, values, color=color, marker=marker, markeredgecolor="white", label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if kind == "branching":
            ax.set_xticks(x, [str(v) for v in x])
            ax.minorticks_off()
        ax.set_xlabel(label)
    axes[0].set_ylabel("µs per graph node (log scale)")
    axes[0].set_title("Autograd cost per node, 1 thread")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    return fig


def chart_accuracy(raw: Raw, plt: Any) -> Any:
    ops = raw.benchmark("grad_accuracy", "1")["ops"]
    fig, ax = plt.subplots(figsize=(8, 9.5), layout="constrained")
    y = np.arange(len(ops))
    for dtype, color, marker in (("float64", BLUE, "o"), ("float32", ORANGE, "D")):
        x = [row[dtype]["dc_vs_fd"]["max_rel"] for row in ops.values()]
        shift = -0.15 if dtype == "float64" else 0.15  # so that equal values stay visible
        ax.scatter(
            x,
            y + shift,
            s=36,
            color=color,
            marker=marker,
            label=dtype,
            edgecolors="white",
            zorder=3,
        )
    ax.set_xscale("log")
    ax.set_yticks(y, list(ops))
    ax.set_ylim(len(ops) - 0.4, -0.6)
    ax.set_xlabel("Largest relative error against float64 finite differences (log scale)")
    ax.set_title("DiffCore gradient error per op, 1 thread")
    fig.legend(loc="outside lower center", ncols=2)
    return fig


def chart_optimizers(raw: Raw, plt: Any) -> Any:
    problems = raw.benchmark("optimizers", "1")["problems"]
    colors = (BLUE, ORANGE, AQUA, YELLOW)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    for ax, (name, title) in zip(axes, PROBLEMS.items(), strict=True):
        rows = optimizer_rows(problems[name])
        for (optimizer, row), color in zip(rows.items(), colors, strict=True):
            ax.plot(row["loss_curve"], color=color, label=optimizer)
        threshold = next(iter(rows.values()))["threshold"]
        ax.axhline(threshold, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
        ax.set_yscale("log")
        ax.set_xlabel("Updates")
        ax.set_title(f"{title}\ndashed: threshold {threshold:.3g}")
    axes[0].set_ylabel("Loss (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    return fig


def chart_mnist(raw: Raw, plt: Any) -> Any:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    width = 0.3
    for ax, model in zip(axes, MODELS, strict=True):
        for i, framework in enumerate(FRAMEWORKS):
            cells = [
                raw.mnist(model, mode)["summary"][framework]["time_per_epoch_s"] for mode in MODES
            ]
            middle = np.array([c["median"] for c in cells])
            low, high = (np.array([c[q] for c in cells]) for q in ("q1", "q3"))
            x = np.arange(len(MODES)) + (i - 0.5) * (width + 0.03)
            ax.bar(x, middle, width, color=COLORS[framework], label=NAMES[framework])
            ax.errorbar(x, middle, (middle - low, high - middle), fmt="none", ecolor=INK, capsize=3)
            for xi, value, top in zip(x, middle, high, strict=True):
                ax.annotate(
                    sig(value), (xi, top), xytext=(0, 4), textcoords="offset points", ha="center"
                )
        ax.set_xticks(range(len(MODES)), [raw.mode_label(m).replace(", ", ",\n") for m in MODES])
        ax.grid(False, axis="x")
        ax.margins(y=0.12)
        ax.set_title(f"MNIST {model.upper()}: seconds per epoch")
    axes[0].set_ylabel("Median (whiskers: Q1–Q3)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig


def chart_threads(raw: Raw, plt: Any) -> Any:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, model in zip(axes, MODELS, strict=True):
        rows = thread_rows(raw, model)
        middle, low, high = (
            np.array([r[key] for r in rows]) * 1e3
            for key in ("epoch_median_s", "epoch_q1_s", "epoch_q3_s")
        )
        x = np.arange(len(rows))
        ax.errorbar(
            x,
            middle,
            (middle - low, high - middle),
            color=BLUE,
            marker="o",
            markeredgecolor="white",
            ecolor=MUTED,
            elinewidth=1.2,
            capsize=3,
        )
        names = [
            f"unset ({r['openblas_threads']})" if r["threads"] == "unset" else r["threads"]
            for r in rows
        ]
        ax.set_xticks(x, names)
        ax.grid(False, axis="x")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("OpenBLAS threads")
        ax.set_title(f"{model.upper()} epoch, ms (diagnostic run)")
    axes[0].set_ylabel("Median (whiskers: Q1–Q3)")
    return fig


CHARTS: dict[str, Callable[[Raw, Any], Any]] = {
    "ops_vs_torch.png": chart_ops,
    "autograd_overhead.png": chart_autograd,
    "grad_accuracy.png": chart_accuracy,
    "optimizers.png": chart_optimizers,
    "mnist_epoch_time.png": chart_mnist,
    "threads.png": chart_threads,
}


def write_charts(raw: Raw, folder: Path) -> None:
    plt = _pyplot()
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in CHARTS.items():
        fig = draw(raw, plt)
        fig.savefig(folder / name, dpi=120, metadata={"Software": None})
        plt.close(fig)


# --------------------------------------------------------------------------- command line
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results", type=Path, default=None, help=f"default: the newest run in {FINAL_RUN.name}"
    )
    parser.add_argument("--threads-file", type=Path, default=THREADS, help="the D105 diagnosis")
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--no-charts", action="store_true", help="write only the text")
    args = parser.parse_args(argv)
    try:
        raw = Raw(args.results or final_run(), args.threads_file)
        report = render(raw)
    except ReportError as exc:
        raise SystemExit(f"make_benchmark_report: {exc}") from exc
    if not args.no_charts:
        write_charts(raw, args.images)
        print(f"wrote {len(CHARTS)} charts to {args.images}")
    args.out.write_bytes(report.encode("utf-8"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
