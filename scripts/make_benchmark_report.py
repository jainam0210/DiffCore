"""Write docs/BENCHMARK_RESULTS.md and its charts from the committed raw results (SPEC 6, D30).

    python scripts/make_benchmark_report.py [--results DIR] [--out FILE] [--images DIR]
        [--no-charts]

It measures nothing. It reads the latest complete ``benchmarks/results/<stamp>-final/`` and the
thread diagnosis of D105, and nothing else. Before any file is used, all of them are checked:

* every raw file must have the SHA-256 that ``manifest.json`` records, and none may be missing;
* the thread diagnosis is older than the final run and not in its manifest, so its SHA-256 is
  pinned here (``THREADS_SHA256``);
* every benchmark file must come from the manifest's commit, a clean tree and a full-size run.

If a check fails, the script exits with an error and writes nothing.

No result is typed into the text: numbers are formatted from the raw data. A sentence that states a
direction or a pattern goes through :func:`claim`, which stops the script when the data do not
support it. The same raw files always give the same report, byte for byte (tests/integration/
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


class ReportError(Exception):
    """The raw files are damaged, incomplete or do not support the text."""


def claim(supported: bool, text: str) -> str:
    """``text``, if the data support it."""
    if not supported:
        raise ReportError(f"the raw data do not support this sentence, rewrite it: {text}")
    return text


# --------------------------------------------------------------------------- raw files
def latest_results(folder: Path = RESULTS) -> Path:
    runs = sorted(folder.glob("*-final"))
    if not runs:
        raise ReportError(f"no final run in {folder}")
    return runs[-1]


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

    def torch_threads(self, mode: str) -> int:
        name = f"ops/ops_threads-{mode}.json"
        return self._record(name)["environment"]["threads"]["torch_num_threads"]

    def mnist(self, model: str, mode: str) -> dict[str, Any]:
        return self.benchmark(f"mnist_compare_{model}", mode)

    def test_images(self) -> int:
        """Size of the MNIST test split: one row of saved logits per image."""
        content = io.BytesIO(self._use("mnist_mlp/logits.npy"))
        return len(np.load(content, allow_pickle=False))

    @property
    def default_label(self) -> str:
        return f"default ({self.manifest['environment']['cpu_count']['logical']} threads)"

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
    rows = []
    for model in MODELS:
        summary = raw.mnist(model, "1")["summary"]
        dc, torch = (summary[f] for f in FRAMEWORKS)
        name = model.upper()
        for framework in FRAMEWORKS:
            s = summary[framework]
            rows.append(
                (
                    f"{name}, {NAMES[framework]}",
                    f"{accuracy(raw, model, '1', framework):.4f}",
                    sig(s["time_per_epoch_s"]["median"]),
                    f"{s['params']:,}",
                    mib(s["rss_sampled_max_bytes"]["median"]),
                )
            )
        claim(dc["params"] == torch["params"], "both frameworks train the same parameters")
    lines += table(
        ("Model", "Test accuracy", "Time per epoch, s", "Parameters", "Peak training RSS, MiB"),
        rows,
    )
    mlp, cnn = (epoch_ratio(raw, model, "1") for model in MODELS)
    lines += para(
        f"A DiffCore epoch takes {sig(mlp)} times as long as a torch epoch for the MLP and",
        f"{sig(cnn)} times as long for the CNN. Peak RSS is mostly the interpreter, the libraries",
        "and the data set, not training: see [memory](#memory).",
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
            ("Checks overridden (`--force`)", "yes" if start["forced"] else "none"),
        ],
        left=2,
    )
    if machine["ac_power_online"] is False:
        lines += para(
            "**The run started on battery.** `scripts/run_final_measurements.sh` asks for AC",
            "power, prints a warning without it and continues. The results are reported as "
            "measured.",
            "Battery power can limit the clock speed, so absolute times may differ on AC power.",
            "Both frameworks ran under the same conditions.",
        )
    base = f"../benchmarks/results/{raw.name}"
    lines += para(
        f"Source: [`manifest.json`]({base}/manifest.json) (SHA-256 `{raw.manifest_sha256}`)."
    )
    return lines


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
    untouched = len(manifest["starts"]) == 1 and not any(
        "earlier_attempts" in step for step in manifest["steps"]
    )
    lines = ["## Methodology", ""]
    lines += bullets(
        [
            "**Threads.** Every benchmark runs in two fresh processes: one with `OMP_NUM_THREADS`, "
            "`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `torch.set_num_threads` at 1, and one "
            "with none of them set. The 1-thread numbers are the headline. The other setting is "
            "labelled "
            f'"{raw.default_label}", after the number of threads OpenBLAS starts for NumPy and '
            f"DiffCore. torch chooses its own default, which was {raw.torch_threads('default')} "
            "threads here.",
            f"**Warm-up.** {WARMUP} untimed runs come before every timed cell of the op and "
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
            "hashes of both in every process and stops on a difference (D101).",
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
    matmul = [ratio[n] for n in cells if n.startswith("matmul ")]
    by_backward = {
        n: (c["dc_forward_backward"] - c["dc_forward"]) / c["numpy"] for n, c in cells.items()
    }
    odd = [n for n in ("mul large", "relu large") if by_backward[n] > 10]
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
            "On large tensors most of that disappears in the arithmetic.",
            f"Forward plus backward takes {span(list(ratio.values()))} times as long as in torch. "
            f"DiffCore is faster in {len(faster)} of {len(ratio)} cells "
            f"({joined([f'`{n}`' for n in faster])}).",
            f"For matrix products the ratio is {span(matmul)}: the time is spent in BLAS.",
            "The largest ratios are " + joined([f"`{n}` ({sig(ratio[n])})" for n in slowest]) + ".",
            claim(
                len(odd) == 2,
                "The backward pass of `mul large` and `relu large` costs "
                + joined([f"{sig(by_backward[n])}" for n in ("mul large", "relu large")])
                + " times the NumPy forward operation, far more than the arithmetic explains. "
                "These benchmarks do not show the cause. This is a real cost, and a candidate for "
                "profiling.",
            ),
            claim(
                all(c["dc_forward"] < c["dc_no_grad"] for n, c in cells.items() if n in small),
                "On small tensors the `no_grad` column is slower than the forward pass that "
                "records a graph. That is not an error: the timed call enters and leaves `no_grad` "
                "each time, which costs more than recording one node.",
            ),
        ]
    )
    if noisy:
        lines += para(
            f"In {joined(noisy)} DiffCore appears faster than the NumPy call it wraps, with IQRs",
            "that do not overlap. DiffCore cannot be faster than its own NumPy call, so",
            "differences of that size at this setting are noise that the IQR does not capture.",
        )
    return lines + source(raw, *both("ops"))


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
        f"rate {settings['cnn']['lr']:g}, batch {settings['cnn']['batch_size']}).",
    )
    lines += para(
        f"Accuracy, loss and total time are the mean of {runs} runs (smallest–largest). Time per",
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
                "Test accuracy",
                *(mean_range(c["test_accuracy"]["samples"], "{:.4f}".format) for c in columns),
            ),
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
        if mode == "default":
            lines += para(
                "The label counts OpenBLAS threads. torch ran with its own default of",
                f"{raw.torch_threads(mode)} threads.",
            )
    lines += image(
        "mnist_epoch_time.png",
        "Median time per epoch of DiffCore and torch for both models and both thread settings",
    )
    lines += ["### Accuracy", ""]
    samples = {
        (m, mode, f): raw.mnist(m, mode)["summary"][f]["test_accuracy"]["samples"]
        for m in MODELS
        for mode in MODES
        for f in FRAMEWORKS
    }
    repeatable = all(len(set(s)) == 1 for s in samples.values())
    acc = {key: statistics.mean(s) for key, s in samples.items()}
    between = [
        abs(acc[m, mode, "diffcore"] - acc[m, mode, "torch"]) * n_test
        for m in MODELS
        for mode in MODES
    ]
    within = [
        abs(acc[m, "1", f] - acc[m, "default", f]) * n_test for m in MODELS for f in FRAMEWORKS
    ]
    losses = {
        m: [raw.mnist(m, "1")["summary"][f]["final_train_loss"]["median"] for f in FRAMEWORKS]
        for m in MODELS
    }
    lines += bullets(
        [
            claim(
                repeatable,
                f"**The spread over the {runs} runs is exactly zero.** All runs use the same seed, "
                "and both frameworks repeat themselves exactly at a fixed thread setting. The "
                "spread therefore shows determinism. It says nothing about how accuracy varies "
                "between seeds, which was not measured.",
            ),
            claim(
                max(between) < max(within),
                "At the same thread setting the two frameworks differ by at most "
                f"{max(between):.0f} of {n_test:,} test images. Changing only the number of "
                f"threads moves one framework by up to {max(within):.0f} images, most likely "
                "because sums are then rounded in another order. The accuracy differences between "
                "the frameworks are within that noise.",
            ),
            "At 1 thread the final training losses are "
            + joined([f"{a:.5f} and {b:.5f} for the {m.upper()}" for m, (a, b) in losses.items()])
            + " (DiffCore and torch).",
        ]
    )
    lines += ["### Time", ""]
    drift = {
        mode: [
            r["epoch_time_s"][-1] / r["epoch_time_s"][0]
            for m in MODELS
            for r in raw.mnist(m, mode)["timing_runs"]
        ]
        for mode in MODES
    }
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
            claim(
                min(drift["default"]) > 1,
                f"**Epochs get slower within a run.** At the default setting the last epoch took "
                f"{span(drift['default'])} times as long as the first, in all "
                f"{len(drift['default'])} runs of both frameworks. At 1 thread the range is "
                f"{span(drift['1'])}. Heat or the battery's power limit could cause this, but "
                "neither was recorded. The default-setting times therefore depend on how long the "
                "run is.",
            ),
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
    return lines + source(raw, *names, "mnist_mlp/logits.npy")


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
        "and DiffCore trains more slowly than with one thread. `scripts/thread_scaling.py` looked",
        "into this before the final run (D105).",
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
            claim(
                all(default_ratio(raw, m, "diffcore") > 1 for m in MODELS),
                "**The final run shows the same direction on a quiet machine.** There the default "
                "setting takes "
                + joined(
                    [
                        f"{sig(default_ratio(raw, m, 'diffcore'))} times ({m.upper()})"
                        for m in MODELS
                    ]
                )
                + " as long as 1 thread in DiffCore. So the slowdown does not need a machine as "
                "busy as in the diagnostic run. The final run did not measure its cause.",
            ),
        ]
    )
    return lines + para(
        f"Source: [`docs/results/threads/{raw.threads_name}`](results/threads/{raw.threads_name})",
        f"(SHA-256 `{THREADS_SHA256}`). The advice for users is in",
        "[LIMITATIONS.md](LIMITATIONS.md#more-blas-threads-can-make-training-slower).",
    )


def limitations(raw: Raw) -> list[str]:
    machine = raw.manifest["starts"][0]["machine"]
    items = [
        "**One machine.** All numbers come from one laptop with a hybrid CPU. Ratios may differ on "
        "other hardware, BLAS libraries and torch versions.",
        "**One seed.** Every MNIST run uses the same seed, so the report has no estimate of how "
        "accuracy varies between seeds.",
        "**The default setting is not equal for both frameworks.** torch starts "
        f"{raw.torch_threads('default')} threads and OpenBLAS "
        f"{raw.manifest['environment']['cpu_count']['logical']}. Compare the frameworks at 1 "
        "thread.",
        "**Epoch times drift** at the default setting, so its medians depend on the length of the "
        "run.",
        "**RSS is a lower bound** on the peak, and most of it is not training memory.",
        "**Microbenchmarks are narrow.** They use one or two sizes per op, float32 and C-ordered "
        "inputs, and the IQR shows only the noise within one process.",
        "**Gradient accuracy** is measured on small random inputs from one seed, away from "
        "non-differentiable points. The tests in `tests/gradcheck` and `tests/reference` cover "
        "more.",
        "**Optimizer runtimes** are single measurements.",
    ]
    if machine["ac_power_online"] is False:
        items.insert(
            1, "**Battery power.** The run started on battery, against the script's advice."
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
    lines += para("This report, from the committed raw files, without measuring anything:")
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
        "The run also regenerated the plots of the examples. Those are not benchmarks and are not",
        "reported here.",
    )
    return lines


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
                    max(gaps) < 1e-3,
                    "**DiffCore trains to the same result as torch** from the same start: at 1 "
                    f"thread the test accuracies differ by at most {max(gaps) * 100:.2f} "
                    "percentage points.",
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
                claim(
                    default_ratio(raw, "cnn", "diffcore")
                    > default_ratio(raw, "mlp", "diffcore")
                    > 1,
                    "**Leaving the thread count unset hurts DiffCore**, most of all for the CNN "
                    f"({sig(default_ratio(raw, 'cnn', 'diffcore'))} times the 1-thread epoch). Set "
                    "`OPENBLAS_NUM_THREADS` before starting Python.",
                ),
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
        ax.set_xticks(range(len(MODES)), [raw.mode_label(mode) for mode in MODES])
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
    parser.add_argument("--results", type=Path, default=None, help="default: the latest final run")
    parser.add_argument("--threads-file", type=Path, default=THREADS, help="the D105 diagnosis")
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--no-charts", action="store_true", help="write only the text")
    args = parser.parse_args(argv)
    try:
        raw = Raw(args.results or latest_results(), args.threads_file)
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
