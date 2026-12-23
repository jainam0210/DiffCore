"""``scripts/run_final_measurements.sh`` in a temporary git repository where every benchmark and
example is a tiny stand-in, as are diffcore, torch, psutil and matplotlib: no real measurement runs
here. The load average, the power supply, the temperatures and the clock speeds come from files."""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "scripts/run_final_measurements.sh"
BENCHMARKS = ["ops", "autograd_overhead", "grad_accuracy", "optimizers", "mnist_compare"]
EXAMPLES = ["mnist_mlp", "mnist_cnn", "linear_regression", "logistic_regression", "xor"]
EXAMPLES += ["multiclass", "init_demo"]
STEPS = [*BENCHMARKS[:4], "mnist_compare_mlp", "mnist_compare_cnn", *EXAMPLES]

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not (shutil.which("bash") and shutil.which("git")),
    reason="needs Linux, bash and git",
)

FAKE_BENCHMARK = """
import json, os, sys, time
from pathlib import Path
from _bench import _git
name, out = Path(__file__).stem, Path(sys.argv[sys.argv.index("--out") + 1])
print("running", name, flush=True)
if os.environ.get("FAIL") == "hang":
    time.sleep(60)
if os.environ.get("FAIL") == name:
    sys.exit(3)
out.mkdir(parents=True, exist_ok=True)
(out / f"{name}.json").write_text(json.dumps({"argv": sys.argv[1:], "git": _git()}))
"""
FAKE_EXAMPLE = """
import json, os, sys
from pathlib import Path
name = Path(__file__).stem
Path("docs/images").mkdir(parents=True, exist_ok=True)
Path(f"docs/images/{name}.png").write_text("new plot")
if os.environ.get("FAIL") == name:
    sys.exit(4)
run = Path("runs") / name / "stamp"
run.mkdir(parents=True)
record = {"argv": sys.argv[1:], "threads": os.environ.get("OMP_NUM_THREADS")}
(run / "record.json").write_text(json.dumps(record))
"""
STUBS = {
    "diffcore/__init__.py": "__version__ = 'stub'",
    "diffcore/data.py": "def load_mnist(split, download=True):\n    assert not download",
    "torch.py": "__version__ = 'stub'\ndef get_num_threads():\n    return 1",
    "psutil.py": (
        "from types import SimpleNamespace\ndef cpu_count(logical=True):\n    return 1\n"
        "def virtual_memory():\n    return SimpleNamespace(total=2**30)"
    ),
    "matplotlib.py": "",
}


class Repo:
    def __init__(self, path: Path) -> None:
        self.path, self.load = path, path.parent / "loadavg"
        self.power, self.thermal = path.parent / "power", path.parent / "thermal"
        self.cpuinfo = path.parent / "cpuinfo"
        self.set_load("0.10")
        self.set_power("1")
        for zone, (kind, value) in enumerate(
            {"pkg": "61500", "broken": "?", "acpi": "40000"}.items()
        ):
            folder = self.thermal / f"thermal_zone{zone}"
            folder.mkdir(parents=True)
            (folder / "type").write_text(f"{kind}\n")
            (folder / "temp").write_text(f"{value}\n")
        speeds = (400.0, 1000.5, 4800.0)
        self.cpuinfo.write_text("".join(f"processor: 0\ncpu MHz\t\t: {mhz}\n\n" for mhz in speeds))

    def set_load(self, value: str) -> None:
        self.load.write_text(f"{value} 0.20 0.30 1/100 4242\n")

    def set_power(self, online: str | None) -> None:
        """The mains supply is online (1) or not (0), next to a battery; None: neither exists."""
        shutil.rmtree(self.power, ignore_errors=True)
        if online is not None:
            for name, kind in (("AC0", "Mains"), ("BAT0", "Battery")):
                (self.power / name).mkdir(parents=True)
                (self.power / name / "type").write_text(f"{kind}\n")
            (self.power / "AC0" / "online").write_text(f"{online}\n")

    def git(self, *args: str) -> str:
        """Inherited GIT_* variables could point git at another repository."""
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        cmd = ["git", *args]
        done = subprocess.run(cmd, cwd=self.path, env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout

    def commit(self) -> None:
        self.git("add", "-A")
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        options = ["-q", "--no-verify", "--allow-empty", "-m", "x"]
        self.git(*identity, "-c", "commit.gpgsign=false", "commit", *options)

    def start(self, *args: str, fail: str = "") -> subprocess.Popen:
        """The script in its own process group, like a job in a terminal."""
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env |= {"PYTHON": sys.executable, "LOADAVG_FILE": str(self.load), "FAIL": fail}
        env |= {"POWER_DIR": str(self.power), "THERMAL_DIR": str(self.thermal)}
        env["CPUINFO_FILE"] = str(self.cpuinfo)
        env.pop("PYTHONPATH", None)
        cmd = ["bash", SCRIPT, *args]
        pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
        return subprocess.Popen(cmd, cwd=self.path, env=env, start_new_session=True, **pipes)

    def run(self, *args: str, fail: str = "") -> subprocess.CompletedProcess:
        process = self.start(*args, fail=fail)
        stdout, stderr = process.communicate(timeout=60)
        return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)

    def results(self) -> list[Path]:
        return sorted((self.path / "benchmarks" / "results").glob("*-final"))

    def manifest(self) -> dict:
        (out,) = self.results()
        return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    path = tmp_path / "repo"
    files = {f"benchmarks/{name}.py": FAKE_BENCHMARK for name in BENCHMARKS}
    files |= {f"examples/{name}.py": FAKE_EXAMPLE for name in EXAMPLES}
    files |= {f"src/{name}": text for name, text in STUBS.items()}
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text + "\n", encoding="utf-8")
    (path / "scripts").mkdir()
    for name in (SCRIPT, "benchmarks/_bench.py", ".gitignore"):
        shutil.copy(ROOT / name, path / name)
    repo = Repo(path)
    repo.git("init", "-q")
    repo.commit()
    return repo


def test_list_and_dry_run_execute_nothing(repo: Repo) -> None:
    repo.set_load("9.00")
    repo.set_power("0")
    (repo.path / "untracked").touch()  # no check applies to these modes
    listed = repo.run("--list")
    assert listed.returncode == 0 and listed.stdout.split() == STEPS

    dry = repo.run("--dry-run")
    assert dry.returncode == 0 and "ESTIMATES" in dry.stdout
    pattern = r"^(\w+) +~(\d+)h (\d\d)m (\d\d)s  threads: (.*)\n    \S+ (.*)$"
    plan = re.findall(pattern, dry.stdout, re.MULTILINE)
    assert [row[0] for row in plan] == STEPS
    seconds = [int(h) * 3600 + int(m) * 60 + int(s) for _, h, m, s, _, _ in plan]
    assert min(seconds) > 0
    h, m, s = map(int, re.search(r"Estimated total: ~(\d+)h (\d+)m (\d+)s", dry.stdout).groups())
    assert h * 3600 + m * 60 + s == sum(seconds)
    for name, _, _, _, threads, command in plan:
        assert "--quick" not in command
        if name in EXAMPLES:
            assert threads == "1" and command == f"examples/{name}.py --docs"
        else:
            assert threads == "1, default" and "--threads both" in command
    assert not repo.results()


def test_unknown_step_and_option_are_refused(repo: Repo) -> None:
    for args in (["--from", "nothing"], ["--from"], ["--fast"]):
        assert repo.run(*args).returncode != 0
    done = repo.run("--from", "ops")
    assert done.returncode != 0 and "no run to continue" in done.stderr


def test_refuses_a_dirty_tree_or_a_high_load(repo: Repo) -> None:
    repo.set_load("1.01")
    done = repo.run()
    assert done.returncode != 0 and "load average is 1.01" in done.stderr
    assert "dirty" not in done.stderr and not repo.results()

    repo.set_load("1.00")  # the limit itself is allowed
    (repo.path / "untracked").touch()
    done = repo.run()
    assert done.returncode != 0 and "dirty: ?? untracked" in done.stderr
    assert "load average" not in done.stderr and not repo.results()


def test_refuses_to_start_or_resume_on_battery(repo: Repo) -> None:
    repo.set_power("0")
    done = repo.run()
    assert done.returncode != 0 and "runs on battery" in done.stderr
    assert "load average" not in done.stderr and not repo.results()

    repo.set_power("1")
    assert repo.run(fail="ops").returncode != 0
    repo.set_power("0")
    assert "runs on battery" in repo.run("--from", "ops").stderr
    assert len(repo.manifest()["starts"]) == 1


def test_a_machine_that_reports_nothing_can_run(repo: Repo) -> None:
    """No mains supply (a desktop), no thermal zone and no clock speed."""
    repo.set_power(None)
    shutil.rmtree(repo.thermal)
    repo.cpuinfo.unlink()
    assert repo.run(fail="autograd_overhead").returncode != 0
    manifest = repo.manifest()
    assert manifest["starts"][0]["machine"]["ac_power_online"] is None
    assert manifest["starts"][0]["overridden"] == []
    step = manifest["steps"][0]
    assert step["status"] == "ok"
    assert step["cpu_start"] == step["cpu_end"] == {"temperature_c": None, "mhz": None}


def test_force_is_recorded_in_the_manifest(repo: Repo) -> None:
    repo.set_load("5.00")
    repo.set_power("0")
    (repo.path / "untracked").touch()
    assert repo.run("--force", fail="ops").returncode != 0  # stop early: only the start matters
    (start,) = repo.manifest()["starts"]
    assert start["forced"] is True
    dirty, load, power = start["overridden"]
    assert "untracked" in dirty and "5.00" in load and "battery" in power
    assert start["machine"]["ac_power_online"] is False


def test_complete_run_writes_the_manifest(repo: Repo) -> None:
    done = repo.run()
    assert done.returncode == 0, done.stderr
    (out,) = repo.results()
    manifest = repo.manifest()
    assert manifest["status"] == "complete"
    assert manifest["commit"] == repo.git("rev-parse", "HEAD").strip()
    assert {"cpu", "os", "python", "numpy", "blas", "git"} <= set(manifest["environment"])
    (start,) = manifest["starts"]
    assert start["forced"] is False and start["overridden"] == []
    assert start["machine"]["load_average"] == [0.1, 0.2, 0.3]
    assert start["machine"]["kernel"] == os.uname().release
    assert start["machine"]["memory_bytes"]["MemFree"] > 0
    assert {"uptime", "cpu_governor", "power_profile"} <= set(start["machine"])
    assert start["machine"]["ac_power_online"] is True
    source = (ROOT / "benchmarks" / "_bench.py").read_text(encoding="utf-8")
    declared = re.findall(r"^([A-Z][A-Z_]+) = ([\d_.]+)\b", source, re.MULTILINE)  # every number
    assert "WARMUP" in dict(declared)
    assert manifest["timing_constants"] == {name: float(value) for name, value in declared}

    assert [s["name"] for s in manifest["steps"]] == STEPS
    for step in manifest["steps"]:
        assert step["status"] == "ok" and step["exit_code"] == 0 and step["duration_s"] >= 0
        assert step["started_utc"] <= step["ended_utc"]
        assert step["cpu_start"] == step["cpu_end"]  # the files do not change
        assert step["cpu_start"]["temperature_c"] == {"pkg": 61.5, "acpi": 40.0}
        assert step["cpu_start"]["mhz"] == {"min": 400.0, "median": 1000.5, "max": 4800.0}

    # every file of the folder is hashed, except the two records themselves
    files = {p.relative_to(out).as_posix(): p for p in out.rglob("*") if p.is_file()}
    assert set(files) - set(manifest["raw_files_sha256"]) == {"manifest.json", "run.log"}
    for name, digest in manifest["raw_files_sha256"].items():
        assert hashlib.sha256(files[name].read_bytes()).hexdigest() == digest

    for model in ("mlp", "cnn"):  # two folders: the script writes one file name for both
        raw = json.loads(files[f"mnist_compare_{model}/mnist_compare.json"].read_text())
        assert raw["argv"][:2] == ["--model", model]
        assert raw["git"]["dirty"] is False  # the run's own files must not count
    for name in EXAMPLES:
        record = json.loads(files[f"{name}/record.json"].read_text())
        assert record == {"argv": ["--docs"], "threads": "1"}

    log = (out / "run.log").read_text()
    starts = re.findall(r"^\d{4}-\d\d-\d\dT[\d:]{8}Z STEP (\w+): \S+", log, re.MULTILINE)
    ends = re.findall(r"^\d{4}-\d\d-\d\dT[\d:]{8}Z END (\w+): exit code 0$", log, re.MULTILINE)
    assert starts == ends == STEPS
    visible = repo.git("status", "--porcelain", "--untracked-files=all")  # hidden until now
    assert f"benchmarks/results/{out.name}/manifest.json" in visible

    assert "is complete" in repo.run("--from", "init_demo").stderr


def test_stops_at_a_failure_and_resumes_there(repo: Repo) -> None:
    done = repo.run(fail="mnist_cnn")
    assert done.returncode != 0
    assert f"{SCRIPT} --from mnist_cnn" in done.stdout
    manifest = repo.manifest()
    assert manifest["status"] == "failed"
    status = {s["name"]: s["status"] for s in manifest["steps"]}
    assert status["mnist_mlp"] == "ok" and status["mnist_cnn"] == "failed"
    assert {status[name] for name in EXAMPLES[2:]} == {"pending"}
    kept = {k: v for k, v in manifest["raw_files_sha256"].items() if k.startswith("ops/")}

    assert "--from mnist_cnn" in repo.run("--from", "xor").stderr  # no step may be skipped
    plot = repo.path / "docs" / "images" / "mnist_mlp.png"
    plot.write_text("edited since")
    done = repo.run("--from", "mnist_cnn")
    assert done.returncode != 0 and "docs/images/mnist_mlp.png" in done.stderr
    plot.write_text("new plot")  # as the first part of the run left it

    done = repo.run("--from", "mnist_cnn")
    assert done.returncode == 0, done.stderr
    manifest = repo.manifest()
    assert manifest["status"] == "complete" and len(manifest["starts"]) == 2
    assert manifest["starts"][1]["from_step"] == "mnist_cnn"
    step = next(s for s in manifest["steps"] if s["name"] == "mnist_cnn")
    assert step["status"] == "ok"
    (attempt,) = step["earlier_attempts"]
    assert attempt["status"] == "failed" and attempt["exit_code"] == 4 and "cpu_end" in attempt
    assert kept and kept.items() <= manifest["raw_files_sha256"].items()


def test_ctrl_c_is_logged_as_a_failed_step(repo: Repo) -> None:
    process = repo.start(fail="hang")
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        output = [p / "ops" / "output.txt" for p in repo.results()]
        if output and output[0].exists() and "running" in output[0].read_text():
            break
        time.sleep(0.05)
    os.killpg(process.pid, signal.SIGINT)
    process.communicate(timeout=30)
    assert process.returncode != 0
    manifest = repo.manifest()
    assert manifest["status"] == "failed" and manifest["steps"][0]["status"] == "failed"
    (out,) = repo.results()
    assert "STOPPED at ops" in (out / "run.log").read_text()


def test_resume_needs_the_same_commit(repo: Repo) -> None:
    assert repo.run(fail="ops").returncode != 0
    repo.commit()
    done = repo.run("--from", "ops")
    assert done.returncode != 0 and "was started at commit" in done.stderr
