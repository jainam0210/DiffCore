#!/usr/bin/env bash
# The final measurement run (SPEC 6, D30): every benchmark at full size, the MNIST comparison and
# the example runs that write docs/images/. Run it after a reboot, on AC power, with nothing else
# open and automatic suspend turned off.
#
# Usage: scripts/run_final_measurements.sh [--force]        start a new run
#        scripts/run_final_measurements.sh --from STEP      continue the latest run at STEP
#        scripts/run_final_measurements.sh --dry-run        print the commands and time estimates
#        scripts/run_final_measurements.sh --list           print the step names
#
# It refuses to start if the git tree is dirty, the 1-minute load average is above 1.0 or the
# machine runs on battery. --force starts anyway, and the manifest records what it overrode. A
# machine that reports no mains supply (most desktops) passes the power check.
#
# The manifest also records the timing constants of benchmarks/_bench.py and, before and after each
# step, the temperatures and clock speeds the kernel reports (left out where it reports none). The
# readings are taken while no step runs: they show how warm a step started and ended, not the
# clock speed during it.
#
# Everything goes to benchmarks/results/<UTC stamp>-final/: one folder per step (raw files and the
# step's output.txt), run.log and manifest.json. Until the last step has finished, the folder holds a
# .gitignore that hides it from git. Without it, the run's own files would make every benchmark
# record a dirty tree.
#
# Benchmarks run at 1 thread and at the machine default, nothing else (D30, D105). Examples run
# once, at 1 thread (the headline setting of D105), so that each evaluates the test split once.
#
# PYTHON overrides the interpreter; .venv/bin/python is used when present, like the Makefile.
# LOADAVG_FILE, CPUINFO_FILE, POWER_DIR and THERMAL_DIR replace /proc/loadavg, /proc/cpuinfo,
# /sys/class/power_supply and /sys/class/thermal (for tests).
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi
# Use this checkout's sources even when the venv's editable install points at another worktree.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
RESULTS=benchmarks/results
MAX_LOAD=1.0

# name | threads | estimated seconds | script and arguments (benchmarks also get --out)
#
# The seconds are ESTIMATES, not results: --quick runs of 2026-12-23 (laptop on battery, "balanced"
# profile, desktop open), with their overhead kept and the rest scaled to full size:
#   ops, autograd_overhead, optimizers   each timed cell by its repeats, tensor size or steps
#   grad_accuracy                        by the number of cases (4.9 s with --quick)
#   mnist_compare_*                      24 workers (2.5 s overhead each for the MLP, 4.9 s for the
#                                        CNN), and 30 epochs of 55,000 images per framework and
#                                        thread setting, from epochs of 5,000 images
#   mnist_mlp, mnist_cnn                 from 1 epoch of 5,000 images
#   the other examples                   timed as they are: they have no smaller mode
STEPS=(
  "ops|1, default|165|benchmarks/ops.py --threads both"
  "autograd_overhead|1, default|11|benchmarks/autograd_overhead.py --threads both"
  "grad_accuracy|1, default|6|benchmarks/grad_accuracy.py --threads both"
  "optimizers|1, default|6|benchmarks/optimizers.py --threads both"
  "mnist_compare_mlp|1, default|320|benchmarks/mnist_compare.py --model mlp --threads both --runs 3 --epochs 5"
  "mnist_compare_cnn|1, default|2130|benchmarks/mnist_compare.py --model cnn --threads both --runs 3 --epochs 5"
  "mnist_mlp|1|10|examples/mnist_mlp.py --docs"
  "mnist_cnn|1|105|examples/mnist_cnn.py --docs"
  "linear_regression|1|1|examples/linear_regression.py --docs"
  "logistic_regression|1|1|examples/logistic_regression.py --docs"
  "xor|1|3|examples/xor.py --docs"
  "multiclass|1|2|examples/multiclass.py --docs"
  "init_demo|1|1|examples/init_demo.py --docs"
)

die() {
  echo "run_final_measurements: $*" >&2
  exit 1
}

# --------------------------------------------------------------------------- manifest.json
# helper COMMAND ARGS...: everything that reads or writes manifest.json in $OUT.
read -r -d '' HELPER <<'PY' || true
import hashlib, json, os, statistics, subprocess, sys
from datetime import UTC, datetime
from pathlib import Path

command, *args = sys.argv[1:]
out = Path(os.environ.get("OUT", "no-run-yet"))
path = out / "manifest.json"
manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
steps = {s["name"]: s for s in manifest.get("steps", [])}
NOT_RAW = {"manifest.json", "run.log", ".gitignore"}


def sha256(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def git(*cmd):
    return subprocess.run(["git", *cmd], capture_output=True, text=True, check=True).stdout


def changed():
    """Paths that differ from HEAD, untracked files included."""
    text = git("status", "--porcelain", "-z", "--no-renames", "--untracked-files=all")
    return [entry[3:] for entry in text.split("\0") if entry]


def image_hashes():
    images = [p for p in changed() if p.startswith("docs/images/") and Path(p).is_file()]
    return {p: sha256(p) for p in images}


def read(file):
    try:
        return Path(file).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None


def run(*cmd):
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def ac_online():
    """True or False from the mains supply, None on a machine that reports none."""
    states = [
        read(supply / "online") == "1"
        for supply in Path(os.environ.get("POWER_DIR", "/sys/class/power_supply")).glob("*")
        if read(supply / "type") == "Mains"
    ]
    return any(states) if states else None


def cpu_state():
    """Temperature per thermal zone type (the hottest, if several share a type) and the clock speeds
    of all CPUs. Either is None when the machine does not report it; this never raises."""
    celsius = {}
    zones = Path(os.environ.get("THERMAL_DIR", "/sys/class/thermal")).glob("thermal_zone*")
    for zone in sorted(zones):
        try:
            kind, value = read(zone / "type") or zone.name, int(read(zone / "temp")) / 1000
        except (TypeError, ValueError):  # unreadable, or not a number
            continue
        celsius[kind] = max(value, celsius.get(kind, value))
    mhz = []
    for line in (read(os.environ.get("CPUINFO_FILE", "/proc/cpuinfo")) or "").splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "cpu MHz":
            try:
                mhz.append(float(value))
            except ValueError:
                continue
    speeds = {"min": min(mhz), "median": statistics.median(mhz), "max": max(mhz)} if mhz else None
    return {"temperature_c": celsius or None, "mhz": speeds}


def machine(loadavg):
    memory = {}
    for line in (read("/proc/meminfo") or "").splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemFree", "MemAvailable"):
            memory[key] = int(value.split()[0]) * 1024
    cpus = Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")
    return {
        "uptime": run("uptime"),
        "load_average": [float(v) for v in loadavg.split()[:3]],
        "cpu_governor": sorted({read(c) for c in cpus} - {None}) or None,
        "power_profile": run("powerprofilesctl", "get"),
        "ac_power_online": ac_online(),
        "kernel": os.uname().release,
        "memory_bytes": memory,
    }


def utc(epoch):
    return datetime.fromtimestamp(float(epoch), UTC).isoformat(timespec="seconds")


def save():
    raw = [p for p in sorted(out.rglob("*")) if p.is_file() and p.name not in NOT_RAW]
    manifest["raw_files_sha256"] = {p.relative_to(out).as_posix(): sha256(p) for p in raw}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


if command == "start":  # LOADAVG OVERRIDDEN FROM, then the step table on stdin
    loadavg, overridden, first = args
    sys.path.insert(0, "benchmarks")
    from _bench import environment, timing_constants

    if not manifest:
        block = environment()
        block.pop("threads")  # of this helper; every raw file records its own
        manifest.update(status="running", commit=git("rev-parse", "HEAD").strip())
        manifest.update(environment=block, timing_constants=timing_constants())
        manifest.update(starts=[], steps=[], docs_images_sha256={})
        for line in sys.stdin.read().splitlines():
            name, threads, _, script = line.split("|")
            step = {"name": name, "command": script, "threads": threads, "status": "pending"}
            manifest["steps"].append(step)
    manifest["status"] = "running"
    manifest["starts"].append(
        {
            "utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "from_step": first,
            "forced": os.environ["FORCE"] == "1",
            "overridden": [reason for reason in overridden.split("\n") if reason],
            "machine": machine(loadavg),
        }
    )
    save()
elif command == "step-start":  # NAME COMMAND EPOCH
    step = steps[args[0]]
    if step["status"] != "pending":  # a failed or interrupted attempt stays on record
        earlier = step.pop("earlier_attempts", [])
        attempt = {k: v for k, v in step.items() if k not in ("name", "threads")}
        step["earlier_attempts"] = [*earlier, attempt]
        for key in ("ended_utc", "duration_s", "exit_code", "cpu_end"):
            step.pop(key, None)
    step.update(command=args[1], status="running", started_utc=utc(args[2]))
    step["cpu_start"] = cpu_state()
    save()
elif command == "step-end":  # NAME START END EXIT_CODE
    name, start, end, code = args
    steps[name]["cpu_end"] = cpu_state()  # first: the CPU cools quickly
    steps[name].update(status="failed" if int(code) else "ok", ended_utc=utc(end))
    steps[name].update(duration_s=round(float(end) - float(start), 3), exit_code=int(code))
    if int(code):
        manifest["status"] = "failed"
    if name == manifest["steps"][-1]["name"] and not int(code):
        manifest["status"] = "complete"
    if steps[name]["command"].find("examples/") >= 0:
        manifest["docs_images_sha256"] = image_hashes()
    save()
elif command == "next":  # the first unfinished step, or nothing
    print(next((s["name"] for s in manifest["steps"] if s["status"] != "ok"), ""))
elif command == "on-battery":
    print("yes" if ac_online() is False else "no")
elif command == "commit":
    print(manifest["commit"])
elif command == "foreign-changes":  # changes that this run's earlier steps did not make
    ours, now = manifest["docs_images_sha256"], image_hashes()
    print("\n".join(p for p in changed() if p not in now or ours.get(p) != now[p]))
PY
helper() { "$PYTHON" -c "$HELPER" "$@"; }

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$OUT/run.log"; }

duration() { printf '%dh %02dm %02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }

# --------------------------------------------------------------------------- command line
MODE=run FORCE=0 FROM=
while (($#)); do
  case "$1" in
    --dry-run) MODE=dry-run ;;
    --list) MODE=list ;;
    --force) FORCE=1 ;;
    --from)
      (($# >= 2)) || die "--from needs a step name (see --list)"
      FROM=$2
      shift
      ;;
    -h | --help)
      sed -n '2,/^set -/{/^#/s/^# \{0,1\}//p}' "$0"
      exit 0
      ;;
    *) die "unknown option $1 (see --help)" ;;
  esac
  shift
done
export FORCE

FIRST=0
if [[ -n "$FROM" ]]; then
  FIRST=-1
  for i in "${!STEPS[@]}"; do
    if [[ "${STEPS[i]%%|*}" == "$FROM" ]]; then FIRST=$i; fi
  done
  ((FIRST >= 0)) || die "unknown step '$FROM' (see --list)"
fi

if [[ "$MODE" == list ]]; then
  for step in "${STEPS[@]}"; do echo "${step%%|*}"; done
  exit 0
fi

if [[ "$MODE" == dry-run ]]; then
  echo "Dry run: nothing is executed. Durations are ESTIMATES scaled from --quick runs."
  total=0
  for step in "${STEPS[@]:FIRST}"; do
    IFS='|' read -r name threads seconds script <<<"$step"
    out_option=
    [[ "$script" == benchmarks/* ]] && out_option=" --out $RESULTS/<UTC stamp>-final/$name"
    printf '%-20s ~%s  threads: %s\n    %s %s%s\n' \
      "$name" "$(duration "$seconds")" "$threads" "$PYTHON" "$script" "$out_option"
    total=$((total + seconds))
  done
  echo "Estimated total: ~$(duration "$total")"
  exit 0
fi

# --------------------------------------------------------------------------- checks
LOADAVG=$(cat "${LOADAVG_FILE:-/proc/loadavg}")  # before anything here adds to the load
if [[ -n "$FROM" ]]; then
  OUT=$(find "$RESULTS" -maxdepth 1 -type d -name '*-final' 2>/dev/null | sort | tail -n 1) || true
  [[ -n "$OUT" && -f "$OUT/manifest.json" ]] || die "--from: no run to continue in $RESULTS"
  export OUT
  next=$(helper next)
  [[ -n "$next" ]] || die "$OUT is complete: start a new run without --from"
  [[ "$next" == "$FROM" ]] || die "$OUT must continue at its first unfinished step: --from $next"
  [[ "$(helper commit)" == "$(git rev-parse HEAD)" ]] ||
    die "$OUT was started at commit $(helper commit): check it out, or start a new run"
  dirty=$(helper foreign-changes)
else
  dirty=$(git status --porcelain --untracked-files=all)
fi

problems=
[[ -z "$dirty" ]] || problems+="the git tree is dirty: ${dirty//$'\n'/, }"$'\n'
if awk -v max="$MAX_LOAD" '{ exit !($1 > max) }' <<<"$LOADAVG"; then
  problems+="the 1-minute load average is ${LOADAVG%% *}, above $MAX_LOAD"$'\n'
fi
on_battery=$(helper on-battery)
if [[ "$on_battery" == yes ]]; then
  problems+="the machine runs on battery: connect AC power"$'\n'
fi
if [[ -n "$problems" ]]; then
  printf '%s' "$problems" >&2
  ((FORCE)) || die "refusing to start (--force overrides this, and the manifest records it)"
fi

"$PYTHON" -c "import torch, psutil, matplotlib" ||
  die "torch, psutil and matplotlib are required: pip install -e '.[ref,bench,viz]'"
"$PYTHON" -c "
from diffcore.data import load_mnist
for split in ('train', 'test'):
    load_mnist(split, download=False)" || die "MNIST must be in the cache before the run"

# --------------------------------------------------------------------------- run
if [[ -z "$FROM" ]]; then
  OUT=$RESULTS/$(date -u +%Y%m%dT%H%M%SZ)-final
  export OUT
  mkdir -p "$RESULTS"
  mkdir "$OUT"
  echo '*' >"$OUT/.gitignore"
fi
helper start "$LOADAVG" "$problems" "${STEPS[FIRST]%%|*}" < <(printf '%s\n' "${STEPS[@]}")
log "START at step ${STEPS[FIRST]%%|*}, commit $(git rev-parse HEAD), load $LOADAVG, force $FORCE"

trap 'true' INT # Ctrl-C ends the running step, which is then logged as failed below
for step in "${STEPS[@]:FIRST}"; do
  IFS='|' read -r name _ _ script <<<"$step"
  read -r -a words <<<"$script"
  if [[ "$script" == benchmarks/* ]]; then
    command=("$PYTHON" "${words[@]}" --out "$OUT/$name")
  else
    command=(env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PYTHON" "${words[@]}")
  fi
  mkdir -p "$OUT/$name"
  before=$(ls "runs/$name" 2>/dev/null || true)
  start=$(date +%s.%N)
  helper step-start "$name" "${command[*]}" "$start"
  log "STEP $name: ${command[*]}"
  code=0
  "${command[@]}" 2>&1 | tee "$OUT/$name/output.txt" || code=${PIPESTATUS[0]}
  end=$(date +%s.%N)
  if ((code == 0)) && [[ "$script" == examples/* ]]; then # collect the run folder it created
    created=$(comm -13 <(echo "$before") <(ls "runs/$name"))
    if [[ -n "$created" && "$created" != *$'\n'* ]]; then
      cp -r "runs/$name/$created/." "$OUT/$name/"
    else
      echo "expected one new folder in runs/$name, got: ${created:-none}" >&2
      code=1
    fi
  fi
  helper step-end "$name" "$start" "$end" "$code"
  log "END $name: exit code $code"
  if ((code)); then
    log "STOPPED at $name. After fixing the cause, continue with:" \
      "scripts/run_final_measurements.sh --from $name"
    exit 1
  fi
done

rm "$OUT/.gitignore"
log "COMPLETE: $OUT"
echo "To report this run: add the line ${OUT##*/} to docs/results/final_run.txt, then run"
echo "  $PYTHON scripts/make_benchmark_report.py"
