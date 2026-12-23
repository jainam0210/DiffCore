#!/usr/bin/env bash
# Full DiffCore-vs-torch MNIST comparison (SPEC 6.5, D30): N=3 runs per framework (seeds
# 0, 1 and 2), at 1 thread and at the machine default, raw JSON in benchmarks/results/<UTC stamp>/.
#
# Usage: scripts/run_mnist_comparison.sh [extra mnist_compare.py options, e.g. --quick]
# Needs the ref and bench extras: pip install -e ".[ref,bench]" (torch, psutil).
# PYTHON overrides the interpreter; .venv/bin/python is used when present, like the Makefile.
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi
# Use this checkout's sources even when the venv's editable install points at another worktree.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON" -c "import torch, psutil" 2>/dev/null || {
  echo "torch and psutil are required: pip install -e '.[ref,bench]'" >&2
  exit 1
}
# mnist_compare.py fetches MNIST (into --root, if given) before it starts any measured run.
exec "$PYTHON" benchmarks/mnist_compare.py --threads both "$@"
