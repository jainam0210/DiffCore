# DiffCore: rules for coding agents

CLAUDE.md and AGENTS.md are byte-identical. Edit both or neither.

## Purpose
DiffCore is an educational, CPU-only deep learning framework in Python on NumPy. It covers tensors, dynamic
graphs, reverse-mode autodiff, modules, losses, optimizers, data loading, training, serialization and graph
visualisation, all verified against finite differences and PyTorch. `SPEC.md` says what must exist and how it
is accepted. `docs/DESIGN_DECISIONS.md` holds the binding choices: D1-D31 from Phase 0, then D32-D108 (D87-D89
were never used). Later entries name the earlier ones they refine or supersede. If SPEC and the decisions ever
disagree, stop and report. Never silently deviate. `docs/API.md` lists the frozen public API.

## Hard rules (SPEC §1)
1. NumPy is the only runtime dependency (storage, vectorised maths, matmul, reductions, random numbers).
2. Gradients, graph construction, backprop, layers, loss derivatives, parameter updates and optimizer state are
   all written here. PyTorch, TensorFlow, Keras, JAX, autograd and every other AD or training framework are
   forbidden in `src/`.
3. PyTorch is allowed only in `tests/reference`, `tests/blind`, `benchmarks/` and the MNIST comparison script,
   and only through the optional `ref` extra.
4. No fabricated numbers. Every number in the docs comes from a committed raw output file produced by a
   committed script.
5. No silently dropped scope. A SPEC §3 feature is DONE, or DEFERRED with Jainam's written approval recorded in
   `docs/DESIGN_DECISIONS.md`.
6. Claim no support without tests. An op without a backward rule raises.
7. Agents never change git state (see below).

## Git and branch rules (these override anything in SPEC.md or elsewhere)
- Never switch branches and never work on `main`. Stay on the branch Jainam created.
- Never run a git command that changes repository state: no commit, add, push, merge, rebase, reset,
  checkout, stash, tag or branch. When one is needed, print `COMMAND: <exact command>` and
  `WHY: <one or two sentences>`, then wait.
- Read-only git (status, diff, log, show) is fine. Git run by tests inside their own temporary directories
  is fine.
- No `Co-authored-by` trailers and no "Generated with" lines anywhere.
- Jainam alone commits, pushes, merges and tags.

## Layout (D3)
| Path | Contents |
|---|---|
| `src/diffcore/` | the library; `docs/ARCHITECTURE.md` explains how its files fit together |
| `tests/` | `unit`, `gradcheck`, `integration`, `docs`, `reference`, `blind` (see Commands) |
| `examples/` | runnable demos; output goes to `runs/`, and to `docs/images/` only with `--docs` (D76) |
| `benchmarks/` | benchmark scripts, and the committed raw runs in `benchmarks/results/<stamp>-final/` |
| `scripts/` | final measurement run, report generator, graph examples, diagnostics |
| `docs/` | documentation; `docs/results/` holds raw files that the docs quote |

## Architecture boundaries
- `src/diffcore/` may import only `numpy` and the Python standard library.
- Ops live in `src/diffcore/ops/` as `autograd.Function` subclasses: static `forward(ctx, *arrays, **params)`
  and `backward(ctx, grad_out)`, which returns one gradient per positional input, `None` for non-tensors (D42).
  The fused losses in `functional.py` follow the same pattern.
- The `Function` instance is both the ctx and the graph node (D37). Save arrays with `ctx.save_for_backward`
  so they can be freed. Python scalars reach `forward` unchanged (NEP 50 weak promotion).
- Every op whose forward broadcasts routes each input gradient through `_broadcast.unbroadcast` (D10).
- No in-place tensor ops (D13). Optimizers update `param.data` in place under `no_grad`.
- Assigning to `Tensor.data` bumps the tensor's version. Code that writes through the array instead
  (`t.data[...] = x`) must call `t._bump_version()`, or backward cannot notice the change (D81).
- Arrays that reach an op as keyword arguments have no version: copy them for backward (D82, D95).
- `Tensor.grad` is an ndarray that the tensor owns (D82). There is no higher-order differentiation.
- Axis arguments are called `axis`; the exceptions are listed in D35. A new function with an `axis` parameter
  needs the `_axis_not_dim` decorator (D70).
- Messages in `src/` never cite decision IDs; docstrings and comments may (D71).
- Public signatures are frozen. Changing one needs a recorded decision and an update to
  `tests/unit/test_api_surface.py`.

## Commands
| Command | What it runs |
|---|---|
| `make install` | `pip install -e ".[dev,viz,bench]"` (torch for `make ref` comes from the `ref` extra or the CPU wheel index) |
| `make format` | ruff format and ruff check --fix (changes files) |
| `make check` | ruff check, ruff format --check, pytest without the reference, slow or network markers |
| `make ref` | torch reference tests (`-m reference`) |
| `make slow` | slow tests (`-m slow`) |
| `make all-tests` | everything, real downloads included |
| `make cov` | the `make check` test set with coverage |
| `python scripts/make_benchmark_report.py` | rebuilds `docs/BENCHMARK_RESULTS.md` from the committed raw files |

Test folders:
- `tests/unit` and `tests/gradcheck`: no torch.
- `tests/integration`: small deterministic training, scripts, examples and benchmarks; no torch, no network.
- `tests/docs`: the code blocks, links and numbers of the docs and of README.md; no torch.
- `tests/reference` and `tests/blind`: `pytest.importorskip("torch")` and `pytestmark = pytest.mark.reference`.
- Mark anything over ~10 s `slow` and real downloads `network`.

pytest uses `pythonpath = ["src"]`, so worktrees that share one venv test their own source. CI runs `make check`
and `make ref` on Python 3.11 and 3.14 (D32).

## Every new op needs
1. A gradcheck test in `tests/gradcheck`: float64, away from kinks, every broadcasting case it supports.
2. A torch reference test in `tests/reference`: forward and gradients, float64 and float32.
3. Its convention at non-differentiable points matches torch (D12) and is documented in `docs/OPS.md`.

## Tolerances (D27)
- gradcheck: float64, central differences, eps=1e-6; an entry passes when `|a-n| <= 1e-6 + 1e-4*|n|`.
  Report the max abs and max rel error.
- Torch reference, float64: `rtol=1e-10, atol=1e-12` for single ops (`FLOAT64_TOL`); `rtol=1e-7` for fused
  multi-step ops and 20-step optimizer trajectories (`FLOAT64_FUSED_TOL`).
- Torch reference, float32: `rtol=1e-5, atol=1e-6` (`FLOAT32_TOL`). Values that are sums use `reduction_tol` in
  `tests/reference/conftest.py` (D65).
- Any loosening needs a comment explaining why. The constants live in `diffcore.testing`.

## Numerical stability (D14)
- Use fused, stable ops instead of compositions:
  - `logsumexp` subtracts the max; an all -inf slice gives -inf. Its gradient differs from torch at large
    offsets on purpose (D85).
  - `softmax` and `log_softmax` subtract the max, and their backward is the full JVP.
  - `sigmoid` is piecewise.
  - BCE-with-logits is `max(x,0) - x*y + log1p(exp(-|x|))`.
  - `cross_entropy` is fused log_softmax + NLL.
  - `var` uses the two-pass formula.
- BCE on probabilities clamps each log term at -100, and its gradient has torch's floor of float32(1e-12) (D44).
- No other silent clipping and no global epsilon. sqrt(0) and log(x <= 0) give inf or nan, reported and not
  clipped.

## Numbers in the docs
- `docs/BENCHMARK_RESULTS.md` is generated. Never edit it by hand: change `scripts/make_benchmark_report.py`.
- The report reads the newest run in `docs/results/final_run.txt` and refuses raw files whose SHA-256 changed.
- `scripts/run_final_measurements.sh` does the final measurement. It refuses a dirty tree, a high load and battery
  power; `--force` overrides that and is recorded (D108).
- Numbers in README.md are copied from the section they link to; `tests/docs/test_readme_numbers.py` checks this.
- Timings at 1 thread are the headline (D105). For training, advise `OPENBLAS_NUM_THREADS=4`.

## Definition of done (SPEC §9)
- Every box in SPEC §3 is ticked, with tests. The feature table in README.md names them.
- `make check`, `make ref` and `make slow` pass, and CI passes.
- Every example runs from a fresh clone.
- The benchmark report is built from raw outputs.
- Every REVIEW.md finding is FIXED, REJECTED with evidence, or DEFERRED with approval (R25 is deferred, D106).
- The mutation audit is recorded, and the docs are complete.
- A fresh clone installs in at most 5 commands.
