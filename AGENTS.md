# DiffCore: rules for coding agents

CLAUDE.md and AGENTS.md are byte-identical. Edit both or neither.

## Purpose
DiffCore is an educational, CPU-only deep learning framework in Python on NumPy. It covers tensors, dynamic
graphs, reverse-mode autodiff, modules, losses, optimizers, data loading, training, serialization and graph
visualisation, all verified against finite differences and PyTorch. `SPEC.md` says what must exist and how it
is accepted. `docs/DESIGN_DECISIONS.md` holds the binding choices (D1-D31, then D32+). If the two ever disagree,
stop and report. Never silently deviate. `docs/API.md` lists the frozen public API.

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

## Architecture boundaries
- `src/diffcore/` may import only `numpy` and the Python standard library.
- Layout is fixed by D3. Ops live in `src/diffcore/ops/` as `autograd.Function` subclasses: static
  `forward(ctx, *arrays, **params)` and `backward(ctx, grad_out)`, which returns one gradient per positional
  input.
- The `Function` instance is both the ctx and the graph node (D37). Save arrays with `ctx.save_for_backward`
  so they can be freed. Python scalars reach `forward` unchanged (NEP 50 weak promotion).
- Every op whose forward broadcasts routes each input gradient through `_broadcast.unbroadcast` (D10).
- No in-place tensor ops (D13). Optimizers update `param.data` in place under `no_grad`.
- `Tensor.grad` is an ndarray. There is no higher-order differentiation.
- Public signatures are frozen. Changing one needs a recorded decision and an update to
  `tests/unit/test_api_surface.py`.

## Commands
| Command | What it runs |
|---|---|
| `make install` | `pip install -e ".[dev,viz,bench]"` (torch for `make ref` comes from the `ref` extra or the CPU wheel index) |
| `make check` | ruff check, ruff format --check, pytest without the reference, slow or network markers |
| `make ref` | torch reference tests (`-m reference`) |
| `make slow` | slow tests (`-m slow`) |
| `make all-tests` | everything |
| `make cov` | the `make check` test set with coverage |

Test folders:
- `tests/unit` and `tests/gradcheck`: no torch.
- `tests/integration`: small deterministic training, no torch, no network.
- `tests/reference` and `tests/blind`: `pytest.importorskip("torch")` and `pytestmark = pytest.mark.reference`.
- Mark anything over ~10 s `slow` and real downloads `network`.

pytest uses `pythonpath = ["src"]`, so worktrees that share one venv test their own source.

## Every new op needs
1. A gradcheck test in `tests/gradcheck`: float64, away from kinks, every broadcasting case it supports.
2. A torch reference test in `tests/reference`: forward and gradients, float64 and float32.
3. Its convention at non-differentiable points matches torch (D12) and is documented.

## Tolerances (D27)
- gradcheck: float64, central differences, eps=1e-6; an entry passes when `|a-n| <= 1e-6 + 1e-4*|n|`.
  Report the max abs and max rel error.
- Torch reference, float64: `rtol=1e-10, atol=1e-12` for single ops (`FLOAT64_TOL`); `rtol=1e-7` for fused
  multi-step ops and 20-step optimizer trajectories (`FLOAT64_FUSED_TOL`).
- Torch reference, float32: `rtol=1e-5, atol=1e-6` (`FLOAT32_TOL`).
- Any loosening needs a comment explaining why. Constants live in `diffcore.testing`.

## Numerical stability (D14)
- Use fused, stable ops instead of compositions:
  - `logsumexp` subtracts the max; an all -inf slice gives -inf.
  - `softmax` and `log_softmax` subtract the max, and their backward is the full JVP.
  - `sigmoid` is piecewise.
  - BCE-with-logits is `max(x,0) - x*y + log1p(exp(-|x|))`.
  - `cross_entropy` is fused log_softmax + NLL.
  - `var` uses the two-pass formula.
- BCE on probabilities clamps each log term at -100 (torch).
- No other silent clipping and no global epsilon. sqrt(0) and log(x <= 0) give inf or nan, reported and not
  clipped.

## Definition of done (SPEC §9)
- Every box in SPEC §3 is ticked, with tests.
- `make check`, `make ref` and `make slow` pass, and CI passes.
- Every example runs from a fresh clone.
- The benchmark report is built from raw outputs.
- Every REVIEW.md finding is FIXED, REJECTED with evidence, or DEFERRED with approval.
- The mutation audit is recorded, and the docs are complete.
- A fresh clone installs in at most 5 commands.
