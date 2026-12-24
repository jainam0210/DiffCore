# DiffCore specification

DiffCore (working name MiniTorch) is an educational, CPU-only deep learning framework written from
scratch in Python on top of NumPy: tensors, dynamic computational graphs, reverse-mode automatic
differentiation, neural network modules, losses, optimizers, data loading, training, serialization and
graph visualisation, verified against finite differences and PyTorch.

Binding technical choices live in `docs/DESIGN_DECISIONS.md` (D1-D31). This file says **what** must
exist and **how it is accepted**. If the two ever disagree, stop and report.

## 1. Hard rules

1. NumPy is the only runtime dependency. NumPy may store arrays and do vectorised maths, matmul,
   reductions and random numbers.
2. Gradient computation, graph construction, backpropagation, layer logic, loss derivatives, parameter
   updates and optimizer state are implemented in this repository. PyTorch, TensorFlow, Keras, JAX,
   autograd and every other AD or training framework are forbidden in `src/`.
3. PyTorch is allowed only in `tests/reference`, `tests/blind`, `benchmarks/` and the comparison
   script for MNIST, and only via the optional `ref` extra.
4. No fabricated numbers. Every number in docs comes from a committed raw output file produced by a
   committed script.
5. No silently dropped scope. A feature in section 3 is DONE, or DEFERRED with Jainam's written
   approval recorded in `docs/DESIGN_DECISIONS.md`.
6. No claimed support for anything without tests (an op without a backward rule raises).
7. Agents never change git state (see `CLAUDE.md` / `AGENTS.md`).

## 2. Target developer experience

```python
import diffcore as dc
from diffcore import nn, optim
from diffcore.data import DataLoader, TensorDataset, load_mnist

dc.manual_seed(0)
x_train, y_train = load_mnist("train")          # float32 (N, 784), int64 (N,)
loader = DataLoader(TensorDataset(x_train, y_train), batch_size=128, shuffle=True, seed=0)

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(5):
    model.train()
    for inputs, targets in loader:
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()

model.eval()
with dc.no_grad():
    preds = model(x_test).argmax(axis=1)
model.save("mlp.npz")
```

Custom models subclass `nn.Module` exactly as in PyTorch. `x = dc.tensor(2.0, requires_grad=True);
z = x * y + x ** 2; z.backward(); dc.viz.render(z, "graph.svg")` works.

## 3. Functional scope (acceptance checklist)

Each line becomes a row in the final status table in README with its test file.
A ticked box is done, and the files after "Covered by" test it.

### 3.1 Tensor and ops
- [x] Tensor class with the attributes, constructors and conversions of D4-D7; float32/float64 with
      gradients, integer and bool tensors without.
      Covered by: `tests/unit/test_tensor.py`, `tests/unit/test_dtypes.py`,
      `tests/unit/test_protocols.py`.
- [x] Every op listed in D12 with forward and backward, the documented conventions at
      non-differentiable points, and a gradcheck test per op.
      Covered by: `tests/gradcheck/test_ops.py`, `tests/gradcheck/test_ops_elementwise.py`,
      `tests/gradcheck/test_ops_reduce.py`, `tests/gradcheck/test_ops_linalg.py`,
      `tests/gradcheck/test_ops_shape.py`, `tests/gradcheck/test_ops_index.py`,
      `tests/gradcheck/test_ops_activation.py`, `tests/gradcheck/test_ops_conv.py`,
      `tests/gradcheck/test_functional_gradcheck.py`, `tests/unit/test_ops_conventions.py`.
- [x] NumPy broadcasting for all binary ops with a single `unbroadcast` used by every rule (D10).
      Tests: scalar-to-tensor, vector-to-matrix, multiple singleton dims, new leading dims, bias
      broadcasting in Linear, mul/div broadcasting, incompatible shapes raise.
      Covered by: `tests/unit/test_broadcast.py`, `tests/gradcheck/test_broadcasting.py`,
      `tests/gradcheck/test_ops_elementwise.py`.
- [x] Indexing and slicing (basic, integer arrays, boolean masks, repeated indices accumulate).
      Covered by: `tests/gradcheck/test_ops_index.py`, `tests/reference/test_ops_index_reference.py`.

### 3.2 Autograd
- [x] Dynamic DAG, Function-object nodes, iterative topological sort, single visit per node (D8, D9).
      Covered by: `tests/unit/test_autograd.py`.
- [x] Scalar backward; explicit upstream gradient for non-scalar outputs; shape-checked.
      Covered by: `tests/unit/test_autograd.py`, `tests/reference/test_autograd_reference.py`.
- [x] Shared nodes, repeated use (`x*x + x`), branching, shared parameters across layers.
      Covered by: `tests/unit/test_autograd.py`.
- [x] Accumulation across backward calls; `zero_grad`; `retain_grad`; `detach`; graph freeing and
      the error on a second backward without `retain_graph=True`.
      Covered by: `tests/unit/test_autograd.py`, `tests/unit/test_optim.py`.
- [x] `no_grad`, `enable_grad`, `set_grad_enabled`; inference builds no graph.
      Covered by: `tests/unit/test_autograd.py`.
- [x] Graph of depth 100,000 backpropagates without RecursionError.
      Covered by: `tests/unit/test_autograd.py`.

### 3.3 Numerical stability (D14)
- [x] Stable softmax, log_softmax, logsumexp, sigmoid, BCE-with-logits, cross-entropy.
      Covered by: `tests/unit/test_stability.py`, `tests/gradcheck/test_ops_activation.py`,
      `tests/gradcheck/test_functional_gradcheck.py`.
- [x] Tests with logits of +/-1e4, inputs near 0 for log/sqrt, all -inf rows, nan/inf propagation;
      behaviour documented honestly in a table.
      Covered by: `tests/unit/test_stability.py`, `tests/reference/test_stability_reference.py`.

### 3.4 Neural networks
- [x] Module, Parameter, buffers, Sequential, ModuleList, train/eval propagation, state_dict (D15).
      Covered by: `tests/unit/test_module.py`.
- [x] Linear, Dropout, BatchNorm1d, LayerNorm, Conv2d, MaxPool2d, AvgPool2d, Flatten, activation
      modules (D16, D17).
      Covered by: `tests/unit/test_layers.py`, `tests/unit/test_norm.py`, `tests/unit/test_conv.py`,
      `tests/reference/test_nn_reference.py`, `tests/reference/test_norm_reference.py`,
      `tests/reference/test_cnn_reference.py`.
- [x] `nn.init` functions with torch-matching formulas (D18) and a short doc section on variance
      preservation and vanishing/exploding gradients, with a measured demo (activation std per layer
      for zero, too-small, Xavier and He init in a 10-layer ReLU MLP).
      Covered by: `tests/unit/test_init.py`, `tests/reference/test_init_reference.py`,
      `tests/integration/test_examples.py`.
- [x] Losses: MSE, L1, BCE, BCEWithLogits, CrossEntropy (index and probability targets), NLL, with
      mean/sum/none (D19).
      Covered by: `tests/unit/test_losses.py`, `tests/unit/test_functional_validation.py`,
      `tests/gradcheck/test_functional_gradcheck.py`, `tests/reference/test_functional_reference.py`.

### 3.5 Optimisation
- [x] SGD (momentum, dampening, Nesterov, weight decay), Adam, AdamW with exact torch semantics (D20).
      Covered by: `tests/unit/test_optim.py`, `tests/reference/test_optim_reference.py`.
- [x] StepLR, ExponentialLR, CosineAnnealingLR.
      Covered by: `tests/unit/test_lr_scheduler.py`, `tests/reference/test_lr_scheduler_reference.py`.
- [x] Optimizer state_dict save/load allows exact training resumption (tested: train 10 steps, save,
      load into fresh objects, train 10 more == 20 straight steps, bitwise in float64).
      Covered by: `tests/integration/test_resume.py`.

### 3.6 Data, training, persistence, visualisation
- [x] Dataset, TensorDataset, DataLoader with deterministic shuffling, drop_last, transforms (D22).
      Covered by: `tests/unit/test_data.py`.
- [x] MNIST loader with mirror fallback, checksums, cache and validation split (D23, D59, D67): cached
      IDX files, then a cached npz, then download IDX, then download npz; a corrupt cached file
      raises and is never silently re-downloaded. The loader never substitutes synthetic data; the
      synthetic fallback is the explicit `--synthetic` flag of the MNIST examples. Dataset
      provenance and licence (CC BY-SA 3.0, LeCun and Cortes) in README.
      Covered by: `tests/unit/test_mnist.py`, `tests/integration/test_examples.py`.
- [x] `fit`, `evaluate`, History, run records, metrics (accuracy, confusion matrix, MSE, MAE, R2)
      (D26).
      Covered by: `tests/unit/test_training.py`, `tests/unit/test_metrics.py`.
- [x] Safe `.npz` + JSON serialization for modules and optimizers; useful errors for missing,
      unexpected, shape and dtype mismatches and corrupt files (D24).
      Covered by: `tests/unit/test_serialization.py`.
- [x] DOT/SVG graph visualisation with parameter/input/intermediate/op styling, shapes, optional
      values and gradients; 3 example graphs committed as SVG (D25).
      Covered by: `tests/unit/test_viz.py`.

## 4. Demonstrations (`examples/`, each runnable as `python examples/<name>.py`)

| Example | Data | Must show | Acceptance |
|---|---|---|---|
| `linear_regression.py` | synthetic y = 3x1 - 2x2 + 0.5 + noise | raw tensor ops, MSE, manual and optimizer GD | learned params within 0.05 of truth; loss plot |
| `logistic_regression.py` | two Gaussian blobs | Linear + BCEWithLogits, accuracy | > 95% train accuracy; decision boundary plot |
| `xor.py` | 4 XOR points | hidden layer, nonlinearity; a linear model failing | 100% accuracy under the documented seed; boundary plot for both models |
| `multiclass.py` | 3-class spirals | CrossEntropy, mini-batches, confusion matrix | val accuracy reported; confusion matrix plot |
| `mnist_mlp.py` | MNIST | full pipeline, save, load, predict single images | test accuracy reported (target > 97%, not guaranteed); loss curve; run record |
| `mnist_cnn.py` | MNIST | Conv2d, MaxPool2d, Flatten | test accuracy, params, time per epoch vs MLP |

Hyperparameters are chosen on the validation split only. Each example writes its plots and its run
record to `runs/<name>/<stamp>/` (gitignored, except the final run records quoted in docs) and copies
the plots to `docs/images/` only with `--docs` (D60, D76; ISSUES I5).

## 5. Verification

- Analytical tests with hand-derived gradients (polynomials, products, nested and shared expressions,
  matmul, reductions).
- `dc.testing.gradcheck(fn, inputs, eps, atol, rtol)` with readable diagnostics (worst element index,
  analytic vs numeric, abs and rel error).
- PyTorch reference tests for every op, layer, loss, optimizer (multi-step), scheduler, full MLP and
  CNN forward/backward, and one full training step, using copied weights and identical inputs (D27).
- Hypothesis tests for broadcasting shapes and reduction axes.
- A blind suite (`tests/blind`) written by a second agent from SPEC and DESIGN_DECISIONS only.
- A mutation audit (Step 5): every backward rule is broken in a scratch copy and at least one test must
  fail; results recorded in `docs/MUTATION_AUDIT.md`.
- Memory-budget test (D28).

## 6. Benchmarks (`benchmarks/`, D30)

1. Op microbenchmarks: add, mul, broadcast add, matmul (64, 256, 1024 square; batched), sum/mean,
   relu, softmax at small and large sizes. Columns: NumPy, DiffCore no_grad, DiffCore forward with
   graph, DiffCore forward+backward, torch CPU forward, torch forward+backward.
2. Autograd overhead: graph build time, backward time and memory vs depth (chain of 10 to 10,000 ops),
   vs tensor size at fixed depth, vs branching factor.
3. Gradient accuracy: max/mean abs and rel error of DiffCore vs finite differences vs torch, per op, in
   float32 and float64.
4. Optimizer convergence: SGD, SGD+momentum, Adam, AdamW on a convex quadratic, linear regression and
   the XOR MLP from identical starts; loss curves, steps to threshold, runtime.
5. MNIST: DiffCore vs torch CPU, same MLP, same initial weights (copied), same batches order, same
   optimizer and epochs, 1 thread and default threads, N=3: time/epoch, total time, final train loss,
   test accuracy, params, peak memory.

## 7. Documentation deliverables

README.md, CLAUDE.md, AGENTS.md (identical content), LICENSE (MIT), docs/ARCHITECTURE.md,
docs/DESIGN_DECISIONS.md, docs/MATHEMATICAL_FOUNDATIONS.md (each derivation links to the source file
and function that implements it), docs/LEARNING_GUIDE.md (15-stage reading order of the real files,
worked examples with expected intermediate values, exercises, debugging walkthroughs, common
mistakes), docs/TECHNICAL_QA.md (a technical Q&A with a "Lessons learned" section),
docs/BENCHMARK_RESULTS.md, docs/MUTATION_AUDIT.md.

## 8. Out of scope

GPU/CUDA, distributed or mixed precision training, JIT or graph compilers, transformers, LLMs, full
PyTorch API compatibility, ONNX, higher-order differentiation, in-place tensor ops, dilated or grouped
convolution, BatchNorm2d, multiprocessing data loading, web dashboards, deployment infrastructure.

## 9. Definition of done

All boxes in section 3 ticked with tests; `make check`, `make ref` and `make slow` green; CI green;
every example runs from a fresh clone; benchmark report built from raw outputs; REVIEW.md findings all
FIXED, REJECTED with evidence, or DEFERRED with approval; mutation audit recorded; docs complete;
fresh-clone install in at most 5 commands.
