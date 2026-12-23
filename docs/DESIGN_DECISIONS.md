# DiffCore design decisions

Status: Phase 0 decisions D1-D31 are **binding**. An agent that believes one is wrong must stop and
report the problem with evidence instead of silently deviating. Later decisions are appended below
the Phase 0 block with an ID, date, reason and the alternatives that were rejected.

PyTorch (CPU, float64) is the semantic reference: wherever this file says "torch semantics", the
DiffCore result must match `torch` within the tolerances in D27, and a reference test must prove it.

---

## Phase 0 (approved 2026-12-19)

### Project and packaging

**D1. Name and identity.** Distribution name `diffcore`, import `import diffcore as dc`,
`from diffcore import nn, optim`. Repository `diffcore`. The project was planned under the working name
MiniTorch; it is renamed to avoid confusion with Cornell Tech's MiniTorch teaching library and the
taken PyPI name. README and repo description state: independent educational implementation, not
affiliated with PyTorch or any MiniTorch project. Licence: MIT.

**D2. Python and dependencies.** Python >= 3.11. Runtime dependency: `numpy>=2.0` only (NEP 50 scalar
promotion is relied on, see D5). Optional extras in `pyproject.toml`:
`dev` (pytest, pytest-cov, hypothesis, ruff), `ref` (torch, CPU wheel), `viz` (matplotlib),
`bench` (psutil). Graphviz is used only as the external `dot` binary if present; there is no Python
graphviz dependency. No pickle anywhere in the package.

**D3. Layout.** `src/` layout:

```text
src/diffcore/
  __init__.py        public API re-exports
  tensor.py          Tensor class, constructors, operator overloads
  autograd.py        Function, Context, backward engine, grad mode (no_grad etc.)
  _broadcast.py      unbroadcast()
  random.py          global Generator, manual_seed
  ops/               elementwise.py reduce.py linalg.py shape.py index.py activation.py conv.py
  functional.py      dc.functional (imported as F): relu, softmax, cross_entropy, conv2d, dropout, ...
  nn/                module.py (Module, Parameter, Sequential, ModuleList), layers.py, conv.py,
                     norm.py, activations.py, losses.py, init.py
  optim/             optimizer.py, sgd.py, adam.py (Adam, AdamW), lr_scheduler.py
  data/              dataset.py, dataloader.py, mnist.py, synthetic.py
  training.py        fit(), evaluate(), History, run record
  metrics.py         accuracy, confusion_matrix, mse, mae, r2
  serialization.py   save/load of state dicts (.npz + JSON metadata)
  viz.py             computational graph to DOT / SVG
  testing.py         gradcheck(), assert helpers used by tests
tests/  unit/ gradcheck/ reference/ integration/ blind/
examples/  benchmarks/  docs/  scripts/
```

Simplify only if a module ends up under ~40 lines; never add layers of abstraction.

### Tensor

**D4. Tensor storage.** `Tensor.data` is an `np.ndarray` (always an ndarray, 0-d for scalars).
Attributes: `requires_grad: bool`, `grad: np.ndarray | None`, `_ctx: Function | None` (the node that
produced it; `None` for leaves), `name: str | None` (debug/viz). Properties: `shape`, `ndim`, `dtype`,
`size`, `is_leaf` (`_ctx is None`), `T`. Methods: `numpy()` (returns a copy), `item()`, `detach()`
(shares data, no graph), `clone()` (copies data, differentiable), `retain_grad()`, `zero_()` is not
provided (no in-place ops, D13). `grad` is a NumPy array, not a Tensor: higher-order differentiation is
out of scope, and this keeps the engine simple. Document this difference from PyTorch.

**D5. Dtypes and promotion.** Supported: float32, float64, int64, int32, bool. Float data built from
Python floats or lists defaults to **float32** (torch default); `dtype=` overrides. Python ints and
int lists become int64. NumPy arrays keep their dtype (float16 is converted to float32 with a warning).
Binary ops follow NumPy 2 promotion: float32 op float64 -> float64; a Python scalar never upcasts a
tensor (NEP 50). Only floating tensors may have `requires_grad=True`; requesting it on an integer or
bool tensor raises `TypeError`. Comparison ops (`<`, `==`, ...) return bool tensors with no graph.

**D6. Constructors.** `dc.tensor(data, dtype=None, requires_grad=False)`, `dc.Tensor(...)` (same),
`dc.zeros`, `dc.ones`, `dc.full`, `dc.zeros_like`, `dc.ones_like`, `dc.arange`, `dc.eye`, `dc.rand`,
`dc.randn`, `dc.randint`, `dc.from_numpy` (shares memory, documented). Random constructors use D21.

**D7. Python protocol.** Operators: `+ - * / ** @`, unary `-`, reflected versions, comparisons.
`__array_priority__ = 1000` so `ndarray + Tensor` dispatches to `Tensor.__radd__`. `__hash__` is
identity-based (`object.__hash__`) even though `__eq__` is elementwise. `__bool__` works only for
single-element tensors (else `ValueError`, like torch). `__len__` = first dim. `__repr__` shows data,
dtype, `requires_grad` and the op name of `_ctx`.

### Graph and autograd

**D8. Graph representation: Function objects.** Each differentiable op is a subclass of
`autograd.Function` with `forward(ctx, *arrays, **params) -> ndarray` and
`backward(ctx, grad_out) -> tuple[ndarray | None, ...]` (one entry per tensor input). `Function.apply`
unwraps Tensor inputs, runs forward on arrays, and, when grad mode is on and any input requires grad,
creates a node holding: op name, parent tensors, `needs_input_grad` flags, and saved arrays
(`ctx.save_for_backward`, plus plain attributes for shapes/params). Chosen over closures because ops
get names (viz, repr, errors), saved state is explicit and can be freed, and each rule is unit-testable.
Forward and backward logic for an op live in one class, one place.

**D9. Backward engine.** `Tensor.backward(gradient=None, retain_graph=False)`:
1. A non-scalar output requires `gradient` with exactly the output's shape and a floating dtype;
   a scalar output defaults to ones. Calling on a tensor with `requires_grad=False` raises.
2. Topological order by **iterative** DFS (no recursion; graphs of depth 10^5 must work), visiting each
   node once.
3. Upstream gradients accumulate in a dict keyed by `id(tensor)`; each node's `backward` runs once with
   the total upstream gradient (so shared subgraphs are not re-traversed).
4. Returned gradients for inputs with `needs_input_grad=False` are ignored; every returned gradient is
   asserted to have its input's shape and is cast to its input's dtype.
5. Leaf tensors with `requires_grad=True` get `grad += g` (allocate on first use). Gradients
   **accumulate across backward calls** (torch semantics); `zero_grad` resets them.
6. Non-leaf tensors keep `.grad` only if `retain_grad()` was called.
7. With `retain_graph=False`, each visited node frees its saved arrays and is marked freed; a second
   backward through a freed node raises `RuntimeError` with a message naming `retain_graph=True`.
   Parent links and op names stay so the graph can still be visualised (D25).

**D10. Unbroadcasting.** `_broadcast.unbroadcast(grad, shape)`: sum over leading axes that broadcasting
added, then sum with `keepdims=True` over axes where `shape[i] == 1` and `grad.shape[i] != 1`; assert
the result's shape equals `shape`. Every op whose forward broadcasts (all binary elementwise ops,
`where`, matmul batch dims, `maximum/minimum`) must route each input gradient through it. Never rely on
NumPy happening to produce the right shape.

**D11. Grad mode.** A thread-local flag in `autograd`. `dc.no_grad()` (context manager and decorator),
`dc.enable_grad()`, `dc.set_grad_enabled(bool)`, `dc.is_grad_enabled()`. With grad disabled,
`Function.apply` builds no node and outputs have `requires_grad=False`. `Module.eval()` does **not**
disable grad (torch semantics); docs explain the difference.

**D12. Ops and gradient conventions.** Required differentiable ops:
add, sub, mul, div, neg, pow (tensor ** scalar, scalar ** tensor, tensor ** tensor; the exponent
gradient uses `log(base)` and is only meaningful for base > 0), exp, log, sqrt, abs, clip/clamp,
maximum, minimum, where (grad to the two value branches), sum, mean, max, min (both with optional axis,
keepdims), var, std (`correction=1` default, torch semantics), logsumexp, matmul (1-D, 2-D and batched
with broadcast batch dims; 1-D operands promoted and squeezed like NumPy), dot, transpose (axes)/`.T`/
swapaxes, reshape/view, flatten(start_dim, end_dim), squeeze, unsqueeze, expand/broadcast_to,
concatenate/cat, stack, split, getitem (basic and advanced indexing; backward via `np.add.at` so
repeated indices accumulate), relu, leaky_relu, sigmoid, tanh, softmax, log_softmax, dropout, conv2d,
max_pool2d, avg_pool2d.
Conventions at non-differentiable points, all matching torch and documented in a table:
relu'(0)=0, abs'(0)=0, leaky_relu'(0)=slope, clip with scalar bounds passes gradient 1 on the
open interval (min, max) and 0 at the bounds and outside, while tensor bounds split the gradient
0.5/0.5 at a tie (corrected by D57; the original "closed interval" wording did not match torch),
max/min **reductions** split the gradient evenly among tied maxima (torch `amax`),
`maximum/minimum` of two tensors split ties 0.5/0.5 (torch), max_pool2d sends the gradient to one
argmax per window. sqrt(0) gives an infinite gradient and log(x<=0) gives -inf/nan:
reported, not clipped. Any op without a backward rule raises `NotImplementedError` if a gradient is
requested through it. No claim of support for arbitrary NumPy functions.

**D13. No in-place ops.** No `add_`, `+=` on tensors that require grad raises, and the docs say so.
Optimizers update `param.data` in place outside the graph, under `no_grad`.

**D14. Numerical stability.** Fused, stable ops instead of compositions:
`logsumexp` (subtract max per axis; all -inf rows give -inf, not nan), `softmax` and `log_softmax`
(max subtraction; backward `s * (g - sum(g*s))` and `g - softmax * sum(g)` respectively, i.e. the full
Jacobian-vector product, never an elementwise derivative), `sigmoid` (piecewise:
`1/(1+exp(-x))` for x >= 0, `exp(x)/(1+exp(x))` for x < 0), `binary_cross_entropy_with_logits`
(`max(x,0) - x*y + log1p(exp(-|x|))`), `cross_entropy` (fused log_softmax + NLL; gradient
`(softmax - onehot) / N` for mean reduction). `binary_cross_entropy` on probabilities clamps each log
term at -100 (torch semantics, documented). `var` uses the two-pass formula (subtract mean first).
No other silent clipping; no global epsilon added to logs.

### Neural network layer

**D15. Module system.** `nn.Module` with `__setattr__` that registers `Parameter` values in
`_parameters`, `Module` values in `_modules`, and `register_buffer(name, ndarray)` for non-trainable
state (BatchNorm running stats), all ordered dicts. Plain Tensors assigned as attributes are **not**
registered. API: `forward`, `__call__`, `parameters()` (recursive, de-duplicated by identity so shared
parameters appear once), `named_parameters()` (dotted names), `buffers()`, `named_buffers()`,
`children()`, `modules()`, `train(mode=True)`, `eval()`, `training`, `zero_grad()`, `state_dict()`
(parameters + buffers as NumPy copies, dotted names), `load_state_dict(state, strict=True)`,
`num_parameters()`, `__repr__` tree. Containers: `Sequential` (also indexable, `len`), `ModuleList`.
`Parameter` is a `Tensor` subclass that always requires grad and is a leaf.

**D16. Layers.** `Linear(in, out, bias=True)` with weight shape `(out, in)` and torch's default init
(weight and bias ~ U(-1/sqrt(in), 1/sqrt(in))). `Dropout(p)` inverted dropout (scale 1/(1-p) at
train time, identity in eval; p=0 and p=1 handled). `BatchNorm1d(C, eps=1e-5, momentum=0.1,
affine=True, track_running_stats=True)` for (N, C) input: training normalises with the biased batch
variance and updates running_var with the unbiased one (torch); eval uses running stats; built from
differentiable primitives. `LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)` over the
trailing dims. `Conv2d(in, out, kernel_size, stride=1, padding=0, bias=True)` NCHW, weight
`(out, in, kh, kw)`, torch default init; dilation and groups are not supported and raise if passed.
`MaxPool2d(kernel_size, stride=None, padding=0)`, `AvgPool2d(kernel_size, stride=None, padding=0)`
(count_include_pad=True, torch default). `Flatten(start_dim=1)`. Activation modules: ReLU, LeakyReLU,
Sigmoid, Tanh, Softmax(dim), LogSoftmax(dim). Every layer is also available in `functional`.

**D17. Convolution implementation.** `conv2d` is one fused `Function`: pad, build the im2col view with
`np.lib.stride_tricks.sliding_window_view`, contract with `np.tensordot`/`einsum`. Backward: weight
gradient by contraction with the saved columns; input gradient by col2im implemented as a loop over the
kh*kw kernel offsets, each iteration a vectorised strided add over the whole batch (no per-pixel Python
loops). Pooling follows the same pattern. Memory note in docs: im2col expands input by kh*kw.

**D18. Initialisation.** `nn.init`: `uniform_`, `normal_`, `constant_`, `zeros_`, `ones_`,
`xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_` (mode fan_in/fan_out,
nonlinearity relu/leaky_relu/linear/tanh/sigmoid), `calculate_gain`. All operate on `param.data` under
no_grad and draw from D21's generator. Formulas match torch's documentation exactly.

**D19. Losses.** `MSELoss`, `L1Loss` (gradient 0 at zero error, torch), `BCELoss` (probabilities),
`BCEWithLogitsLoss` (optional `pos_weight`), `CrossEntropyLoss` (logits `(N, C)`; targets either int
class indices `(N,)` or float probabilities `(N, C)`, e.g. one-hot; optional `weight`, no
`ignore_index`, no label smoothing), `NLLLoss`. Reductions `'mean' | 'sum' | 'none'`. Shape and dtype
mismatches raise `ValueError` with both shapes in the message; targets out of range raise.

### Optimisation

**D20. Optimizers (torch semantics, exact equations in docstrings).** Base `Optimizer(params, defaults)`
with `param_groups` (list of dicts) so schedulers can change `lr`; `zero_grad(set_to_none=True)`;
`step()`; `state_dict()` / `load_state_dict()` (state keyed by parameter index, arrays only).
Parameters whose `grad is None` are skipped.
- `SGD(lr, momentum=0, dampening=0, weight_decay=0, nesterov=False)`:
  `g = g + wd*p`; if momentum: `buf = g` on the first step else `buf = mu*buf + (1-dampening)*g`;
  `g = g + mu*buf` if nesterov else `buf`; `p -= lr*g`.
- `Adam(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)`: L2 style, `g = g + wd*p`;
  `m = b1*m + (1-b1)*g`; `v = b2*v + (1-b2)*g*g`; `m_hat = m/(1-b1^t)`; `v_hat = v/(1-b2^t)`;
  `p -= lr*m_hat/(sqrt(v_hat)+eps)`.
- `AdamW(lr=1e-3, betas, eps, weight_decay=1e-2)`: decoupled, `p *= (1 - lr*wd)` first, then the Adam
  update without L2. The docs explain why Adam(weight_decay) != AdamW.
- `lr_scheduler`: `StepLR(step_size, gamma)`, `ExponentialLR(gamma)`, `CosineAnnealingLR(T_max,
  eta_min=0)` (closed form), each with `step()`, `get_last_lr()`, `state_dict()`.

**D21. Randomness.** `diffcore.random` holds one module-level `np.random.Generator` (PCG64).
`dc.manual_seed(seed)` reseeds it. Every random draw in the package (init, rand/randn, dropout masks,
DataLoader shuffling unless given its own seed, synthetic data) uses it or an explicitly passed
`np.random.Generator`. Never `np.random.seed` or the legacy global state. Note: DiffCore cannot
reproduce torch's random streams; reference tests copy weights and inputs, never seeds.

### Data, training, persistence

**D22. Data.** `Dataset` (abstract `__len__`, `__getitem__`), `TensorDataset(*arrays_or_tensors)`
(equal first dims checked), `DataLoader(dataset, batch_size=1, shuffle=False, drop_last=False,
seed=None, transform=None)`. Fast path: for `TensorDataset`, batches index the arrays with the batch's
index vector (no per-sample Python loop). Shuffling: one `Generator(seed)` per loader, a fresh
permutation per epoch, so epoch k is deterministic for a given seed. Yields `(Tensor x, Tensor y)`;
floating arrays keep their dtype, integer arrays become int64, bool stays bool (corrected by D58; the
original "float features as float32" wording is superseded). No multiprocessing.

**D23. MNIST.** `dc.data.load_mnist(root=None, split='train'|'test', normalize=True, flatten=True,
download=True)`; cache dir `$DIFFCORE_DATA` or `~/.cache/diffcore/mnist`. Primary source the four IDX
gzip files at `https://ossci-datasets.s3.amazonaws.com/mnist/`; fallback
`https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz` (loaded with
`allow_pickle=False`). Pinned SHA-256 for every file, verified after download and on load; the
agent computes them from a real download and cross-checks MD5s against the list in torchvision's
`mnist.py` source, recording both in the code. Download to a temp file and rename atomically; never
commit data. Normalisation constants (mean 0.1307, std 0.3081) are applied after scaling to [0,1].
Validation: the last 5,000 training images (fixed) form the validation split used for every
hyperparameter choice; the test set is evaluated once per reported run. `synthetic.py` provides
deterministic small datasets (regression, blobs, XOR, spirals, fake 28x28 digits) for CI and offline
tests.

**D24. Serialization.** `dc.save(state_dict, path)` writes `.npz` (uncompressed) with one array per
dotted name plus a `__diffcore_meta__` entry: a uint8 array holding UTF-8 JSON
`{format_version: 1, diffcore_version, dtypes, shapes, kind: "module"|"optimizer"}`. `dc.load(path)`
uses `np.load(allow_pickle=False)` and validates the metadata. Convenience `Module.save(path)` /
`Module.load(path, strict=True)`. `load_state_dict` reports all missing keys, unexpected keys, shape
mismatches and dtype mismatches in one error. Optimizer state is saved the same way (step counts as
int64 arrays). `FORMAT_VERSION` is a constant bumped whenever the layout changes.

**D25. Graph visualisation.** `dc.viz.to_dot(tensor, show_data=False, show_grad=True, max_elems=6)`
returns a DOT string built in pure Python: parameter leaves, input leaves, intermediate tensors and op
nodes styled differently; labels carry name, shape, dtype, optional small values and gradients.
`dc.viz.render(tensor, path, format='svg')` calls the `dot` binary if found, else writes `.dot` and
raises a clear error naming the install command. Works after `backward()` because parent links survive
graph freeing (D9).

**D26. Training utilities.** `training.fit(model, train_loader, loss_fn, optimizer, epochs,
val_loader=None, metrics=(), scheduler=None, log_every=None) -> History` and
`training.evaluate(model, loader, loss_fn, metrics)`. `fit` switches train/eval modes, uses `no_grad`
for validation, records per-epoch loss, metrics and wall time, and prints one line per epoch.
`training.run_record(...)` writes JSON with hyperparameters, seed, `repr(model)`, parameter count,
init scheme, Python/NumPy/DiffCore versions, platform, CPU model and BLAS info. Users can always write
the raw loop instead; examples show both.

### Verification and benchmarks

**D27. Tolerances.** gradcheck in float64, central differences, eps=1e-6, pass if
`|a - n| <= atol + rtol*|n|` with atol=1e-6, rtol=1e-4 elementwise; report max abs and max rel error.
Torch reference tests: float64 `rtol=1e-10, atol=1e-12` for forward values and gradients of single ops
(looser, `rtol=1e-7`, for fused multi-step ops and optimizer trajectories of 20 steps); float32
`rtol=1e-5, atol=1e-6`. Any loosening needs a comment explaining why.

**D28. Test layout and markers.** `tests/unit` (no torch), `tests/gradcheck` (no torch),
`tests/integration` (small deterministic training, no torch, no network), `tests/reference` and
`tests/blind` (use `pytest.importorskip("torch")`, marker `reference`), marker `slow` for anything over
~10 s, marker `network` for real downloads. `make check` = ruff check + ruff format --check +
`pytest -m "not reference and not slow and not network"`; `make ref`; `make slow`; `make all-tests`.
Hypothesis drives broadcasting and shape tests with bounded sizes. A **memory-budget test** trains 200
steps and asserts (a) no previous iteration's loss graph is reachable (weakref is dead) and (b)
tracemalloc peak after step 200 is within 10% of after step 20.

**D29. CI.** GitHub Actions: job `core` on Python 3.11 and 3.12 runs `make check` without torch;
job `reference` installs the CPU torch wheel from `https://download.pytorch.org/whl/cpu` and runs
`make ref`. No dataset download in CI.

**D30. Benchmarks.** Scripts in `benchmarks/`, each writing raw JSON to
`benchmarks/results/<UTC timestamp>/` with the environment block (CPU, OS, Python, NumPy, torch, BLAS
from `np.show_config(mode='dicts')`, thread settings). Threads pinned with `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `torch.set_num_threads`, run once at 1 thread and once at
the machine default. Microbenchmarks: 5 warm-up runs, then `timeit` repeats, median and IQR reported.
Training comparisons: N=3 runs. Memory: tracemalloc peak for DiffCore, RSS via psutil for both.
`BENCHMARK_RESULTS.md` quotes only numbers present in committed raw output files.

**D31. Attribution and originality.** Code is written for this project, not copied. Influences are
credited in this file's Acknowledgements section: PyTorch (API and semantics), DeZero (Function object
design), micrograd (topological sort idea), CMU 10-414 Needle (module design), NumPy broadcasting docs.

---

## Later decisions

(Append as D32, D33, ... with date, reason and rejected alternatives.)

**D32. CI Python matrix (2026-12-19, step 1).** Both CI jobs (`core`, `reference`) run on Python 3.11
and 3.14. This replaces D29's 3.12. 3.11 is the floor from D2. 3.14 is the version of the local
development venv (`.venv/bin/python --version` gives 3.14.4), so CI covers exactly the interpreter that
local `make check` / `make ref` runs. CPU torch wheels exist for 3.14 (2.16.0+cpu is installed locally).
Rejected: 3.11 + 3.12 as in D29, which would leave the interpreter actually used untested in CI.

**D33. `load_mnist` argument order and splits (2026-12-19, approved by Jainam).** The signature is
`load_mnist(split='train', root=None, normalize=True, flatten=True, download=True)`. `split` comes
first so the SPEC §2 call `load_mnist("train")` works. As written in D23, `"train"` would have been
taken as `root`. `split` accepts `'train' | 'val' | 'test'`. `'val'` is the fixed last 5,000 training
images from D23, and `'train'` then returns the first 55,000, so validation data never leaks into
training. Rejected: keeping D23's order and changing the SPEC example; making every argument
keyword-only.

**D34. `argmax` / `argmin` (2026-12-19, approved by Jainam).** SPEC §2 uses `.argmax(axis=1)`, but no
Phase 0 decision lists it. Added as `Tensor.argmax/argmin(axis=None, keepdims=False)` and
`dc.argmax/argmin`. They are non-differentiable, return int64 and record no graph, like comparisons
(D7), with torch's first-occurrence semantics. Rejected: removing them from the SPEC example.

**D35. Argument naming and axis semantics (2026-12-19).**
- Axis arguments are `axis` / `keepdims` (NumPy, as D12 words it) in `dc.*`, Tensor methods and
  `functional`, including `F.softmax(x, axis=-1)`.
- `dim` appears only where a D-entry names it: `nn.Softmax(dim)`, `nn.LogSoftmax(dim)` and
  `flatten(start_dim, end_dim)`.
- `transpose(*axes)` follows NumPy and permutes all axes, which is `torch.permute`. Torch's two-axis
  transpose is `swapaxes`. `.T` reverses all axes, as in NumPy.
- `view` is an alias of `reshape`, with no contiguity requirement.
- `reshape`, `view`, `expand` and the shape constructors accept both `f(2, 3)` and `f((2, 3))`.

Rejected: torch's `dim`/`keepdim`, because it would contradict D12's wording and mix two conventions in
one API.

**D36. dtype aliases (2026-12-19).** `dc.float32`, `dc.float64`, `dc.int32`, `dc.int64` and `dc.bool`
are `np.dtype` objects. Every `dtype=` argument also accepts NumPy types and strings. `Tensor.dtype`
returns an `np.dtype`. Rejected: a custom dtype class, which would add a layer with no benefit.

**D37. Graph node and op-application details (2026-12-19).**
- *Node identity.* `Function` subclasses `Context`. The `Function` instance created by `apply` is both
  the `ctx` passed to `forward`/`backward` and the graph node stored in `_ctx`. This refines D8 without
  changing it.
- *Operands.* Python and NumPy scalars reach `forward` unchanged. Converting them to 0-d arrays would
  make them strongly typed and break D5's NEP 50 rule (`float32 * 2.0` stays float32). ndarray operands
  are wrapped as constant tensors. Gradients for non-Tensor operands are never computed.
- *When a node is built.* Only if grad mode is on, some input requires grad, and the output is floating.
  So integer and bool results never require grad.
- *`Tensor.__slots__`.* Tensor uses `__slots__` (including `__weakref__`) for lower per-tensor
  overhead in deep graphs. Arbitrary attributes cannot be set; `name` exists for debugging.
- *Backward engine.*
  - An implicit upstream gradient of ones is allowed for any one-element output, as in torch's numel
    check.
  - Per D9.7, a second backward through a freed node always raises, even for ops that saved nothing.
    Torch only raises when saved tensors are accessed, so DiffCore is stricter there.
- *`retain_grad`.* On a leaf it is a no-op. On a tensor without `requires_grad` it raises (torch).

**D38. Augmented assignment (2026-12-19, refines D13).** `+=, -=, *=, /=, **=, @=` on a tensor that
requires grad (leaf or not) raise `RuntimeError`. On other tensors they rebind the name to a new,
out-of-place result, so other references to the old tensor are unchanged. This differs from torch,
which mutates in place. Rejected: raising for every tensor, which is needlessly hostile for plain data
tensors; mutating `.data` in place, which D13 forbids.

**D39. dtype validation and randomness defaults (2026-12-19).**
- Supported dtypes are canonicalised by kind and size, so `np.longlong` becomes int64.
- float16 input converts to float32 with a `UserWarning`. Requesting `dtype=float16` raises.
- Every other dtype raises `TypeError` naming the supported set: uint8, int8, int16, unsigned ints,
  complex, string and object.
- `dc.tensor(t)` for a Tensor `t` copies its data into a new leaf with no graph.
- Until `manual_seed` is called, the global generator (D21) is seeded from OS entropy, as in NumPy.
  `manual_seed` resets its state in place, so references from `dc.random.get_generator()` stay valid.
- Rejected: silently converting uint8 or int16 to int64, since D5 lists the supported dtypes. Data
  loaders convert explicitly.

**D40. gradcheck design and op conventions found in step 1 (2026-12-19).**
- *gradcheck.* `dc.testing.gradcheck` builds the **full** Jacobian: one backward per output element
  with `retain_graph=True`, against central differences. It is not a random projection, so it
  pinpoints the failing input element and output element. It returns a truthy `GradcheckResult`
  (max abs and rel error, worst entry) and raises `GradcheckError` on failure. Inputs that require
  grad must be float64.
- *Tolerances.* The D27 constants live in `diffcore.testing` as `FLOAT64_TOL`, `FLOAT64_FUSED_TOL`
  and `FLOAT32_TOL`.
- *`pow`.* Matches torch's masks: the base gradient is 0 where the exponent is 0, and the exponent
  gradient is 0 where `base == 0 and exponent >= 0`. Elsewhere `log(base)` yields nan or -inf as D12
  says.
- *`relu`.* Propagates nan forward. Backward passes `g` unless `relu(x) <= 0`, as in torch's
  `threshold_backward`. So `relu'(0) = 0` and nan inputs pass gradient through.
- *Verification.* All three conventions are covered by torch reference tests.

**D41. Tooling adjustments (2026-12-19).**
- `.gitignore`'s `data/` and `runs/` became `/data/` and `/runs/`. The unanchored `data/` also matched
  `src/diffcore/data/`, which would have left the data package out of git.
- Ruff excludes `*.md`, because ruff 0.17 reformats Python blocks inside Markdown, including SPEC.md.
- Ruff allows long lines in `tests/unit/test_api_surface.py` only, so the frozen signature table keeps
  one entry per line.
- pytest runs with `--import-mode=importlib`. Test folders have no `__init__.py`, and shared reference
  helpers are fixtures in `tests/reference/conftest.py`.
- Contract stubs raise `NotImplementedError("<name>: implemented in step 2/3")` inline rather than
  through a helper. This keeps them greppable and avoids adding a module.

### Step 2 integration (round 1, approved by Jainam 2026-12-19)

**D42. `Function.backward` arity (2026-12-19).** `backward(ctx, grad_out)` returns a tuple with one
slot per **positional** input of `forward`, in order, and `None` in the slot of every non-Tensor input
(Python or NumPy scalars, `None`). The engine checks the tuple length and ignores the slots of inputs
that need no gradient. Keyword parameters (`**params`) never get a slot. Reason: makes D8's "one entry
per tensor input" precise for ops that mix tensors and scalars (`pow`, `clip`, `maximum(x, 1.0)`).
Rejected: one slot per Tensor input only, which shifts positions whenever a scalar operand moves.

**D43. `dot` and `split` (2026-12-19).** `dot` accepts exactly two 1-D tensors of equal length
(`torch.dot`); anything else raises `ValueError`. `split(x, size_or_sections, axis)`: an int is the
chunk size, so the last chunk may be smaller; a list gives the section sizes and must sum to the axis
length (`ValueError` otherwise), as in `torch.split`. Rejected: NumPy's `np.dot` (matmul-like for N-D)
and `np.split` (an int means the number of equal sections, a list means split indices).

**D44. `binary_cross_entropy` input gradient (2026-12-19).** `grad * (x - y) / max(x * (1 - x), eps)`
with `eps = float32(1e-12)` (= 9.99999996e-13) in every dtype, exactly as torch, so float64 gradients
at `x` in {0, 1} match torch bit for bit. Together with D14's -100 clamp on each log term this is the
only epsilon in the losses. Rejected: a float64 `1e-12` (differs from torch by a relative 4e-9).

**D45. MSE/L1 shape mismatch (2026-12-19).** `mse_loss` / `l1_loss` (and their modules) raise
`ValueError` naming both shapes when input and target shapes differ. This is a deliberate difference
from torch, which broadcasts with a warning: broadcasting a `(N,)` target against an `(N, 1)` output is
a classic silent bug. Rejected: torch's broadcast-with-warning.

**D46. Module and optimizer state details (2026-12-19).**
- `Module.zero_grad()` and `Optimizer.zero_grad()` (default `set_to_none=True`) set gradients to
  `None` (torch default).
- `state_dict()` lists a parameter shared between submodules under every dotted name that reaches it
  (torch); `parameters()` and `num_parameters()` count it once (D15).
- Optimizers accept either an iterable of parameters or a list of param-group dicts
  (`{"params": ..., "lr": ...}`); keys missing from a group take the constructor defaults (torch).
- `load_state_dict(state, strict=True)` returns `(missing_keys, unexpected_keys)` (two lists, as
  torch's named tuple). After a successful strict load both are empty; with `strict=False` they list
  the tolerated key mismatches.

Rejected: returning `None` (the caller of a non-strict load could not see what was skipped).

**D47. DataLoader transform (2026-12-19).** `transform` runs once per batch on the feature array
(the first field, after the D58 dtype rules); the targets and any further fields are never
transformed. It may return an ndarray or a Tensor. Rejected: per-sample transforms (a Python loop per
sample, against D22's fast path).

**D48. Lane A's step-2 op conventions (2026-12-19; reference: torch 2.16 CPU).** Recorded as
drafted by lane A, with the clip line replaced by D57. Full tables with tests: `docs/OPS.md`.

Shape and indexing
- squeeze(axis) ignores listed axes whose size is not 1, as torch does.
- broadcast_to/expand returns a read-only view and does not accept -1.
- Basic indexing returns a view of the input.
- cat raises on an empty list or 0-d inputs. stack raises on unequal shapes. A list of split sizes
  must sum to the axis length.

Reductions
- max/min: a nan in a slice gives that whole slice a nan gradient.
- std: gradient 0 where std is 0.
- logsumexp: an all -inf slice gives -inf with a nan gradient.
- argmax/argmin: nan counts as the extreme value.

Elementwise
- abs: gradient 0 at nan.
- maximum/minimum: nan passes the full gradient to both sides.
- where: the condition must be bool (TypeError).
- clip: both bounds None raises ValueError. Gradient at the exact bounds: see D57.
- dot: only equal-length 1-D tensors (ValueError otherwise); mixed float types follow NumPy.

Losses
- Integer targets for mse/l1/bce and float targets for nll raise ValueError. float32 mixed with
  float64 follows NumPy, as torch also accepts.
- Class targets out of range raise IndexError.
- weight or pos_weight that requires grad raises NotImplementedError (torch raises too).
- cross_entropy and nll_loss accept only (N, C) input.
- For probability targets, a 'mean' reduction divides by N; for index targets it divides by
  sum(weight[target]).
- The BCE gradient floor is float32(1e-12).
- Dropout returns x itself in eval mode or when p = 0, and zeros when p = 1.

Stability script
- scripts/ops_stability.py doesn't import torch (hard rule 3); torch agreement is checked by
  reference tests.

Rejected: NumPy's squeeze semantics; making pos_weight differentiable.

**D49. `load_state_dict` errors (2026-12-19, lane B).** load_state_dict raises RuntimeError and
reports every problem in one message. With strict=False only key mismatches are tolerated. It never
casts dtypes.

**D50. Shared parameters in `state_dict` (2026-12-19, lane B).** state_dict lists a shared parameter
under every path, as torch does. parameters() returns it once.

**D51. DataLoader casting (2026-12-19, lane B). SUPERSEDED by D58.** The DataLoader casts floating
data to float32 and integers to int64, following D22 literally. Kept for the record only; D58 is the
rule.

**D52. Loss weights are plain attributes (2026-12-19, lane B).** Loss weight and pos_weight are plain
attributes, so they are not in state_dict (torch registers them as buffers). Deliberate difference,
documented.

**D53. Optimizer state keys (2026-12-19, lane B).** Optimizer.state is keyed by parameter index, not
by parameter object.

**D54. Optimizer checkpoint layout (2026-12-19, lane B).** Optimizer checkpoint files store dotted
names state.<i>.<name> and param_groups.<j>.<key>, and dc.load rebuilds the nested dict.

**D55. `r2` of a constant target (2026-12-19, lane B).** metrics.r2 returns nan when the target is
constant.

**D56. `evaluate` and train/eval mode (2026-12-19, lane B).** evaluate restores the model's previous
train/eval mode.

**D57. clip at the exact bounds (2026-12-19).** clip/clamp gradients match torch 2.16, which is what
D12 intended; D12's "closed interval" sentence is corrected.
- Scalar bounds: gradient 1 strictly inside `(min, max)`, **0 at `x == min` and `x == max`**, 0
  outside and 0 at nan. With `min >= max` every gradient is 0.
- Tensor (or ndarray) bounds, both given: a fused op whose masks were fitted to torch on the full grid
  `x, min, max` in {0, 0.5, 1, nan} and match it exactly. A value on a bound splits the gradient
  **0.5/0.5** with that bound (unless `min == max`, when all of it goes to `x`); below `min` it goes
  to `min`, above `max` to `max`; with `min > max` it all goes to `max`; nan in `x` gives `x` the full
  gradient and the bounds none. Bounds broadcast (D10) and get their own gradients.
- One tensor bound: exactly `maximum(x, min)` / `minimum(x, max)` (torch's gradients coincide).
- A scalar bound mixed with a tensor bound raises `TypeError`, as torch does.
- Before this decision, tensor bounds were not handled at all (the forward silently produced an
  object array); that is fixed and covered by unit, gradcheck and reference tests.

Rejected: keeping the closed interval (contradicts torch, the semantic reference); composing
`minimum(maximum(x, min), max)` for two tensor bounds (differs from torch at nan and at `min == max`).

**D58. DataLoader dtypes (2026-12-19, supersedes D51, corrects D22).** Batches keep each floating
array's dtype: float32 stays float32 and float64 stays float64 (float16, which Tensors cannot hold, is
converted explicitly to float32, per D39). Integer arrays of any width (including uint8) become int64.
bool stays bool. The same rules apply on the TensorDataset fast path and the per-sample path, and to
the feature batch before `transform` (D47). Reason: a float64 pipeline (gradcheck-style experiments,
the bitwise resume test) must not be silently downcast. Rejected: D22's cast of every float to float32.

### Step 3 integration (round 2, approved by Jainam 2026-12-20)

**D59. MNIST loader (2026-12-20, refines D23).** `$DIFFCORE_DATA` is the directory that holds the files
directly. Source order: cached IDX files, then a cached npz, then download IDX, then download npz. A
corrupt cached file raises an error and is never silently re-downloaded. There is no silent synthetic
substitute: the synthetic fallback is an explicit `--synthetic` flag in the MNIST examples. SPEC 3.6's
wording is updated to say this.
- *Code.* A cached file that fails its SHA-256 raises `ValueError` ("delete it to download it again")
  before any download starts. This includes a single cached IDX file whose partner is missing: it is
  verified first instead of falling through to the npz mirror.

**D60. Examples (2026-12-20).** Outputs go to `runs/<name>/<UTC stamp>/`; matplotlib is optional. Only
the MNIST examples touch test, once per run. `mnist_mlp` gets `--sweep` and `--skip-test`, and the
chosen hyperparameters point at their sweep record: `docs/results/sweeps/mnist_mlp_20261223T070637Z.json`
(a re-run; the 2026-12-19 record was lost) and `docs/results/sweeps/mnist_cnn_20261219T200529Z.json`.
- *Code.* Both MNIST examples share `--epochs`, `--lr`, `--limit N` (train on the first N training
  images), `--sweep` (validation split only) and `--skip-test`. Every run writes its plots into its
  run directory; `docs/images/` changes only with `--docs` (D76). `mnist_cnn` also gets the
  save, reload and identical-predictions check of `mnist_mlp`, and both save the logits they
  compared (`logits.npy`) so a fresh process can repeat the check.

**D61. Benchmarks (2026-12-20, refines D30).** `--threads both` reruns the script in subprocesses,
re-executing when the environment does not match. Quick results go to `<stamp>-quick/` so they cannot
be mistaken for results. `mnist_compare` runs each (framework, run) in its own subprocess and records a
SHA-256 of the batch order and initial weights. The finite-difference reference in `grad_accuracy` is
always float64. The network test is marked `network` only. `benchmarks/results/*-quick/` is
gitignored.

**D62. Conv and pool conventions (2026-12-20, refines D12, D16, D17).** torch's measured max-pool argmax
rules (on a tie the first max; with NaNs the last NaN; an all -inf window picks its first real
element); pool padding above `kernel // 2` raises `ValueError`; 4-D floating input only (no unbatched
input, `ceil_mode`, `return_indices`, `divisor_override` or `'same'` padding); `ValueError`/`TypeError`
where torch raises `RuntimeError`; modules store their arguments as `(h, w)` pairs.

**D63. BatchNorm1d (2026-12-20, refines D16).** BatchNorm1d registers a `num_batches_tracked` buffer
(int64, 0-d) so its state_dict matches torch's and loads a torch BatchNorm1d. `momentum=None` raises
`TypeError`; `(N, C)` input only; training with N=1 raises `ValueError`. CHANGE: with
`track_running_stats=False`, eval mode uses batch statistics exactly as torch does (it must not raise).
`Module.state_dict` lists all parameters then all buffers, unlike torch's module-by-module order;
loading is by name, so this is documented, not changed.

**D64. Viz (2026-12-20, refines D25).** Drawn in the forward direction with four node kinds; a
"grad sums N paths" mark where gradient paths merge; constants appear as "input (no grad)"; Python
scalar operands are not drawn; output is deterministic; without `dot`, `render` writes a `.dot` file
next to the target and raises an error naming the install command.

**D65. float32 tolerance for sums; one looser float32 test (2026-12-20, generalised 2026-12-22).**
A float32 value that is a sum of mixed-sign terms changes by up to a few ulps of `sum(|terms|)`
when the summation order changes (NumPy vs torch, AVX2 vs AVX-512, one BLAS kernel vs another).
When the terms cancel, that can exceed D27's per-entry allowance `1e-6 + 1e-5*|expected|`, even
though both frameworks are within a fraction of an ulp of `sum(|terms|)` of the exact value. CI
hit this in a conv2d bias gradient. So every float32 reference comparison of such a value uses
`atol = max(1e-6, 1e-5 * max|expected|)` (finite entries) with `rtol = 1e-5`. This is a tolerance
heuristic, not an error bound: the largest output stands in for `sum(|terms|)`, and when the terms
cancel in every entry it can be far smaller than the summands. That is one helper,
`reduction_tol` in `tests/reference/conftest.py`, reached through `compare(..., reduced=...)` or the
`reduction_tol` fixture. It covers the values and gradients of conv2d, linear and matmul; dot, sum
and mean values; var and std gradients; avg_pool2d and overlapping max_pool2d input gradients;
softmax and log_softmax input gradients; and every batch_norm and layer_norm value, gradient and
running statistic. float64 keeps D27 exactly. Elementwise ops keep `FLOAT32_TOL`, though their
broadcast gradients are sums (of at most 24 terms in the reference tests). The 12-layer CNN test
(`tests/reference/test_cnn_reference.py`) keeps its own `rtol=1e-4, atol=1e-5`, explained in that
test: gradients whose exact value is 0 have no scale to be relative to.

**D66. Conv2d dilation and groups (2026-12-20, refines D16).** `nn.Conv2d` keeps `dilation=1` and
`groups=1` parameters and raises `ValueError` for any other value; `F.conv2d` has no such parameters
(passing them is a `TypeError`).

**D67. MNIST validation split (2026-12-20, refines D33).** `load_mnist`: val is always the last 5,000
rows of the train file and train the rest; a train file with 5,000 rows or fewer raises `ValueError`.
Blind tests cannot drive parsing because checksums are pinned with no public override; parsing is
covered by `tests/unit/test_mnist.py`.

### Step 5, lane A (library fixes from Jainam's hands-on test, 2026-12-23)

**D68. Class-target messages (2026-12-23, refines D19, D48; I10).** `cross_entropy` and `nll_loss` (and
their modules) answer any target whose dtype or shape is wrong with one message that names both valid
forms: "class-index targets must be an integer tensor of shape (N,) (got float32); for probability
targets pass shape (N, C)", followed by both shapes (D19). Before, float class indices were told that the
input and target shapes "must be equal". Int and bool one-hot targets are told to pass a floating
tensor. `nll_loss` has no probability form, so its message sends probabilities to `cross_entropy`.
`binary_cross_entropy` on values outside [0, 1] names `binary_cross_entropy_with_logits`. The exception
types are unchanged, and input that is not `(N, C)` is still reported first. The messages of the other
losses were checked and are kept. Rejected: casting whole-number float targets to int, a silent
conversion that torch does not do either.

**D69. Shape errors of matmul, dot and Linear (2026-12-23, refines D12, D16; I9).** `matmul` checks shapes
before NumPy runs and raises `ValueError` "matmul: shapes (2, 3) and (4, 5) are incompatible: inner
dimensions 3 and 4 differ"; the reason can also be batch dimensions that do not broadcast, or a 0-d
operand. It accepts exactly what `np.matmul` accepts (tested over all shapes up to 3-D with sizes 0-3).
`dot` uses the same wording. `nn.Linear` compares the input's last dimension with `in_features` and names
itself with its sizes, so the failing layer of a model can be found; replacing `layer.weight` by one of
another width therefore needs `in_features` updated too. `F.linear` names the weight as passed, not
transposed. `conv2d` already checked channels and is unchanged. Rejected: catching and rewording NumPy's
exception, which depends on its text.

**D70. `dim=` is answered with `axis=` (2026-12-23, refines D35; I12).** Every public function and method
with an `axis` parameter raises `TypeError("<name>() takes axis=, not dim= (DiffCore follows NumPy
naming)")` when called with `dim=`. One decorator, `tensor._axis_not_dim`, does it; signatures are
unchanged, and a test finds the functions by introspection. `nn.Softmax(dim)` and `nn.LogSoftmax(dim)`
keep `dim` (D35). Rejected: accepting `dim=` as an alias, which D35 already rejected.

**D71. No decision IDs in runtime strings (2026-12-23; I11).** Error messages, warnings and printed text in
`src/` never cite an entry of this file; docstrings and comments may. A test parses every module and
fails on any other string that holds one.

**D72. Printed precision in `fit` (2026-12-23, refines D26; I6).** Losses print with 4 significant digits
and metrics with 4 decimals, trailing zeros kept ("0.5000", "1.0000"). `History`, the values returned by
`evaluate` (which prints nothing itself) and run records keep full precision. A metric below 0.00005
therefore prints as 0.0000. Rejected: `.4g`, which drops trailing zeros.

**D73. Tensor names (2026-12-23, refines D6, D25; I1).** `dc.tensor` and `Tensor` take a keyword-only
`name=None` that sets `Tensor.name`; anything but a str or None raises `TypeError`. Names are not
propagated to results. `viz.to_dot` and `viz.render` take a keyword-only `names=None`, a mapping from
name to tensor such as `dict(model.named_parameters())`. It wins over `Tensor.name`, changes no tensor,
ignores tensors outside the graph and uses the first name of a tensor listed twice. Rejected: having
Module registration set `Tensor.name`, because a shared parameter has several paths and a parameter does
not know its root module.

**D74. Graph labels (2026-12-23, refines D25, supersedes D64's "Python scalar operands are not drawn"; I2,
I3).** Op nodes show their positional Python or NumPy scalar operands: "Pow (^2)", "Mul (×0.5)",
"Add (+1)", "Sub (−1)", "Div (÷2)". When the scalar comes first and the order matters, "…" stands for the
tensor: "Pow (2^…)", "Div (1÷…)". Other ops list the value, and `where` says which branch it is. The
values are kept on the node, so they survive graph freeing. Keyword parameters (axis, clip bounds,
slopes) are not shown. 0-d shapes read "scalar" instead of "()". Rejected: a node per scalar, which
clutters the graph.

**D75. `show_data=None` (2026-12-23, refines D25; I4).** `to_dot` and `render` default to
`show_data=None`: values are shown for tensors with at most `max_elems` elements and hidden otherwise.
True shows every tensor's values, truncated to `max_elems`; False shows none. The three committed example
graphs use the default. Rejected: `show_data=True` by default, which adds truncated, uninformative
values to every large tensor.

### Step 5 lane B

**D76. Example plots and `--docs` (2026-12-23, refines D60; ISSUES I5, I7).** Every example writes its
plots only into `runs/<name>/<UTC stamp>/`, so running one leaves `git status` clean. `--docs` also
copies the plots into `docs/images/`. The MNIST examples refuse `--docs` together with `--limit`,
`--skip-test`, `--synthetic` or `--sweep`, so only full runs produce the figures the docs quote. This
replaces SPEC §4's original "each example writes its plot to `docs/images/`". Plot titles that state a result
are computed from the run, so another seed cannot produce a false title. Rejected: writing to
`docs/images/` by default, which dirties the repository on every run.

**D77. Tracked sweep records (2026-12-23, refines D60).** The sweep records behind the example
constants live in `docs/results/sweeps/<example>_<UTC stamp>.json`, because `runs/` is gitignored and
the first MLP record was lost there. `--sweep` still writes to `runs/`; adopting a sweep means copying
its record there and updating the constants. A test checks that each example's `LR`, `EPOCHS` and
`BATCH` equal the pick of the record it names. `--sweep` without `--epochs` uses the epoch range of
the original sweeps (`SWEEP_EPOCHS`: MLP 10, CNN 5). The MLP re-run gave the same pick as the lost
record: lr 1e-3, 7 epochs, validation accuracy 0.9786.

**D78. Cosine schedule in `multiclass.py` (2026-12-23; ISSUES I8).** Adam with
`CosineAnnealingLR(T_max=epochs)`, base lr 1e-2, 60 epochs. Record:
`docs/results/sweeps/multiclass_20261223T070720Z.json` (validation only, 5 seeds, constant and cosine
schedules).
- *Rule.* The lowest mean final-epoch validation loss among cosine settings with lr <= 1e-2, never the
  best epoch of one run.
- *Why cosine.* At lr 1e-2 and 60 epochs the validation loss climbs above its running minimum by
  0.014 on average in the second half of a run, against 0.234 at a constant lr. The mean final losses
  (0.035 and 0.038) do not differ meaningfully; the gain is stability.
- *Why the lr limit.* It was added after seeing that lr 3e-2 has a lower mean loss (0.026 at 40
  epochs). That gap is within the spread between seeds, and the spikes return there (0.098).
- Rejected: a constant lr of 1e-3, which is smooth but ends at a higher loss (0.049 at 80 epochs).

### Step 5 cleanup

**D79. Schedulers exported from `diffcore.optim` (2026-12-23, refines D20).** `StepLR`, `ExponentialLR`
and `CosineAnnealingLR` can be imported from `diffcore.optim`, next to the optimizers. They are the same
classes as in `optim.lr_scheduler`, which keeps working, and their signatures are unchanged. The base
class `LRScheduler` stays in `optim.lr_scheduler` only.

**D80. `diffcore_version` is required in checkpoints (2026-12-23, refines D24).** `dc.load` and
`Module.load` raise `ValueError` when the metadata lacks `diffcore_version`, as they already did for
`format_version`, `kind`, `dtypes` and `shapes`; the message lists every missing field. Before, a file
without it loaded silently, although D24 lists it as part of the format. Only its presence is checked: the
value is informational, and compatibility is decided by `format_version` alone. `dc.save` has always
written the field, so its files are unaffected and `FORMAT_VERSION` stays 1. Rejected: treating it as
optional, which lets a file that `dc.save` cannot have written pass validation; comparing it with the
running version, which would refuse good checkpoints after every release.

### Step 8, lane A (engine and ops fixes from REVIEW.md, rulings by Jainam 2026-12-23)

**D81. Version counters (2026-12-23, refines D8, D9, D13; REVIEW R3).** Every tensor has a version, as in
PyTorch. It counts framework writes to the tensor's storage.
- *What bumps it.* Any assignment to `Tensor.data`, now a property, which includes `p.data -= ...` in the
  optimizers. Framework code that writes through the array (`t.data[...] = x`) calls `Tensor._bump_version()`.
- *Sharing.* `detach()` and every op result that is a view of an input share the input's counter. This is
  what catches a step on `Linear`, which saves `weight.T`. Assigning a new array gives the tensor a counter of
  its own, so rebinding an alias does not affect the original.
- *Check.* A node records the version of each input, and of its result, whose memory it saved. `backward`
  raises `RuntimeError` naming the op, the tensor and both versions if one has moved.
- *Stricter than torch.* A changed tensor is rejected if the op saved it, even when the gradient asked for would
  not read it (`p * 3.0`). torch saves less and allows that. The cost is a spurious error in rare retained
  graphs, never a wrong gradient.
- *Not seen.* User writes into an ndarray: `t.data[0] = 1`, or the source array of `from_numpy`.
- Rejected: copying every saved input (memory); saving only what each requested gradient reads, as torch does
  (touches five ops for a rare case).

**D82. Snapshots and owned gradients (2026-12-23, refines D9.5, D37; REVIEW R2, R3).** Index arrays, masks and
index lists are copied when a graph is recorded, and so is every raw ndarray operand, since an ndarray has no
version. Tensors are never copied. `Tensor.grad` is always an owned, writable ndarray, also for shape `()`,
and later backwards add to it in place with `np.add(..., out=)`. An explicit `gradient` argument is copied.
Both copies are needed because of the in-place accumulation: `q * p.grad` and `y.backward(p.grad)` would
otherwise read `p.grad` while backward changes it. Rejected: snapshots of index arrays and masks only.

**D83. A rejected backward changes nothing (2026-12-23, refines D9.7; REVIEW R7).** Freed nodes and changed
tensors are looked for during the topological traversal, before any gradient is written or node freed. A
graph that contains a freed node is therefore rejected even if no gradient would reach that node.

**D84. Grad guards and threads (2026-12-23, refines D11; REVIEW R8).** A guard object keeps the modes it must
restore per thread, so one object can be nested, reused and shared between threads. This also fixes entering
one `set_grad_enabled(...)` object twice, which raised `IndexError`.

**D85. `logsumexp` gradient at large offsets (2026-12-23, refines D14, D48; REVIEW R11).** The gradient is
`g * exp((x - m) - log(sum(exp(x - m))))`, so over a finite slice it sums to `g` at any offset. torch 2.16
computes `g * exp(x - out)` and gives `[1, 1]` for float32 `[1e8, 1e8]`. This is a deliberate difference from
the reference: two float32 reference tests compare that gradient with torch run in float64. Slices whose
maximum is not finite use the old formula and still match torch. Rejected: matching torch.

**D86. dtype and range checks (2026-12-23, refines D5, D39; REVIEW R13, R18).**
- `Function.apply` applies D39 to NumPy scalar operands and to every result, as it already did to ndarray
  operands. So `x + np.complex64(1j)`, `x + 1j` and bool `**` bool (int8 in NumPy) raise `TypeError`, and
  `exp` of a bool tensor (float16 in NumPy) gives float32 with the warning. Python scalars stay weak (D37).
- Building a tensor raises `OverflowError` when an integer does not fit the integer dtype, where it used to
  wrap: `dc.tensor(2**64 - 1)` was -1. This covers Python ints and explicit conversions such as
  `dc.tensor(uint64_array, dtype=dc.int64)`.

### Step 8, lane B (state, optimizer, training and data fixes from REVIEW.md)

**D90. Checkpoint names (2026-12-23, refines D24; REVIEW R1).** `dc.save` raises `ValueError` before
writing when two entries flatten to one name (`{"x.y": ..., "x": {"y": ...}}`) or a key contains NUL,
where a ZIP member name would end. `dc.load` reads the archive with `zipfile`: member names must be
unique and end in `.npy`, exactly one suffix is stripped, and each exact member is read with
`allow_pickle=False` and must have no trailing bytes. This replaces D24's `np.load`, whose `npz["x.npy"]`
returns the array `x`. Only an integer list named exactly `params` is stored as int64; before, a float
list such as `hyperparams` was truncated. The format is unchanged and `FORMAT_VERSION` stays 1. Rejected:
forbidding names that end in `.npy`, which are harmless once members are read exactly.

**D91. State of 0-d parameters (2026-12-23, refines D20; R2).** Arithmetic on 0-d arrays returns NumPy
scalars, which in-place updates do not change. SGD therefore creates its momentum buffer with
`np.array(g, copy=True)`, and `zero_grad(set_to_none=False)` replaces a scalar gradient with a zero
array. Shape `()` is part of the torch optimizer trajectories.

**D92. Optimizer checkpoints (2026-12-23, refines D46, D53, D54; R4, R6).**
- *Types follow names.* `lr`, `momentum`, `dampening`, `weight_decay`, `eps` and `initial_lr` are
  restored as floats, `nesterov` as a bool and `betas` as two floats, whatever the optimizer was
  constructed with. Any other hyperparameter keeps the type it was saved with. Rates are now written as
  float64; older files with integer rates still load.
- *Structure.* One check serves `dc.save(kind="optimizer")` (before writing), `dc.load` and
  `Optimizer.load_state_dict` (before anything changes): at least one group, unique non-negative
  parameter indices, state only for listed parameters, `step` a non-negative int64 scalar, well-typed
  hyperparameters. `load_state_dict` also requires every hyperparameter of the target optimizer.
- *Completeness.* A parameter's state is either absent (it never received a gradient) or complete. A file
  does not name its algorithm, so save and load infer it when a group's hyperparameters are exactly those
  of SGD or of Adam/AdamW. User-defined optimizers and subclasses get the structural checks only.
- Rejected: storing the algorithm's name, which changes the format; casting by the constructor's
  value, which truncated a restored `lr` to 0.

**D93. Epoch loss (2026-12-23, refines D26; R5).** `fit` and `evaluate` sum the numerators and the
denominators of the batch losses. The denominator is the sample count, or `sum(weight[target])` for
`CrossEntropyLoss`, `NLLLoss`, `F.cross_entropy` and `F.nll_loss` (also inside a `functools.partial`) with
mean reduction, class weights and index targets. The result is the loss of the full dataset for any
batch size. A batch whose targets all have weight 0 has a mean of 0/0: it adds nothing to the epoch loss,
and `fit` makes no update from it, because its gradients are nan and one step would destroy the model. If
every batch is like that, the epoch loss is nan, as it is for the full dataset. Other callables, and
`'sum'` reduction, keep the sample-weighted mean of the batch losses. Rejected: asking custom callables
for a denominator, a new public protocol for a case that `evaluate` with one full batch already covers.

**D94. `evaluate` restores each module's mode (2026-12-23, refines D56; R14).** The `training` flag of
every module is saved and restored individually, on success and on an exception. Before, the root's flag
was applied to all descendants, which unfroze a BatchNorm kept in eval mode. `fit` still calls
`model.train()` at the start of every epoch (D26), so a layer that must stay frozen during `fit`
overrides `train`, as in torch.

**D95. Losses check and own their targets (2026-12-23, refines D19; R12, R26, part of R3).**
`binary_cross_entropy` raises `ValueError` for targets outside [0, 1] or nan, as torch does. The class
targets of `cross_entropy` and `nll_loss` and the `pos_weight` of `binary_cross_entropy_with_logits` are
copied for backward: they reach the op as keywords, so no version check on its inputs can notice a
later write. `pos_weight` is a saved array and is released with the graph.

**D96. Constant target in `r2` (2026-12-23, refines D55; R15).** A target is constant when all its
values are equal, not when `SS_tot` is 0: the rounded mean of three 0.1s is not 0.1, which gave -5e31.
Rejected: a tolerance on `SS_tot`, which would hide targets that really vary a little.

**D97. gradcheck works on copies (2026-12-23, refines D40; R16).** `gradcheck` passes leaf copies of the
inputs that require grad, so the caller's data, gradients and graphs are untouched even when `fn` raises,
and non-leaf inputs are checked correctly. A `fn` that uses a checked input from its closure instead of
its argument raises `ValueError`; perturbing the copy would not reach it, and the check would pass with
two zero Jacobians.

**D98. DataLoader fast path and integer range (2026-12-23, refines D22, D58; R17, R18).** The vectorised
path is used only for datasets whose class keeps `TensorDataset.__getitem__`; a subclass that overrides
it is read sample by sample. A uint64 value above 2^63 - 1 raises `OverflowError` instead of wrapping to
a negative index. The error appears when the batch that holds the value is drawn.

**D99. Half of a cached MNIST pair (2026-12-23, refines D59; R19).** A cached IDX file whose partner is
missing is verified before the cached npz is used and before the `download=False` error, so a corrupt file
is always reported. A valid half still falls through to the npz.

### Step 8, lane C (benchmark and example fixes from REVIEW.md, 2026-12-23)

**D100. Loss curves count updates (2026-12-23, refines D30; REVIEW R20).** In `benchmarks/optimizers.py` and
`examples/xor.py`, entry `k` of a loss curve is the loss after `k` updates: entry 0 is the initial loss, and
a run of N updates has N + 1 entries. The last one comes from one extra forward of the final model, outside
the timer, and the search for the first loss below the threshold includes it. `xor.py` takes the final loss
and the accuracy from that same forward. Both outputs state the convention. Rejected: keeping N entries and
renaming the last one "loss before the last update", which leaves the trained model's loss unreported.

**D101. The MNIST comparison checks the models themselves (2026-12-23, refines D61; REVIEW R21).** Each
`mnist_compare` worker hashes the named parameters of the model it is about to train, just before the first
update: SHA-256 over name, dtype, shape and values, in name order. It counts them through that framework's
own API. After each worker the driver compares hash, count and batch order with the first worker, and
raises, naming both workers, on any difference. Before, both workers hashed the DiffCore source state, so a
bad copy into torch went unnoticed. Rejected: comparing the first batch's losses, which differ by rounding
and need a tolerance.

**D102. Memory runs and timing runs are separate (2026-12-23, refines D30, D61; REVIEW R22).**
- *Two modes.* `mnist_compare` runs every (framework, run) twice, each time in a fresh process: once for
  time, loss and accuracy, once for memory. Both train identically; neither reports the other's numbers.
  A full run therefore trains twice as often as before.
- *Sampling.* The driver samples the worker's RSS from outside with psutil, pausing 1 ms between samples
  (`RSS_INTERVAL_S`), from just before the first training step to the end of the last. The worker waits at
  both ends of that window, so setup, test evaluation and tracing are never sampled.
- *Reported.* The baseline, the sampled maximum, their difference, the number of samples and the largest gap
  between two. The maximum is a lower bound: shorter-lived memory can be missed, and memory freed during
  setup and used again does not raise RSS.
- *Kept apart.* `process_lifetime_peak_rss_bytes` includes imports and data loading. It is read from `VmHWM`
  where that exists, because Linux carries `ru_maxrss` across `exec`, so a small worker would report the
  peak of the driver that started it (`test_lifetime_peak_is_not_inherited_from_the_parent`). The
  DiffCore `tracemalloc` peak is taken after the window.
- Rejected: a sampling thread inside the worker, which competes with training for the GIL.

**D103. One set of inputs in `grad_accuracy`, and its coverage (2026-12-23, refines D61; REVIEW R23, nit).**
Inputs, floating constants and the cotangent are rounded to the row's dtype once. DiffCore, torch and the
finite differences all start from those values; the perturbations and the differencing stay in float64. The
`leaky_relu` slope became 0.125, which float32 holds exactly. New cases: `where`, `min`, `split`,
`broadcast_to`, `neg` and scalar ** tensor. The D12 ops still without a case are listed in the output with
the reason: `swapaxes`, `flatten`, `squeeze` and `unsqueeze` share the backward of transpose or reshape, and
torch cannot reproduce the mask of `dropout`. Cases that `--quick` leaves out are listed too.

**D104. The MNIST script does not prefetch (2026-12-23; REVIEW nit).** `scripts/run_mnist_comparison.sh`
fetched into the default cache whatever `--root` said. The prefetch is removed: `mnist_compare.py` already
loads the data from `--root` before it starts any worker. Rejected: parsing `--root` in the script as well.

### Step 8 integration (step 8M, 2026-12-23)

**D105. BLAS threads: finding and reporting (2026-12-23, refines D30).** `scripts/thread_scaling.py` timed the example
MLP (10,000 images) and CNN (2,000 images) at 1, 2, 4, 8 threads and unset, 3 rounds. The machine was not idle: the
load average before the run was 3.37, 5.84 and 4.58 (over 1, 5 and 15 minutes). Raw data:
`docs/results/threads/20261223T132044Z.json`; table and advice: docs/LIMITATIONS.md. (Corrected in step 7c: this entry
said that only the desktop session was open. The findings stand.)
- *Finding.* On the 22-CPU laptop used here (Core Ultra 7 155H: 6 performance cores with two threads each, 10 slower
  cores), 1 to 4 threads are within about 20 % of each other. Unset means 22 OpenBLAS threads, and that is the
  slowest setting: median MLP epoch 194 ms against 124 ms at 1 thread and 102 ms at 4; CNN 1318, 598 and 534 ms.
- *Little to gain.* BLAS takes 44 of the 122 ms of a traced MLP epoch at 1 thread, and 90 of 554 ms for the CNN. The
  rest is Python and single-threaded NumPy. The matrices are small: the largest MLP product is (128, 784) @ (784, 128).
- *Cause of the slowdown.* OpenBLAS splits a product over all its threads and waits for the last one. With one thread
  per logical CPU nothing is left for other processes, so threads get descheduled and the others wait. The
  median large product stays fast (179 us, against 234 us at 1 thread), but the total BLAS time of an epoch rises from
  44 to 183 ms: a few calls stall. The three rounds had 1129, 2765 and 5335 involuntary context switches and epochs of
  159, 195 and 319 ms, in that order. Restricted to the performance cores (12 threads, the other CPUs free) there
  were about 20 switches, and an epoch took 103 ms.
- *Second effect.* Idle OpenBLAS threads spin for about 0.1 s after each call. Training calls BLAS more often
  than that, so all 22 threads stay busy (21 CPU seconds per second), and a pure Python loop runs 1.3 times slower
  beside them. Spinning is not the main cause: with `OPENBLAS_THREAD_TIMEOUT=4` it disappears, but epochs get slower
  (504 ms), because sleeping threads must be woken for every product.
- *Not the RSS monitor.* It runs only in `mnist_compare`'s memory runs (D102), never while the clock does. At 1 thread it
  changed nothing (125 against 124 ms). At 22 threads its effect is within the spread.
- *Not separated.* The performance-core run removes both the slow cores and the contention, so the share of the slow
  cores alone is not known.
- *Reporting (recommendation).* Keep both D30 configurations. Use the 1-thread numbers as the headline, because they
  are the most comparable between frameworks and machines. Label the other column "default (22 threads)" (now with both counts, D108), never
  "multi-threaded", and link to this entry. The README should advise `OPENBLAS_NUM_THREADS=4`, or the number of
  performance cores, for training. No setting from 1 to 4 is clearly best, so no third configuration is added. The
  benchmark code is unchanged.

**D106. REVIEW R25 is deferred (2026-12-23, approved by Jainam in the step 8M instructions).** Backward through n `split`
chunks allocates n gradients of the size of the whole input. The fix, scattering all chunks into one shared pending
gradient, changes the engine's accumulation, which is too risky this late. Results are correct and only the cost is
quadratic. docs/LIMITATIONS.md has the measured scaling (`scripts/split_scaling.py`,
`docs/results/split_scaling.json`) and the workaround.

**D107. The MNIST comparison also covers the CNN (2026-12-23, refines D61).** `mnist_compare --model cnn` trains the
`mnist_cnn.py` model with its sweep's lr 3e-3 and batch 64, under the same checks (D101) and separate timing and memory
runs (D102). The final example runs use 1 thread (D105), so each evaluates the test split once.

**D108. Changes after the first final run (2026-12-24, step 7c, refines D30, D101, D105 and D107).** The first run
(`20261223T175220Z-final`) started on battery, used one seed and did not record enough to explain its surprises.
- *Seeds.* Run i of `mnist_compare` uses seed i (`--seed` + i) for the initial weights and the batch order, in both
  frameworks and in both the timing and the memory runs. The D101 checks compare the workers of one run. The driver
  also stops if two runs share weights or batch order, because the seed then had no effect. With one seed, the
  spread over the runs showed only that training is deterministic. Rejected: several runs per seed, which repeat each
  other exactly at a fixed thread count and multiply the running time.
- *Thread labels.* Every raw file and every `mnist_compare` worker records the OpenBLAS thread count, read from the
  library, and torch's (None in a DiffCore worker, which never imports torch). The label is now "default (OpenBLAS 22,
  torch 16 threads)" instead of D105's "default (22 threads)", which hid that the two libraries differ.
- *Run conditions.* `run_final_measurements.sh` refuses to start on battery; `--force` overrides that and is recorded. The
  manifest holds every timing constant of `_bench.py`, and temperatures and clock speeds before and after each step.
  They are not sampled during a step, because a sampler would compete with what is measured.
- *Report.* `docs/results/final_run.txt` lists the final runs, and the report reads the newest. Comparison accuracies and
  the accuracies of the final example runs are in separate tables.
- *Backward of large `mul` and `relu`.* Profiled, no code changed. The causes are page faults and mispredicted branches,
  not a needless copy in the engine. docs/LIMITATIONS.md has the measurement. Rejected: skipping the copy into `.grad`
  for arrays that look unshared. A backward rule may return an array that something else still uses (D82), and the page
  faults would remain.

## Acknowledgements

See D31.
