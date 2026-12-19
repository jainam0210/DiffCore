# DiffCore public API (contracts-v1)

This page lists the frozen public surface. Signatures are enforced by `tests/unit/test_api_surface.py`;
semantics are in each docstring and in `docs/DESIGN_DECISIONS.md`. **Built** means implemented and tested
in step 1, in step 2 lane A (ops and functional; conventions in `docs/OPS.md`) or in step 2 lane B (nn, optim,
data, serialization, training, metrics). Everything else is a stub that raises `NotImplementedError("<name>: implemented in step 2/3")`.
Axis arguments are called `axis`, as in NumPy (D35). The exceptions are `Softmax(dim)`, `LogSoftmax(dim)` and
`flatten(start_dim, end_dim)`.

## `diffcore` (`import diffcore as dc`)

| Group | Names | Status |
|---|---|---|
| Tensor | `Tensor(data, dtype=None, requires_grad=False)`: `data`, `grad`, `requires_grad`, `name`, `shape`, `ndim`, `dtype`, `size`, `is_leaf`, `T`, `numpy()`, `item()`, `detach()`, `clone()`, `retain_grad()`, `backward(gradient=None, retain_graph=False)` | Built |
| Tensor protocol | `+ - * / ** @`, unary `-`, reflected forms, `< <= > >= == !=` (bool tensors, no graph), `hash` (identity), `bool`, `len`, `repr`; augmented assignment raises if `requires_grad` (D38) | Built |
| Tensor methods | `pow exp log sum mean reshape view transpose matmul relu` | Built |
| Tensor methods | `sqrt abs clip clamp maximum minimum max min var std logsumexp argmax argmin dot swapaxes flatten squeeze unsqueeze expand broadcast_to split sigmoid tanh softmax log_softmax`, `x[index]` | Built |
| Constructors | `tensor zeros ones full zeros_like ones_like arange eye rand randn randint from_numpy` | Built |
| dtypes | `float32 float64 int32 int64 bool` (NumPy dtype objects, D36) | Built |
| Grad mode | `no_grad() enable_grad() set_grad_enabled(mode) is_grad_enabled()` | Built |
| Randomness | `manual_seed(seed)` | Built |
| Elementwise | `add sub mul div neg pow exp log` | Built |
| Elementwise | `sqrt abs clip clamp maximum minimum where` | Built |
| Reductions | `sum(x, axis=None, keepdims=False)`, `mean(...)` | Built |
| Reductions | `max min var std logsumexp argmax argmin` | Built |
| Linear algebra | `matmul` | Built |
| Linear algebra | `dot` | Built |
| Shape | `reshape(x, shape)`, `transpose(x, axes=None)` | Built |
| Shape | `swapaxes flatten squeeze unsqueeze broadcast_to cat concatenate stack split` | Built |
| Activations | `relu` | Built |
| Activations | `sigmoid tanh softmax log_softmax` | Built |
| Persistence | `save(state_dict, path, *, kind='module')`, `load(path)` | Built |

## `diffcore.autograd`

`Context` (`save_for_backward`, `saved_tensors`, `needs_input_grad`, `freed`, `free`),
`Function` (`forward`, `backward`, `apply`, `name`, `parents`), `backward(root, gradient, retain_graph)`,
plus the grad-mode names above. **Built.**

## `diffcore.functional` (`F`)

**Built:** `relu leaky_relu sigmoid tanh softmax log_softmax logsumexp dropout linear flatten mse_loss l1_loss
binary_cross_entropy binary_cross_entropy_with_logits cross_entropy nll_loss`.
**Built (step 3 lane A):** `conv2d max_pool2d avg_pool2d batch_norm layer_norm` (conventions in `docs/OPS.md`).

## `diffcore.nn`

**Built:** `Module` (`forward __call__ register_buffer parameters named_parameters buffers named_buffers
children modules train eval zero_grad state_dict load_state_dict num_parameters save load`), `Parameter`,
`Sequential`, `ModuleList`, `Linear`, `Dropout`, `Flatten`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`,
`Softmax`, `LogSoftmax`, `MSELoss`, `L1Loss`, `BCELoss`, `BCEWithLogitsLoss`, `CrossEntropyLoss`,
`NLLLoss`.
**Built (step 3 lane A):** `BatchNorm1d`, `LayerNorm`, `Conv2d`, `MaxPool2d`, `AvgPool2d`.
`nn.init`: `calculate_gain uniform_ normal_ constant_ zeros_ ones_ xavier_uniform_ xavier_normal_
kaiming_uniform_ kaiming_normal_`.

## `diffcore.optim` (Built)

`Optimizer(params, defaults)`, `SGD`, `Adam`, `AdamW`; `optim.lr_scheduler`: `LRScheduler`, `StepLR`,
`ExponentialLR`, `CosineAnnealingLR`.

## `diffcore.data`

**Built:** `Dataset`, `TensorDataset`, `DataLoader`; `data.synthetic`: `make_regression make_blobs make_xor
make_spirals make_fake_digits`.
**Stub:** `load_mnist(split='train', root=None, normalize=True, flatten=True, download=True)` (D33).

## Other modules

| Module | Names | Status |
|---|---|---|
| `diffcore.random` | `manual_seed`, `get_generator` | Built |
| `diffcore.testing` | `gradcheck`, `GradcheckResult`, `GradcheckError`, `assert_close`, `FLOAT64_TOL`, `FLOAT64_FUSED_TOL`, `FLOAT32_TOL` | Built |
| `diffcore.serialization` | `FORMAT_VERSION`, `save`, `load` | Built |
| `diffcore.viz` | `to_dot`, `render` | Built (step 3 lane A) |
| `diffcore.training` | `History`, `fit`, `evaluate`, `run_record` | Built |
| `diffcore.metrics` | `accuracy`, `confusion_matrix`, `mse`, `mae`, `r2` | Built |
| `diffcore._broadcast` | `unbroadcast(grad, shape)` (internal, used by every rule) | Built |
