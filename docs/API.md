# DiffCore public API (contracts-v1)

This page lists the frozen public surface. Signatures are enforced by `tests/unit/test_api_surface.py`;
semantics are in each docstring and in `docs/DESIGN_DECISIONS.md`. **Built** means implemented and tested
in any step; op conventions are in `docs/OPS.md`. A name not yet built would be a stub that raises
`NotImplementedError("<name>: implemented in step 2/3")`; as of step 3 every name below is built.
Axis arguments are called `axis`, as in NumPy (D35). The exceptions are `Softmax(dim)`, `LogSoftmax(dim)` and
`flatten(start_dim, end_dim)`. Passing `dim=` to a function or method that takes `axis=` raises a `TypeError`
that says so (D70).

## `diffcore` (`import diffcore as dc`)

| Group | Names | Status |
|---|---|---|
| Tensor | `Tensor(data, dtype=None, requires_grad=False, *, name=None)` (`name` labels the tensor in `repr` and `viz`, D73): `data`, `grad`, `requires_grad`, `name`, `shape`, `ndim`, `dtype`, `size`, `is_leaf`, `T`, `numpy()`, `item()`, `detach()`, `clone()`, `retain_grad()`, `backward(gradient=None, retain_graph=False)` | Built |
| Tensor protocol | `+ - * / ** @`, unary `-`, reflected forms, `< <= > >= == !=` (bool tensors, no graph), `hash` (identity), `bool`, `len`, `repr`; augmented assignment raises if `requires_grad` (D38) | Built |
| Tensor methods | `pow exp log sum mean reshape view transpose matmul relu` | Built |
| Tensor methods | `sqrt abs clip clamp maximum minimum max min var std logsumexp argmax argmin dot swapaxes flatten squeeze unsqueeze expand broadcast_to split sigmoid tanh softmax log_softmax`, `x[index]` | Built |
| Constructors | `tensor(data, dtype=None, requires_grad=False, *, name=None)`, `zeros ones full zeros_like ones_like arange eye rand randn randint from_numpy` | Built |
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

`Tensor.data` is a property: assigning to it bumps the tensor's version, which `backward` checks (D81). Optimizer steps,
`load_state_dict` and the `nn.init` functions bump it too, so `backward` through a graph recorded before one of them raises
`RuntimeError` if the graph saved the changed tensor. Integers that do not fit the target dtype raise `OverflowError` (D86).

## `diffcore.autograd`

`Context` (`save_for_backward`, `saved_tensors`, `needs_input_grad`, `freed`, `free`),
`Function` (`forward`, `backward`, `apply`, `name`, `parents`), `backward(root, gradient, retain_graph)`,
plus the grad-mode names above. **Built.**

## `diffcore.functional` (`F`)

**Built:** `relu leaky_relu sigmoid tanh softmax log_softmax logsumexp dropout linear flatten mse_loss l1_loss
binary_cross_entropy binary_cross_entropy_with_logits cross_entropy nll_loss`;
`conv2d max_pool2d avg_pool2d batch_norm layer_norm` (conventions in `docs/OPS.md`).
`binary_cross_entropy` raises `ValueError` for inputs or targets outside [0, 1] or nan (D95).

## `diffcore.nn`

**Built:** `Module` (`forward __call__ register_buffer parameters named_parameters buffers named_buffers
children modules train eval zero_grad state_dict load_state_dict num_parameters save load`), `Parameter`,
`Sequential`, `ModuleList`, `Linear`, `Dropout`, `Flatten`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`,
`Softmax`, `LogSoftmax`, `MSELoss`, `L1Loss`, `BCELoss`, `BCEWithLogitsLoss`, `CrossEntropyLoss`,
`NLLLoss`, `BatchNorm1d`, `LayerNorm`, `Conv2d`, `MaxPool2d`, `AvgPool2d`.
`nn.init`: `calculate_gain uniform_ normal_ constant_ zeros_ ones_ xavier_uniform_ xavier_normal_
kaiming_uniform_ kaiming_normal_`.

## `diffcore.optim` (Built)

`Optimizer(params, defaults)`, `SGD`, `Adam`, `AdamW`, `StepLR`, `ExponentialLR`, `CosineAnnealingLR`;
`optim.lr_scheduler`: `LRScheduler` and the same three schedulers (D79). `load_state_dict` checks the whole state before it
changes anything, and restores rates as floats whatever the constructor was given (D92).

## `diffcore.data`

**Built:** `Dataset`, `TensorDataset`, `DataLoader`; `data.synthetic`: `make_regression make_blobs make_xor
make_spirals make_fake_digits`; `load_mnist(split='train', root=None, normalize=True, flatten=True,
download=True)` (D23, D33, D59, D67: cached IDX, cached npz, S3 IDX mirror, GCS npz fallback; pinned
SHA-256; atomic download; a corrupt cache raises, also when only half of an image/label pair is there, D99). `DataLoader` reads a
`TensorDataset` subclass with its own `__getitem__` sample by sample, and raises `OverflowError` for integers beyond int64 (D98).

## Other modules

| Module | Names | Status |
|---|---|---|
| `diffcore.random` | `manual_seed`, `get_generator` | Built |
| `diffcore.testing` | `gradcheck`, `GradcheckResult`, `GradcheckError`, `assert_close`, `FLOAT64_TOL`, `FLOAT64_FUSED_TOL`, `FLOAT32_TOL` | Built |
| `diffcore.serialization` | `FORMAT_VERSION`, `save`, `load` | Built |
| `diffcore.viz` | `to_dot(tensor, show_data=None, show_grad=True, max_elems=6, *, names=None)`, `render(tensor, path, format='svg', show_data=None, show_grad=True, max_elems=6, *, names=None)`. `show_data=None` shows the values of tensors with at most `max_elems` elements (D75). `names` maps names to tensors, e.g. `dict(model.named_parameters())`, and wins over `Tensor.name` (D73) | Built |
| `diffcore.training` | `History`, `fit`, `evaluate`, `run_record`. With a built-in mean loss, the epoch loss is the loss of the full dataset, class weights included; other callables are weighted by sample count (D93). `evaluate` restores each module's own mode (D94) | Built |
| `diffcore.metrics` | `accuracy`, `confusion_matrix`, `mse`, `mae`, `r2` | Built |
| `diffcore._broadcast` | `unbroadcast(grad, shape)` (internal, used by every rule) | Built |
