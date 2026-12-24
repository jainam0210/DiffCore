# Architecture

How DiffCore is put together, and what happens during one training step. This page describes the structure. The rules
of each operation are in [OPS.md](OPS.md), the derivations in [MATHEMATICAL_FOUNDATIONS.md](MATHEMATICAL_FOUNDATIONS.md)
and the reasons behind the choices in [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) (D-numbers below).

Contents: [Layers](#layers) · [Tensors](#tensors) · [Functions and the graph](#functions-and-the-graph) ·
[Backward](#the-backward-engine) · [Broadcasting](#broadcasting) · [Modules](#modules-and-parameters) ·
[Optimizers](#optimizers) · [Data](#data-loading) · [Checkpoints](#checkpoints) · [Graph drawings](#graph-drawings) ·
[Memory](#memory) · [One training step](#one-training-step-through-the-files)

## Layers

An arrow means "uses"; arrows that follow from others are left out. NumPy is the only dependency, and it only computes
values: it knows nothing about gradients.

```mermaid
flowchart TD
    training["<b>training.py</b><br/>fit, evaluate, run_record"]
    nn["<b>nn/</b><br/>Module, layers, losses, init"]
    optim["<b>optim/</b><br/>SGD, Adam, AdamW, schedulers"]
    data["<b>data/</b><br/>Dataset, DataLoader, MNIST"]
    metrics["<b>metrics.py</b>"]
    serialization["<b>serialization.py</b><br/>save, load"]
    viz["<b>viz.py</b><br/>to_dot, render"]
    testing["<b>testing.py</b><br/>gradcheck"]
    functional["<b>functional.py</b><br/>losses, normalisation, dropout"]
    ops["<b>ops/</b><br/>one Function class per operation"]
    core["<b>tensor.py + autograd.py</b><br/>Tensor, Function, backward, grad mode"]
    numpy[("NumPy")]

    training --> nn
    training --> optim
    training --> data
    training --> metrics
    nn --> functional
    nn -. "Module.save, Module.load" .-> serialization
    serialization --> optim
    functional --> ops
    ops --> core
    optim --> core
    data --> core
    metrics --> core
    viz --> core
    viz -. "recognises Parameter" .-> nn
    testing --> core
    core --> numpy
```

Two small modules serve several layers: `random.py` holds the one random generator of the package (D21), and
`_broadcast.py` holds `unbroadcast`.

`tensor.py`, `autograd.py` and `ops/` depend on each other, because `a + b` on a `Tensor` must reach the `Add`
operation, which returns a `Tensor`. `tensor.py` breaks the circle: it defines `Tensor` first and imports `autograd` and
the operations at the end of the file. `diffcore/__init__.py` therefore imports `tensor` before anything else.

## Tensors

`Tensor` in [`src/diffcore/tensor.py`](../src/diffcore/tensor.py) is a NumPy array plus what differentiation needs:

| Field | Meaning |
|---|---|
| `data` | the values, always an ndarray (0-d for a scalar) |
| `requires_grad` | whether gradients flow to this tensor; floating dtypes only |
| `grad` | the accumulated gradient, an ndarray or `None` |
| `_ctx` | the graph node that produced the tensor; `None` for a leaf |
| `_counter` | the version counter of the storage, shared by tensors that share memory |
| `name` | an optional label for `repr` and drawings |

- **`grad` is an array, not a tensor.** Backward therefore records no graph, and higher-order derivatives are not
  available (D4).
- **dtypes.** `_to_array` and `_check_array` allow float32, float64, int32, int64 and bool. Python floats become float32,
  Python integers int64, and NumPy arrays keep their dtype (D5, D39).
- **Operators only forward.** `Tensor.__add__` calls `ops.elementwise.add`, and so on. Comparisons return bool tensors
  without a graph.
- **`Tensor._make`** is the internal constructor. It wraps an array without copying it; operations use it for their
  results.

## Functions and the graph

There is no graph object. The graph is the set of links from each result to the node that made it, and from that node to
its inputs. It is built while the forward code runs, so ordinary Python control flow decides its shape.

```mermaid
flowchart LR
    x["Tensor x<br/>(leaf)"] --> mul(["Mul"])
    y["Tensor y<br/>(leaf)"] --> mul
    mul --> xy["Tensor x*y"]
    x --> pow(["Pow (^2)"])
    pow --> x2["Tensor x**2"]
    xy --> add(["Add"])
    x2 --> add
    add --> z["Tensor z"]
```

The arrows show the forward direction. The stored links point the other way: `z._ctx` is the `Add` node, and
`z._ctx.inputs` holds the two intermediate tensors.

Every differentiable operation is a subclass of `Function` in [`src/diffcore/autograd.py`](../src/diffcore/autograd.py),
with two static methods:

- `forward(ctx, *arrays, **params)` computes the result and keeps what backward needs, through
  `ctx.save_for_backward`.
- `backward(ctx, grad_out)` returns one gradient per positional input, or `None` for an input that needs none.

Both see plain arrays. The `Function` instance is at once the `ctx` argument and the graph node (D37).

`Function.apply` is the only way into an operation. It

1. unwraps tensors to arrays. Python scalars stay as they are, so that `float32 * 2.0` stays float32;
2. decides whether to record: grad mode must be on and some input must require a gradient. If so, it copies raw ndarray
   operands, because nobody could notice a later change to them (D82);
3. runs `forward` and checks the dtype of the result;
4. when recording, stores `inputs` and `needs_input_grad` on the node, notes the version of every tensor whose memory was
   saved, and returns a tensor whose `_ctx` is the node.

Grad mode is a flag per thread. `no_grad`, `enable_grad` and `set_grad_enabled` change it and restore it on exit
(`_GradModeGuard`). Inside `no_grad`, operations compute values and record nothing.

Most operations are a single `Function`. Where a chain of simple operations would overflow or lose precision, one fused
`Function` replaces it, for example `CrossEntropy` in `functional.py` and `LogSumExp` in `ops/reduce.py` (D14). `Conv2d`
in `ops/conv.py` is fused so that the whole convolution is one matrix product (D17). `batch_norm` and `layer_norm` are composed
from simple operations and have no rule of their own.

## The backward engine

`Tensor.backward` calls `backward` in [`src/diffcore/autograd.py`](../src/diffcore/autograd.py).

1. **Upstream gradient.** `_root_gradient` uses ones for a one-element output. Any other output needs an explicit
   `gradient` of exactly the same shape.
2. **Order.** `_topological_order` walks from the output to the leaves with an explicit stack. There is no recursion, so
   depth is limited by memory and not by Python's recursion limit. Every tensor appears once, inputs before outputs.
3. **Checks.** The same walk calls `_check_usable` on every node. A node that was already freed, or whose saved tensors
   have changed, raises here, before any gradient is written. A rejected backward leaves everything as it was (D83).
4. **Propagation.** The engine goes through the order in reverse. Gradients that arrive at one tensor over several paths
   are added up in a dictionary keyed by `id(tensor)`. Because all consumers come first, each node runs `backward` once,
   with its complete upstream gradient.
5. **Validation.** Each returned gradient must have the shape of its input, and is cast to its dtype.
6. **Leaves.** `_accumulate` adds to `.grad`, which is always an array that the tensor owns. Gradients therefore
   accumulate over several backward calls until `zero_grad`. Other tensors keep theirs only after `retain_grad()`.
7. **Freeing.** Unless `retain_graph=True`, each node drops its saved arrays as soon as it has run. The links between
   nodes stay, so the graph can still be drawn. A second backward raises and names `retain_graph=True`.

**Version counters** (D81). Operations save references to their inputs, not copies. If an optimizer changed a weight
between forward and backward, the gradient would silently be wrong. So every storage has a `_VersionCounter`, shared by
all tensors on the same memory, such as `weight` and `weight.T`. Assigning to `Tensor.data` raises it, and library code
that writes through the array calls `Tensor._bump_version`. A node remembers the versions it saw
(`Function._record_versions`), and step 3 compares them. A user's write directly into the array, `t.data[0] = 1`, is the
one change that cannot be seen.

## Broadcasting

If `b` of shape `(3,)` is added to `a` of shape `(2, 3)`, NumPy uses `b` twice. The gradient of `b` is therefore the sum
over both uses. `unbroadcast(grad, shape)` in [`src/diffcore/_broadcast.py`](../src/diffcore/_broadcast.py) does this for
every operation:

1. sum over the leading axes that broadcasting added;
2. sum, keeping the axis, wherever the input had size 1 and the gradient does not;
3. raise if the result does not have exactly the input's shape.

All binary operations, `where`, `broadcast_to`, the bounds of `clip` and the batch dimensions of `matmul` go through it.
The bias of a `Linear` layer needs no special case: it is an `Add` with broadcasting.

## Modules and parameters

`Module` in [`src/diffcore/nn/module.py`](../src/diffcore/nn/module.py) finds parameters by watching attribute assignment.
`Module.__setattr__` sorts each value into one of three dictionaries:

| Assigned value | Stored in | In `parameters()` | In `state_dict()` |
|---|---|---|---|
| `Parameter` | `_parameters` | yes | yes |
| `Module` | `_modules` | its own parameters | its own entries |
| array given to `register_buffer` | `_buffers` | no | yes |
| anything else, plain tensors included | the object itself | no | no |

- `Parameter` is a `Tensor` that always requires a gradient and is a leaf.
- `named_parameters` walks the tree and joins the names with dots, as in `0.weight`. A parameter shared by two layers is
  returned once, so an optimizer updates it once. `state_dict` lists it under both names, as PyTorch does (D50).
- `train()` and `eval()` set `training` on every submodule. Only `Dropout` and `BatchNorm1d` read it. `eval()` does not
  switch gradients off; that is the job of `no_grad` (D11).
- `load_state_dict` reports every problem in one error and changes nothing if there is one. It writes into the existing
  arrays, so optimizers that hold the parameters stay valid.
- `Sequential` and `ModuleList` are modules whose children are named `0`, `1`, `2` and so on.

Layers in `nn/` hold parameters and options. The computation is in `functional.py` and `ops/`, except for `Linear`, which
is `x @ weight.T + bias`. Initialisers in `nn/init.py` write into `Tensor.data` in place and draw from the generator of
`random.py`.

## Optimizers

`Optimizer` in [`src/diffcore/optim/optimizer.py`](../src/diffcore/optim/optimizer.py) holds two things:

- `param_groups`: a list of dictionaries, each with its `params` and its own hyperparameters. A scheduler changes the
  learning rate by writing `group["lr"]`.
- `state`: the arrays an algorithm keeps per parameter, under the parameter's index and not under the object (D53). `SGD`
  keeps `momentum_buffer`. `Adam` and `AdamW` keep `step`, `exp_avg` and `exp_avg_sq`.

`step` skips parameters without a gradient, creates missing state, and updates `p.data` in place under `no_grad`. The
assignment raises the parameter's version, so a retained graph from before the step refuses to run. `Adam` and `AdamW`
share `_adam_step`; they differ only in where weight decay enters.

`LRScheduler` in `optim/lr_scheduler.py` stores each group's initial rate and computes the current one from the epoch
number in closed form.

## Data loading

- `Dataset` needs `__len__` and `__getitem__`. `TensorDataset` holds arrays of equal length
  ([`src/diffcore/data/dataset.py`](../src/diffcore/data/dataset.py)).
- `DataLoader` ([`src/diffcore/data/dataloader.py`](../src/diffcore/data/dataloader.py)) draws one order of the samples per
  epoch, cuts it into batches and yields tensors. With `seed`, it owns a generator, so epoch *k* is the same in every run.
- For a `TensorDataset`, a batch is one indexing operation per array. Other datasets, and subclasses with their own
  `__getitem__`, are read sample by sample (D98).
- Floating data keeps its dtype and integers become int64 (D58). There are no worker processes.
- `load_mnist` ([`src/diffcore/data/mnist.py`](../src/diffcore/data/mnist.py)) looks in the cache, then tries two mirrors.
  Every file is compared with a pinned SHA-256 on each load, and a corrupt file raises.

## Checkpoints

`save` and `load` in [`src/diffcore/serialization.py`](../src/diffcore/serialization.py) write and read an uncompressed
`.npz` file, which is a ZIP archive of `.npy` arrays:

```text
model.npz                          optimizer.npz
  0.weight.npy                       state.0.step.npy
  0.bias.npy                         state.0.exp_avg.npy
  2.weight.npy                       state.0.exp_avg_sq.npy
  2.bias.npy                         param_groups.0.lr.npy
  __diffcore_meta__.npy              param_groups.0.params.npy
                                     ...
                                     __diffcore_meta__.npy
```

`__diffcore_meta__` is JSON stored as bytes, with `format_version`, `diffcore_version`, `kind` (`module` or
`optimizer`), and the dtype and shape of every array.

- **No pickle.** Loading a file cannot run code. An array of Python objects is refused.
- **Atomic.** `save` writes a temporary file and renames it, so an interrupted save never damages an existing checkpoint.
- **Checked.** `load` compares names, dtypes and shapes with the metadata and refuses foreign or damaged files.
  Optimizer checkpoints are checked for structure both before writing and after reading (D92).

The names come from `Module.state_dict` and `Optimizer.state_dict`. The file holds no code and no model structure: to
load a model, build it first and then call `model.load(path)`.

## Graph drawings

`to_dot` in [`src/diffcore/viz.py`](../src/diffcore/viz.py) follows the same links as the backward engine, from the output to
the leaves, and writes DOT text: boxes for tensors, ellipses for operations. It marks tensors whose gradient is the sum of
several paths. The output is the same for the same graph, so tests can compare it. `render` passes the text to the
Graphviz `dot` program. Drawing works after `backward`, because freeing a node keeps its links.

Examples: [a scalar expression](images/graphs/scalar_expression.svg), [an MLP](images/graphs/mlp_cross_entropy.svg) and
[a shared layer with a skip connection](images/graphs/shared_branching.svg).

## Memory

- **What a graph keeps alive.** Each result refers to its node, the node to its inputs and saved arrays, and so on back to
  the leaves. Holding the loss holds the whole graph.
- **When it is released.** Backward drops the saved arrays node by node. The rest goes when the last reference to the
  loss does. Nodes refer to their inputs but never to their result, so there are no reference cycles, and Python frees the
  graph at once without the garbage collector.
- **Views.** `transpose`, `reshape`, `broadcast_to` and basic indexing return views where NumPy does. They share the
  version counter of the original.
- **Copies.** `.grad` is copied when first written, so it never shares memory with a gradient that is still in use (D82).
  Index arrays, masks and class targets are copied for backward.
- **Convolution.** `conv2d` expands its input into a matrix of all windows, about `kh * kw / (sh * sw)` times the input.
  The matrix is temporary: the node saves only a view of the windows and the weight. See the memory note in
  [OPS.md](OPS.md).
- **`no_grad`** keeps no intermediate arrays at all.

`tests/integration/test_memory_budget.py` trains for many steps and checks that old graphs are gone and that peak memory
does not grow.

## One training step through the files

The model is `Sequential(Linear(784, 64), ReLU(), Linear(64, 10))`, trained with `CrossEntropyLoss` and `Adam`.

```python
import diffcore as dc
from diffcore import nn, optim
from diffcore.data import DataLoader, TensorDataset, synthetic

images, labels = synthetic.make_fake_digits(256, seed=0)
loader = DataLoader(TensorDataset(images, labels), batch_size=64, shuffle=True, seed=0)
model = nn.Sequential(nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

for inputs, targets in loader:                # 1
    optimizer.zero_grad()                     # 2
    loss = criterion(model(inputs), targets)  # 3 and 4
    loss.backward()                           # 5
    optimizer.step()                          # 6

assert loss.shape == () and loss.dtype == dc.float32
```

1. **Batch** (`data/dataloader.py`). `DataLoader.__iter__` takes the next part of the epoch's order. `DataLoader._fetch`
   indexes the image and label arrays with it, and `from_numpy` wraps the results: float32 `(N, 784)` and int64 `(N,)`.
   Neither requires a gradient.
2. **Reset** (`optim/optimizer.py`). `Optimizer.zero_grad` sets `.grad` of every parameter to `None`.
3. **Forward** (`nn/module.py`, `nn/layers.py`, `ops/`). `Sequential.forward` calls each layer in turn. `Linear.forward`
   checks the input size and computes `x @ self.weight.T + self.bias`, which records `Transpose`, `MatMul` and `Add`.
   `ReLU` records one node. Each goes through `Function.apply`. The first `MatMul` saves `x` and a view of the weight and
   notes the weight's version. The images need no gradient, so `needs_input_grad` is `(False, True)` there.
4. **Loss** (`nn/losses.py`, `functional.py`). `CrossEntropyLoss` calls `cross_entropy`, which checks the targets and
   records `CrossEntropy`, with one loss per sample, and then `Mean`. The loss is a float32 scalar at the end of nine
   nodes:

   ```text
   Transpose → MatMul → Add → ReLU → MatMul → Add → CrossEntropy → Mean
                                       ↑
                                     Transpose
   ```

5. **Backward** (`autograd.py`). The engine orders the graph, checks all nodes and starts with a gradient of 1. `Mean`
   spreads it as `1/N`. `CrossEntropy` returns `(softmax - onehot) * g`. `Add` passes the gradient on and reduces it to
   the shape of the bias with `unbroadcast`. `MatMul` returns the gradient of the weight view, and of its input where
   needed, and `Transpose` turns the former back. `ReLU` passes it where its output is positive. The four parameters
   receive their `.grad`, and every node frees its arrays.
6. **Update** (`optim/adam.py`). `_adam_step` updates `exp_avg` and `exp_avg_sq` from each `.grad`, corrects their bias
   and subtracts the step from `p.data` in place. The version of each parameter rises. Nothing is recorded, because the
   update works on arrays.

On the next pass `loss` is assigned again. The old graph then has no owner and is freed.

`training.fit` runs the same six steps, and adds the epoch loss, metrics, validation and the scheduler.
