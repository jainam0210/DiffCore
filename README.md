# DiffCore

A small deep learning framework written from scratch in Python on NumPy: tensors, dynamic graphs, reverse-mode
automatic differentiation, layers, optimizers and training. It runs on the CPU and is meant to be read.

DiffCore is an independent educational project. It is not affiliated with PyTorch or with Cornell's MiniTorch. Its API
and semantics follow PyTorch, which serves as the reference in the tests and is never imported by the library.

- **Every gradient rule is written here** and checked against finite differences and PyTorch. In float64 the largest
  relative difference from PyTorch is 5.6e-14 over 51 cases
  ([gradient accuracy](docs/BENCHMARK_RESULTS.md#gradient-accuracy)).
- **It trains MNIST to the same result as PyTorch** from the same start: at 1 thread, the mean test accuracies differ by
  at most 0.05 percentage points ([conclusions](docs/BENCHMARK_RESULTS.md#conclusions)).
- **It is slower than PyTorch.** At 1 thread an epoch takes 1.34 times as long for the MLP and 2.94 times as long for the
  CNN ([time](docs/BENCHMARK_RESULTS.md#time)).

**What it implements**

- *Tensors and autograd:* broadcasting, indexing, reductions, matrix products, convolution and pooling; `backward`,
  `no_grad`, `detach`, `retain_grad`; an error instead of a wrong gradient when a saved tensor has changed.
- *Models:* `Module`, `Sequential`, `ModuleList`, `Linear`, `Conv2d`, pooling, `BatchNorm1d`, `LayerNorm`, `Dropout`,
  activations, six losses, Xavier and He initialisation.
- *Training:* SGD, Adam, AdamW, three learning-rate schedulers, `DataLoader`, MNIST, `fit` and `evaluate`, metrics,
  checkpoints without pickle, and graph drawings.

## Install

Python 3.11 or newer, `git` and `make`. CI tests 3.11 and 3.14 on Linux.

```bash
git clone https://github.com/jainam0210/DiffCore.git
cd DiffCore
python3 -m venv .venv
source .venv/bin/activate
make install
```

NumPy is the only dependency of the library itself. `make install` also adds the tools for tests, plots and benchmarks;
`pip install .` installs the library alone. Drawing graphs needs the Graphviz `dot` program.

## Quick start

A tensor with `requires_grad=True` records the operations applied to it. `backward` fills in the gradients:

```python
import diffcore as dc

x = dc.tensor(2.0, requires_grad=True, name="x")
y = dc.tensor(3.0, requires_grad=True, name="y")
z = x * y + x**2
z.backward()
print(z.item(), x.grad, y.grad)  # dz/dx = y + 2x, dz/dy = x
```

```text
10.0 7.0 2.0
```

A training loop looks as it does in PyTorch. This one uses generated 28x28 images, so it needs no download:

```python
import diffcore as dc
from diffcore import nn, optim
from diffcore.data import DataLoader, TensorDataset, synthetic

dc.manual_seed(0)
images, labels = synthetic.make_fake_digits(2000, seed=0)  # float32 (N, 784), int64 (N,)
loader = DataLoader(TensorDataset(images, labels), batch_size=64, shuffle=True, seed=0)

model = nn.Sequential(nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(3):
    model.train()
    for inputs, targets in loader:
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()

model.eval()
test_images, test_labels = synthetic.make_fake_digits(500, seed=1)
with dc.no_grad():
    predictions = model(dc.tensor(test_images)).argmax(axis=1)
print(f"test accuracy {(predictions.data == test_labels).mean():.2f}")
```

```text
test accuracy 1.00
```

The generated digits are easy on purpose. For the real data, use `load_mnist("train")` and `load_mnist("test")` from
`diffcore.data`, or run the full example, which also saves, reloads and predicts. The first command is a short trial, the
second the full run:

```bash
python examples/mnist_mlp.py --limit 10000 --skip-test --epochs 1
python examples/mnist_mlp.py
```

MNIST is downloaded once. The examples without `mnist` in their name, such as `python examples/xor.py`, need no download.
Every example writes its plots and a record of the run to `runs/<name>/<time>/`.

<p align="center">
  <img src="docs/images/graphs/scalar_expression.svg" width="300"
       alt="Graph of z = x * y + x ** 2 with the values and gradients of x and y">
</p>

`dc.viz.render(z, "graph.svg")` draws the graph of the first example (here in float64). `x` is used twice, so its gradient is the sum over
two paths. A larger drawing shows an [MLP with cross-entropy](docs/images/graphs/mlp_cross_entropy.svg).

![First eight MNIST test images with the label predicted by the example MLP](docs/images/mnist_mlp_predictions.png)

The first eight MNIST test images, as classified by the example MLP.

## Results

All numbers come from one laptop (Intel Core Ultra 7 155H) and are copied from
[docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md), which is generated from committed raw files.

### MNIST accuracy

In the comparison, DiffCore and PyTorch start from the same weights and see the same batches. The final example runs are
DiffCore only, with the number of epochs tuned on the validation split.

| Model | Run | Epochs | Test accuracy | Source |
|---|---|---:|---:|---|
| MLP, DiffCore | comparison, mean of seeds 0, 1 and 2 (range) | 5 | 0.9740 (0.9721–0.9750) | [headline](docs/BENCHMARK_RESULTS.md#headline) |
| MLP, PyTorch | comparison, mean of seeds 0, 1 and 2 (range) | 5 | 0.9745 (0.9718–0.9759) | [headline](docs/BENCHMARK_RESULTS.md#headline) |
| CNN, DiffCore | comparison, mean of seeds 0, 1 and 2 (range) | 5 | 0.9860 (0.9838–0.9878) | [headline](docs/BENCHMARK_RESULTS.md#headline) |
| CNN, PyTorch | comparison, mean of seeds 0, 1 and 2 (range) | 5 | 0.9864 (0.9860–0.9868) | [headline](docs/BENCHMARK_RESULTS.md#headline) |
| MLP, DiffCore | final example, seed 0 | 7 | 0.9791 | [final example runs](docs/BENCHMARK_RESULTS.md#final-example-runs-tuned-settings) |
| CNN, DiffCore | final example, seed 0 | 5 | 0.9863 | [final example runs](docs/BENCHMARK_RESULTS.md#final-example-runs-tuned-settings) |

### Speed and memory against PyTorch

A ratio above 1 means that DiffCore takes longer.

| Measurement | MLP | CNN | Source |
|---|---:|---:|---|
| Parameters | 109,386 | 52,138 | [headline](docs/BENCHMARK_RESULTS.md#headline) |
| Epoch time, DiffCore / PyTorch, 1 thread | 1.34 | 2.94 | [time](docs/BENCHMARK_RESULTS.md#time) |
| Epoch time, DiffCore / PyTorch, default threads | 1.36 | 6.44 | [time](docs/BENCHMARK_RESULTS.md#time) |
| Peak memory in training, DiffCore, MiB | 248.2 | 257.7 | [MNIST, 1 thread](docs/BENCHMARK_RESULTS.md#mnist-1-thread-headline) |
| Peak memory in training, PyTorch, MiB | 542.3 | 556.8 | [MNIST, 1 thread](docs/BENCHMARK_RESULTS.md#mnist-1-thread-headline) |
| Memory before training, DiffCore, MiB | 247.4 | 247.8 | [MNIST, 1 thread](docs/BENCHMARK_RESULTS.md#mnist-1-thread-headline) |
| Memory before training, PyTorch, MiB | 530.7 | 530.9 | [MNIST, 1 thread](docs/BENCHMARK_RESULTS.md#mnist-1-thread-headline) |

Memory is the resident memory of the whole process. Nearly all of it is there before the first step: the interpreter,
the data and the libraries, including PyTorch in its own runs. The table therefore does not show that DiffCore needs
less memory to train ([memory](docs/BENCHMARK_RESULTS.md#memory)).

| Single operations, forward and backward, 1 thread | DiffCore / PyTorch | Source |
|---|---:|---|
| All 18 cells | 0.497 to 9.58 | [op microbenchmarks](docs/BENCHMARK_RESULTS.md#op-microbenchmarks) |
| Matrix products | 0.874 to 1.12 | [op microbenchmarks](docs/BENCHMARK_RESULTS.md#op-microbenchmarks) |
| Slowest, `relu` on 1024 x 1024 | 9.58 | [op microbenchmarks](docs/BENCHMARK_RESULTS.md#op-microbenchmarks) |

DiffCore is faster in 7 of the 18 cells, all of them on 64 x 64 tensors
([op microbenchmarks](docs/BENCHMARK_RESULTS.md#op-microbenchmarks)).

### Set the number of threads

Set the BLAS thread count before Python starts:

```bash
export OPENBLAS_NUM_THREADS=4
```

Without it, OpenBLAS starts one thread per logical CPU. On the test machine a DiffCore epoch then takes 1.28 times (MLP)
and 1.99 times (CNN) as long as at 1 thread ([time](docs/BENCHMARK_RESULTS.md#time)). Between 1 and 4 threads the
differences are about as large as the noise; decision D105 and
[docs/LIMITATIONS.md](docs/LIMITATIONS.md#more-blas-threads-can-make-training-slower) have the measurements.

## How correctness is verified

| Method | What it does | Result | Source |
|---|---|---|---|
| Gradient check | compares each backward rule with central differences in float64 | in the gradient benchmark: largest relative error 3.0e-07 over 51 cases | [gradient accuracy](docs/BENCHMARK_RESULTS.md#gradient-accuracy) |
| PyTorch reference tests | same inputs and weights in both; values, gradients and optimizer steps must agree | in the gradient benchmark, float64: identical in 35 of 51 cases, largest relative difference 5.6e-14 | [gradient accuracy](docs/BENCHMARK_RESULTS.md#gradient-accuracy) |
| Blind suites | two rounds of tests written from the specification and design decisions only | part of `make ref` | [SPEC.md](SPEC.md) |
| Mutation audit | breaks the code on purpose; a test must fail | first run: 85 of 89 mutants caught; after new tests: 90 of 90 | [mutation audit](docs/MUTATION_AUDIT.md) |
| Independent review | a review of the whole repository at one commit | 26 findings (5 High, 20 Medium, 1 Low): 25 fixed, 1 deferred | [REVIEW.md](REVIEW.md) |

The deferred finding is about speed, not results: backward through many `split` chunks takes quadratic time.

```bash
make check                   # lint and all fast tests, without PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu
make ref                     # reference and blind tests against PyTorch
```

## Features and their tests

Each row is one item of the acceptance list in [SPEC.md](SPEC.md), section 3. All of them are implemented.

| Feature | Tests |
|---|---|
| **Tensors and operations** | |
| Tensor class, constructors, dtypes and conversions | [test_tensor.py](tests/unit/test_tensor.py), [test_dtypes.py](tests/unit/test_dtypes.py), [test_protocols.py](tests/unit/test_protocols.py) |
| Differentiable operations and their conventions | [test_ops.py](tests/gradcheck/test_ops.py), [test_ops_elementwise.py](tests/gradcheck/test_ops_elementwise.py), [test_ops_reduce.py](tests/gradcheck/test_ops_reduce.py), [test_ops_linalg.py](tests/gradcheck/test_ops_linalg.py), [test_ops_shape.py](tests/gradcheck/test_ops_shape.py), [test_ops_conventions.py](tests/unit/test_ops_conventions.py) |
| Broadcasting with one shared `unbroadcast` | [test_broadcast.py](tests/unit/test_broadcast.py), [test_broadcasting.py](tests/gradcheck/test_broadcasting.py) |
| Indexing and slicing, repeated indices included | [test_ops_index.py](tests/gradcheck/test_ops_index.py) |
| **Autograd** | |
| Dynamic graph, topological order, one visit per node | [test_autograd.py](tests/unit/test_autograd.py) |
| Scalar backward and explicit upstream gradients | [test_autograd.py](tests/unit/test_autograd.py), [test_autograd_reference.py](tests/reference/test_autograd_reference.py) |
| Shared nodes, branches and shared parameters | [test_autograd.py](tests/unit/test_autograd.py) |
| Accumulation, `zero_grad`, `retain_grad`, `detach`, graph freeing | [test_autograd.py](tests/unit/test_autograd.py) |
| Detection of tensors changed before backward | [test_versioning.py](tests/unit/test_versioning.py) |
| `no_grad`, `enable_grad`, `set_grad_enabled` | [test_autograd.py](tests/unit/test_autograd.py) |
| Graphs 100,000 operations deep | [test_autograd.py](tests/unit/test_autograd.py) |
| **Numerical stability** | |
| Stable softmax, log-softmax, logsumexp, sigmoid and losses | [test_stability.py](tests/unit/test_stability.py), [test_ops_activation.py](tests/gradcheck/test_ops_activation.py) |
| Behaviour at extreme, infinite and nan inputs | [test_stability.py](tests/unit/test_stability.py), [test_stability_reference.py](tests/reference/test_stability_reference.py) |
| **Neural networks** | |
| `Module`, `Parameter`, buffers, containers, `state_dict` | [test_module.py](tests/unit/test_module.py) |
| `Linear`, `Dropout`, `Flatten`, activations | [test_layers.py](tests/unit/test_layers.py), [test_nn_reference.py](tests/reference/test_nn_reference.py) |
| `Conv2d`, `MaxPool2d`, `AvgPool2d` | [test_conv.py](tests/unit/test_conv.py), [test_ops_conv.py](tests/gradcheck/test_ops_conv.py), [test_cnn_reference.py](tests/reference/test_cnn_reference.py) |
| `BatchNorm1d`, `LayerNorm` | [test_norm.py](tests/unit/test_norm.py), [test_norm_gradcheck.py](tests/gradcheck/test_norm_gradcheck.py), [test_norm_reference.py](tests/reference/test_norm_reference.py) |
| Xavier, He and basic initialisers | [test_init.py](tests/unit/test_init.py), [test_init_reference.py](tests/reference/test_init_reference.py) |
| MSE, L1, BCE, BCE with logits, cross-entropy, NLL | [test_losses.py](tests/unit/test_losses.py), [test_functional_gradcheck.py](tests/gradcheck/test_functional_gradcheck.py), [test_functional_reference.py](tests/reference/test_functional_reference.py) |
| **Optimisation** | |
| SGD, Adam, AdamW | [test_optim.py](tests/unit/test_optim.py), [test_optim_reference.py](tests/reference/test_optim_reference.py) |
| StepLR, ExponentialLR, CosineAnnealingLR | [test_lr_scheduler.py](tests/unit/test_lr_scheduler.py), [test_lr_scheduler_reference.py](tests/reference/test_lr_scheduler_reference.py) |
| Bitwise identical resumption from a checkpoint | [test_resume.py](tests/integration/test_resume.py) |
| **Data, training and tools** | |
| `Dataset`, `TensorDataset`, `DataLoader`, synthetic data | [test_data.py](tests/unit/test_data.py), [test_synthetic.py](tests/unit/test_synthetic.py) |
| MNIST with mirrors, checksums and a validation split | [test_mnist.py](tests/unit/test_mnist.py) |
| `fit`, `evaluate`, run records, metrics | [test_training.py](tests/unit/test_training.py), [test_metrics.py](tests/unit/test_metrics.py) |
| Checkpoints as `.npz` and JSON, without pickle | [test_serialization.py](tests/unit/test_serialization.py) |
| Graph drawings as DOT and SVG | [test_viz.py](tests/unit/test_viz.py) |
| Constant memory over many training steps | [test_memory_budget.py](tests/integration/test_memory_budget.py) |
| All example scripts | [test_examples.py](tests/integration/test_examples.py) |

## Limitations

- CPU only, with tensors in float32, float64, int32, int64 and bool.
- No higher-order derivatives and no in-place tensor operations.
- No dilated or grouped convolution and no `BatchNorm2d`.
- Every operation has a fixed Python cost, so many small operations are slow. Convolution needs memory for every window
  of its input at once.
- A write straight into a tensor's array (`t.data[0] = 1`) cannot be detected, unlike an assignment to `t.data`.

[docs/LIMITATIONS.md](docs/LIMITATIONS.md) gives the reason, the measurements and a workaround for each.

## MNIST data and its licence

MNIST was made by Yann LeCun and Corinna Cortes and is licensed under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). `load_mnist` downloads it from a public mirror, checks
every file against a pinned SHA-256 and keeps it in `~/.cache/diffcore/mnist`, or in the folder named by
`DIFFCORE_DATA`. The data set is never committed to this repository. The picture of eight digits above, also
kept with the raw results, is taken from it and carries the same licence.

## Project layout

```text
src/diffcore/
  tensor.py          Tensor, constructors, operators
  autograd.py        graph nodes, backward engine, grad mode
  _broadcast.py      unbroadcast
  ops/               one Function class per operation: forward and backward
  functional.py      losses, normalisation, dropout, linear
  nn/                modules, layers, losses, initialisers
  optim/             SGD, Adam, AdamW, schedulers
  data/              datasets, loader, MNIST, synthetic data
  training.py        fit, evaluate, run records
  metrics.py  random.py  serialization.py  testing.py  viz.py
tests/               unit, gradcheck, reference, blind, integration, docs
examples/            linear and logistic regression, XOR, spirals, initialisation, MNIST
benchmarks/          benchmark scripts and the raw results
scripts/             final measurement run, report generator, diagnostics
docs/                see below
```

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | how the parts fit together, and one training step through the files |
| [Learning guide](docs/LEARNING_GUIDE.md) | fifteen stages through the source, with worked examples and exercises |
| [Mathematical foundations](docs/MATHEMATICAL_FOUNDATIONS.md) | the derivation of every gradient, linked to its code |
| [Technical Q&A](docs/TECHNICAL_QA.md) | questions and answers about the design, and lessons learned |
| [API](docs/API.md) | the public names and signatures |
| [Operations](docs/OPS.md) | conventions, edge cases and numerical stability of each operation |
| [Design decisions](docs/DESIGN_DECISIONS.md) | what was decided, why, and what was rejected |
| [Benchmark results](docs/BENCHMARK_RESULTS.md) | speed, memory, accuracy and how they were measured |
| [Limitations](docs/LIMITATIONS.md) | what is missing or slow, and what to do instead |
| [Mutation audit](docs/MUTATION_AUDIT.md) | every deliberate bug and the test that caught it |
| [Hands-on issues](docs/HANDS_ON_ISSUES.md) | what using the library by hand turned up, and the fixes |
| [Review](REVIEW.md) | the findings of the independent review and their fixes |
| [Specification](SPEC.md) | the scope and the acceptance criteria |
| [CLAUDE.md](CLAUDE.md), [AGENTS.md](AGENTS.md) | the rules for coding agents that work on this repository |

## Licence

[MIT](LICENSE). The influences on the design are credited in decision D31 of
[docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md).
