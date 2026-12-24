# Learning guide: from tensors to MNIST

Fifteen stages through the real source files. Each one builds only on the ones before it. At the end you should be able to open any
file in `src/diffcore/`, say why each part is there, and work its numbers out by hand. The derivations are in
[MATHEMATICAL_FOUNDATIONS.md](MATHEMATICAL_FOUNDATIONS.md) ("Maths §n" below), and the binding design choices are in
[DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) (D-numbers).

**How to use a stage**

1. Read the listed functions in order, with the file open. They are short.
2. Work the example **on paper first**, then run it. Every Python block runs on its own, and the text block below it is its exact output
   (`tests/docs/test_doc_examples.py` checks both).
3. Do the exercises before opening the answers.
4. When a part is done, test yourself with [TECHNICAL_QA.md](TECHNICAL_QA.md): questions on the same topics, each with a short answer first. Say your own answer aloud before you read it.

**Setup:** `make install`, then `make check`. Nothing here needs a GPU or PyTorch, and no dataset is downloaded until the last part of stage 12.

| Part | Stages |
|---|---|
| Values and ops | [1 Tensors](#stage-1-tensors), [2 Basic ops](#stage-2-basic-ops) |
| The engine | [3 Graph construction](#stage-3-graph-construction), [4 Chain rule](#stage-4-the-chain-rule-on-a-graph), [5 Reverse mode](#stage-5-reverse-mode), [6 Broadcasting](#stage-6-broadcasting), [7 Accumulation](#stage-7-accumulation) |
| Models | [8 Matmul](#stage-8-matmul), [9 Layers](#stage-9-layers), [10 Losses](#stage-10-losses) |
| Training | [11 Optimizers](#stage-11-optimizers), [12 Training loops and MNIST](#stage-12-training-loops-and-mnist) |
| Doing it properly | [13 Numerical stability](#stage-13-numerical-stability), [14 Evaluation](#stage-14-evaluation), [15 Benchmarking](#stage-15-benchmarking) |
| Practice | [Debugging walkthroughs](#debugging-walkthroughs) |

## Stage 1: Tensors

**Why it exists.** NumPy stores numbers and does fast arithmetic, but an array does not remember where it came from. A `Tensor` is an array plus
the few fields that differentiation needs: whether it wants a gradient, the gradient itself, and the op that produced it.

**Read, in order**

1. [`src/diffcore/tensor.py`](../src/diffcore/tensor.py): `Tensor`, `Tensor.__init__`, `Tensor._make`. The state is the array (`_data`, reached
   through the property `data`), a version counter, `_requires_grad`, `grad`, `_ctx`, `name` and one flag for `retain_grad`. Assigning to `data` raises the version; stage 5 shows why that matters (D81).
2. The same file: `_to_array` and `_check_array` hold the dtype rules, `Tensor.requires_grad` the "floating only" rule.
3. [`src/diffcore/tensor.py`](../src/diffcore/tensor.py): `Tensor.__add__`, `Tensor.__radd__`, `Tensor._compare`. Operators only forward to ops.
   Comparisons return plain bool tensors.

**Worked example.** Predict each dtype before you run it. Python floats become float32, NumPy arrays keep their dtype, and Python ints become
int64. A Python scalar never upcasts a tensor (D5), and an int too large for int64 raises `OverflowError` (D86).

```python
import numpy as np

import diffcore as dc

a = dc.tensor([1.0, 2.0])
b = dc.tensor(np.array([1.0, 2.0]))
labels = dc.tensor([3, 4])
print(a.dtype, b.dtype, labels.dtype)
print((a * 2.0).dtype, (a * b).dtype)

w = dc.tensor([1.0, 2.0], requires_grad=True)
print("leaf:", w.is_leaf, w.grad, w._ctx)
print("result:", w * 2)

try:
    dc.tensor([1, 2], requires_grad=True)
except TypeError as error:
    print("TypeError:", error)
```

```text
float32 float64 int64
float32 float64
leaf: True None None
result: tensor([2., 4.], dtype=float32, requires_grad=True, grad_fn=<Mul>)
TypeError: only floating tensors can require gradients, got dtype int64
```

**Exercises**

1. `dc.tensor(array)`, `dc.from_numpy(array)`, `t.numpy()` and `t.detach()`: which share memory with their source?
2. What is the dtype of `dc.tensor([1.0]) * np.float64(2.0)`? Why does it differ from multiplying by `2.0`?
3. `==` is elementwise on tensors. How can a tensor still be a dictionary key?

<details>
<summary>Answers</summary>

1. `from_numpy` and `detach` share. `dc.tensor` and `numpy()` copy.
2. float64. A NumPy scalar carries a dtype, so NumPy 2 promotes. A Python float is "weak" and adopts the tensor's dtype.
3. `__hash__` is `object.__hash__`, so the hash is the object's identity (D7).

```python
import numpy as np

import diffcore as dc

array = np.zeros(2)
copied, shared = dc.tensor(array), dc.from_numpy(array)
array[0] = 7.0
assert copied.data[0] == 0.0 and shared.data[0] == 7.0
assert shared.detach().data is shared.data
assert shared.numpy() is not shared.data

t = dc.tensor([1.0])
assert (t * np.float64(2.0)).dtype == dc.float64
assert (t * 2.0).dtype == dc.float32
assert {t: "found"}[t] == "found"
```

</details>

**Common mistakes**

- Expecting `t.numpy()` to share memory, as in PyTorch. It copies, so writing to it changes nothing.
- Mixing one float64 array into a float32 model. The results become float64 without an error, only slower.
- Writing `if t:` for a tensor with more than one element. It raises, because the answer is ambiguous.

## Stage 2: Basic ops

**Why it exists.** Backpropagation needs, for every op, a forward computation and a rule that turns an output gradient into input gradients.
DiffCore keeps both in one class, so each rule can be read and tested alone.

**Read, in order**

1. [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Context`, `Context.save_for_backward`, `Context.saved_tensors`, `Function`.
2. [`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Add`, `Mul`, `Div`, `Exp`, `Log`. Ignore `unbroadcast` until stage 6: for
   equal shapes it returns its input.
3. The same file: `Pow` is the hardest elementwise rule. Its two masks are torch's conventions at zero (D40).

**Worked example.** Call an op by hand, without the engine. For $y = ab$ the local derivatives are $b$ and $a$, so with upstream gradient $g$ the
rule returns $(g b, g a)$. Here $a = (2, 3)$, $b = (5, 7)$ and $g = (1, 10)$, which gives $(5, 70)$ and $(2, 30)$.

```python
import numpy as np

from diffcore.ops.elementwise import Mul

a, b, g = np.array([2.0, 3.0]), np.array([5.0, 7.0]), np.array([1.0, 10.0])
node = Mul()  # one object is both the ctx and, later, the graph node
print("forward ", Mul.forward(node, a, b).tolist())
node.needs_input_grad = (True, True)  # apply() normally fills this in
grad_a, grad_b = Mul.backward(node, g)
print("backward", grad_a.tolist(), grad_b.tolist())
```

```text
forward  [10.0, 21.0]
backward [5.0, 70.0] [2.0, 30.0]
```

**Exercises**

1. For $y = a / b$ at $a = 6$, $b = 3$, $g = 1$, compute both gradients by hand.
2. What must `Add`, `Exp` and `Log` save for backward, and why does each choose that?
3. Write a `Square` op as a `Function` and check it with `gradcheck`.

<details>
<summary>Answers</summary>

1. $g / b = 1/3$ and $-g a / b^2 = -6/9 = -2/3$.
2. `Add` saves only the two shapes, because its local derivatives are 1. `Exp` saves its output, because the derivative **is** the output. `Log` saves
   its input, because the derivative is $1/a$.
3. See below. The rule is $g \cdot 2a$.

```python
import diffcore as dc
from diffcore.autograd import Function


class Square(Function):
    @staticmethod
    def forward(ctx, a):
        ctx.save_for_backward(a)
        return a * a

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        return (2 * a * g,)  # a tuple, one entry per input


x = dc.tensor([1.0, -2.0, 3.0], dtype=dc.float64, requires_grad=True)
assert dc.testing.gradcheck(Square.apply, [x])

p, q = dc.tensor(6.0, requires_grad=True), dc.tensor(3.0, requires_grad=True)
(p / q).backward()
assert round(p.grad.item(), 4) == 0.3333 and round(q.grad.item(), 4) == -0.6667
```

</details>

**Common mistakes**

- Forgetting to multiply by `g`. The rule then works when the op is last in the graph and fails everywhere else.
- Returning a bare array instead of a tuple. The engine raises and names the op.
- Storing an array as `ctx.a = a`. It works, but `Context.free` cannot release it. Arrays go through `save_for_backward`. Shapes and small
  parameters may be attributes.

## Stage 3: Graph construction

**Why it exists.** To run rules backwards, something must remember which ops ran, on what, in which order. DiffCore records this while your code runs. The graph
is therefore **dynamic**: Python `if` and `for` need no special support, because only the ops that actually ran are recorded.

**Read, in order**

1. [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Function.apply`. This is the most important function in the project. It unwraps tensors to arrays,
   runs `forward`, and links a node only if grad mode is on, some input requires grad, and the output is floating. When it records, it also copies plain ndarray operands (D82) and notes the version
   of every tensor whose memory was saved (D81), so that stage 5 can refuse a graph whose inputs have changed.
2. The same file: `_GradMode`, `_GradModeGuard` and `no_grad` are the switch that `apply` reads.
3. [`src/diffcore/viz.py`](../src/diffcore/viz.py): `to_dot`, `render`. They walk the same links and draw them.

**Worked example.** $z = xy + x^2$ again. The result points to its node (`_ctx`), a node points to its input tensors (`inputs`), and so on down to the leaves.
Links go from outputs to inputs only.

```python
import diffcore as dc

x = dc.tensor(2.0, requires_grad=True, name="x")
y = dc.tensor(3.0, requires_grad=True, name="y")
z = x * y + x**2


def show(t, indent=0):
    label = t.name or f"[{t._ctx.name}]"
    print("  " * indent + f"{label} = {t.item()}")
    if t._ctx is not None:
        for parent in t._ctx.parents:
            show(parent, indent + 1)


show(z)
print("Pow inputs:", [None if t is None else t.name for t in z._ctx.inputs[1]._ctx.inputs])

with dc.no_grad():
    silent = x * y
print("under no_grad:", silent.requires_grad, silent._ctx)
```

```text
[Add] = 10.0
  [Mul] = 6.0
    x = 2.0
    y = 3.0
  [Pow] = 4.0
    x = 2.0
Pow inputs: ['x', None]
under no_grad: False None
```

`x` is printed twice but is one object. The structure is a directed acyclic graph, not a tree. The `None` is the Python scalar 2: it keeps its place in `inputs`,
so that `backward` can return one slot per argument (D42).

To see it drawn, call `dc.viz.render(z, "graph.svg")`. That needs the Graphviz `dot` binary. Committed examples are in `docs/images/graphs/`.

**Exercises**

1. For `c = dc.tensor(5.0)`, `u = c * 2` and `v = x * c` with `x` requiring grad: which are leaves, and which require grad?
2. What does `(x > 0)` record?
3. After `h = x * 3; k = h.detach() * x; k.backward()`, what is `x.grad` at $x = 2$?

<details>
<summary>Answers</summary>

1. `c` and `u` are leaves that do not require grad: nothing upstream needs a gradient, so no node was built. `v` is not a leaf and requires grad.
2. Nothing. The output is bool.
3. `h.detach()` is the constant 6, so $dk/dx = 6$. Without `detach`, $k = 3x^2$ and the answer would be 12.

```python
import diffcore as dc

x = dc.tensor(2.0, requires_grad=True)
c = dc.tensor(5.0)
u, v = c * 2, x * c
assert c.is_leaf and u.is_leaf and not u.requires_grad
assert not v.is_leaf and v.requires_grad
assert (x > 0).is_leaf

h = x * 3
(h.detach() * x).backward()
assert x.grad == 6.0
```

</details>

**Common mistakes**

- Collecting `losses.append(loss)`. Each loss keeps its whole graph reachable. Append `loss.item()`.
- Running evaluation without `no_grad`. The values are right, but every batch builds a graph for nothing.
- Computing part of the model in NumPy through `.data`. The recorded path ends there and earlier parameters receive no gradient.

## Stage 4: The chain rule on a graph

**Why it exists.** Stage 2 gave the local rules and stage 3 the wiring. The chain rule says how to combine them: multiply along a path, add over paths. Do it by hand
once and the engine has no mystery left.

**Read, in order**

1. Maths [§1](MATHEMATICAL_FOUNDATIONS.md#1-the-chain-rule).
2. [`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Sub.backward`, `Pow.backward`.
3. [`src/diffcore/tensor.py`](../src/diffcore/tensor.py): `Tensor.retain_grad`. Intermediate gradients are discarded unless you ask for them.

**Worked example.** One neuron with squared error, $L = (wx + b - t)^2$ at $w = 2$, $x = 3$, $b = 1$, $t = 5$.

| Forward | Value | Backward | Value |
|---|---|---|---|
| $p = wx$ | 6 | $\bar{L}$ | 1 |
| $q = p + b$ | 7 | $\bar{r} = 2r$ | 4 |
| $r = q - t$ | 2 | $\bar{q} = \bar{r}$ | 4 |
| $L = r^2$ | 4 | $\bar{p} = \bar{q}$, $\bar{b} = \bar{q}$ | 4, 4 |
| | | $\bar{w} = \bar{p} x$ | 12 |

```python
import diffcore as dc

w = dc.tensor(2.0, requires_grad=True)
b = dc.tensor(1.0, requires_grad=True)
x, t = 3.0, 5.0
p = w * x
q = p + b
r = q - t
loss = r**2
for node in (p, q, r):
    node.retain_grad()
loss.backward()
print("forward ", [v.item() for v in (p, q, r, loss)])
print("backward", [v.grad.item() for v in (r, q, p)])
print("w.grad", w.grad.item(), "b.grad", b.grad.item())
```

```text
forward  [6.0, 7.0, 2.0, 4.0]
backward [4.0, 4.0, 4.0]
w.grad 12.0 b.grad 4.0
```

**Exercises**

1. Change $t$ to 10. Predict all gradients.
2. Put a sigmoid after $q$: $L = (\sigma(q) - t)^2$ with $q = 0$ and $t = 1$. Find $\bar{q}$.
3. Take one gradient step on $w$ and $b$ from the worked example with learning rate 0.05. What is the new loss?

<details>
<summary>Answers</summary>

1. $r = -3$, so $\bar{r} = \bar{q} = \bar{p} = \bar{b} = -6$ and $\bar{w} = -18$.
2. $\sigma(0) = 0.5$, so $\bar{\sigma} = 2(0.5 - 1) = -1$. Then $\bar{q} = -1 \cdot 0.5 \cdot 0.5 = -0.25$.
3. $w = 2 - 0.6 = 1.4$ and $b = 1 - 0.2 = 0.8$. The prediction is $4.2 + 0.8 = 5$, which is exactly the target, so the loss is 0.

```python
import diffcore as dc

w = dc.tensor(2.0, requires_grad=True)
b = dc.tensor(1.0, requires_grad=True)
((w * 3.0 + b - 10.0) ** 2).backward()
assert (w.grad, b.grad) == (-18.0, -6.0)

q = dc.tensor(0.0, requires_grad=True)
((q.sigmoid() - 1.0) ** 2).backward()
assert q.grad == -0.25

assert abs(1.4 * 3.0 + 0.8 - 5.0) < 1e-12
```

</details>

**Common mistakes**

- Reading `p.grad` without `retain_grad()`. It is `None` for every non-leaf.
- Evaluating a local derivative at the updated value instead of the value from the forward pass. This is why ops save arrays, and why parameters must not
  change between forward and backward.

## Stage 5: Reverse mode

**Why it exists.** By hand you chose the order. The engine needs a rule for it: a node may run only when its **total** upstream gradient is known, which means after
everything that used its output. A reversed topological order guarantees that.

**Read, in order**

1. Maths [§2](MATHEMATICAL_FOUNDATIONS.md#2-forward-mode-and-reverse-mode) and [§3](MATHEMATICAL_FOUNDATIONS.md#3-jacobians-and-vector-jacobian-products).
2. [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `_topological_order`, `_root_gradient`, `backward`.
3. [`tests/unit/test_autograd.py`](../tests/unit/test_autograd.py): `test_shared_node_backward_runs_once`, `test_depth_100000_chain`.

**Worked example.** The engine in about 20 lines. The real `backward` adds an iterative traversal (Python's recursion limit would stop this version at a depth of
about a thousand), shape and dtype checks, a check that no saved tensor was overwritten since the forward pass (D81), accumulation into `.grad`, and freeing.

```python
import numpy as np

import diffcore as dc


def mini_backward(root):
    order, visited = [], set()

    def visit(t):  # depth-first: a tensor is appended after all its inputs
        if id(t) in visited or not t.requires_grad:
            return
        visited.add(id(t))
        for parent in t._ctx.parents if t._ctx else ():
            visit(parent)
        order.append(t)

    visit(root)
    grads = {id(root): np.ones_like(root.data)}
    for t in reversed(order):
        g = grads[id(t)]  # complete: every user of t has already run
        print(f"{t.name or t._ctx.name:4s} g = {g}")
        if t._ctx is None:
            continue
        for parent, pg in zip(t._ctx.inputs, t._ctx.backward(t._ctx, g)):
            if pg is not None:
                grads[id(parent)] = grads.get(id(parent), 0) + pg
    return grads


x = dc.tensor(2.0, requires_grad=True, name="x")
y = dc.tensor(3.0, requires_grad=True, name="y")
z = x * y + x**2
grads = mini_backward(z)

z.backward()  # the real engine agrees
assert grads[id(x)] == x.grad == 7.0
assert grads[id(y)] == y.grad == 2.0
```

```text
Add  g = 1.0
Pow  g = 1.0
Mul  g = 1.0
y    g = 2.0
x    g = 7.0
```

`x` comes after both `Pow` and `Mul`, and by then its gradient is complete: $4 + 3 = 7$.

**Exercises**

1. Why would breadth-first order from the output be wrong? Give a graph.
2. What does `(x * 2).backward()` do when `x` has shape `(3,)`? How do you fix it?
3. Why does a second `z.backward()` raise, and what does `retain_graph=True` cost?

<details>
<summary>Answers</summary>

1. Take `h = x * 2; z = h.exp().exp() * h`. `h` is one step from `z` directly and three steps through the exponentials. Breadth-first order handles `h` before the
   inner `exp` has sent its share, so `h`'s rule would run with a partial gradient.
2. It raises: only a one-element output has a natural upstream gradient of 1. Pass `gradient=` with shape `(3,)`, or reduce to a scalar first.
3. The first pass freed the saved arrays (D9). `retain_graph=True` keeps them, which costs their memory until the graph itself is garbage-collected.

```python
import numpy as np

import diffcore as dc

x = dc.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x * 2
try:
    y.backward()
except RuntimeError as error:
    assert "pass gradient=" in str(error)
else:
    raise AssertionError("expected an error")
y.backward(np.array([1.0, 0.0, 10.0]))
assert x.grad.tolist() == [2.0, 0.0, 20.0]
try:
    y.backward(np.ones(3))
except RuntimeError as error:
    assert "retain_graph=True" in str(error)
else:
    raise AssertionError("expected an error")
```

</details>

**Common mistakes**

- Thinking the engine computes Jacobians. Each rule returns a vector-Jacobian product, and no Jacobian is ever built.
- Adding `retain_graph=True` to silence the second-backward error. The usual cause is a graph that was accidentally reused, such as a loss computed once outside the loop.
- Changing weights between a forward pass and its `backward`, by `optimizer.step()` or `load_state_dict`. The saved values would no longer match, so `backward` raises and asks for a
  new forward pass (D81).

## Stage 6: Broadcasting

**Why it exists.** Broadcasting is what lets one bias vector serve a whole batch. In the backward pass that vector must receive one gradient of its own shape, so
the copies have to be summed again. Forgetting this is the classic bug of hand-written autodiff.

**Read, in order**

1. Maths [§4](MATHEMATICAL_FOUNDATIONS.md#4-broadcasting-and-unbroadcast).
2. [`src/diffcore/_broadcast.py`](../src/diffcore/_broadcast.py): `unbroadcast`.
3. [`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Add.backward`, `Mul.backward`. Note the order: multiply by the local derivative, then unbroadcast.
4. [`tests/unit/test_broadcast.py`](../tests/unit/test_broadcast.py): `test_unbroadcast_inverts_broadcasting`. It checks the transpose identity on random shapes.

**Worked example.** Three samples with two features, plus a bias of shape `(2,)`. With $L = \sum y^2$, $g = 2y$, and the bias gradient is the **column sum** of $g$.

$y = ((1, 2), (3, 4), (5, 6)) + (10, 20) = ((11, 22), (13, 24), (15, 26))$, so $\bar{b} = 2 (11 + 13 + 15,\ 22 + 24 + 26) = (78, 144)$.

```python
import diffcore as dc

x = dc.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
b = dc.tensor([10.0, 20.0], requires_grad=True)
y = x + b
(y**2).sum().backward()
print("y     ", y.data.tolist())
print("x.grad", x.grad.tolist())
print("b.grad", b.grad.tolist())
```

```text
y      [[11.0, 22.0], [13.0, 24.0], [15.0, 26.0]]
x.grad [[22.0, 44.0], [26.0, 48.0], [30.0, 52.0]]
b.grad [78.0, 144.0]
```

**Exercises**

1. `a` has shape `(3, 1)` and `b` has shape `(4,)`. What is the shape of `a * b`, and over which axes is each gradient summed?
2. A model returns `pred` of shape `(N, 1)` and the targets have shape `(N,)`. What does `((pred - target) ** 2).mean()` compute? What does `F.mse_loss` do?
3. Why does `unbroadcast` check the final shape instead of trusting its two steps?

<details>
<summary>Answers</summary>

1. `(3, 4)`. For `a`, sum over axis 1 with `keepdims`. For `b`, sum over the added leading axis 0.
2. `(N, 1) - (N,)` broadcasts to `(N, N)`: every prediction against every target. The loss is wrong but finite, and nothing raises. `F.mse_loss` raises `ValueError` naming
   both shapes. That is a deliberate difference from torch, which only warns (D45).
3. A gradient of an impossible shape is a bug in the op that produced it. The check reports it there, instead of letting a wrong array travel on.

```python
import numpy as np

import diffcore as dc
from diffcore import functional as F

pred, target = dc.tensor([[1.0], [2.0], [3.0]]), dc.tensor([1.0, 2.0, 3.0])
assert (pred - target).shape == (3, 3)
assert ((pred - target) ** 2).mean().item() > 1.0  # although every prediction is perfect
try:
    F.mse_loss(pred, target)
except ValueError as error:
    assert "(3, 1)" in str(error) and "(3,)" in str(error)
else:
    raise AssertionError("expected an error")

a = dc.tensor(np.ones((3, 1)), requires_grad=True)
b = dc.tensor(np.ones(4), requires_grad=True)
(a * b).sum().backward()
assert a.grad.shape == (3, 1) and a.grad[0, 0] == 4.0
assert b.grad.shape == (4,) and b.grad[0] == 3.0
```

</details>

**Common mistakes**

- Averaging instead of summing. The copies are separate paths, and paths add. The $1/N$ of a mean loss is already inside $g$.
- Unbroadcasting before multiplying by the local derivative. For `a * b` the derivative differs per copy, so the result is wrong.

## Stage 7: Accumulation

**Why it exists.** Gradients are added in two different places, and people mix them up.

- **Within one backward pass**, a tensor used several times receives one gradient per use. The chain rule requires adding them.
- **Across backward calls**, a leaf's `.grad` keeps growing until you reset it. This is a convention (torch's), and it makes gradient accumulation over micro-batches
  possible. It is also why every loop needs `zero_grad`.

**Read, in order**

1. [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `backward`, `_accumulate`. The dictionary `grads` does the first kind and `_accumulate` the second.
   The first gradient is copied into `.grad` and later ones are added to it in place, so `.grad` never shares memory with anything else (D82).
2. [`src/diffcore/optim/optimizer.py`](../src/diffcore/optim/optimizer.py): `Optimizer.zero_grad`.
3. [`tests/unit/test_autograd.py`](../tests/unit/test_autograd.py): `test_x_times_x_plus_x`, `test_gradients_accumulate_across_calls`, `test_same_parameter_in_two_layers`.

**Worked example.** $z = x \cdot x + x$ at $x = 3$ has three paths to $x$: 3 and 3 from the product, and 1 from the sum. The gradient is 7. A second forward and
backward without a reset gives 14.

```python
import diffcore as dc

x = dc.tensor(3.0, requires_grad=True)
(x * x + x).backward()
print("one pass:        ", x.grad.item())
(x * x + x).backward()
print("two passes:      ", x.grad.item())
x.grad = None
(x * x + x).backward()
print("after resetting: ", x.grad.item())
```

```text
one pass:         7.0
two passes:       14.0
after resetting:  7.0
```

**Exercises**

1. A batch of 4 does not fit in memory. How do you get the same gradient from two batches of 2 with a mean loss?
2. The same `Parameter` is used in two layers. What does its `.grad` contain?
3. Why does `_accumulate` copy the first gradient instead of storing the array it was given?

<details>
<summary>Answers</summary>

1. Call `backward` on each half **without** `zero_grad` in between, and divide each half's mean loss by 2.
2. The sum of the gradients from both uses, because both are paths from the same leaf.
3. A rule may return an array that something else still uses: `Add` returns the same `g` for both operands. Without a copy, two leaves would share one buffer, and an in-place
   change to one gradient would change the other.

```python
import numpy as np

import diffcore as dc

data = np.array([[1.0], [2.0], [3.0], [4.0]])
w = dc.tensor([[0.5]], dtype=dc.float64, requires_grad=True)

((dc.tensor(data) @ w) ** 2).mean().backward()
full = w.grad

w.grad = None
for half in (data[:2], data[2:]):
    (((dc.tensor(half) @ w) ** 2).mean() / 2).backward()
np.testing.assert_allclose(w.grad, full)

a = dc.tensor([1.0], requires_grad=True)
b = dc.tensor([1.0], requires_grad=True)
(a + b).backward()
assert not np.shares_memory(a.grad, b.grad)
```

</details>

**Common mistakes**

- Forgetting `zero_grad`. Training does not crash. The step direction becomes a sum over all past batches, and the loss gets noisy or diverges.
- Calling `zero_grad` between `backward` and `step`. Then `step` skips every parameter, because its gradient is `None`.

## Stage 8: Matmul

**Why it exists.** A dense layer is a matrix product, and so is a convolution once its windows are laid out as rows. This one rule carries most of the arithmetic in
training.

**Read, in order**

1. Maths [§5](MATHEMATICAL_FOUNDATIONS.md#5-matrix-multiplication).
2. [`src/diffcore/ops/linalg.py`](../src/diffcore/ops/linalg.py): `_check_matmul`, `MatMul`. In `backward`, find the promotion of 1-D operands, the two products and
   the `unbroadcast` over batch axes.
3. [`tests/unit/test_shape_errors.py`](../tests/unit/test_shape_errors.py) shows the error messages for bad shapes.

**Worked example.** One sample $x = (1, 2, 3)$ as a `(1, 3)` row, $W$ of shape `(3, 2)`, and $L$ the sum of the outputs, so $g = (1, 1)$.

- $\bar{W} = x^T g$: every column is $x$. An input feature of size 3 gives its weights a gradient three times as large as a feature of size 1. This is one reason to
  normalise inputs.
- $\bar{x} = g W^T$: the row sums of $W$.

```python
import diffcore as dc

x = dc.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
W = dc.tensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], requires_grad=True)
y = x @ W
y.sum().backward()
print("y     ", y.data.tolist())
print("W.grad", W.grad.tolist())
print("x.grad", x.grad.tolist())
```

```text
y      [[14.0, 32.0]]
W.grad [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
x.grad [[5.0, 7.0, 9.0]]
```

**Exercises**

1. $A$ is `(5, 3)`, $B$ is `(3, 4)`. Write the shapes of $g$, $\bar{A}$ and $\bar{B}$, and the product that gives each gradient.
2. Derive the gradient of $f(x) = x^T A x$ from the two matmul rules.
3. `A` has shape `(10, 2, 3)` and `B` has shape `(3, 4)`. What extra step does $\bar{B}$ need?

<details>
<summary>Answers</summary>

1. $g$ is `(5, 4)`. $\bar{A} = g B^T$ is `(5, 4) @ (4, 3) = (5, 3)`. $\bar{B} = A^T g$ is `(3, 5) @ (5, 4) = (3, 4)`.
2. $x$ is used twice. Through the left factor it receives $Ax$, through the right factor $A^T x$. The sum is $(A + A^T) x$.
3. `B` is broadcast over the batch of 10. The raw product has shape `(10, 3, 4)`, and `unbroadcast` sums it to `(3, 4)`.

```python
import numpy as np

import diffcore as dc

A = np.array([[1.0, 2.0], [3.0, 4.0]])
x = dc.tensor([1.0, -1.0], dtype=dc.float64, requires_grad=True)
(x @ A @ x).backward()
np.testing.assert_allclose(x.grad, (A + A.T) @ x.data)

B = dc.tensor(np.ones((3, 4)), requires_grad=True)
(dc.ones(10, 2, 3) @ B).sum().backward()
assert B.grad.shape == (3, 4) and B.grad[0, 0] == 20.0
```

</details>

**Common mistakes**

- Using `*` where `@` was meant. If the shapes happen to broadcast, nothing raises.
- Reversing all axes of a batched array with `.T`. For batches, use `swapaxes(-1, -2)`.

## Stage 9: Layers

**Why it exists.** A model has many parameters. A `Module` finds them all, so the optimizer, `zero_grad`, `save` and `num_parameters` work without knowing the
architecture. A layer adds **no new calculus**: it holds parameters and calls ops.

**Read, in order**

1. [`src/diffcore/nn/module.py`](../src/diffcore/nn/module.py): `Parameter`, `Module.__setattr__`, `Module.named_parameters`, `Module.train`,
   `Module.state_dict`, `Sequential`.
2. [`src/diffcore/nn/layers.py`](../src/diffcore/nn/layers.py): `Linear`, `Dropout`.
3. [`src/diffcore/nn/init.py`](../src/diffcore/nn/init.py): `kaiming_uniform_`, with Maths [§22](MATHEMATICAL_FOUNDATIONS.md#22-xavier-and-he-initialisation).
4. Later: [`src/diffcore/nn/norm.py`](../src/diffcore/nn/norm.py): `BatchNorm1d`, and [`src/diffcore/nn/conv.py`](../src/diffcore/nn/conv.py): `Conv2d`.

**Worked example.** A two-layer network with chosen weights, input $x = (1, 2)$ and output $L$.

- $W_1 = ((1, 1), (1, -1))$, $b_1 = (0, 0)$: the hidden values are $z = (3, -1)$ and $h = \mathrm{relu}(z) = (3, 0)$.
- $W_2 = ((2, 5))$, $b_2 = 1$: $L = 6 + 0 + 1 = 7$.
- Backward: $\bar{h} = (2, 5)$. ReLU blocks the second unit, so $\bar{z} = (2, 0)$.
- $\bar{W}_1 = \bar{z}^T x = ((2, 4), (0, 0))$ and $\bar{W}_2 = h = (3, 0)$.

```python
import numpy as np

import diffcore as dc
from diffcore import nn

model = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
weights = {
    "0.weight": [[1, 1], [1, -1]],
    "0.bias": [0, 0],
    "2.weight": [[2, 5]],
    "2.bias": [1],
}
model.load_state_dict({name: np.array(v, dtype=np.float32) for name, v in weights.items()})

out = model(dc.tensor([[1.0, 2.0]]))
out.backward()
print("output", out.item())
for name, p in model.named_parameters():
    print(name, p.grad.tolist())
```

```text
output 7.0
0.weight [[2.0, 4.0], [0.0, 0.0]]
0.bias [2.0, 0.0]
2.weight [[3.0, 0.0]]
2.bias [1.0]
```

The names come from the attribute path: child `0` of the `Sequential`, then its `weight`. The ReLU is child `1` and has no parameters.

**Exercises**

1. Count the parameters of a 784-128-64-10 MLP by hand.
2. Write a module that computes $a x^2 + b$ with learnable $a$ and $b$.
3. What is wrong with `self.layers = [nn.Linear(2, 2)]` in a module? How do you fix it?

<details>
<summary>Answers</summary>

1. $784 \cdot 128 + 128 = 100480$, $128 \cdot 64 + 64 = 8256$, $64 \cdot 10 + 10 = 650$. The total is 109386.
2. See below.
3. A plain list is not a `Module` or a `Parameter`, so nothing in it is registered. The optimizer never sees the weights and they never train. Use `nn.ModuleList`.

```python
import numpy as np

import diffcore as dc
from diffcore import nn


class Quadratic(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(np.array([2.0]))
        self.b = nn.Parameter(np.array([1.0]))

    def forward(self, x):
        return self.a * x**2 + self.b


model = Quadratic()
model(dc.tensor([3.0], dtype=dc.float64)).backward()
assert model.a.grad == 9.0 and model.b.grad == 1.0


class Lost(nn.Module):
    def __init__(self, container):
        super().__init__()
        self.layers = container([nn.Linear(2, 2)])


assert len(list(Lost(list).parameters())) == 0
assert len(list(Lost(nn.ModuleList).parameters())) == 2

mlp = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
assert mlp.num_parameters() == 100480 + 8256 + 650 == 109386
```

</details>

**Common mistakes**

- Forgetting `super().__init__()`. The first parameter or layer assignment raises and says so.
- Assigning a plain `Tensor` with `requires_grad=True`. It gets a gradient but is not registered. Use `Parameter`.
- Believing `model.eval()` disables gradients. It changes how Dropout and BatchNorm1d behave. `no_grad` stops recording. Evaluation usually wants both.

## Stage 10: Losses

**Why it exists.** Backpropagation starts from one number that says how wrong the model is. The loss also decides the gradient the last layer receives, and a good
pairing of output and loss keeps that gradient simple and bounded.

**Read, in order**

1. Maths [§13](MATHEMATICAL_FOUNDATIONS.md#13-cross-entropy) and [§14](MATHEMATICAL_FOUNDATIONS.md#14-binary-cross-entropy-with-logits).
2. [`src/diffcore/functional.py`](../src/diffcore/functional.py): `mse_loss`, `_reduce_loss`, `cross_entropy`, `CrossEntropy`, `_class_targets`.
3. The same file: `BinaryCrossEntropyWithLogits`.
4. [`src/diffcore/nn/losses.py`](../src/diffcore/nn/losses.py): `CrossEntropyLoss` only stores options and calls the function.

**Worked example.** One sample with logits $(\ln 2, 0, 0)$. The softmax is $(2, 1, 1)/4 = (0.5, 0.25, 0.25)$. For target 1:

- loss $= -\ln 0.25 = \ln 4 \approx 1.3863$;
- gradient $= s - \mathrm{onehot} = (0.5, -0.75, 0.25)$. Descent raises the logit of class 1 and lowers the others, class 0 most, because it took the most probability.

```python
import numpy as np

import diffcore as dc
from diffcore import nn

logits = dc.tensor([[np.log(2.0), 0.0, 0.0]], dtype=dc.float64, requires_grad=True)
loss = nn.CrossEntropyLoss()(logits, dc.tensor([1]))
loss.backward()
print("loss", round(loss.item(), 4))
print("grad", logits.grad.round(4).tolist())
```

```text
loss 1.3863
grad [[0.5, -0.75, 0.25]]
```

**Exercises**

1. What loss should an untrained 10-class model show, and why?
2. Someone applies `nn.Softmax` and then `nn.CrossEntropyLoss`. It trains, but badly. Compute the smallest loss a perfect 3-class prediction can reach.
3. You switch from `reduction="mean"` to `"sum"` with batch size 128. What happens to an SGD run?

<details>
<summary>Answers</summary>

1. About $\ln 10 \approx 2.303$, the loss of a uniform guess.
2. The loss applies log-softmax to values already in $[0, 1]$. The best input is $(1, 0, 0)$, with loss $-\ln \frac{e}{e + 2} \approx 0.5514$. It can never reach 0, and the
   gradients are squeezed.
3. Gradients become 128 times larger, which for plain SGD equals a learning rate 128 times larger. It will probably diverge.

```python
import numpy as np

import diffcore as dc
from diffcore import functional as F

target = dc.tensor([0])
assert abs(F.cross_entropy(dc.zeros(1, 10), target).item() - np.log(10)) < 1e-6
double_softmax = F.cross_entropy(dc.tensor([[1.0, 0.0, 0.0]]), target).item()
assert abs(double_softmax - 0.5514) < 1e-4
```

</details>

**Common mistakes**

- Passing probabilities to a loss that expects logits. `CrossEntropyLoss` and `BCEWithLogitsLoss` both want raw scores.
- Passing float class indices. The error names both valid target forms (D68).
- Squeezing the wrong axis so that `(N, 1)` meets `(N,)`. The built-in losses refuse. A hand-written one broadcasts silently (stage 6).

## Stage 11: Optimizers

**Why it exists.** The gradient gives a direction. The optimizer decides how far to go and what to remember between steps. It works on `param.data` outside the graph: an update is not
part of the function being differentiated.

**Read, in order**

1. [`src/diffcore/optim/optimizer.py`](../src/diffcore/optim/optimizer.py): `Optimizer.__init__`, `Optimizer._indexed`, `Optimizer.zero_grad`.
2. [`src/diffcore/optim/sgd.py`](../src/diffcore/optim/sgd.py): `SGD.step`, with Maths [§19](MATHEMATICAL_FOUNDATIONS.md#19-sgd-momentum-and-nesterov).
3. [`src/diffcore/optim/adam.py`](../src/diffcore/optim/adam.py): `_adam_step`, with Maths [§20](MATHEMATICAL_FOUNDATIONS.md#20-adam-and-bias-correction) and
   [§21](MATHEMATICAL_FOUNDATIONS.md#21-adamw-and-l2-weight-decay).
4. [`src/diffcore/optim/optimizer.py`](../src/diffcore/optim/optimizer.py): `Optimizer.state_dict`, `Optimizer.load_state_dict`. State is stored by parameter position, and a damaged or incomplete
   checkpoint is refused before anything changes (D92).
5. [`src/diffcore/optim/lr_scheduler.py`](../src/diffcore/optim/lr_scheduler.py): `LRScheduler`, `CosineAnnealingLR`. They only rewrite `group["lr"]`.

**Worked example.** Two parameters at $(1, 1)$ with gradients $(100, 0.01)$, one step each, learning rate 0.01.

- SGD: $1 - 0.01 \cdot 100 = 0$ and $1 - 0.0001 = 0.9999$. One moves far, the other hardly at all.
- Adam: both move by the learning rate, to 0.99, because the first step is $\eta \cdot \mathrm{sign}(g)$.

```python
import numpy as np

import diffcore as dc
from diffcore import optim

for cls in [optim.SGD, optim.Adam]:
    theta = dc.tensor([1.0, 1.0], dtype=dc.float64, requires_grad=True)
    theta.grad = np.array([100.0, 0.01])
    cls([theta], lr=0.01).step()
    print(f"{cls.__name__:4s}", theta.data.round(6).tolist())
```

```text
SGD  [0.0, 0.9999]
Adam [0.99, 0.99]
```

**Exercises**

1. On $L = \theta^2$ from $\theta = 1$, for which learning rates does gradient descent converge? What happens at $\eta = 1$?
2. Why does each `step` run under `no_grad` and change `p.data` in place, instead of assigning `p = p - lr * grad`?
3. `CosineAnnealingLR(T_max=10)` with base rate 0.1: what is the rate at epochs 0, 5 and 10?

<details>
<summary>Answers</summary>

1. One step gives $\theta (1 - 2\eta)$, which converges for $0 < \eta < 1$. At $\eta = 1$ it jumps between 1 and $-1$ forever.
2. The assignment would create a new, non-leaf tensor whose graph contains the whole history, and the model would still hold the old one. Updating in place keeps the
   identity that the module and the optimizer share.
3. 0.1, 0.05 and 0.

```python
import diffcore as dc
from diffcore import optim

theta = dc.tensor([1.0], requires_grad=True)
sgd = optim.SGD([theta], lr=1.0)
path = []
for _ in range(4):
    sgd.zero_grad()
    (theta**2).sum().backward()
    sgd.step()
    path.append(theta.item())
assert path == [-1.0, 1.0, -1.0, 1.0]

optimizer = optim.SGD([theta], lr=0.1)
scheduler = optim.CosineAnnealingLR(optimizer, T_max=10)
rates = [scheduler.get_last_lr()[0]]
for _ in range(10):
    scheduler.step()
    rates.append(scheduler.get_last_lr()[0])
assert [round(rates[i], 6) for i in (0, 5, 10)] == [0.1, 0.05, 0.0]
```

</details>

**Common mistakes**

- Using `Adam(weight_decay=...)` and expecting AdamW. They are different algorithms (Maths §21).
- Saving only the model when you intend to resume. Momentum and Adam averages are state too: save `optimizer.state_dict()` as well.
- Replacing a parameter object after building the optimizer. The optimizer keeps updating the old one. Load weights with `load_state_dict`, which copies in place.

## Stage 12: Training loops and MNIST

**Why it exists.** Everything so far is one step. Training repeats it over shuffled mini-batches: reset, forward, loss, backward, step. If you can write these five lines from memory and
explain what breaks when each one is missing, you understand the framework.

**Read, in order**

1. [`src/diffcore/data/dataset.py`](../src/diffcore/data/dataset.py): `TensorDataset`, then [`src/diffcore/data/dataloader.py`](../src/diffcore/data/dataloader.py): `DataLoader`,
   `DataLoader._order`.
2. [`examples/linear_regression.py`](../examples/linear_regression.py): `train_by_hand`, `train_with_optimizer`. The same descent twice, first without `nn` or `optim`.
3. [`src/diffcore/training.py`](../src/diffcore/training.py): `fit`.
4. [`src/diffcore/data/mnist.py`](../src/diffcore/data/mnist.py): `load_mnist`, then [`examples/mnist_mlp.py`](../examples/mnist_mlp.py): `train`, `main`.

**Worked example.** The full loop on fake digits: MNIST-shaped data made from random prototypes, no download. The block writes the loop by hand and then runs `fit` from the same seeds.
Both give **identical** weights, because `fit` is the same loop with bookkeeping.

```python
import contextlib
import io

import numpy as np

import diffcore as dc
from diffcore import nn, optim, training
from diffcore.data import DataLoader, TensorDataset, synthetic

x, y = synthetic.make_fake_digits(640, seed=0)


def setup():
    dc.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True, seed=0)
    return model, loader, optim.Adam(model.parameters(), lr=1e-3), nn.CrossEntropyLoss()


model, loader, optimizer, criterion = setup()
epoch_losses = []
for epoch in range(3):
    model.train()
    total = 0.0
    for inputs, targets in loader:
        optimizer.zero_grad()  # 1. forget the last batch
        loss = criterion(model(inputs), targets)  # 2, 3. forward and loss build the graph
        loss.backward()  # 4. fill every .grad
        optimizer.step()  # 5. update the weights
        total += loss.item() * len(inputs)
    epoch_losses.append(total / len(x))

print("batches per epoch:", len(loader), "| input:", inputs.shape, inputs.dtype)
print("falls every epoch:", epoch_losses[0] > epoch_losses[1] > epoch_losses[2])

model2, loader2, optimizer2, criterion2 = setup()
with contextlib.redirect_stdout(io.StringIO()):  # fit prints one line per epoch
    history = training.fit(model2, loader2, criterion2, optimizer2, epochs=3)
same = all(np.array_equal(p.data, q.data) for p, q in zip(model.parameters(), model2.parameters()))
print("fit gives identical weights:", same, "| identical losses:", history.train_loss == epoch_losses)
```

```text
batches per epoch: 10 | input: (64, 784) float32
falls every epoch: True
fit gives identical weights: True | identical losses: True
```

**Now the real thing.** The same loop, a larger model and real images:

```bash
python examples/mnist_mlp.py --synthetic            # offline rehearsal on fake digits
python examples/mnist_mlp.py --limit 5000 --skip-test  # quick run on real MNIST (downloads once)
python examples/mnist_mlp.py                        # the full run, evaluates the test split once
```

It trains a 784-128-64-10 MLP with Adam, saves it, reloads it, checks that the predictions are identical, and classifies single images. The run record goes to
`runs/mnist_mlp/`. Accuracy and timing are in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

**Exercises**

1. For each of the five numbered steps, say what happens if you delete it.
2. Before a long run, check that the model can memorise one batch. Why is this such a good test?
3. The loader shuffles with `seed=0`. Is the batch order the same in every epoch? In every run?

<details>
<summary>Answers</summary>

1. Without `zero_grad`, gradients of all past batches add up. Without the forward pass or the loss there is nothing to differentiate; reusing an old loss raises, because its graph was freed.
   Without `backward`, every `.grad` is `None` and `step` skips everything. Without `step`, the weights never change and the loss stays flat.
2. It is fast, and a correct pipeline must succeed. If the loss does not go to nearly 0 on 16 samples, the bug is in the model, the loss or the update. The amount of data and the
   regularisation are not to blame.
3. Different in every epoch and the same in every run. One generator per loader draws a fresh permutation per epoch (D22).

```python
import numpy as np

import diffcore as dc
from diffcore import nn, optim
from diffcore.data import DataLoader, TensorDataset, synthetic

x, y = synthetic.make_fake_digits(16, seed=0)
dc.manual_seed(0)
model = nn.Sequential(nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
optimizer = optim.Adam(model.parameters(), lr=1e-2)
for _ in range(100):
    optimizer.zero_grad()
    loss = nn.CrossEntropyLoss()(model(dc.tensor(x)), dc.tensor(y))
    loss.backward()
    optimizer.step()
assert loss.item() < 0.01


def orders():
    loader = DataLoader(TensorDataset(np.arange(8)), batch_size=8, shuffle=True, seed=0)
    return [next(iter(loader))[0].data.tolist() for _ in range(2)]


first_run, second_run = orders(), orders()
assert first_run[0] != first_run[1]
assert first_run == second_run
```

</details>

**Common mistakes**

- Averaging batch losses equally when the last batch is smaller. Weight each by its size, as `fit` does. With class weights, the right weight of a batch is the sum of its targets' weights
  (stage 14).
- Forgetting `model.train()` after an evaluation. Dropout stays off and BatchNorm1d keeps using running statistics.
- Freezing a layer with `layer.eval()` and then calling `fit`. `fit` calls `model.train()` at the start of every epoch, which unfreezes it. In a loop of your own, call `layer.eval()` right after
  `model.train()` ([LIMITATIONS.md](LIMITATIONS.md#fit-puts-the-whole-model-in-training-mode-every-epoch)).
- Choosing hyperparameters on the test split. `load_mnist("val")` exists for that (D33).

## Stage 13: Numerical stability

**Why it exists.** Two formulas can be equal in algebra and very different in floating point. Models do produce large logits, so a textbook formula that returns nan at 1000 will eventually ruin
a run.

**Read, in order**

1. Maths [§12](MATHEMATICAL_FOUNDATIONS.md#12-log-sum-exp-and-log-softmax), [§14](MATHEMATICAL_FOUNDATIONS.md#14-binary-cross-entropy-with-logits) and the "two passes" part of
   [§8](MATHEMATICAL_FOUNDATIONS.md#8-variance-and-standard-deviation).
2. [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `_shifted`, `Softmax`, `LogSoftmax`, `Sigmoid`.
3. [`src/diffcore/ops/reduce.py`](../src/diffcore/ops/reduce.py): `LogSumExp`, `_centered`.
4. The stability table in [OPS.md](OPS.md) and the tests behind it: [`tests/unit/test_stability.py`](../tests/unit/test_stability.py).

**Worked example.** Logits $(1000, 1001)$. Only the difference matters: $s = (1, e) / (1 + e) \approx (0.2689, 0.7311)$. The naive version computes $\infty / \infty$. The stable one shifts to
$(-1, 0)$ first.

```python
import numpy as np

import diffcore as dc

x = np.array([1000.0, 1001.0])
with np.errstate(over="ignore", invalid="ignore"):
    e = np.exp(x)
    print("naive  ", (e / e.sum()).tolist())
shifted = np.exp(x - x.max())
print("shifted", (shifted / shifted.sum()).round(4).tolist())
print("dc     ", dc.softmax(dc.tensor(x)).data.round(4).tolist())
```

```text
naive   [nan, nan]
shifted [0.2689, 0.7311]
dc      [0.2689, 0.7311]
```

**Exercises**

1. From which $x$ does $e^x$ overflow in float32 and in float64?
2. The gradient of $\lVert x \rVert = \sqrt{\sum x_i^2}$ at $x = 0$ comes out as nan. Trace why.
3. Why does DiffCore not add a small constant inside every `log`?

<details>
<summary>Answers</summary>

1. The largest finite values are about $3.4 \cdot 10^{38}$ and $1.8 \cdot 10^{308}$. Their logarithms are about 88.7 and 709.8.
2. `Sqrt.backward` computes $g / (2 \cdot 0) = \infty$. The rule for the square multiplies that by $2x = 0$, and $\infty \cdot 0$ is nan. The norm really has a kink at 0, and DiffCore
   reports it instead of hiding it (D12).
3. It would change every correct result slightly and turn a visible $-\infty$ into a plausible wrong number. The fused ops remove the cause instead (D14).

```python
import numpy as np

import diffcore as dc

assert round(float(np.log(np.finfo(np.float32).max)), 1) == 88.7
assert round(float(np.log(np.finfo(np.float64).max)), 1) == 709.8

x = dc.zeros(2, requires_grad=True)
with np.errstate(invalid="ignore"):
    (x**2).sum().sqrt().backward()
assert np.isnan(x.grad).all()
```

</details>

**Common mistakes**

- Writing `softmax(x).log()`. Use `log_softmax`, or give the logits to `cross_entropy`.
- Clipping a nan loss instead of finding its first source. Check the forward values op by op until one stops being finite.

## Stage 14: Evaluation

**Why it exists.** The training loss tells you that optimisation works. It does not tell you that the model works on new data. That needs held-out data, the right mode, and an average that is
computed correctly.

**Read, in order**

1. [`src/diffcore/training.py`](../src/diffcore/training.py): `evaluate`, `_batch_loss`. Find the four parts: `model.eval()`, `no_grad`, the summed numerators and denominators
   of the batch losses, and the `finally` that gives every module its own mode back (D94).
2. [`src/diffcore/metrics.py`](../src/diffcore/metrics.py): `accuracy`, `confusion_matrix`.
3. [`src/diffcore/functional.py`](../src/diffcore/functional.py): `dropout`, `batch_norm`. These are the two functions whose result depends on the mode.
4. [`tests/unit/test_training.py`](../tests/unit/test_training.py): `test_evaluate_loss_is_sample_weighted_mean`.

**Worked example.** Three predictions $(0, 0, 3)$ with targets 0 and batch size 2. The batch losses are 0 (two samples) and 9 (one sample). The correct mean is
$(2 \cdot 0 + 1 \cdot 9) / 3 = 3$. An equal average of the two batches gives 4.5.

In general `evaluate` returns $\sum_b L_b d_b / \sum_b d_b$, where $L_b$ is the loss of batch $b$ and $d_b$ the denominator that its mean used (D93). For most losses $d_b$ is the number of samples,
so the result is the sample-weighted mean, as here. For cross-entropy and NLL with class weights, `'mean'` divides by the summed weights of the targets, so $d_b = \sum_n w_{t_n}$. Either way the result is
the loss of the whole dataset, whatever the batch size. A loss function of your own is weighted by sample count, which is right only if it averages over samples.

This is a real story. In the mutation audit, breaking `evaluate` in exactly this way **survived** the whole test suite, because no test of `evaluate` told the two averages apart. The test in the reading list
was added afterwards. See [MUTATION_AUDIT.md](MUTATION_AUDIT.md).

```python
import numpy as np

import diffcore as dc
from diffcore import nn, training
from diffcore.data import DataLoader, TensorDataset

identity = nn.Sequential()  # returns its input
x = np.array([[0.0], [0.0], [3.0]])
loader = DataLoader(TensorDataset(x, np.zeros((3, 1))), batch_size=2)
print("evaluate:       ", training.evaluate(identity, loader, nn.MSELoss())["loss"])
batch_losses = [nn.MSELoss()(identity(a), b).item() for a, b in loader]
print("equal weighting:", np.mean(batch_losses))

logits, targets = np.array([[0.0, 0.0], [2.0, 0.0]]), np.array([0, 1])
weighted = nn.CrossEntropyLoss(weight=np.array([1.0, 9.0]))
for size in (1, 2):  # the batch size does not matter
    loader = DataLoader(TensorDataset(logits, targets), batch_size=size)
    print(f"class weights, batch size {size}:", round(training.evaluate(identity, loader, weighted)["loss"], 6))

scores = np.array([[2.0, 1.0], [0.0, 1.0], [3.0, 0.0], [0.0, 5.0]])
labels = np.array([0, 1, 1, 1])
print("accuracy:", dc.metrics.accuracy(scores, labels))
print("confusion[true, predicted]:", dc.metrics.confusion_matrix(scores, labels).tolist())
```

```text
evaluate:        3.0
equal weighting: 4.5
class weights, batch size 1: 1.98355
class weights, batch size 2: 1.98355
accuracy: 0.75
confusion[true, predicted]: [[1, 0], [1, 2]]
```

**Exercises**

1. Dropout with $p = 0.5$ on an input of ones: what values can appear in training mode, and what in eval mode?
2. Why does BatchNorm1d in training mode make a prediction depend on the other samples in the batch?
3. During `fit`, the training accuracy of an epoch can be lower than the validation accuracy. Give two reasons that are not bugs.

<details>
<summary>Answers</summary>

1. In training 0 or 2: survivors are scaled by $1/(1 - p)$, so the expected value stays 1. In eval the input is returned unchanged.
2. It normalises with the mean and variance of the current batch. Eval mode uses the stored running statistics instead.
3. Training metrics are collected during the epoch, while the weights are still improving, and with dropout active. Validation runs at the end of the epoch in eval mode.

```python
import numpy as np

import diffcore as dc
from diffcore import nn

dc.manual_seed(0)
layer = nn.Dropout(0.5)
ones = dc.ones(1000)
assert set(np.unique(layer(ones).data)) == {0.0, 2.0}
layer.eval()
assert layer(ones) is ones

norm = nn.BatchNorm1d(1)
first = dc.tensor([[1.0], [2.0]])
second = dc.tensor([[1.0], [9.0]])  # same first sample, different neighbour
assert norm(first).data[0, 0] != norm(dc.tensor([[1.0], [2.0], [9.0]])).data[0, 0]
norm.eval()
assert norm(first).data[0, 0] == norm(second).data[0, 0]
```

</details>

**Common mistakes**

- Calling only one of `eval()` and `no_grad()`. They do different jobs (stage 9).
- Looking at the test split more than once per reported run. Every look that influences a decision makes the number less honest.
- Trusting accuracy alone on unbalanced classes. The confusion matrix shows which class is failing.

## Stage 15: Benchmarking

**Why it exists.** "Is it fast?" has no answer without a method. This stage is about measuring honestly: what is compared, under which conditions, and how much the numbers vary.

**Read, in order**

1. [`benchmarks/_bench.py`](../benchmarks/_bench.py): `time_call`, `summarize`, `thread_env`, `environment`. Then `monitored_window` and `monitor_rss`: memory is sampled
   from **another process**, about every millisecond and only while training runs, so that the sampler neither slows the training nor misses memory that exists only inside a step (D102).
2. [`benchmarks/autograd_overhead.py`](../benchmarks/autograd_overhead.py): `chain`, `measure`.
3. [`benchmarks/mnist_compare.py`](../benchmarks/mnist_compare.py): `batch_order`, `worker`, `check_identical`. DiffCore and torch get the same initial weights and the same batch order,
   and the run fails if they do not. Each repeat has its own seed, because repeats with one seed show no variation (D108). Time and memory are measured in separate runs.
4. [`scripts/run_final_measurements.sh`](../scripts/run_final_measurements.sh) runs everything once. It refuses to start with uncommitted changes, on a busy machine or on battery, and records the conditions.
5. D30, D61, D100-D105, D107 and D108 in [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) for the rules.

**Worked example.** Timings differ between machines, but the **amount of work** does not. A chain of $d$ multiplications by a constant on 100 float32 values records $d$ nodes. Each one saves a
reference to its 400-byte input, and backward releases them all. That is the overhead to look for in the timings: a fixed Python cost per node, which dominates for small arrays, and memory
proportional to depth.

```python
import numpy as np

import diffcore as dc


def nodes_and_saved_bytes(root):
    nodes, saved, t = 0, 0, root
    while t._ctx is not None:  # a chain: one tensor input per node
        nodes += 1
        saved += sum(a.nbytes for a in t._ctx._saved if isinstance(a, np.ndarray))
        t = t._ctx.parents[0]
    return nodes, saved


for depth in [10, 1000]:
    h = x = dc.ones(100, requires_grad=True)
    for _ in range(depth):
        h = h * 1.0001
    before = nodes_and_saved_bytes(h)
    h.backward(np.ones(100))
    print(f"depth {depth}: (nodes, bytes) before {before}, after backward {nodes_and_saved_bytes(h)}")
```

```text
depth 10: (nodes, bytes) before (10, 4000), after backward (10, 0)
depth 1000: (nodes, bytes) before (1000, 400000), after backward (1000, 0)
```

To measure time, run the scripts. `--quick` is a smoke test, and its output is not a result:

```bash
python benchmarks/autograd_overhead.py --quick --threads 1
python benchmarks/ops.py --quick --threads 1
```

The measured results, their environment and their limits are in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

**Exercises**

1. Why report a median and an interquartile range instead of a mean?
2. You time a $1024 \times 1024$ matmul in NumPy and in DiffCore under `no_grad`. What difference do you expect, and why? What about adding two scalars?
3. Name three things that must be equal for a fair comparison of training time with torch.

<details>
<summary>Answers</summary>

1. Timing noise is one-sided: other processes only make a run slower. A few slow outliers move the mean but hardly the median, and the IQR shows the spread.
2. Almost none for the matmul: both call the same BLAS routine, and the wrapper cost is constant. For scalars the wrapper is nearly all of the work, so the ratio is large.
3. For example: thread count, dtype, model and initial weights, batch order, optimizer settings, number of epochs, and what is inside the timed region.

```python
import statistics

samples = [1.0, 1.1, 1.0, 1.2, 1.1, 9.0]  # one run was interrupted
assert round(statistics.mean(samples), 2) == 2.4
assert round(statistics.median(samples), 2) == 1.1
```

</details>

**Common mistakes**

- Timing the first call. It includes imports, cache misses and allocation. Warm up first.
- Setting `OMP_NUM_THREADS` after NumPy is imported. BLAS reads it when it loads, which is why the harness re-executes itself.
- Assuming that more threads are faster. On a 22-CPU laptop the default of 22 threads was the slowest setting for this MLP and CNN
  ([LIMITATIONS.md](LIMITATIONS.md#more-blas-threads-can-make-training-slower), D105).
- Repeating a measurement with the same seed and calling the result a spread. Before you repeat, ask what can differ between the repeats.
- Quoting a number without its raw file and environment. In this project that is a rule violation, not a style issue.

## Debugging walkthroughs

Each walkthrough starts from a real mutant in [MUTATION_AUDIT.md](MUTATION_AUDIT.md): one line of the source was broken on purpose and the tests had to notice. The outputs below come from repeating
those mutations. To try one yourself, use a scratch copy and never your working tree:

```bash
mkdir /tmp/dc-mutant && git archive HEAD | tar -x -C /tmp/dc-mutant && cd /tmp/dc-mutant
```

The Python blocks reproduce each bug without touching any file.

### Walkthrough A: a dropped unbroadcast (a loud failure)

**The mutant.** "Add backward drops unbroadcast", in [`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Add.backward`.

```diff
-        return (unbroadcast(g, sa) if na else None, unbroadcast(g, sb) if nb else None)
+        return (g if na else None, g if nb else None)
```

**Which test fails.** In the audit, the first failure was `tests/blind/round2/test_models.py::test_full_model_matches_torch` (the `cnn` case), which needs torch. Without torch,
`tests/gradcheck/test_broadcasting.py::test_bias_broadcasting_in_linear` fails:

```bash
python -m pytest -q tests/gradcheck/test_broadcasting.py::test_bias_broadcasting_in_linear
```

```text
RuntimeError: Add.backward returned a gradient of shape (8, 3) for an input of shape (3,)
```

**Trace it back.**

1. *Read the message before the traceback.* It names the op (`Add`), what its rule returned, and what was expected. The traceback ends in the engine, but the engine is only the messenger: it checks
   every returned shape.
2. *Compare the shapes.* `(8, 3)` is a batch of 8 with 3 features, and `(3,)` is a bias. The gradient still has the **output** shape. Broadcasting was not undone.
3. *Find the operand.* In the test the expression is `x @ w.T + b`, so the second operand of `Add` was broadcast.
4. *Go to the rule.* `Add.backward` must send both gradients through `unbroadcast`. It does not.
5. *Confirm with the smallest case.* Equal shapes work and a broadcast one fails, as below.

```python
import numpy as np

import diffcore as dc
from diffcore.ops.elementwise import Add


class BrokenAdd(Add):
    @staticmethod
    def backward(ctx, g):
        return (g, g)  # unbroadcast is missing


x = dc.tensor(np.ones((8, 3)), requires_grad=True)
BrokenAdd.apply(x, dc.tensor(np.ones((8, 3)))).sum().backward()
print("equal shapes: fine")

b = dc.tensor(np.zeros(3), requires_grad=True)
try:
    BrokenAdd.apply(x, b).sum().backward()
except RuntimeError as error:
    print("broadcast:   ", error)
```

```text
equal shapes: fine
broadcast:    BrokenAdd.backward returned a gradient of shape (8, 3) for an input of shape (3,)
```

**Lesson.** The engine's shape check turns a silent bug into a loud one. Without it, `(8, 3)` would be stored as the bias gradient, and the failure would surface later in the optimizer or not at all.

### Walkthrough B: softmax with an elementwise derivative (a silent failure)

**The mutant.** "Softmax backward uses the elementwise derivative", in [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `Softmax.backward`. It treats softmax like a sigmoid.

```diff
-        return (s * (g - np.sum(g * s, axis=ctx.axis, keepdims=True)),)
+        return (g * s * (1 - s),)
```

**Which test fails.** The shape is right, so the engine is satisfied, and nothing crashes. In the audit, `tests/blind/test_elementwise.py::test_softmax_extreme_logits` failed first (needs torch).
Without torch, all four softmax cases of `tests/gradcheck/test_ops_activation.py::test_softmax_family` fail. The `axis=2` case reports:

```bash
python -m pytest -q tests/gradcheck/test_ops_activation.py::test_softmax_family
```

```text
GradcheckError: gradcheck FAILED: max abs error 2.274e-01, max rel error 1.000e+00;
worst entry: input 0 element (1, 2, 0) -> output (1, 2, 2):
analytic -0.0 vs numeric -0.22737638311065567 (abs 2.274e-01, rel 1.000e+00)
```

(The message is one line. It is wrapped here.)

**Trace it back.**

1. *Trust the numeric side.* It uses only the forward pass, whose values other tests already check. So the backward rule is wrong.
2. *Read the indices.* Input element `(1, 2, 0)` and output element `(1, 2, 2)` lie in the same row and at different positions along the softmax axis. This is an **off-diagonal** Jacobian entry.
3. *Read the values.* The analytic value is 0 and the numeric one is not. A relative error of exactly 1 is what "the rule returned zero" looks like. The rule claims that input 0 does not affect output 2,
   but in a softmax every input affects every output.
4. *Print both Jacobians* for one small vector, as below. The diagonals agree and everything else is missing.
5. *Fix it* with the full vector-Jacobian product from Maths [§11](MATHEMATICAL_FOUNDATIONS.md#11-softmax).

```python
import numpy as np

import diffcore as dc
from diffcore.ops.activation import Softmax


class BrokenSoftmax(Softmax):
    @staticmethod
    def backward(ctx, g):
        (s,) = ctx.saved_tensors
        return (g * s * (1 - s),)


def jacobian(op):
    x = dc.tensor(np.log([1.0, 1.0, 2.0]), requires_grad=True)  # softmax = (1/4, 1/4, 1/2)
    y = op.apply(x, axis=-1)
    rows = []
    for one_hot in np.eye(3):
        x.grad = None
        y.backward(one_hot, retain_graph=True)
        rows.append((x.grad + 0.0).round(4).tolist())  # + 0.0 turns -0.0 into 0.0
    return rows


print("broken ", jacobian(BrokenSoftmax))
print("correct", jacobian(Softmax))
```

```text
broken  [[0.1875, 0.0, 0.0], [0.0, 0.1875, 0.0], [0.0, 0.0, 0.25]]
correct [[0.1875, -0.0625, -0.125], [-0.0625, 0.1875, -0.125], [-0.125, -0.125, 0.25]]
```

**Lesson.** Training MNIST would not have caught this. `cross_entropy` is fused and never calls the `Softmax` op, so the model learns normally. In the audit the full-model tests passed with this mutant.
Only a test of the op itself, with a non-uniform upstream gradient, sees it.

### Walkthrough C: the engine forgets a path (every op is correct)

**The mutant.** "Engine overwrites a pending gradient when paths merge", in [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `backward`.

```diff
-            grads[id(parent)] = pg if prev is None else prev + pg
+            grads[id(parent)] = pg
```

**Which test fails.** In the audit, `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` failed first, with input gradients that looked random.
That is a hard place to start, so look for the **simplest** failing test instead. It is `tests/unit/test_autograd.py::test_x_times_x_plus_x`:

```bash
python -m pytest -q tests/unit/test_autograd.py::test_x_times_x_plus_x \
    tests/gradcheck/test_ops_elementwise.py tests/gradcheck/test_ops_activation.py
```

```text
    assert x.grad == 7.0  # 2x + 1
E   assert array(3.) == 7.0
1 failed, 51 passed
```

**Trace it back.**

1. *Is it an op?* The elementwise and activation gradchecks all pass, so the individual rules are fine. The bug is in how they are combined.
2. *Which expressions fail?* Across the suite they are `mse_loss` (computed as `diff * diff`), `dot(x, x)`, `split`, batch norm and layer norm. In each of them, some tensor is used **more than once**.
3. *Read the size of the error.* For `mse_loss`, gradcheck reports a relative error of `5.000e-01`: exactly half of the gradient is missing. One of two equal paths was lost.
4. *Work the smallest case.* $x \cdot x + x$ at 3 has the paths 1 (from the sum), then 3 and 3 (from the product). The answer 3 is the **last** path alone. So contributions are replaced, not added.
5. *Find the place where paths merge.* Within one backward pass there is only one: the `grads[id(parent)] = ...` line.

```python
import numpy as np

import diffcore as dc
from diffcore.autograd import _topological_order


def engine(root, leaf, add_paths):
    grads = {id(root): np.ones_like(root.data)}
    for t in reversed(_topological_order(root)):
        if t._ctx is None:
            continue
        for parent, pg in zip(t._ctx.inputs, t._ctx.backward(t._ctx, grads[id(t)])):
            if pg is None:
                continue
            if add_paths and id(parent) in grads:
                pg = grads[id(parent)] + pg
            grads[id(parent)] = pg
    return float(grads[id(leaf)])


x = dc.tensor(3.0, requires_grad=True)
for name, fn in [("x * 2", lambda: x * 2), ("x * x", lambda: x * x), ("x * x + x", lambda: x * x + x)]:
    print(f"{name:9s} broken {engine(fn(), x, False)}  correct {engine(fn(), x, True)}")
```

```text
x * 2     broken 2.0  correct 2.0
x * x     broken 3.0  correct 6.0
x * x + x broken 3.0  correct 7.0
```

**Lesson.** A plain MLP uses each tensor once, so it would train perfectly on this broken engine. Reuse is what exposes it: batch norm, residual connections, shared parameters. An engine needs its own tests,
separate from the tests of its ops.

### The method

1. Reproduce the failure with the smallest input you can. Prefer a scalar or a 2-vector with simple numbers.
2. Decide whether an op or the engine is at fault: run `gradcheck` on the single op.
3. Read what the error says about **structure** before you look at any code.

| Symptom | First suspect |
|---|---|
| Error naming an op and two shapes | a missing `unbroadcast` |
| Gradient off by a factor of the batch size | mean and sum confused, or an axis size confused with the total size |
| Gradient is exactly half | one of two paths lost |
| Off-diagonal Jacobian entries are 0 | an elementwise rule on an op that mixes elements |
| Gradient grows every step | missing `zero_grad` |
| `.grad` is `None` | `detach`, `no_grad`, NumPy in the middle of the model, or an unregistered parameter |
| Correct in float64, wrong in float32 | cancellation or overflow: look for an unfused formula |
| Gradcheck fails at one special point | a kink: check the documented convention, then move the test point |

## Where to go next

[TECHNICAL_QA.md](TECHNICAL_QA.md) covers the same ground as questions and answers, grouped by topic. Cover the answers and explain each one in your own words; where you get stuck, go back to the stage
or the Maths section it names. Its last part tells what went wrong while DiffCore was built and how each problem was found. What DiffCore cannot do is in [LIMITATIONS.md](LIMITATIONS.md).
