# Mathematical foundations of DiffCore

This document derives every gradient rule in the framework, works a small example by hand, and names the
class that implements it. It is written for a reader who knows calculus and matrix multiplication and
wants to be able to explain each rule at a whiteboard. For a guided reading order of the code, start with
[LEARNING_GUIDE.md](LEARNING_GUIDE.md) and come here for the derivations.

**How the examples work.** Every Python block runs on its own: paste it into an interpreter with DiffCore
installed. The text block under it is its exact output. `tests/docs/test_doc_examples.py` runs all of them and
compares, so an example that stops matching the code fails `make check`.

**Notation.**

- $L$ is the final scalar, usually the loss. For any array $x$ in the computation, $\bar{x}$ means
  $\partial L / \partial x$. It always has the same shape as $x$.
- An op computes $y = f(x)$. Its backward rule receives $g = \bar{y}$, the **upstream gradient**, and returns
  $\bar{x}$. In the code these are `g` (or `grad_out`) and the returned tuple.
- $\odot$ is elementwise multiplication. $\delta_{ij}$ is 1 when $i = j$ and 0 otherwise.
- D-numbers such as D12 refer to [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md). "Torch" is PyTorch, the semantic
  reference for every convention.

**Contents**

| Engine | Ops | Layers and losses | Training |
|---|---|---|---|
| [1. Chain rule](#1-the-chain-rule) | [5. Matmul](#5-matrix-multiplication) | [13. Cross-entropy](#13-cross-entropy) | [19. SGD](#19-sgd-momentum-and-nesterov) |
| [2. Forward vs reverse](#2-forward-mode-and-reverse-mode) | [6. Sum, mean](#6-sum-and-mean) | [14. BCE](#14-binary-cross-entropy-with-logits) | [20. Adam](#20-adam-and-bias-correction) |
| [3. Jacobians, VJPs](#3-jacobians-and-vector-jacobian-products) | [7. Max](#7-max-and-ties) | [15. Conv2d](#15-conv2d-as-im2col-and-matmul) | [21. AdamW](#21-adamw-and-l2-weight-decay) |
| [4. Broadcasting](#4-broadcasting-and-unbroadcast) | [8. Var, std](#8-variance-and-standard-deviation) | [16. Pooling](#16-pooling) | [22. Xavier, He](#22-xavier-and-he-initialisation) |
| | [9. ReLU](#9-relu-and-leaky-relu) | [17. BatchNorm1d](#17-batchnorm1d) | [23. Gradcheck](#23-gradient-checking-and-float64) |
| | [10. Sigmoid, tanh](#10-sigmoid-and-tanh) | [18. LayerNorm](#18-layernorm) | |
| | [11. Softmax](#11-softmax) | | |
| | [12. Log-softmax](#12-log-sum-exp-and-log-softmax) | | |

## 1. The chain rule

For one path, $L = f(u)$ and $u = h(x)$, the derivative is a product:

$$
\frac{dL}{dx} = \frac{dL}{du} \frac{du}{dx}
$$

A computation is rarely one path. If $x$ feeds several intermediate values $u_1, \dots, u_k$, then changing $x$
changes $L$ through every one of them, and to first order the effects add:

$$
\frac{\partial L}{\partial x} = \sum_{i=1}^{k} \frac{\partial L}{\partial u_i} \frac{\partial u_i}{\partial x}
$$

Read it as: **multiply along a path, add over paths**. Those are the only two operations backpropagation
performs. A backward rule does the multiplication for one op, and the engine does the addition when several ops
return a gradient for the same tensor.

**Worked example.** Take $z = xy + x^2$ at $x = 2$, $y = 3$. Name the intermediates $a = xy = 6$ and $b = x^2 = 4$,
so $z = a + b = 10$.

- $\bar{a} = \bar{b} = 1$, because $z$ is their sum.
- Through $a$, $x$ receives $\bar{a} \cdot y = 3$. Through $b$ it receives $\bar{b} \cdot 2x = 4$. The sum is 7.
- $y$ has one path: $\bar{a} \cdot x = 2$.

```python
import diffcore as dc

x = dc.tensor(2.0, requires_grad=True)
y = dc.tensor(3.0, requires_grad=True)
a = x * y
b = x**2
z = a + b
a.retain_grad()  # keep gradients of intermediates, normally discarded
b.retain_grad()
z.backward()
print("a, b, z      ", a.item(), b.item(), z.item())
print("a.grad b.grad", a.grad.item(), b.grad.item())
print("x.grad y.grad", x.grad.item(), y.grad.item())
```

```text
a, b, z       6.0 4.0 10.0
a.grad b.grad 1.0 1.0
x.grad y.grad 7.0 2.0
```

**In the code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `backward`, `_topological_order`, `Function.backward`

The addition is the expression `prev + pg` near the end of `backward`. The multiplication is in each op's own
`backward`.

## 2. Forward mode and reverse mode

Write a computation as a chain $y = f_3(f_2(f_1(x)))$, where step $i$ has Jacobian $J_i$ (section 3). The chain
rule gives

$$
J = J_3 J_2 J_1
$$

Matrix multiplication is associative, so the product may be evaluated from either end. The result is the same but
the cost is not.

- **Forward mode** starts at the input. Pick one input direction $v$ and compute $J_1 v$, then $J_2 (J_1 v)$, and so
  on, alongside the forward pass. One pass yields $Jv$: how **every output** responds to **one input
  direction**. A full gradient over $n$ inputs takes $n$ passes.
- **Reverse mode** starts at the output. Pick one output weighting $g$ and compute $g^T J_3$, then
  $(g^T J_3) J_2$, and so on, after the forward pass. One pass yields $g^T J$: how **one weighted output**
  responds to **every input**. A full Jacobian over $m$ outputs takes $m$ passes.

Training differentiates one output (the loss) with respect to every parameter, often millions of them, so $m = 1$ and
$n$ is huge. Reverse mode
gets the whole gradient in one backward pass, whose cost is a small constant multiple of the forward pass.
Backpropagation is reverse mode applied to a scalar loss.

The price is memory. Reverse mode uses the intermediates in the opposite order to the one they were computed in, so
they must be kept until the backward pass. That is why a graph holds saved arrays, why inference should run under
`no_grad`, and why DiffCore frees each node's arrays as soon as `backward` has used them (D9).

The formula is also only right for the values of the forward pass. If a saved tensor is overwritten in between, for
example by an optimizer step, $J^T g$ would mix old and new values without any sign of it. So each tensor counts the
writes to its storage, a node records the count of what it saves, and `backward` refuses a graph whose counts have
moved (D81).

**Worked example.** $f(x_1, x_2, x_3) = x_1 x_2 + x_2 x_3$ at $(2, 3, 4)$. By hand the value is 18 and the gradient is
$(x_2,\ x_1 + x_3,\ x_2) = (3, 6, 3)$. The block implements forward mode with dual numbers: each value carries its
derivative along the chosen direction. It needs three passes where reverse mode needs one.

```python
import diffcore as dc
from diffcore import nn


class Dual:
    """A value and its derivative along one input direction (forward mode)."""

    def __init__(self, value, dot):
        self.value, self.dot = value, dot

    def __add__(self, other):
        return Dual(self.value + other.value, self.dot + other.dot)

    def __mul__(self, other):
        return Dual(self.value * other.value, self.dot * other.value + self.value * other.dot)


def f(x1, x2, x3):
    return x1 * x2 + x2 * x3


point = [2.0, 3.0, 4.0]

forward = []
for i in range(3):  # one pass per input
    duals = [Dual(v, 1.0 if i == j else 0.0) for j, v in enumerate(point)]
    forward.append(f(*duals).dot)
print("forward mode, 3 passes:", forward)

xs = [dc.tensor(v, requires_grad=True) for v in point]
f(*xs).backward()  # one pass for all inputs
print("reverse mode, 1 pass:  ", [x.grad.item() for x in xs])

mlp = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
print("forward passes the MNIST MLP would need:", mlp.num_parameters())
```

```text
forward mode, 3 passes: [3.0, 6.0, 3.0]
reverse mode, 1 pass:   [3.0, 6.0, 3.0]
forward passes the MNIST MLP would need: 109386
```

**In the code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `backward`, `Context.save_for_backward`, `Context.free`, `no_grad`

DiffCore implements reverse mode only. It cannot differentiate a gradient again, because `Tensor.grad` is a plain NumPy
array with no graph behind it (D4).

## 3. Jacobians and vector-Jacobian products

For $y = f(x)$ with $x \in \mathbb{R}^n$ and $y \in \mathbb{R}^m$, the **Jacobian** is the $m \times n$ matrix

$$
J_{ij} = \frac{\partial y_i}{\partial x_j}
$$

Apply the sum-over-paths rule to one input $x_j$. It can reach $L$ through every output $y_i$:

$$
\bar{x}_j = \sum_{i} \bar{y}_i \frac{\partial y_i}{\partial x_j} = \sum_i g_i J_{ij}
\qquad \text{that is} \qquad \bar{x} = J^T g
$$

This is a **vector-Jacobian product** (VJP). It is all a backward rule ever has to return. $J$ appears in the
formula, but the code never needs it as a matrix, for two reasons.

1. **Size.** ReLU on a $128 \times 128$ activation has $16384$ inputs and outputs, so its Jacobian has $16384^2$
   entries, exactly 1 GiB in float32. The activation itself takes 64 KiB.
2. **Structure.** Almost all of those entries are zero or repeated. For an elementwise op $y_i = \phi(x_i)$, $J$ is
   diagonal, and $J^T g$ collapses to $g \odot \phi'(x)$: one multiplication per element. Every rule below follows
   the same recipe. Write $J_{ij}$, put it in the sum, and simplify until no matrix is left.

**Worked example.** $y = x^2$ at $x = (1, 2, 3)$ has $J = \mathrm{diag}(2, 4, 6)$. With $g = (1, 10, 100)$ the VJP is
$(2, 40, 600)$. The block also recovers the full $J$, one row per backward pass, by using one-hot upstream
gradients. `gradcheck` does exactly that (section 23), and nothing else in DiffCore does.

```python
import numpy as np

import diffcore as dc

x = dc.tensor([1.0, 2.0, 3.0], dtype=dc.float64, requires_grad=True)
y = x**2

rows = []
for i in range(3):
    x.grad = None
    y.backward(np.eye(3)[i], retain_graph=True)  # one-hot g picks out row i of J
    rows.append(x.grad)
J = np.stack(rows)
print(J.tolist())

g = np.array([1.0, 10.0, 100.0])
x.grad = None
y.backward(g)
print("J.T @ g ", (J.T @ g).tolist())
print("backward", x.grad.tolist())

n = 128 * 128
print("ReLU Jacobian:", n * n * 4 // 2**30, "GiB; activation:", n * 4 // 2**10, "KiB")
```

```text
[[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]]
J.T @ g  [2.0, 40.0, 600.0]
backward [2.0, 40.0, 600.0]
ReLU Jacobian: 1 GiB; activation: 64 KiB
```

**In the code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Function.backward`, `_root_gradient`

`Function.backward` takes `grad_out` ($g$) and returns one VJP per positional input. The engine then checks that each
one has its input's shape, which is the statement "$\bar{x}$ has the shape of $x$" turned into an error.

## 4. Broadcasting and unbroadcast

NumPy lets a `(3,)` vector be added to a `(2, 3)` matrix by behaving as if the vector were copied into every row. For
$y_{ij} = a_{ij} + b_j$, one element $b_j$ is used once per row, so it has one path to $L$ per row, and paths add:

$$
\bar{b}_j = \sum_i g_{ij} \frac{\partial y_{ij}}{\partial b_j} = \sum_i g_{ij}
$$

**Copying forward means summing backward.** Formally, broadcasting is a linear map $B$, and its VJP is $B^T$. The defining
property of the transpose is the identity below, which the unit tests check on random shapes:

$$
\langle g, B b \rangle = \langle B^T g, b \rangle
$$

For an op with a local derivative, the order is: multiply first, in the full output shape, then sum. For
$y = a \odot b$ with $b$ broadcast,

$$
\bar{b} = \mathrm{unbroadcast}(g \odot a,\ \mathrm{shape}(b))
$$

NumPy aligns shapes from the right. It adds missing leading axes, then stretches axes of size 1. `unbroadcast` undoes
the two steps:

1. sum away the leading axes that $b$ does not have;
2. sum, with `keepdims=True`, over each axis where $b$ has size 1 and $g$ does not.

It then checks that the result has exactly the requested shape. For example, `(4, 2, 3)` to `(1, 3)`: step 1 sums axis
0 and gives `(2, 3)`, step 2 sums axis 0 keeping it and gives `(1, 3)`.

**Worked example.** With $g = ((1, 2, 3), (4, 5, 6))$, a `(3,)` operand receives the column sums $(5, 7, 9)$, a `(2, 1)`
operand receives the row sums $((6), (15))$, and a scalar receives 21.

```python
import numpy as np

import diffcore as dc
from diffcore._broadcast import unbroadcast

g = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
for shape in [(3,), (2, 1), ()]:
    print(shape, unbroadcast(g, shape).tolist())
print(unbroadcast(np.ones((4, 2, 3)), (1, 3)).tolist())

# The same rule inside an op: y = a * b, so b receives unbroadcast(g * a).
a = dc.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
b = dc.tensor([10.0, 20.0, 30.0], requires_grad=True)
(a * b).sum().backward()
print("a.grad", a.grad.tolist())
print("b.grad", b.grad.tolist())  # column sums of a
```

```text
(3,) [5.0, 7.0, 9.0]
(2, 1) [[6.0], [15.0]]
() 21.0
[[8.0, 8.0, 8.0]]
a.grad [[10.0, 20.0, 30.0], [10.0, 20.0, 30.0]]
b.grad [5.0, 7.0, 9.0]
```

**In the code:** [`src/diffcore/_broadcast.py`](../src/diffcore/_broadcast.py): `unbroadcast`

It is used by every broadcasting op, for instance
[`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Add.backward`, `Mul.backward`, `Where.backward`
and [`src/diffcore/ops/shape.py`](../src/diffcore/ops/shape.py): `BroadcastTo.backward`.
Walkthrough A in the learning guide shows what happens when an op forgets it.

## 5. Matrix multiplication

Let $C = AB$ with $A$ of shape $(n, k)$ and $B$ of shape $(k, m)$, so $C_{ij} = \sum_p A_{ip} B_{pj}$. The entry $A_{ip}$
appears in row $i$ of $C$, in every column $j$, with coefficient $B_{pj}$. Summing over those paths:

$$
\bar{A}_{ip} = \sum_j g_{ij} B_{pj} = (g B^T)_{ip}
\qquad
\bar{B}_{pj} = \sum_i A_{ip} g_{ij} = (A^T g)_{pj}
$$

So $\bar{A} = g B^T$ and $\bar{B} = A^T g$. **Shapes confirm the formula.** $g$ is $(n, m)$ and $\bar{A}$ must be
$(n, k)$. Among products of $g$ with $B$ or $B^T$, only $g B^T$ has that shape whatever $n$, $k$ and $m$ are.

**A linear layer.** With samples as rows, `nn.Linear` computes $Y = X W^T + b$, where $W$ has shape `(out, in)`. Substitute
$A = X$ and $B = W^T$: the gradient of $W^T$ is $X^T g$, so

$$
\bar{W} = g^T X \qquad \bar{X} = g W \qquad \bar{b} = \sum_{n} g_{n}
$$

The bias is broadcast over the batch, so its gradient is a sum over the batch (section 4). $\bar{W}$ is also a sum over
the batch: one outer product of output gradient and input per sample.

**Batched matmul.** For shapes `(..., n, k)` and `(..., k, m)` each batch index is an independent product, so the same
formulas hold with the transpose taken over the last two axes only. If the batch axes were broadcast, for example one
matrix shared by a whole batch, the gradient is then reduced by `unbroadcast`.

**1-D operands.** NumPy promotes a left vector `(n,)` to `(1, n)` and a right vector to `(n, 1)`, then drops the added
axis from the result. The backward rule puts that axis back into $g$, applies the 2-D formulas and reshapes.

**Worked example.** $A = ((1, 2), (3, 4))$, $B = ((5, 6), (7, 8))$ and $g$ all ones. Then $g B^T$ has the row sums of $B$,
$(11, 15)$, in each row, and $A^T g$ has the column sums of $A$, 4 and 6, one per row.

```python
import numpy as np

import diffcore as dc

A = dc.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
B = dc.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
C = A @ B
C.backward(np.ones((2, 2)))
print("C     ", C.data.tolist())
print("A.grad", A.grad.tolist())
print("B.grad", B.grad.tolist())

# One (2, 2) matrix shared by a batch of three: its gradient is summed over the batch.
batch = dc.tensor(np.stack([A.data, 2 * A.data, 3 * A.data]))
shared = dc.tensor(B.data, requires_grad=True)
(batch @ shared).backward(np.ones((3, 2, 2)))
print("shared", shared.grad.tolist())  # (1 + 2 + 3) times B.grad
```

```text
C      [[19.0, 22.0], [43.0, 50.0]]
A.grad [[11.0, 15.0], [11.0, 15.0]]
B.grad [[4.0, 4.0], [6.0, 6.0]]
shared [[24.0, 24.0], [36.0, 36.0]]
```

**In the code:** [`src/diffcore/ops/linalg.py`](../src/diffcore/ops/linalg.py): `MatMul`, `Dot`

The layer that uses it is [`src/diffcore/nn/layers.py`](../src/diffcore/nn/layers.py): `Linear.forward`.

## 6. Sum and mean

For $y = \sum_i x_i$ every $\partial y / \partial x_i$ is 1, so each input receives $g$ unchanged. When only some axes
are reduced, each input receives the $g$ of the output cell it was summed into: $g$ is **broadcast back** over
the reduced axes. This mirrors section 4. Broadcast and sum are transposes of each other, so each is the other's
backward.

The mean over $n$ elements is the sum divided by $n$:

$$
y = \frac{1}{n} \sum_i x_i \qquad \bar{x}_i = \frac{g}{n}
$$

Here $n$ is the number of elements **reduced into one output**, not the size of the whole input.

One detail matters in code. With `keepdims=False` the reduced axes have disappeared from $g$. They must be put back as
size-1 axes in their original positions before broadcasting, otherwise NumPy aligns $g$ with the wrong axis. For a square
input that mistake raises no error.

**Worked example.** $x$ has shape `(2, 3)`, reduced over axis 1, with $g = (10, 20)$. Sum gives 10 across the first row and 20
across the second. Mean divides by 3, not by 6. With $g = (3, 6)$ it gives 1 and 2.

```python
import numpy as np

import diffcore as dc

x = dc.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)

s = x.sum(axis=1)
s.backward(np.array([10.0, 20.0]))
print("sum ", s.data.tolist(), x.grad.tolist())

x.grad = None
m = x.mean(axis=1)
m.backward(np.array([3.0, 6.0]))
print("mean", m.data.tolist(), x.grad.tolist())
```

```text
sum  [6.0, 15.0] [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]]
mean [2.0, 5.0] [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]
```

**In the code:** [`src/diffcore/ops/reduce.py`](../src/diffcore/ops/reduce.py): `Sum`, `Mean`, `_expand`

## 7. Max and ties

If one element $x_k$ is strictly the largest, a small change to any other element leaves $\max(x)$ alone and a small
change to $x_k$ passes straight through. The gradient is $g$ at position $k$ and 0 elsewhere.

When several elements share the maximum, the function has a kink and no derivative. Any split of $g$ among the tied
elements that is non-negative and adds up to $g$ is a valid **subgradient**. A framework has to choose one.
DiffCore follows torch's `amax` and splits evenly (D12). With $c$ tied maxima:

$$
\bar{x}_i = \frac{g}{c} \ \text{ if } x_i = \max(x) \qquad \bar{x}_i = 0 \ \text{ otherwise}
$$

The even split treats tied elements alike, so the result does not depend on their order. The related ops make these
choices, all copied from torch:

| Op | At a tie |
|---|---|
| `max`, `min` over an axis | $g / c$ to each of the $c$ tied elements |
| `maximum(a, b)`, `minimum(a, b)` | $g / 2$ to each operand |
| `max_pool2d` | all of $g$ to the first maximum in the window |

**Worked example.** $x = (1, 3, 3, 2)$ with $g = 1$ gives $(0, 0.5, 0.5, 0)$. The second half of the block shows why
gradient checks must stay away from kinks. With three tied maxima the rule gives $1/3$ each. A central difference gives
$1/2$: raising one element by $\epsilon$ raises the max by $\epsilon$, lowering it changes nothing, and
$(\epsilon - 0) / 2\epsilon = 1/2$.

```python
import diffcore as dc

x = dc.tensor([1.0, 3.0, 3.0, 2.0], requires_grad=True)
x.max().backward()
print("two tied:  ", x.grad.tolist())

y = dc.tensor([3.0, 3.0, 3.0], dtype=dc.float64, requires_grad=True)
result = dc.testing.gradcheck(lambda t: t.max(), [y], raise_exception=False)
print("three tied: analytic", round(result.worst["analytic"], 4))
print("            numeric ", round(result.worst["numeric"], 4))
```

```text
two tied:   [0.0, 0.5, 0.5, 0.0]
three tied: analytic 0.3333
            numeric  0.5
```

**In the code:** [`src/diffcore/ops/reduce.py`](../src/diffcore/ops/reduce.py): `_Extremum`, `Max`, `Min`

The elementwise versions are in
[`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Maximum`, `Minimum`, `_tie_split`.

## 8. Variance and standard deviation

With mean $\mu$ and correction $c$ (1 for the unbiased estimate, 0 for the biased one):

$$
v = \frac{1}{n - c} \sum_i (x_i - \mu)^2
$$

Changing $x_k$ changes its own deviation and, through $\mu$, every other deviation: $\partial (x_i - \mu) / \partial x_k = \delta_{ik} - 1/n$.
Therefore

$$
\frac{\partial v}{\partial x_k}
= \frac{2}{n - c} \sum_i (x_i - \mu) \left( \delta_{ik} - \frac{1}{n} \right)
= \frac{2 (x_k - \mu)}{n - c} - \frac{2}{n (n - c)} \sum_i (x_i - \mu)
= \frac{2 (x_k - \mu)}{n - c}
$$

The last sum is zero because deviations from the mean cancel. So the indirect path through $\mu$ contributes nothing, and
$\bar{x} = 2 g (x - \mu) / (n - c)$.

For $s = \sqrt{v}$, one more chain-rule step with $ds/dv = 1/(2s)$ gives

$$
\bar{x} = \frac{g (x - \mu)}{(n - c) s}
$$

This is $0/0$ when all elements are equal. DiffCore returns 0 there, as torch does (D48).

**Why two passes.** Algebraically $v = E[x^2] - \mu^2$ for $c = 0$. Numerically that subtracts two large, nearly equal
numbers. At $x = 10^9 + (0, 1, 2)$ the squares are near $10^{18}$, where consecutive float64 values are 128 apart, so a
variance of order 1 is lost. The code computes the mean first, subtracts it, then averages the squares (D14).

**Worked example.** $x = (1, 2, 3, 6)$ has $\mu = 3$, deviations $(-2, -1, 0, 3)$ and sum of squares 14. With $c = 1$,
$v = 14/3 \approx 4.6667$ and the gradient is $\tfrac{2}{3} (-2, -1, 0, 3)$.

```python
import numpy as np

import diffcore as dc

x = dc.tensor([1.0, 2.0, 3.0, 6.0], dtype=dc.float64, requires_grad=True)
v = x.var()
v.backward()
print("var", round(v.item(), 4), x.grad.round(4).tolist())

x.grad = None
s = x.std()
s.backward()
print("std", round(s.item(), 4), x.grad.round(4).tolist())

big = np.array([1e9, 1e9 + 1, 1e9 + 2])
print("two-pass:", dc.tensor(big).var().item())
print("E[x^2] - E[x]^2, rescaled:", (np.mean(big**2) - np.mean(big) ** 2) * 3 / 2)
```

```text
var 4.6667 [-1.3333, -0.6667, 0.0, 2.0]
std 2.1602 [-0.3086, -0.1543, 0.0, 0.4629]
two-pass: 1.0
E[x^2] - E[x]^2, rescaled: 0.0
```

**In the code:** [`src/diffcore/ops/reduce.py`](../src/diffcore/ops/reduce.py): `_centered`, `Var`, `Std`

## 9. ReLU and leaky ReLU

$\mathrm{relu}(x) = \max(x, 0)$ has slope 1 for $x > 0$ and 0 for $x < 0$. It is elementwise, so the VJP is a mask:

$$
\bar{x} = g \odot [x > 0]
$$

At $x = 0$ any slope in $[0, 1]$ is a valid subgradient. DiffCore uses 0, as torch does (D12). In practice the choice matters
only when exact zeros are common, for instance after zero initialisation, where a slope of 0 means nothing flows.

A unit whose input is negative for every sample gets zero gradient, so its incoming weights stop moving: a "dead" unit.
**Leaky ReLU** keeps a small slope $\alpha$ on the negative side, and its gradient is $g$ for $x > 0$ and $\alpha g$ for
$x \le 0$, including at 0.

**Worked example.** $x = (-2, 0, 3)$, $g = (10, 10, 10)$, $\alpha = 0.5$.

```python
import numpy as np

import diffcore as dc
from diffcore import functional as F

g = np.array([10.0, 10.0, 10.0])
for name, fn in [("relu", dc.relu), ("leaky_relu", lambda t: F.leaky_relu(t, 0.5))]:
    x = dc.tensor([-2.0, 0.0, 3.0], requires_grad=True)
    y = fn(x)
    y.backward(g)
    print(name, y.data.tolist(), x.grad.tolist())
```

```text
relu [0.0, 0.0, 3.0] [0.0, 0.0, 10.0]
leaky_relu [-1.0, 0.0, 3.0] [5.0, 5.0, 10.0]
```

**In the code:** [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `ReLU`, `LeakyReLU`

`ReLU` saves its **output** and masks where `out <= 0`. That is equivalent to testing the input, and a nan input still passes its
gradient through, as in torch (D40).

## 10. Sigmoid and tanh

Let $\sigma(x) = 1 / (1 + e^{-x})$. By the quotient rule

$$
\sigma'(x) = \frac{e^{-x}}{(1 + e^{-x})^2} = \frac{1}{1 + e^{-x}} \cdot \frac{e^{-x}}{1 + e^{-x}} = \sigma(x) (1 - \sigma(x))
$$

because $1 - \sigma(x) = e^{-x} / (1 + e^{-x})$. For $\tanh = \sinh / \cosh$,

$$
\tanh'(x) = \frac{\cosh^2 x - \sinh^2 x}{\cosh^2 x} = 1 - \tanh^2(x)
$$

Both derivatives can be written in terms of the output, so the op saves its output and never needs $x$ in the backward
pass. The VJPs are $g \odot \sigma (1 - \sigma)$ and $g \odot (1 - t^2)$ with $t = \tanh(x)$.

**Vanishing gradients.** $\sigma'$ peaks at $1/4$, at $x = 0$. Ignoring the weights, ten sigmoid layers scale a gradient by at most
$(1/4)^{10} \approx 10^{-6}$. $\tanh'$ peaks at 1, which is better, but both go to 0 when the unit saturates. ReLU has slope exactly 1
on its active side.

**Stability.** $e^{-x}$ overflows for large negative $x$. The code uses the form whose exponent is never positive (D14):

$$
\sigma(x) = \frac{1}{1 + e^{-x}} \ \text{ for } x \ge 0
\qquad
\sigma(x) = \frac{e^{x}}{1 + e^{x}} \ \text{ for } x < 0
$$

**Worked example.** At $x = \ln 3$, $e^{-x} = 1/3$, so $\sigma = 3/4$ and $\sigma' = 3/16 = 0.1875$. Also
$\tanh = (3 - 1/3) / (3 + 1/3) = 0.8$ and $\tanh' = 0.36$.

```python
import numpy as np

import diffcore as dc

for name in ["sigmoid", "tanh"]:
    x = dc.tensor(np.log(3.0), requires_grad=True)
    y = getattr(dc, name)(x)
    y.backward()
    print(name, round(y.item(), 6), round(x.grad.item(), 6))

print(dc.sigmoid(dc.tensor([-1e4, 0.0, 1e4])).data.tolist())  # no overflow
```

```text
sigmoid 0.75 0.1875
tanh 0.8 0.36
[0.0, 0.5, 1.0]
```

**In the code:** [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `Sigmoid`, `Tanh`

## 11. Softmax

Softmax turns a vector of logits into probabilities:

$$
s_i = \frac{e^{x_i}}{\sum_k e^{x_k}}
$$

Every output depends on every input through the denominator, so the Jacobian is **not** diagonal. Differentiate
$\ln s_i = x_i - \ln \sum_k e^{x_k}$ with respect to $x_j$. The result is $\delta_{ij} - s_j$, so

$$
J_{ij} = \frac{\partial s_i}{\partial x_j} = s_i (\delta_{ij} - s_j)
\qquad \text{that is} \qquad J = \mathrm{diag}(s) - s s^T
$$

Put it into the VJP and simplify:

$$
\bar{x}_j = \sum_i g_i s_i (\delta_{ij} - s_j) = g_j s_j - s_j \sum_i g_i s_i = s_j \left( g_j - \sum_i g_i s_i \right)
$$

That is one weighted sum and one elementwise product: $O(C)$ work for $C$ classes instead of building a $C \times C$ matrix. The
common mistake is to copy the sigmoid rule and return $g \odot s (1 - s)$. That keeps only the diagonal of $J$ (walkthrough B
in the learning guide).

**A useful check.** Adding a constant to all logits does not change $s$, so the gradient has no component along the all-ones
direction: the entries of $\bar{x}$ must sum to 0 for any $g$.

The same invariance gives the stable forward pass. Subtracting $m = \max(x)$ first leaves $s$ unchanged and makes every
exponent at most 0, so nothing overflows (D14).

**Worked example.** $x = (0, \ln 2, \ln 5)$ has exponentials $(1, 2, 5)$ with sum 8, so $s = (0.125, 0.25, 0.625)$. With
$g = (8, 4, 0)$ the weighted sum is $1 + 1 + 0 = 2$, and $\bar{x} = s \odot (6, 2, -2) = (0.75, 0.5, -1.25)$. It sums to 0. The
elementwise mistake gives $(0.875, 0.75, 0)$, which does not.

```python
import numpy as np

import diffcore as dc

x = dc.tensor(np.log([1.0, 2.0, 5.0]), requires_grad=True)
g = np.array([8.0, 4.0, 0.0])
s = dc.softmax(x)
s.backward(g)
p = s.data
print("softmax   ", p.round(6).tolist())
print("VJP       ", x.grad.round(6).tolist())
print("J^T g     ", ((np.diag(p) - np.outer(p, p)).T @ g).round(6).tolist())
print("diag only ", (g * p * (1 - p)).round(6).tolist(), "<- wrong")
assert abs(x.grad.sum()) < 1e-12
```

```text
softmax    [0.125, 0.25, 0.625]
VJP        [0.75, 0.5, -1.25]
J^T g      [0.75, 0.5, -1.25]
diag only  [0.875, 0.75, 0.0] <- wrong
```

**In the code:** [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `Softmax`, `_shifted`

## 12. Log-sum-exp and log-softmax

**Log-sum-exp** is $\mathrm{lse}(x) = \ln \sum_k e^{x_k}$. Factor out the maximum $m$:

$$
\ln \sum_k e^{x_k} = \ln \left( e^m \sum_k e^{x_k - m} \right) = m + \ln \sum_k e^{x_k - m}
$$

Each exponent is now at most 0, so each term is at most 1, and the largest term is exactly 1. The sum therefore lies in $[1, n]$: it
cannot overflow, and its logarithm is never $\ln 0$. The gradient is softmax:

$$
\frac{\partial \mathrm{lse}}{\partial x_j} = \frac{e^{x_j}}{\sum_k e^{x_k}} = s_j = e^{x_j - \mathrm{lse}(x)}
$$

The last form is exact on paper but not in floating point. When $m$ is large, adding it rounds $\ln \sum_k e^{x_k - m}$ away:
in float32, $\mathrm{lse}(10^8, 10^8)$ is stored as $10^8$, and $e^{x_j - \mathrm{lse}(x)}$ gives $(1, 1)$ instead of
$(\tfrac{1}{2}, \tfrac{1}{2})$. `LogSumExp.backward` therefore normalises before $m$ comes back in:

$$
s_j = \exp\left( (x_j - m) - \ln \sum_k e^{x_k - m} \right)
$$

These always sum to 1, up to rounding, whatever the offset. torch uses the last form above, so the two differ there (D85).

**Log-softmax** is $\ell_i = \ln s_i = x_i - \mathrm{lse}(x)$. Its Jacobian is $\partial \ell_i / \partial x_j = \delta_{ij} - s_j$, so

$$
\bar{x}_j = \sum_i g_i (\delta_{ij} - s_j) = g_j - s_j \sum_i g_i
$$

**Why not `log(softmax(x))`?** Softmax can underflow to exactly 0, and then the logarithm is $-\infty$ although the true answer is
an ordinary number. For $x = (0, -1000)$ the true $\ell_2$ is $-1000$. Fusing the two steps never forms the tiny probability.

An all $-\infty$ slice gives $-\infty$ from `logsumexp` but nan from `softmax` and `log_softmax`, as in torch. The full table of
extreme inputs is in [OPS.md](OPS.md).

**Worked example.** The logits of section 11, with $g = (1, 0, 0)$. Then $\sum g = 1$ and
$\bar{x} = (1 - 0.125,\ -0.25,\ -0.625)$.

```python
import numpy as np

import diffcore as dc

x = dc.tensor(np.log([1.0, 2.0, 5.0]), requires_grad=True)
dc.log_softmax(x).backward(np.array([1.0, 0.0, 0.0]))
print("log_softmax VJP", x.grad.round(6).tolist())

x.grad = None
total = dc.logsumexp(x)
total.backward()
print("logsumexp", round(total.item(), 6), "= ln 8 =", round(np.log(8.0), 6))
print("its grad ", x.grad.round(6).tolist())

far = dc.tensor([0.0, -1000.0], dtype=dc.float64)
with np.errstate(divide="ignore"):
    print("log(softmax)", dc.softmax(far).log().data.tolist())
print("log_softmax ", dc.log_softmax(far).data.tolist())

offset = dc.tensor([1e8, 1e8], requires_grad=True)  # float32
top = dc.logsumexp(offset)
top.backward()
print("textbook gradient", np.exp(offset.data - top.data).tolist(), "DiffCore", offset.grad.tolist())
```

```text
log_softmax VJP [0.875, -0.25, -0.625]
logsumexp 2.079442 = ln 8 = 2.079442
its grad  [0.125, 0.25, 0.625]
log(softmax) [0.0, -inf]
log_softmax  [0.0, -1000.0]
textbook gradient [1.0, 1.0] DiffCore [0.5, 0.5]
```

**In the code:** [`src/diffcore/ops/reduce.py`](../src/diffcore/ops/reduce.py): `LogSumExp`

The fused activation is [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `LogSoftmax`.

## 13. Cross-entropy

For logits $x$ of shape $(N, C)$ and integer targets $t_n$, the mean cross-entropy is

$$
L = -\frac{1}{N} \sum_{n=1}^{N} \ell_{n, t_n} \qquad \ell_n = \mathrm{logsoftmax}(x_n)
$$

Take one sample, $L_n = -\ell_{n, t}$. The upstream gradient of $\ell_n$ is $-1$ at position $t$ and 0 elsewhere, so
$\sum_i g_i = -1$. Insert it in the log-softmax VJP of section 12:

$$
\bar{x}_{nj} = -\delta_{jt} - s_{nj} \cdot (-1) = s_{nj} - \delta_{jt}
$$

Averaging over the batch divides by $N$:

$$
\bar{x} = \frac{\mathrm{softmax}(x) - \mathrm{onehot}(t)}{N}
$$

**Predicted minus actual, over $N$.** Each row sums to 0. Each entry of $s - \mathrm{onehot}$ lies in $[-1, 1]$. A confidently wrong
prediction gets a gradient near $\pm 1$, so the logits always receive a useful signal. Putting a squared error on top of softmax
multiplies in the softmax Jacobian, which goes to 0 exactly when the model is confidently wrong.

**A sanity check for training.** With all logits equal, $s = 1/C$ and $L = \ln C$. A freshly initialised 10-class classifier should start
near $\ln 10 \approx 2.303$. A much larger first loss usually means the logits are too big or the labels are wrong.

In DiffCore the per-sample loss is one fused node, and the $1/N$ comes from the `Mean` node after it, which sends $g = 1/N$ to
every sample. With class weights, `'mean'` divides by $\sum_n w_{t_n}$ instead of $N$ (torch).
`fit` and `evaluate` therefore add up numerators and denominators over the batches, which gives the loss of the full dataset for any batch
size (D93). Probability targets of shape $(N, C)$
take a second route, through the `LogSoftmax` op.

**Worked example.** $N = 2$. Row 1 has the logits of section 11 and target 2: $s - \mathrm{onehot} = (0.125, 0.25, -0.375)$. Row 2 has
equal logits and target 0: $(-2/3, 1/3, 1/3)$. Both are divided by 2. The loss is $-(\ln 0.625 + \ln \tfrac{1}{3}) / 2 \approx 0.7843$.

```python
import numpy as np

import diffcore as dc
from diffcore import functional as F

x = dc.tensor(np.stack([np.log([1.0, 2.0, 5.0]), np.zeros(3)]), requires_grad=True)
target = dc.tensor([2, 0])
loss = F.cross_entropy(x, target)
loss.backward()
print("loss", round(loss.item(), 4))
print("grad", x.grad.round(4).tolist())

expected = (dc.softmax(x, axis=1).data - np.eye(3)[target.data]) / 2
np.testing.assert_allclose(x.grad, expected, rtol=1e-12)

untrained = F.cross_entropy(dc.zeros(4, 10), dc.tensor([0, 1, 2, 3]))
print("ln 10 =", round(untrained.item(), 4))
```

```text
loss 0.7843
grad [[0.0625, 0.125, -0.1875], [-0.3333, 0.1667, 0.1667]]
ln 10 = 2.3026
```

**In the code:** [`src/diffcore/functional.py`](../src/diffcore/functional.py): `CrossEntropy`, `cross_entropy`, `NLLLoss`

## 14. Binary cross-entropy with logits

For one logit $x$ and a target $y \in [0, 1]$:

$$
L = -\left[ y \ln \sigma(x) + (1 - y) \ln (1 - \sigma(x)) \right]
$$

Let $\mathrm{softplus}(u) = \ln(1 + e^u)$. Then $\ln \sigma(x) = -\mathrm{softplus}(-x)$ and
$\ln(1 - \sigma(x)) = -x - \mathrm{softplus}(-x)$. Substitute and collect:

$$
L = (1 - y) x + \mathrm{softplus}(-x)
$$

**Stable form.** $e^{-x}$ overflows when $x$ is very negative. Pull out the large part:
$\mathrm{softplus}(-x) = \max(-x, 0) + \ln(1 + e^{-|x|})$. Since $x + \max(-x, 0) = \max(x, 0)$,

$$
L = \max(x, 0) - x y + \ln \left( 1 + e^{-|x|} \right)
$$

The exponent is never positive, and `log1p` keeps full precision when $e^{-|x|}$ is tiny.

**Gradient.** Since $\frac{d}{dx} \mathrm{softplus}(-x) = -\sigma(-x) = -(1 - \sigma(x))$,

$$
\frac{dL}{dx} = (1 - y) - (1 - \sigma(x)) = \sigma(x) - y
$$

This is predicted minus actual again. With `pos_weight` $p$ on the positive term, let $w = 1 + (p - 1) y$. The loss becomes
$(1 - y) x + w \cdot \mathrm{softplus}(-x)$ and the gradient $w \sigma(x) - p y$.

**Why not a sigmoid followed by BCE on probabilities?** For $x = -10^4$ the sigmoid is exactly 0 in floating point and its logarithm is
$-\infty$. `binary_cross_entropy` has to clamp each log term at $-100$, as torch does. The fused form returns the true loss, $10^4$.
On probabilities the formula also makes sense only for $y \in [0, 1]$: outside, the loss can be negative. `binary_cross_entropy` raises
`ValueError` for such targets and for nan, as torch does (D95).

**Worked example.** $x = \ln 3$, so $\sigma = 0.75$. For $y = 1$: $L = -\ln 0.75 \approx 0.2877$ and gradient $-0.25$. For $y = 0$:
$L = -\ln 0.25 \approx 1.3863$ and gradient $0.75$.

```python
import numpy as np

import diffcore as dc
from diffcore import functional as F

x = dc.tensor(np.log([3.0, 3.0]), requires_grad=True)
y = dc.tensor([1.0, 0.0], dtype=dc.float64)
loss = F.binary_cross_entropy_with_logits(x, y, reduction="none")
loss.backward(np.ones(2))
print("loss", loss.data.round(4).tolist())
print("grad", x.grad.round(4).tolist())

bad = dc.tensor([-1e4], dtype=dc.float64)
one = dc.tensor([1.0], dtype=dc.float64)
print("with logits  ", F.binary_cross_entropy_with_logits(bad, one).item())
print("sigmoid + BCE", F.binary_cross_entropy(bad.sigmoid(), one).item())
```

```text
loss [0.2877, 1.3863]
grad [-0.25, 0.75]
with logits   10000.0
sigmoid + BCE 100.0
```

**In the code:** [`src/diffcore/functional.py`](../src/diffcore/functional.py): `BinaryCrossEntropyWithLogits`, `BinaryCrossEntropy`

## 15. Conv2d as im2col and matmul

The layer computes a cross-correlation: the kernel is not flipped, as in torch. With zero-padded input $x$, kernel size
$k_h \times k_w$ and strides $s_h, s_w$, for sample $n$ and output channel $o$:

$$
y_{n,o,r,q} = b_o + \sum_{c,i,j} w_{o,c,i,j} x_{n,\ c,\ r s_h + i,\ q s_w + j}
$$

The output height is $\lfloor (H + 2 p_h - k_h) / s_h \rfloor + 1$, and the width is analogous.

**Step 1, im2col.** Collect the input values under each window into an array

$$
\mathrm{cols}_{n,c,r,q,i,j} = x_{n,\ c,\ r s_h + i,\ q s_w + j}
$$

**Step 2, matmul.** Flatten $(n, r, q)$ into rows and $(c, i, j)$ into columns. The convolution is now one matrix product: a matrix
with one row per window, times $W^T$ with one column per output channel. `np.tensordot` performs exactly this
reshape-and-multiply.

**Backward.** The two steps are undone in reverse order.

- *Matmul step.* These are the linear-layer rules of section 5. The weight gradient contracts $g$ with the columns, and the gradient of
  the columns contracts $g$ with the weights:

$$
\bar{w}_{o,c,i,j} = \sum_{n,r,q} g_{n,o,r,q} \mathrm{cols}_{n,c,r,q,i,j}
\qquad
\overline{\mathrm{cols}}_{n,c,r,q,i,j} = \sum_o w_{o,c,i,j} g_{n,o,r,q}
$$

- *im2col step.* im2col only copies values, and one pixel is copied into every window that covers it. Copying forward means summing
  backward, so each pixel receives the **sum** of its gradients over all windows. This scatter-add is called **col2im**.
- *Bias.* It is broadcast over $n, r, q$, so $\bar{b}_o = \sum_{n,r,q} g_{n,o,r,q}$.

col2im loops over the $k_h k_w$ kernel offsets in Python. For one offset $(i, j)$, the pixels hit by all windows form a regular strided grid
with no repeats, so a whole batch is added with one slice assignment (D17). Finally the padding border is cropped off.

The price of im2col is memory: the columns hold about $k_h k_w / (s_h s_w)$ times as many values as the input.

**Worked example.** $x$ is $3 \times 3$ with values 1 to 9 and $w = ((1, 2), (3, 4))$, stride 1, no padding. The first output is
$1 \cdot 1 + 2 \cdot 2 + 3 \cdot 4 + 4 \cdot 5 = 37$. With $g$ all ones:

- $\bar{w}_{00}$ is the sum of the top-left pixels of the four windows, $1 + 2 + 4 + 5 = 12$.
- The centre pixel is in all four windows, once under each weight, so it gets $1 + 2 + 3 + 4 = 10$. The top-left corner is in one window
  and gets $w_{00} = 1$.

The block compares the library with a direct im2col, matmul and col2im.

```python
import numpy as np

import diffcore as dc
from diffcore import functional as F

image = np.arange(1.0, 10.0).reshape(3, 3)
kernel = np.array([[1.0, 2.0], [3.0, 4.0]])
x = dc.tensor(image[None, None], requires_grad=True)  # (N, C, H, W) = (1, 1, 3, 3)
w = dc.tensor(kernel[None, None], requires_grad=True)  # (O, C, kh, kw) = (1, 1, 2, 2)
b = dc.tensor([0.0], dtype=dc.float64, requires_grad=True)
y = F.conv2d(x, w, b)
y.backward(np.ones((1, 1, 2, 2)))
print("y     ", y.data[0, 0].tolist())
print("w.grad", w.grad[0, 0].tolist())
print("x.grad", x.grad[0, 0].tolist())
print("b.grad", b.grad.tolist())

# By hand: one row per window, one column per kernel offset.
corners = [(0, 0), (0, 1), (1, 0), (1, 1)]
cols = np.stack([image[r : r + 2, q : q + 2].ravel() for r, q in corners])  # im2col
g = np.ones((4, 1))
assert np.array_equal((cols @ kernel.ravel()).reshape(2, 2), y.data[0, 0])  # matmul
assert np.array_equal((g.T @ cols).reshape(2, 2), w.grad[0, 0])
cols_grad = g @ kernel.ravel()[None, :]
image_grad = np.zeros((3, 3))
for row, (r, q) in zip(cols_grad, corners):  # col2im: overlapping windows add
    image_grad[r : r + 2, q : q + 2] += row.reshape(2, 2)
assert np.array_equal(image_grad, x.grad[0, 0])
```

```text
y      [[37.0, 47.0], [67.0, 77.0]]
w.grad [[12.0, 16.0], [24.0, 28.0]]
x.grad [[1.0, 3.0, 2.0], [4.0, 10.0, 6.0], [3.0, 7.0, 4.0]]
b.grad [4.0]
```

**In the code:** [`src/diffcore/ops/conv.py`](../src/diffcore/ops/conv.py): `Conv2d`, `_windows`, `_col2im`, `conv2d`

## 16. Pooling

Pooling uses the same windows but no weights. Each channel is handled separately, and the backward pass is col2im with a different
piece per offset.

**Max pooling.** Each output copies one input element, the window's argmax, so all of $g$ goes to that element. Overlapping windows
that pick the same element add. On a tie the **first** maximum in row-major order gets everything, as in torch (D12, D62). This
differs from the `max` reduction, which splits evenly (section 7).

**Average pooling.** Each output is a mean over $k_h k_w$ values, so every element of the window gets $g / (k_h k_w)$. Padded zeros
count in the divisor (torch's `count_include_pad=True`).

**Worked example.** A $4 \times 4$ input with $2 \times 2$ windows and $g = ((1, 2), (3, 4))$. The top-right window $((0, 1), (1, 0))$
has a tie, and the first 1 wins.

```python
import numpy as np

import diffcore as dc
from diffcore import functional as F

image = np.array([[1, 2, 0, 1], [3, 4, 1, 0], [5, 5, 2, 1], [0, 1, 1, 3]], dtype=np.float64)
g = np.array([[1.0, 2.0], [3.0, 4.0]])[None, None]
for pool in [F.max_pool2d, F.avg_pool2d]:
    x = dc.tensor(image[None, None], requires_grad=True)
    y = pool(x, 2)
    y.backward(g)
    print(pool.__name__, y.data[0, 0].tolist())
    print(x.grad[0, 0])
```

```text
max_pool2d [[4.0, 1.0], [5.0, 3.0]]
[[0. 0. 0. 2.]
 [0. 1. 0. 0.]
 [3. 0. 0. 0.]
 [0. 0. 0. 4.]]
avg_pool2d [[2.5, 0.5], [2.75, 1.75]]
[[0.25 0.25 0.5  0.5 ]
 [0.25 0.25 0.5  0.5 ]
 [0.75 0.75 1.   1.  ]
 [0.75 0.75 1.   1.  ]]
```

**In the code:** [`src/diffcore/ops/conv.py`](../src/diffcore/ops/conv.py): `MaxPool2d`, `AvgPool2d`, `_col2im`

## 17. BatchNorm1d

For each feature column of an $(N, C)$ batch, with $\sigma = \sqrt{v + \epsilon}$:

$$
\mu = \frac{1}{N} \sum_n x_n \qquad
v = \frac{1}{N} \sum_n (x_n - \mu)^2 \qquad
\hat{x}_n = \frac{x_n - \mu}{\sigma} \qquad
y_n = \gamma \hat{x}_n + \beta
$$

**Backward.** The affine part is easy: $\bar{\gamma} = \sum_n g_n \hat{x}_n$, $\bar{\beta} = \sum_n g_n$, and the normalised value gets
$h_n = \gamma g_n$. An input $x_n$ then reaches $\hat{x}$ by three routes: directly, through $\mu$ and through $v$.

- $\bar{v} = \sum_n h_n (x_n - \mu) \cdot \left( -\tfrac{1}{2} \sigma^{-3} \right)$, from $\partial \sigma^{-1} / \partial v = -\tfrac{1}{2} \sigma^{-3}$.
- $\bar{\mu} = -\tfrac{1}{\sigma} \sum_n h_n$. The route from $\mu$ through $v$ is zero, because deviations cancel (section 8).
- $\bar{x}_n = \dfrac{h_n}{\sigma} + \bar{v} \cdot \dfrac{2 (x_n - \mu)}{N} + \dfrac{\bar{\mu}}{N}$.

Substitute the first two into the third, using $x_n - \mu = \sigma \hat{x}_n$:

$$
\bar{x}_n = \frac{1}{\sigma} \left[ h_n - \frac{1}{N} \sum_m h_m - \hat{x}_n \cdot \frac{1}{N} \sum_m h_m \hat{x}_m \right]
$$

In words: scale by $1/\sigma$ after removing from $h$ its mean and its component along $\hat{x}$. Those are the two directions the
normalisation cancels, since shifting or (up to $\epsilon$) rescaling the whole column does not change $\hat{x}$. The gradient of one sample depends on the
whole batch.

DiffCore has **no hand-written rule** for this. `batch_norm` is composed from `mean`, `var`, `sub`, `add`, `sqrt`, `div` and `mul`, and the engine
adds the three routes by itself (D16). The formula above is a check on that.

**Training and evaluation.** Training normalises with the biased variance and updates running statistics outside the graph,
$r \leftarrow (1 - m) r + m \cdot \mathrm{stat}$, using the **unbiased** variance for `running_var` (torch). Evaluation uses the running
statistics as constants, so the gradient is just $\bar{x}_n = \gamma g_n / \sigma$ and samples are independent.

**Worked example.** One feature, $x = (0, 0, 2, 2)$, $\epsilon = 0$, $\gamma = 1$, $\beta = 0$. Then $\mu = 1$, $v = 1$ and
$\hat{x} = (-1, -1, 1, 1)$. With $g = (1, 0, 0, 0)$ the mean of $h$ is $0.25$ and the mean of $h \hat{x}$ is $-0.25$, so
$\bar{x}_1 = 1 - 0.25 - 0.25 = 0.5$, $\bar{x}_2 = 0 - 0.25 - 0.25 = -0.5$, and the last two are $-0.25 + 0.25 = 0$. With momentum 0.1
the running mean becomes $0.1$ and the running variance $0.9 + 0.1 \cdot \tfrac{4}{3} \approx 1.0333$.

```python
import numpy as np

import diffcore as dc
from diffcore import functional as F

x = dc.tensor([[0.0], [0.0], [2.0], [2.0]], dtype=dc.float64, requires_grad=True)
gamma = dc.tensor([1.0], dtype=dc.float64, requires_grad=True)
beta = dc.tensor([0.0], dtype=dc.float64, requires_grad=True)
running_mean, running_var = np.zeros(1), np.ones(1)
y = F.batch_norm(x, running_mean, running_var, gamma, beta, training=True, eps=0.0)
y.backward(np.array([[1.0], [0.0], [0.0], [0.0]]))
print("y      ", y.data.ravel().tolist())
print("x.grad ", x.grad.ravel().tolist())
print("gamma, beta grads", gamma.grad.tolist(), beta.grad.tolist())
print("running", running_mean.round(4).tolist(), running_var.round(4).tolist())
```

```text
y       [-1.0, -1.0, 1.0, 1.0]
x.grad  [0.5, -0.5, 0.0, 0.0]
gamma, beta grads [-1.0] [1.0]
running [0.1] [1.0333]
```

**In the code:** [`src/diffcore/functional.py`](../src/diffcore/functional.py): `batch_norm`, `_affine`

The layer with its buffers is [`src/diffcore/nn/norm.py`](../src/diffcore/nn/norm.py): `BatchNorm1d`.

## 18. LayerNorm

LayerNorm applies the same formula along the other direction: for each sample, $\mu$ and $v$ (biased) are taken over the trailing feature
axes. The backward derivation is unchanged, with sums over features instead of over the batch:

$$
\bar{x}_i = \frac{1}{\sigma} \left[ h_i - \mathrm{mean}(h) - \hat{x}_i \cdot \mathrm{mean}(h \hat{x}) \right]
$$

The consequences are what differ. Samples do not interact, a batch of one works, there are no running statistics, and training and evaluation
compute the same thing. The affine parameters have one entry per normalised position.

**Worked example.** Two samples with the pattern of section 17. The second is $10x + 10$, so it has the same $\hat{x}$, but its $\sigma$ is 10 and its
gradient is ten times smaller.

```python
import numpy as np

import diffcore as dc
from diffcore import functional as F

data = [[0.0, 0.0, 2.0, 2.0], [10.0, 10.0, 30.0, 30.0]]
x = dc.tensor(data, dtype=dc.float64, requires_grad=True)
y = F.layer_norm(x, 4, eps=0.0)
y.backward(np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))
print(y.data.tolist())
print(x.grad.round(6).tolist())
```

```text
[[-1.0, -1.0, 1.0, 1.0], [-1.0, -1.0, 1.0, 1.0]]
[[0.5, -0.5, 0.0, 0.0], [0.05, -0.05, 0.0, 0.0]]
```

**In the code:** [`src/diffcore/functional.py`](../src/diffcore/functional.py): `layer_norm`

The layer is [`src/diffcore/nn/norm.py`](../src/diffcore/nn/norm.py): `LayerNorm`.

## 19. SGD, momentum and Nesterov

**Gradient descent.** To first order, $L(\theta + d) \approx L(\theta) + g^T d$. Choosing $d = -\eta g$ changes the loss by about
$-\eta \lVert g \rVert^2$, a decrease if $\eta$ is small enough for the approximation to hold. "Stochastic" means that $g$ comes from a
mini-batch: a noisy but unbiased estimate of the full gradient.

How small is small enough? On $L = \tfrac{1}{2} \lambda \theta^2$ the gradient is $\lambda \theta$ and one step gives
$\theta \leftarrow (1 - \eta \lambda) \theta$. This converges only if $|1 - \eta \lambda| < 1$, so $\eta < 2 / \lambda$. The steepest
direction limits the learning rate, and flat directions then move slowly.

**Momentum** keeps a decaying sum of past gradients:

$$
v \leftarrow \mu v + g \qquad \theta \leftarrow \theta - \eta v
$$

If $g$ is constant, $v$ approaches $g / (1 - \mu)$, ten times $g$ for $\mu = 0.9$. If $g$ keeps changing sign, the terms cancel. Consistent
directions speed up and oscillations are damped.

**Nesterov** momentum evaluates the gradient at the point momentum is about to reach:

$$
v_{t+1} = \mu v_t + \nabla L(\theta_t - \eta \mu v_t) \qquad \theta_{t+1} = \theta_t - \eta v_{t+1}
$$

Code only has the gradient at the stored parameters. So store the look-ahead point instead, $\phi_t = \theta_t - \eta \mu v_t$, and let
$g = \nabla L(\phi_t)$. Then, using $\mu v_t = v_{t+1} - g$ in the last step,

$$
\phi_{t+1} = \theta_{t+1} - \eta \mu v_{t+1}
= \phi_t + \eta \mu v_t - \eta v_{t+1} - \eta \mu v_{t+1}
= \phi_t - \eta (g + \mu v_{t+1})
$$

which is the line `g = g + mu * buf` in `SGD.step`.

**Conventions (torch, D20).** The first momentum buffer is $g$ itself. Later steps use $\mu v + (1 - \mathrm{dampening}) g$. The learning rate multiplies
the buffer when it is applied, not when it is stored, so changing $\eta$ rescales the whole step at once. `weight_decay` $\lambda$ adds
$\lambda \theta$ to $g$, the gradient of $\tfrac{\lambda}{2} \lVert \theta \rVert^2$.

**Worked example.** $L = \tfrac{1}{2} \theta^2$, so $g = \theta$. Start at 1 with $\eta = 0.1$, $\mu = 0.9$.

| Step | SGD | Momentum: $v$, then $\theta$ | Nesterov: $v$, $g + \mu v$, then $\theta$ |
|---|---|---|---|
| 1 | 0.9 | 1, 0.9 | 1, 1.9, 0.81 |
| 2 | 0.81 | 0.9 + 0.9 = 1.8, 0.72 | 0.9 + 0.81 = 1.71, 2.349, 0.5751 |
| 3 | 0.729 | 1.62 + 0.72 = 2.34, 0.486 | 1.539 + 0.5751 = 2.1141, 2.47779, 0.327321 |

```python
import diffcore as dc
from diffcore import optim

for name, options in [
    ("sgd     ", {}),
    ("momentum", {"momentum": 0.9}),
    ("nesterov", {"momentum": 0.9, "nesterov": True}),
]:
    theta = dc.tensor([1.0], dtype=dc.float64, requires_grad=True)
    optimizer = optim.SGD([theta], lr=0.1, **options)
    path = []
    for _ in range(3):
        optimizer.zero_grad()
        (0.5 * theta**2).sum().backward()
        optimizer.step()
        path.append(round(theta.item(), 6))
    print(name, path)
```

```text
sgd      [0.9, 0.81, 0.729]
momentum [0.9, 0.72, 0.486]
nesterov [0.81, 0.5751, 0.327321]
```

**In the code:** [`src/diffcore/optim/sgd.py`](../src/diffcore/optim/sgd.py): `SGD.step`

## 20. Adam and bias correction

One learning rate for all parameters is a poor fit when their gradients differ in scale by orders of magnitude. Adam keeps two exponential
moving averages per parameter, of the gradient and of its square:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

and steps by $\hat{m} / \sqrt{\hat{v}}$: a direction divided by its typical size. Multiplying all gradients by a constant leaves that ratio unchanged
(up to $\epsilon$), so $\eta$ sets the step size almost directly.

**Bias correction.** Both averages start at 0, so early values are too small. Unroll the recursion:

$$
m_t = (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{t - i} g_i
$$

If the gradients have a constant mean, take expectations and sum the geometric series:

$$
E[m_t] = E[g] (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{t-i} = E[g] (1 - \beta_1^t)
$$

Dividing by $1 - \beta_1^t$ removes the bias. The same argument gives $\hat{v} = v_t / (1 - \beta_2^t)$. The full update is

$$
\hat{m} = \frac{m_t}{1 - \beta_1^t} \qquad \hat{v} = \frac{v_t}{1 - \beta_2^t} \qquad
\theta \leftarrow \theta - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
$$

**What it changes.** At $t = 1$, $\hat{m} = g$ and $\hat{v} = g^2$, so the first step is $\eta \cdot \mathrm{sign}(g)$ whatever the size of $g$.
Without correction it would be larger by $(1 - \beta_1) / \sqrt{1 - \beta_2} \approx 3.16$ with the default betas, because $v$ is more biased than $m$.

$\epsilon$ is added **after** the square root and after bias correction, as in torch. Inside the root it would be a different, much larger floor:
$\sqrt{10^{-8}} = 10^{-4}$.

**Worked example.** $\theta = 1$, $\eta = 0.1$, default betas, gradients 2 then $-1$.

- Step 1: $m = 0.2$, $v = 0.004$, so $\hat{m} = 2$, $\hat{v} = 4$ and $\theta = 1 - 0.1 \cdot 2/2 = 0.9$.
- Step 2: $m = 0.18 - 0.1 = 0.08$ and $v = 0.003996 + 0.001 = 0.004996$. Then $\hat{m} = 0.08 / 0.19 \approx 0.42105$,
  $\hat{v} = 0.004996 / 0.001999 \approx 2.49925$ and $\theta \approx 0.9 - 0.1 \cdot 0.42105 / 1.58090 \approx 0.873366$.

```python
import numpy as np

import diffcore as dc
from diffcore import optim

theta = dc.tensor([1.0], dtype=dc.float64, requires_grad=True)
optimizer = optim.Adam([theta], lr=0.1)
for grad in [2.0, -1.0]:
    theta.grad = np.array([grad])  # set by hand instead of calling backward
    optimizer.step()
    state = optimizer.state[0]
    print(
        f"t={state['step']}",
        f"m={state['exp_avg'][0]:.6f}",
        f"v={state['exp_avg_sq'][0]:.6f}",
        f"theta={theta.item():.6f}",
    )
```

```text
t=1 m=0.200000 v=0.004000 theta=0.900000
t=2 m=0.080000 v=0.004996 theta=0.873366
```

**In the code:** [`src/diffcore/optim/adam.py`](../src/diffcore/optim/adam.py): `Adam`, `_adam_step`, `_lerp_`

`_adam_step` computes $\sqrt{v} / \sqrt{1 - \beta_2^t} + \epsilon$, which is the same denominator in the order torch evaluates it.

## 21. AdamW and L2 weight decay

Weight decay shrinks every weight a little at each step. For plain SGD it can be written in two equivalent ways, as an L2 penalty added to the
gradient or as a direct shrink:

$$
\theta - \eta (g + \lambda \theta) = (1 - \eta \lambda) \theta - \eta g
$$

For Adam the two are **not** equivalent. If $\lambda \theta$ is added to $g$, it passes through $m$ and is divided by $\sqrt{\hat{v}}$ like everything
else. The decay of a weight then depends on the size of its gradients: weights with large gradients are barely decayed. AdamW decouples the two.
It shrinks first and gives Adam the pure gradient:

$$
\theta \leftarrow (1 - \eta \lambda) \theta \qquad \text{then the Adam step on } g
$$

**Worked example.** $\theta = 1$, $\eta = 0.1$, $\lambda = 0.01$, first step.

- With $g = 0$, Adam sees $0 + 0.01 \cdot 1$, and its first step is $\eta \cdot \mathrm{sign}$, so $\theta$ drops to $0.9$. The size of $\lambda$ makes no
  difference. AdamW shrinks by $1 - 0.001$ to $0.999$.
- With $g = 2$, Adam gives $0.9$ again: the decay has disappeared. AdamW gives $0.999 - 0.1 = 0.899$.

```python
import numpy as np

import diffcore as dc
from diffcore import optim

for grad in [0.0, 2.0]:
    for cls in [optim.Adam, optim.AdamW]:
        theta = dc.tensor([1.0], dtype=dc.float64, requires_grad=True)
        theta.grad = np.array([grad])
        cls([theta], lr=0.1, weight_decay=0.01).step()
        print(f"g={grad} {cls.__name__:5s} theta={theta.item():.4f}")
```

```text
g=0.0 Adam  theta=0.9000
g=0.0 AdamW theta=0.9990
g=2.0 Adam  theta=0.9000
g=2.0 AdamW theta=0.8990
```

**In the code:** [`src/diffcore/optim/adam.py`](../src/diffcore/optim/adam.py): `AdamW`, `_adam_step`

The two differ in one branch of `_adam_step`, on its `decoupled` argument.

## 22. Xavier and He initialisation

Consider one unit, $y = \sum_{j=1}^{n_{in}} w_j x_j$, with weights independent of the inputs and of each other, zero mean and variance
$\mathrm{Var}(w)$. The cross terms vanish, so

$$
\mathrm{Var}(y) = n_{in} \mathrm{Var}(w) E[x^2]
$$

**Forward condition.** With zero-mean inputs, $E[x^2] = \mathrm{Var}(x)$. The variance is preserved when $n_{in} \mathrm{Var}(w) = 1$.

**Backward condition.** $\bar{X} = g W$ is the same kind of sum with $n_{out}$ terms, so gradients keep their variance when
$n_{out} \mathrm{Var}(w) = 1$.

**Xavier (Glorot).** Both conditions hold only if $n_{in} = n_{out}$. The compromise is

$$
\mathrm{Var}(w) = \frac{2}{n_{in} + n_{out}}
$$

A uniform distribution on $[-a, a]$ has variance $a^2 / 3$, so the uniform version uses $a = \sqrt{6 / (n_{in} + n_{out})}$. The argument assumes
an activation close to the identity near 0, such as tanh.

**He (Kaiming).** After a ReLU the inputs are not zero-mean. If the pre-activation $z$ is symmetric around 0, ReLU removes half of its second moment:
$E[\mathrm{relu}(z)^2] = \tfrac{1}{2} \mathrm{Var}(z)$. Then $\mathrm{Var}(y) = \tfrac{1}{2} n_{in} \mathrm{Var}(w) \mathrm{Var}(z)$, and preserving it needs

$$
\mathrm{Var}(w) = \frac{2}{n_{in}}
$$

**Why depth makes it matter.** The per-layer factor is raised to the power of the depth. Xavier weights in a square ReLU network multiply the variance by
$1/2$ per layer. After ten layers the standard deviation has fallen by $2^{-5} = 1/32$, and gradients shrink in the same way. Weights that are too large
make both explode instead. Zero weights are worse still: with zero biases every ReLU output and every weight gradient is 0, and if all units start
equal they stay equal. A measured version, with plots for four schemes, is `examples/init_demo.py`.

`nn.Linear` uses torch's default, $U(-1/\sqrt{n_{in}},\ 1/\sqrt{n_{in}})$, whose variance is $1 / (3 n_{in})$. That is smaller than both, which is fine
for shallow networks. For a deep ReLU network, call `kaiming_normal_` yourself.

**Worked example.** Width 256 everywhere: Xavier has standard deviation $\sqrt{2 / 512} = 1/16$ and He has $\sqrt{2 / 256} = \sqrt{2} / 16$. With the same random
draws the two networks differ by $1/\sqrt{2}$ per layer, so after ten layers their outputs differ by exactly $1/32$.

```python
import numpy as np

import diffcore as dc
from diffcore import nn


def activation_stds(init):
    dc.manual_seed(0)
    h = dc.randn(256, 256, dtype=dc.float64)
    stds = []
    for _ in range(10):
        w = init(dc.zeros(256, 256, dtype=dc.float64))
        h = (h @ w.T).relu()
        stds.append(float(h.data.std()))
    return stds


xavier = activation_stds(nn.init.xavier_normal_)
he = activation_stds(lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"))
print("Xavier / He after layer 1: ", round(xavier[0] / he[0], 6))
print("Xavier / He after layer 10:", round(xavier[9] / he[9], 6))
assert 0.5 < he[9] / he[0] < 2.0  # He keeps the scale
assert xavier[9] / xavier[0] < 0.1  # Xavier under ReLU does not

w = nn.init.xavier_uniform_(dc.zeros(300, 500, dtype=dc.float64))
assert abs(w.data).max() <= np.sqrt(6 / 800)
assert abs(w.data.var() / (2 / 800) - 1) < 0.05
```

```text
Xavier / He after layer 1:  0.707107
Xavier / He after layer 10: 0.03125
```

**In the code:** [`src/diffcore/nn/init.py`](../src/diffcore/nn/init.py): `_fans`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `calculate_gain`

`Linear` stores its weight as `(out, in)`, so `fan_in` is `shape[1]`. For a convolution both fans are multiplied by $k_h k_w$.

## 23. Gradient checking and float64

A backward rule can be wrong and still look plausible. The independent check is the definition of the derivative. Expand in a Taylor series:

$$
f(x \pm \epsilon) = f(x) \pm \epsilon f'(x) + \frac{\epsilon^2}{2} f''(x) \pm \frac{\epsilon^3}{6} f'''(x) + \dots
$$

A one-sided difference keeps the $f''$ term and has error $O(\epsilon)$. In the **central** difference the even terms cancel:

$$
\frac{f(x + \epsilon) - f(x - \epsilon)}{2 \epsilon} = f'(x) + \frac{\epsilon^2}{6} f'''(x) + \dots
$$

**Why not make $\epsilon$ tiny?** Each evaluation of $f$ carries a relative rounding error of about $u$, the unit roundoff. Subtracting two nearly equal
values keeps that error, and dividing by $\epsilon$ magnifies it to about $u |f| / \epsilon$. The total error is roughly

$$
\frac{\epsilon^2}{6} |f'''| + \frac{u |f|}{\epsilon}
$$

which is smallest near $\epsilon \approx (3 u |f| / |f'''|)^{1/3}$.

**Why float64?** For quantities of order 1:

| | $u$ | best $\epsilon$ | error there | rounding error at $\epsilon = 10^{-6}$ |
|---|---|---|---|---|
| float64 | $1.1 \cdot 10^{-16}$ | about $10^{-5}$ | about $10^{-11}$ | about $10^{-10}$ |
| float32 | $6 \cdot 10^{-8}$ | about $5 \cdot 10^{-3}$ | about $10^{-5}$ | about $10^{-1}$ |

DiffCore uses $\epsilon = 10^{-6}$ and accepts $|a - n| \le 10^{-6} + 10^{-4} |n|$ (D27). In float64 the numerical error is far below that tolerance. In
float32 it would be far above, and correct rules would fail. `gradcheck` therefore rejects float32 inputs. The float32 path is
covered by the torch comparison tests instead.

**What `gradcheck` does.** It builds the full Jacobian twice: row by row with one-hot backward passes (section 3) and column by column with central
differences. Then it compares every entry and reports the worst one, so a failure names the exact input and output element. It perturbs copies, so your
tensors and their `.grad` are never touched, and the function must use its arguments rather than a tensor from its closure (D97). That is affordable only for tiny
test inputs.

**What it cannot tell you.**

- At a kink the central difference averages the two sides (section 7). Test inputs must stay away from kinks, and the convention at the kink needs its own test.
- It checks the points you give it. A rule that is wrong only for repeated indices or broadcast shapes needs a test with those.
- If the function you check ends in `.sum()`, the upstream gradient is all ones and some mistakes become invisible. The entries of a softmax always sum
  to 1, so the correct gradient of that sum is 0 everywhere, and a rule that returned zeros for every input would pass. Use a non-uniform weighting, as
  `tests/gradcheck/` does.

**Worked example.** $f(x) = x^3$ at $x = 2$ has $f' = 12$ and $f''' = 6$, so the truncation error is exactly $\epsilon^2$. The first table shows the error
falling with $\epsilon$ and then rising again. The last two lines run `gradcheck` on a correct and on a broken rule.

```python
import numpy as np

import diffcore as dc
from diffcore.autograd import Function


def error(dtype, eps):
    x, e = dtype(2.0), dtype(eps)
    up, down = x + e, x - e
    return abs(float((up * up * up - down * down * down) / (2 * e)) - 12.0)


for eps in [1e-1, 1e-3, 1e-5, 1e-9, 1e-12]:
    print(f"float64 eps={eps:.0e} error={error(np.float64, eps):.0e}")
assert error(np.float64, 1e-6) < 1e-8
assert error(np.float32, 1e-6) > 1e-2  # useless


class BadCube(Function):
    @staticmethod
    def forward(ctx, a):
        ctx.save_for_backward(a)
        return a**3

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        return (g * 2 * a**2,)  # should be 3


x = dc.tensor([1.0, 2.0], dtype=dc.float64, requires_grad=True)
assert dc.testing.gradcheck(lambda t: t**3, [x])
result = dc.testing.gradcheck(BadCube.apply, [x], raise_exception=False)
worst = result.worst
print("passed:", result.passed, "at input element", worst["element_index"])
print(f"analytic {worst['analytic']:.3f}, numeric {worst['numeric']:.3f}")
```

```text
float64 eps=1e-01 error=1e-02
float64 eps=1e-03 error=1e-06
float64 eps=1e-05 error=2e-10
float64 eps=1e-09 error=1e-06
float64 eps=1e-12 error=1e-03
passed: False at input element (1,)
analytic 8.000, numeric 12.000
```

**In the code:** [`src/diffcore/testing.py`](../src/diffcore/testing.py): `gradcheck`, `_analytic_jacobians`, `_numeric_jacobians`, `GradcheckResult`

## Formula sheet

$g$ is the upstream gradient, and $\mathrm{unb}$ is `unbroadcast` to the operand's shape.

| Op | Backward |
|---|---|
| $a + b$ | $\mathrm{unb}(g)$ and $\mathrm{unb}(g)$ |
| $a - b$ | $\mathrm{unb}(g)$ and $\mathrm{unb}(-g)$ |
| $a \odot b$ | $\mathrm{unb}(g \odot b)$ and $\mathrm{unb}(g \odot a)$ |
| $a / b$ | $\mathrm{unb}(g / b)$ and $\mathrm{unb}(-g ((a / b) / b))$, which avoids overflow in $b^2$ |
| $a^b$ | $\mathrm{unb}(g b a^{b-1})$ and $\mathrm{unb}(g a^b \ln a)$ |
| $e^x$, $\ln x$, $\sqrt{x}$ | $g e^x$, $g / x$, $g / (2 \sqrt{x})$ |
| $AB$ | $g B^T$ and $A^T g$, transposing the last two axes |
| $XW^T + b$ | $\bar{W} = g^T X$, $\bar{X} = g W$, $\bar{b} = \sum_n g_n$ |
| sum, mean | $g$ broadcast back; the same divided by $n$ |
| max | $g / c$ at the $c$ tied maxima |
| var, std | $2 g (x - \mu) / (n - c)$; $g (x - \mu) / ((n - c) s)$ |
| relu, leaky relu | $g$ for $x > 0$; otherwise 0, or $\alpha g$ |
| sigmoid, tanh | $g s (1 - s)$; $g (1 - t^2)$ |
| softmax | $s \odot (g - \sum g s)$ |
| log-softmax | $g - s \sum g$ |
| log-sum-exp | $g s$ |
| cross-entropy, mean | $(s - \mathrm{onehot}) / N$ |
| BCE with logits | $g (\sigma(x) - y)$ |
| conv2d | $\bar{w}$: $g$ times im2col columns; $\bar{x}$: col2im of $w$ times $g$; $\bar{b}$: sum of $g$ |
| max pool, average pool | $g$ to the first argmax; $g / (k_h k_w)$ to every element |
| batch or layer norm | $\frac{1}{\sigma} [h - \mathrm{mean}(h) - \hat{x} \cdot \mathrm{mean}(h \hat{x})]$ with $h = \gamma g$ |

The exponent gradient of $a^b$ is meaningful only for $a > 0$, and both power gradients have torch's masks at zero (D40).
