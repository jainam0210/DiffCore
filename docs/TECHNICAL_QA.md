# Technical Q&A

Questions about how DiffCore works, why it is built this way and how well it works. The reader is assumed to know basic
calculus and Python. Each answer starts with the short version, continues with the detail, and ends with the code that
implements it.

**Where the numbers come from.** Every measured number is quoted from one of three documents and linked where it is
used: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md), [REVIEW.md](../REVIEW.md) and
[MUTATION_AUDIT.md](MUTATION_AUDIT.md). Other numbers are settings read from the code (such as a default `eps`) or small
worked examples that can be checked by hand. D-numbers refer to [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md), "Maths §n"
to [MATHEMATICAL_FOUNDATIONS.md](MATHEMATICAL_FOUNDATIONS.md), and "stage n" to the [learning guide](LEARNING_GUIDE.md),
which has runnable examples of most of what follows.

**Notation.** `L` is the loss, a single number. For any value `v`, the letter `g` or the phrase "gradient of `v`" means
dL/dv, an array of the same shape as `v`. `@` is the matrix product and `ᵀ` a transpose.

| Group | Questions |
|---|---|
| [1. Motivation and design](#1-motivation-and-design) | Q1–Q5 |
| [2. Autograd and the chain rule](#2-autograd-and-the-chain-rule) | Q6–Q9 |
| [3. Reverse mode, forward mode and numerical differentiation](#3-reverse-mode-forward-mode-and-numerical-differentiation) | Q10–Q13 |
| [4. Graphs, topological order and accumulation](#4-graphs-topological-order-and-accumulation) | Q14–Q20 |
| [5. Broadcasting in backward](#5-broadcasting-in-backward) | Q21–Q23 |
| [6. Derivatives of matmul, softmax, cross-entropy and conv](#6-derivatives-of-matmul-softmax-cross-entropy-and-conv) | Q24–Q29 |
| [7. Numerical stability](#7-numerical-stability) | Q30–Q34 |
| [8. Optimizers](#8-optimizers) | Q35–Q40 |
| [9. Parameter discovery and serialization](#9-parameter-discovery-and-serialization) | Q41–Q45 |
| [10. Correctness verification](#10-correctness-verification) | Q46–Q49 |
| [11. Performance](#11-performance) | Q50–Q54 |
| [12. GPUs](#12-gpus) | Q55–Q57 |
| [13. Memory management](#13-memory-management) | Q58–Q61 |
| [14. Limitations](#14-limitations) | Q62–Q65 |
| [Lessons learned](#lessons-learned) | 10 entries |

## 1. Motivation and design

### Q1. What is DiffCore, and what is it for?

DiffCore is a small deep learning framework for the CPU, written in Python on top of NumPy. It has tensors, automatic
differentiation, layers, losses, optimizers, data loading, training helpers and checkpoints. Its purpose is to make
these parts readable and checkable, not to compete with PyTorch.

**In detail.** A framework such as PyTorch hides its engine in compiled code. In DiffCore the whole path from
`loss.backward()` to an updated weight is ordinary Python that can be read and stepped through in a debugger. That goal
explains most design choices: when a faster version would have been harder to follow, the readable one was usually kept.
It still trains real models. With the same starting weights, batches and seeds, its mean MNIST test accuracy is 0.9740
for the MLP and 0.9860 for the CNN, against 0.9745 and 0.9864 for PyTorch ([Benchmarks,
Headline](BENCHMARK_RESULTS.md#headline)).

**Code:** [`src/diffcore/__init__.py`](../src/diffcore/__init__.py) lists the public names, and [API.md](API.md) their
signatures.

### Q2. What does NumPy do here, and what does DiffCore do itself?

NumPy stores the arrays and does the arithmetic on them: element-wise maths, sums, matrix products and random numbers.
DiffCore adds everything about learning: the graph, the backward rules, the layers, the losses and the parameter
updates. No other library is needed at runtime.

**In detail.** NumPy has no notion of a derivative. Each op in DiffCore therefore has two parts: a forward computation,
often one NumPy call, and a hand-written rule that computes the gradients. Matrix products go through NumPy to a BLAS
library, OpenBLAS on the benchmark machine, so the heaviest arithmetic runs in the same kind of compiled code that
PyTorch uses. PyTorch appears only in tests and benchmarks, as something to compare with.

**Code:** the ops are in [`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py),
[`src/diffcore/ops/linalg.py`](../src/diffcore/ops/linalg.py) and their neighbours.

### Q3. What happens in one training step?

The forward pass computes the loss and records which operation produced each value. `backward` walks that record from
the loss back to the parameters and leaves a gradient in each parameter's `.grad`. The optimizer then changes every
parameter a little, in the direction that lowers the loss.

**In detail.** The usual loop has four lines:

1. `optimizer.zero_grad()` clears the old gradients. Otherwise the new ones would be added to them (Q17).
2. `loss = criterion(model(x), y)` runs the forward pass. Every op that involves a parameter adds a node to the graph.
3. `loss.backward()` runs each node's backward rule once, in reverse order, and frees what the nodes had saved.
4. `optimizer.step()` updates the parameters. The update itself is not recorded in any graph.

The graph is rebuilt in every step, so a Python `if` or a loop of varying length in the model needs no special support.

**Code:** [`src/diffcore/training.py`](../src/diffcore/training.py): `fit` contains this loop;
[`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Function.apply`, `backward`.

### Q4. Why is each op a class with a `forward` and a `backward`?

The two belong together: the backward rule depends on exactly what the forward pass computed and saved. Keeping them
side by side in one class makes an op readable on its own. One object of that class is also the node in the graph.

**In detail.** `Mul`, for example, saves its two inputs in `forward` and multiplies the incoming gradient by them in
`backward`. Calling `Mul.apply(a, b)` creates an instance, runs `forward` on the plain arrays and, if a gradient will be
needed, links the instance to its inputs and to its result. The instance carries the saved arrays, so no separate
context object is needed (D37). An alternative is a closure per op, a small function that remembers its surroundings.
That is shorter, but it is harder to name, inspect, draw or free (D8).

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Context`, `Function`, `Function.apply`;
[`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Mul`.

### Q5. Where does DiffCore follow PyTorch, and where does it differ on purpose?

It follows PyTorch in names, defaults, optimizer equations and gradient conventions, so that every result can be
compared directly. It differs where NumPy's style or a safer behaviour was preferred. The differences are recorded as
decisions and tested.

**In detail.** The main deliberate differences are:

- Reductions and softmax take `axis=`, as in NumPy, and passing `dim=` raises an error that says so (D70).
- Tensors that require grad cannot be changed with `+=`. PyTorch allows it in many cases (D13).
- The check for tensors changed after the forward pass is stricter than PyTorch's (Q19, D81).
- The gradient of `logsumexp` stays correct at very large offsets, where PyTorch 2.16 loses accuracy (Q33, D85).

**Code:** [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) for the reasons, [OPS.md](OPS.md) for the conventions of each op.

## 2. Autograd and the chain rule

### Q6. What is automatic differentiation?

It is a way to compute exact derivatives of a program by applying the chain rule to every operation the program ran.
Each operation only needs to know its own derivative. The method then combines these local derivatives, and the only
error is ordinary floating-point rounding.

**In detail.** Two other methods are easily confused with it. *Symbolic* differentiation turns a formula into another
formula, which can grow very large and does not fit code with loops. *Numerical* differentiation runs the function twice
with slightly different inputs and divides, which is approximate and slow (Q12). Automatic differentiation works on the
values of one actual run. For `y = exp(x * x)` at `x = 1`, it knows that the product's derivative is `2x = 2` and that
the exponential's is `exp(1)`, and it multiplies them.

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `backward`. Maths §1.

### Q7. What does a backward rule compute?

It receives the gradient of the loss with respect to the op's output, and returns the gradient with respect to each
input. This is the chain rule for one step. It is called a vector-Jacobian product, or VJP.

**In detail.** Take `c = a * b`. A small change in `a` changes `c` by `b` times as much, so `dL/da = g * b`, where
`g = dL/dc`. Likewise `dL/db = g * a`. The rule needs no knowledge of what came before or after it.

The *Jacobian* is the full table of derivatives of every output with respect to every input. An op on a million elements
would have a table with a million times a million entries. For element-wise ops almost all of them are zero, and for
others the product with `g` has a short formula. Every rule in DiffCore computes that product directly and never builds
the table.

**Code:** [`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Mul.backward`, `Exp.backward`. Maths
§3.

### Q8. Why does `backward()` need a scalar, or else an explicit gradient?

A gradient says how one number changes. If the output has several elements, "the gradient" is ambiguous, because each
element has its own. `backward()` therefore starts from 1 for a one-element output and asks for a `gradient` argument
otherwise.

**In detail.** The starting value is the derivative of the loss with respect to itself, which is 1. For a larger output
`y`, passing an array `w` computes the gradient of `sum(w * y)`. That is how one row of a Jacobian can be extracted: use
a `w` that is 1 in one position and 0 elsewhere. The gradient checker does exactly this for every output element. The
argument must have the output's exact shape, so that broadcasting cannot hide a mistake.

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `_root_gradient`;
[`src/diffcore/testing.py`](../src/diffcore/testing.py): `gradcheck`.

### Q9. What happens where a function has no derivative, such as ReLU at 0?

DiffCore picks one fixed, documented value and uses the same one as PyTorch. For ReLU at exactly 0 the gradient is 0.
When two values tie for a maximum, the rule depends on the op.

**In detail.** At a kink, any slope between the left and the right one is a valid choice (a *subgradient*). The
conventions in use are:

- `relu` and `abs` give 0 at 0. `leaky_relu` gives its negative slope.
- `max` and `min` over an axis share the gradient equally among all tied elements.
- `maximum(a, b)` gives each side half at a tie.
- `max_pool2d` sends the whole gradient to one of the tied elements.
- `clip` with scalar bounds gives 0 exactly at a bound.

`max` and `max_pool2d` disagree with each other because PyTorch's do. Gradient checks avoid these points, since a finite
difference that straddles a kink measures neither slope. Comparisons with PyTorch cover them instead.

**Code:** [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `ReLU`;
[`src/diffcore/ops/reduce.py`](../src/diffcore/ops/reduce.py): `_Extremum`;
[`src/diffcore/ops/conv.py`](../src/diffcore/ops/conv.py): `MaxPool2d`. Decisions D12 and D57.

## 3. Reverse mode, forward mode and numerical differentiation

### Q10. What is the difference between forward mode and reverse mode?

Both apply the chain rule to the same operations, in opposite directions. Forward mode starts at one input and tracks
how a change in it spreads to all outputs. Reverse mode starts at one output and tracks how it depends on all inputs.

**In detail.** Write the derivative of a chain of three operations as a product of Jacobians, `J3 @ J2 @ J1`. Forward
mode multiplies from the right, starting with a column that selects an input. Reverse mode multiplies from the left,
starting with a row that selects an output. The result is the same, because matrix multiplication is associative, but
the amount of work differs. One forward pass gives the derivatives of everything with respect to *one input*. One
reverse pass gives the derivatives of *one output* with respect to everything.

**Code:** DiffCore implements reverse mode only, in [`src/diffcore/autograd.py`](../src/diffcore/autograd.py):
`backward`. Maths §2 works one example in both directions.

### Q11. Why is reverse mode the right choice for training?

Training has one output, the loss, and very many inputs, the parameters. Reverse mode gets all their gradients in a
single backward pass. Forward mode would need one pass per parameter.

**In detail.** The MNIST MLP has 109,386 parameters ([Benchmarks, Headline](BENCHMARK_RESULTS.md#headline)), so forward
mode would need 109,386 passes for one full gradient. The price of reverse mode is memory: the backward pass starts at
the end, so the values it needs from the forward pass must be kept until then. Forward mode can discard them as it goes,
and is the better choice for a function with few inputs and many outputs.

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `backward`, `Context.save_for_backward`.

### Q12. Why not simply use numerical derivatives?

They are too slow for training and only approximate. A central difference needs two evaluations of the loss for each
parameter. They are, however, an excellent independent test, because they use nothing but the forward pass.

**In detail.** The central difference is `(f(x + eps) - f(x - eps)) / (2 * eps)`. For the 109,386 parameters of the MLP
([Benchmarks, Headline](BENCHMARK_RESULTS.md#headline)) that means 218,772 forward passes per gradient, against one
forward and one backward pass with autograd. In testing the cost does not matter, because the inputs are tiny. What
matters is that a mistake in a backward rule cannot also be present in the finite difference.

**Code:** [`src/diffcore/testing.py`](../src/diffcore/testing.py): `gradcheck`. Maths §23.

### Q13. Why does the gradient checker use float64 and `eps = 1e-6`?

A finite difference has two errors that pull in opposite directions. A large step misses the curvature of the function,
while a small step subtracts two nearly equal numbers and loses digits. `1e-6` in float64 is a good compromise, and in
float32 no good compromise exists.

**In detail.** The first error shrinks like `eps**2`, about `1e-12` here. The second grows like the rounding unit
divided by `eps`. In float64 that is about `1e-16 / 1e-6 = 1e-10`. In float32 it would be about `6e-8 / 1e-6 = 0.06`,
which is useless as a check. The benchmarks show this limit. In float64 the largest relative difference from finite
differences is 3.0e-07, while the largest difference from PyTorch is only 5.6e-14. The first number is therefore mostly
the error of the finite differences themselves ([Benchmarks, Gradient
accuracy](BENCHMARK_RESULTS.md#gradient-accuracy)).

**Code:** [`src/diffcore/testing.py`](../src/diffcore/testing.py): `gradcheck`, which accepts float64 inputs only.

## 4. Graphs, topological order and accumulation

### Q14. How does the graph come into being?

It is recorded while the forward pass runs. Every op call creates a node that points to its input tensors, and the
result tensor points back to that node. There is no separate compile step.

**In detail.** A node is recorded only if three things hold: gradient recording is on, at least one input requires a
gradient, and the result is a floating-point array. If not, the op returns a plain tensor with no history. Links go only
from results to inputs. Starting at the loss, one can reach everything that contributed to it, and nothing else. A
tensor that the user created is called a *leaf*. It has no node behind it, and this is where gradients are finally
stored.

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Function.apply`. Stage 3 draws such a graph, and
[`src/diffcore/viz.py`](../src/diffcore/viz.py): `render` draws any other.

### Q15. Why does backward need a topological order?

A value that is used in several places receives a gradient from each of them. Its own backward rule may run only after
all of these have arrived. A topological order guarantees that.

**In detail.** Let `a = 3 * x`, `b = a * a` and `c = a + b`. The gradient of `a` has two parts: 1 from the sum directly,
and `2a` through `b`. If the engine handled `a` right after `c`, it would pass on only the first part. It would then
either lose the second one or have to run the rest of the graph again. In topological order every tensor comes after its
inputs. Walking that list backwards visits `c`, then `b`, then `a`, and by then the gradient of `a` is complete. Each
rule runs exactly once, however many paths lead to it.

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `_topological_order`, `backward`. The mutation
audit replaced this order by plain discovery order, and the tests caught it ([Mutation audit,
Results](MUTATION_AUDIT.md#results)).

### Q16. How is the order computed without hitting Python's recursion limit?

With a depth-first search that keeps its own stack in a list instead of calling itself. Python limits how deeply
functions may call each other, and a long chain of ops would exceed that. A list has no such limit.

**In detail.** Each stack entry is a tensor with a flag. When a tensor comes up for the first time, it is put back with
the flag set, and its inputs are pushed on top. When it comes up again with the flag set, all its inputs have been
handled, so it is appended to the order. A set of visited tensors ensures that shared ones appear once. The independent
review ran a chain of 200,000 nodes ([Review, What I verified as sound](../REVIEW.md#what-i-verified-as-sound)).

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `_topological_order`.

### Q17. Where are gradients added together, and why?

In two places. Within one backward pass, contributions from different paths to the same tensor are added, because the
chain rule says so. Across backward passes, new gradients are added to what is already in `.grad`, because that is the
convention PyTorch users expect.

**In detail.** For `y = x * x + x` at `x = 3`, the paths contribute 3, 3 and 1, and their sum is the correct derivative,
`2x + 1 = 7`. The engine keeps these partial sums in a dictionary, with one entry per tensor. The second kind of adding
is a convenience: calling `backward` on several small batches before one optimizer step gives the gradient of their
summed losses. The drawback is that forgetting `zero_grad()` silently mixes old gradients with new ones.

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `backward` (the dictionary `grads`), `_accumulate`.
Stage 7.

### Q18. What happens to the graph after `backward()`?

Every node that was used drops the arrays it had saved and is marked as freed. A second `backward()` through it raises
an error. With `retain_graph=True` everything is kept, and the graph can be used again.

**In detail.** Freeing early is a sensible default, because a training step uses its graph once. The links between nodes
and tensors stay, so a graph can still be drawn after backward (D25). A freed graph and a fresh one can be mixed by
accident, for example by adding an old loss to a new one. The engine therefore checks the whole graph before it changes
anything. Before the review, such a rejected call could already have written some gradients and freed some nodes
([Review, R7](../REVIEW.md#r7--a-rejected-backward-can-consume-a-fresh-graph)).

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Context.free`, `_check_usable`,
`_topological_order`.

### Q19. What if a tensor is changed between the forward and the backward pass?

`backward` raises an error that names the op and the tensor. The backward rule would otherwise combine new values with
an old result and return a wrong gradient without any warning.

**In detail.** Every tensor has a version number that goes up each time the framework writes to it, for example in an
optimizer step. A node remembers the versions of the tensors whose memory it saved, and `backward` compares them first.
Tensors that share memory, such as a matrix and its transpose, share one version number. That matters in practice,
because `Linear` saves a transposed *view* of its weight.

Before this check existed, the review squared a parameter `p = 2`, took one optimizer step and ran backward again on the
old result. The output was still 4, but the gradient had changed from 4 to 2 ([Review,
R3](../REVIEW.md#r3--backward-reads-mutable-forward-inputs)). One gap remains: a write straight into the array,
`t.data[0] = 1`, cannot be seen. In the other direction the check is stricter than necessary, because it also rejects a
changed tensor that the requested gradient would not have read (D81).

**Code:** [`src/diffcore/tensor.py`](../src/diffcore/tensor.py): `Tensor.data`, `_VersionCounter`;
[`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Function._record_versions`, `_check_usable`.

### Q20. What does `no_grad` do, and when is it needed?

Inside `with dc.no_grad():` no graph is recorded. It is used for evaluation, where no gradient is needed, and for
parameter updates, which should not become part of the model's history. Recording is switched back on when the block
ends, even after an error.

**In detail.** Without a graph nothing is saved for backward, so intermediate results are freed at once. `no_grad` is
not the same as `model.eval()`. The first concerns recording, and the second changes how layers such as dropout behave.
Evaluation usually needs both. The setting is kept per thread, so one thread that evaluates does not affect another that
trains.

It is not free. For tiny tensors, entering and leaving the block for every single op usually costs more than recording
one node: in the benchmarks this holds for 6 of 7 small ops at 1 thread ([Benchmarks, Ops, 1
thread](BENCHMARK_RESULTS.md#ops-1-thread)). Wrapped once around a whole evaluation loop, that cost disappears.

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `no_grad`, `_GradModeGuard`.

## 5. Broadcasting in backward

### Q21. What problem does broadcasting cause for gradients?

Broadcasting repeats a small array to fit a large one, so one element is used many times. Its gradient is the sum over
all those uses. The backward rule must therefore add the gradient back up until it has the shape of the original input.

**In detail.** A bias of shape `(3,)` added to a batch of shape `(8, 3)` is used once per row. Raising `bias[0]` by a
little raises all eight entries of column 0, and the loss feels all eight changes. So `dL/dbias[0]` is the sum of the
eight gradients in that column. It is a sum and not an average, because the effects add up. If the loss itself is a mean
over the batch, its factor 1/8 is already contained in each of the eight gradients.

**Code:** [`src/diffcore/_broadcast.py`](../src/diffcore/_broadcast.py): `unbroadcast`. Maths §4.

### Q22. How does `unbroadcast` work?

It undoes NumPy's two broadcasting steps. First it sums over the leading axes that NumPy added. Then it sums over the
axes where the input had size 1, keeping them as axes of size 1. At the end it checks that the shape is exactly right.

**In detail.** NumPy compares shapes from the right. Take an input of shape `(3, 1)` used in a result of shape
`(2, 3, 4)`. NumPy added a leading axis of size 2 and stretched the last axis from 1 to 4. `unbroadcast` sums over axis
0, giving `(3, 4)`, and then over the last axis with `keepdims=True`, giving `(3, 1)`. Without `keepdims` the result
would have shape `(3,)`, which can broadcast in the wrong direction later. Every op that broadcasts uses this one
function, so the logic exists once (D10).

**Code:** [`src/diffcore/_broadcast.py`](../src/diffcore/_broadcast.py): `unbroadcast`;
[`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Add.backward`.

### Q23. How would a forgotten `unbroadcast` be noticed?

Immediately. The engine compares the shape of every returned gradient with the shape of its input and raises an error
that names the op. Without that check, NumPy would often broadcast the wrong shape again and carry on.

**In detail.** This is a cheap check that turns a silent error into a loud one. The mutation audit tested it from the
other side: it removed the `unbroadcast` call from the addition, subtraction, multiplication and division rules one at a
time, and also broke each of the two steps inside `unbroadcast`. The test suite caught all of these changes ([Mutation
audit, Results](MUTATION_AUDIT.md#results)). Walkthrough A in the [learning
guide](LEARNING_GUIDE.md#walkthrough-a-a-dropped-unbroadcast-a-loud-failure) goes through the case of a bias.

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `backward`.

## 6. Derivatives of matmul, softmax, cross-entropy and conv

### Q24. What is the gradient of a matrix product?

For `C = A @ B` with `G = dL/dC`, the gradients are `dL/dA = G @ Bᵀ` and `dL/dB = Aᵀ @ G`. Both are matrix products
themselves, so a backward pass costs about two forward products.

**In detail.** One entry of the product is `C[i, j] = sum over k of A[i, k] * B[k, j]`. The entry `A[i, k]` appears in
the whole row `i` of `C`, each time multiplied by `B[k, j]`. Adding up its effects gives
`dL/dA[i, k] = sum over j of G[i, j] * B[k, j]`, which is entry `(i, k)` of `G @ Bᵀ`. The other formula follows in the
same way.

The shapes are a good memory aid. With `A` of shape `(n, k)` and `B` of shape `(k, m)`, `G` has shape `(n, m)`, and
`G @ Bᵀ` is `(n, m) @ (m, k) = (n, k)`. If all dimensions are equal, however, a wrong formula has the right shape too,
so tests use dimensions that differ.

**Code:** [`src/diffcore/ops/linalg.py`](../src/diffcore/ops/linalg.py): `MatMul.backward`. Maths §5.

### Q25. How are vectors and batches of matrices handled in `matmul`?

A vector is treated as a matrix with one row or one column, and the extra axis is removed again at the end. For batches,
the same formulas apply to each pair of matrices. If one batch was broadcast, its gradient is summed back with
`unbroadcast`.

**In detail.** As a left operand, a vector of shape `(n,)` becomes `(1, n)`. As a right operand it becomes `(n, 1)`. The
backward rule applies the same reshaping to the gradient, computes the two products and restores the original shapes. In
a batched product, one matrix of shape `(k, m)` can be multiplied with a stack of shape `(32, n, k)`. The single matrix
is used 32 times, so its gradient is the sum of 32 matrices, exactly as with a bias in Q21.

**Code:** [`src/diffcore/ops/linalg.py`](../src/diffcore/ops/linalg.py): `MatMul.forward`, `MatMul.backward`.

### Q26. What is the backward rule of softmax, and what is the common mistake?

With `s = softmax(x)`, the rule is `dL/dx = s * (g - sum(g * s))`. The common mistake is `g * s * (1 - s)`, which copies
the rule for sigmoid. It ignores that every output of softmax depends on every input.

**In detail.** The outputs of softmax sum to 1, so raising one input raises its own output and lowers all the others.
The derivatives are `ds[i]/dx[j] = s[i] * (1 - s[i])` if `i = j`, and `-s[i] * s[j]` otherwise. Multiplying by `g[i]`
and summing over `i` gives `s[j] * (g[j] - sum of g[i] * s[i])`. The wrong rule keeps only the first case.

The mistake is dangerous because nothing crashes. The shape is right, the sign is often right, and a model may even
still learn. A gradient check finds it at once, and it is one of the errors the mutation audit planted and the tests
caught ([Mutation audit, Results](MUTATION_AUDIT.md#results)).

**Code:** [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `Softmax.backward`. Maths §11.

### Q27. Why is the gradient of cross-entropy so simple?

For one sample with logits `x` and correct class `t`, the gradient is `softmax(x) - onehot(t)`: the predicted
probabilities minus the desired ones. The logarithm in the loss cancels the exponential in softmax, and only this
difference remains.

**In detail.** The loss is `L = -log(softmax(x)[t]) = -x[t] + log(sum of exp(x[j]))`. The first term contributes -1 at
position `t`. The derivative of the second is `exp(x[j]) / sum of exp`, which is `softmax(x)[j]`. The result has a clear
meaning: the logit of the right class is pushed up by the missing probability, and the others are pushed down by the
probability they wrongly received. For a confident and correct prediction the gradient is close to zero.

DiffCore computes class-index cross-entropy as a single op. If the target is a table of probabilities instead, the loss
is built from `log_softmax`, a product and a sum, which leads to the same kind of gradient through three smaller rules.

**Code:** [`src/diffcore/functional.py`](../src/diffcore/functional.py): `CrossEntropy`, `CrossEntropy.backward`,
`cross_entropy`. Maths §13.

### Q28. How is a convolution computed?

As one large matrix product. Every position of the kernel on the image covers a small window. The windows are arranged
as rows, the kernels as columns, and one product computes all outputs. This arrangement is known as *im2col*.

**In detail.** For images of shape `(N, C, H, W)` and a kernel of size `kh × kw`, each output value is the sum of
`C * kh * kw` products. NumPy's `sliding_window_view` presents all windows as a view without copying, and `tensordot`
then flattens them and calls BLAS. The output height is `(H + 2 * padding - kh) // stride + 1`, rounded down, and the
width follows the same formula. Strictly speaking this is a *cross-correlation*, since the kernel is not flipped. Deep
learning libraries call it convolution anyway, and a learned kernel makes the distinction irrelevant.

The alternative, a Python loop over output positions, would need far less memory but would be very slow.

**Code:** [`src/diffcore/ops/conv.py`](../src/diffcore/ops/conv.py): `Conv2d.forward`, `_windows`. Maths §15.

### Q29. How does the gradient flow back through a convolution?

Since the forward pass is a matrix product, the matmul rule applies. The kernel's gradient is a product of the incoming
gradient with the windows. The input's gradient is first computed per window and then added back onto the image, because
neighbouring windows overlap.

**In detail.** The three gradients are:

- **Bias:** the bias of a channel is added to every output of that channel, so its gradient is the sum over the batch
  and all positions.
- **Kernel:** each kernel entry multiplies one pixel in every window. Its gradient is the sum over all windows of that
  pixel times the gradient of the window's output.
- **Input:** one pixel lies in several windows and receives a gradient from each. Adding these up is called *col2im*.
  The code loops over the `kh * kw` positions inside the kernel and handles all windows for one position with a single
  NumPy addition. Finally the padding is cut off.

The expanded arrays are large, so the code keeps only one alive at a time. This change came out of the review, where it
reduced the traced memory of one backward pass from 27,273,160 to 14,226,176 bytes with identical gradients ([Review,
R24](../REVIEW.md#r24--conv2d-backward-holds-two-expanded-matrices-at-once)).

**Code:** [`src/diffcore/ops/conv.py`](../src/diffcore/ops/conv.py): `Conv2d.backward`, `Conv2d._input_gradient`,
`_col2im`.

## 7. Numerical stability

### Q30. Why does softmax subtract the maximum first?

Exponentials overflow quickly, and `inf / inf` gives nan. Subtracting the largest input from all inputs does not change
the result of softmax, but it makes the largest exponent 0. Every exponential is then between 0 and 1.

**In detail.** Softmax is a ratio, `exp(x[i]) / sum of exp(x[j])`. Subtracting a constant `m` from every input
multiplies the numerator and the denominator by the same factor `exp(-m)`, which cancels. For the inputs `[1000, 1001]`
the direct formula overflows even in float64. After the shift the inputs are `[-1, 0]` and nothing special happens. Very
negative inputs may become exactly 0, which is harmless here, but not if a logarithm follows (Q31).

**Code:** [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `_shifted`, `Softmax`.

### Q31. Why take logits in the loss instead of applying softmax and then a logarithm?

Because the detour through probabilities loses information. A very small probability rounds to exactly 0, and its
logarithm is -inf. Working with the logarithm from the start keeps the exact size of the error.

**In detail.** Take the logits `[0, -1000]` with class 1 as the target. The probability of class 1 is `exp(-1000)`,
which is 0 in floating point, so `-log(0)` gives an infinite loss, and its gradient is useless. The fused form computes
`log_softmax` directly as `x - max - log(sum of exp(x - max))`, which gives -1000 and a loss of 1000. The gradient,
`softmax - onehot`, is `[1, -1]` and points the right way. This is why `cross_entropy` takes raw logits, and why a model
should not end in a softmax layer when it is trained with it.

**Code:** [`src/diffcore/functional.py`](../src/diffcore/functional.py): `CrossEntropy`;
[`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `LogSoftmax`. Maths §12.

### Q32. How are sigmoid and binary cross-entropy kept stable?

Sigmoid uses two equivalent formulas, one for positive and one for negative inputs, so that it only ever computes `exp`
of a number that is not positive. Binary cross-entropy has a version that takes logits and never computes the
probability at all.

**In detail.** `1 / (1 + exp(-x))` overflows for very negative `x`, while `exp(x) / (1 + exp(x))` does so for very
positive `x`. Each is safe where the other fails. The loss on logits is

    max(x, 0) - x * y + log1p(exp(-|x|))

where `y` is the target. For `x = 40` and `y = 0`, sigmoid rounds to exactly 1, so computing `log(1 - 1)` gives -inf.
The formula gives 40, which is right. `log1p(z)` computes `log(1 + z)` accurately for tiny `z`. The version that takes
probabilities follows PyTorch and limits each logarithm to at least -100, the only silent clipping in the library (D14).

**Code:** [`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `Sigmoid`;
[`src/diffcore/functional.py`](../src/diffcore/functional.py): `BinaryCrossEntropyWithLogits`, `BinaryCrossEntropy`.
Maths §14.

### Q33. Can two mathematically equal backward formulas give different results?

Yes. The order of operations decides whether an intermediate value overflows or loses digits. The review found two
backward rules in DiffCore that were correct on paper and wrong for extreme inputs.

**In detail.**

- **Division.** The derivative of `a / b` with respect to `b` is `-a / b**2`. In float32, squaring `b = 1e-25` gives 0,
  and the gradient became `-inf` although the true value, -1e25, is representable. The rule is now `-g * ((a / b) / b)`
  and never squares ([Review, R9](../REVIEW.md#r9--division-backward-loses-finite-gradients)).
- **logsumexp.** Its gradient is a softmax, so it must sum to 1. For float32 inputs `[1e8, 1e8]` it came out as `[1, 1]`
  instead of `[0.5, 0.5]`: adding the maximum back had rounded the rest of the result away, and backward then used that
  rounded result. PyTorch 2.16 gives the same wrong answer, so comparing with it could not reveal the problem. The fix
  normalises before the maximum is added back, and DiffCore now deliberately differs from PyTorch here ([Review,
  R11](../REVIEW.md#r11--a-large-common-offset-can-double-the-logsumexp-gradient)).

**Code:** [`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Div.backward`;
[`src/diffcore/ops/reduce.py`](../src/diffcore/ops/reduce.py): `LogSumExp`.

### Q34. Does DiffCore hide infinities and nans?

No. If a formula has no finite answer, the result is `inf` or `nan`, as in NumPy and PyTorch. Adding a small constant
everywhere would hide errors and change correct results slightly.

**In detail.** The gradient of `sqrt` at 0 is infinite, and `log(0)` is -inf. Both are reported as they are (D14). A
visible nan leads to its cause, whereas a silently clipped value lets a broken model train on. The exceptions are
explicit and documented: the limit of -100 inside `binary_cross_entropy` (Q32), and `eps` in Adam and the normalisation
layers, which is a parameter the user can set. The gradient of `std` is defined as 0 for constant values, following
PyTorch.

**Code:** [`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Sqrt`, `Log`;
[`src/diffcore/ops/reduce.py`](../src/diffcore/ops/reduce.py): `Std`. Stage 13.

## 8. Optimizers

### Q35. What does plain gradient descent do?

It moves every parameter a small step against its gradient: `p = p - lr * g`. The gradient points in the direction in
which the loss grows fastest, so the opposite direction lowers it. The learning rate `lr` sets the size of the step.

**In detail.** The *stochastic* in SGD refers to the data: each gradient comes from one batch and is a noisy estimate of
the gradient over the whole data set. The learning rate has an upper limit. On the curve `L = 0.5 * c * p**2` the
gradient is `c * p`, so one step multiplies `p` by `1 - lr * c`. If `lr` exceeds `2 / c`, that factor is below -1, and
the parameter jumps back and forth with growing distance. In a model, the steepest direction sets this limit for all the
others, which is the main reason for momentum and Adam.

**Code:** [`src/diffcore/optim/sgd.py`](../src/diffcore/optim/sgd.py): `SGD.step`. Maths §19.

### Q36. What does momentum add?

It keeps a running mix of past gradients and steps along that instead of the latest gradient. Directions in which the
gradients agree build up speed. Directions in which they alternate cancel out.

**In detail.** With momentum `mu`, the buffer is updated as `buf = mu * buf + g`, and the step is `p = p - lr * buf`. If
the gradient stays constant, the buffer approaches `g / (1 - mu)`. With `mu = 0.9` the steps therefore become ten times
as large, and a learning rate that suits plain SGD can be too high with momentum. The first buffer is the first gradient
itself and not zero, as in PyTorch. Nesterov momentum steps along `g + mu * buf`, which looks one step ahead.

**Code:** [`src/diffcore/optim/sgd.py`](../src/diffcore/optim/sgd.py): `SGD.step`.

### Q37. How does Adam work?

Adam keeps two running averages for each parameter: one of the gradient and one of its square. It steps along the first
divided by the square root of the second. Every parameter thus gets its own step size, which hardly depends on how large
its gradients are.

**In detail.** With `t` counting the steps:

    m = b1 * m + (1 - b1) * g            average gradient (direction)
    v = b2 * v + (1 - b2) * g * g        average squared gradient (scale)
    m_hat = m / (1 - b1**t)              bias correction, see Q38
    v_hat = v / (1 - b2**t)
    p = p - lr * m_hat / (sqrt(v_hat) + eps)

If all gradients of a parameter were 100 times larger, `m_hat` and `sqrt(v_hat)` would both grow by 100, and the step
would stay the same. So `lr` is roughly the largest distance a parameter moves per step. `eps` avoids a division by
zero. It is added outside the square root, as in PyTorch, and the audit confirmed that the tests notice if it is moved
inside ([Mutation audit, Results](MUTATION_AUDIT.md#results)).

**Code:** [`src/diffcore/optim/adam.py`](../src/diffcore/optim/adam.py): `_adam_step`, `Adam`. Maths §20.

### Q38. Why does Adam need bias correction?

Both averages start at zero, so in the first steps they are far too small. Dividing by `1 - b**t` removes exactly this
effect. As `t` grows, the divisor approaches 1 and the correction fades out.

**In detail.** After one step, `m = (1 - b1) * g` and `v = (1 - b2) * g * g`. With the defaults 0.9 and 0.999 that is
`0.1 * g` and `0.001 * g * g`. Correction restores `g` and `g * g`, so the first step has size `lr`, in the direction
against the sign of `g`. Without it, the step would be `0.1 / sqrt(0.001)`, about 3.2 times as large, because `v` is
underestimated more strongly than `m`. The first steps would then be too long, exactly when the averages are least
reliable.

**Code:** [`src/diffcore/optim/adam.py`](../src/diffcore/optim/adam.py): `_adam_step` (`bias_correction1`,
`bias_correction2`). Maths §20.

### Q39. What is the difference between AdamW and Adam with weight decay?

Weight decay pulls parameters towards zero. Adam adds this pull to the gradient, where it is then divided by
`sqrt(v_hat)` like everything else. AdamW applies it directly to the parameter, so every parameter shrinks by the same
proportion.

**In detail.** In `Adam(weight_decay=wd)` the gradient becomes `g + wd * p`. A parameter with large gradients has a
large `v_hat`, so its decay is scaled down, and it is regularised less than intended. `AdamW` first computes
`p = p * (1 - lr * wd)` and then performs the normal Adam step on `g` alone. For plain SGD the two approaches are the
same.

Decay changes where training ends. In the convergence benchmark, AdamW is the only one of 12 runs that misses its
threshold, on a quadratic whose minimum is not at zero. It ends at a loss of 1.92e-03, as expected ([Benchmarks,
Optimizer convergence](BENCHMARK_RESULTS.md#optimizer-convergence)).

**Code:** [`src/diffcore/optim/adam.py`](../src/diffcore/optim/adam.py): `_adam_step` (the `decoupled` branch), `AdamW`.
Maths §21.

### Q40. How does an optimizer change parameters without confusing autograd?

It writes into the parameter's array, inside `no_grad`, so the update is not recorded as an operation. The parameter
remains the same object, and the model and the optimizer keep pointing to it. Each such write raises the parameter's
version number.

**In detail.** If the update were recorded, every step would extend the graph, and memory would grow without end. If the
optimizer replaced the parameter by a new tensor, the model would go on using the old one. The version number protects
the opposite case: a graph that saved the old values can no longer be used after the step (Q19). An optimizer's own
values, such as momentum buffers, are stored by the *position* of the parameter in the list and not by the object. This
is what allows them to be saved and loaded into a new model.

**Code:** [`src/diffcore/optim/optimizer.py`](../src/diffcore/optim/optimizer.py): `Optimizer`, `Optimizer.zero_grad`;
[`src/diffcore/optim/sgd.py`](../src/diffcore/optim/sgd.py): `SGD.step`.

## 9. Parameter discovery and serialization

### Q41. How does a model know its parameters?

Assigning a `Parameter` or a layer to an attribute registers it. `Module` intercepts attribute assignment and sorts
these values into dictionaries. `parameters()` then walks through all layers and collects them.

**In detail.** `self.fc = Linear(4, 2)` calls Python's `__setattr__`, which `Module` overrides. A `Parameter` goes into
one dictionary and a submodule into another. The names form a path, such as `0.weight` for the weight of the first layer
in a `Sequential`. The order is the order of assignment, so it is always the same.

A common trap follows from this: a plain list, `self.layers = [Linear(4, 4), Linear(4, 2)]`, is neither a parameter nor
a module. The layers work in the forward pass, but the optimizer never sees their weights. `ModuleList` solves this.

**Code:** [`src/diffcore/nn/module.py`](../src/diffcore/nn/module.py): `Module.__setattr__`, `Module.parameters`,
`Module._named_members`, `ModuleList`. Stage 9.

### Q42. What happens if two layers share one parameter?

`parameters()` returns it once, so the optimizer updates it once per step. Its gradient is the sum of the contributions
from both uses. A checkpoint lists it under both names, as in PyTorch.

**In detail.** Sharing is recognised by object identity: two parameters are the same only if they are the same object,
not if their values happen to be equal. If the parameter were listed twice, the optimizer would apply two updates per
step. The gradient needs no special treatment, since a shared parameter is just a tensor with two paths to the loss
(Q17). The mutation audit removed the de-duplication, and the tests caught it ([Mutation audit,
Results](MUTATION_AUDIT.md#results)).

**Code:** [`src/diffcore/nn/module.py`](../src/diffcore/nn/module.py): `Module._named_members`, `Module.state_dict`.

### Q43. What is the difference between a parameter and a buffer?

A parameter is learned: it has a gradient, and the optimizer changes it. A buffer is state that belongs to the model but
is not learned, such as the running mean in batch normalisation. Both are saved in a checkpoint.

**In detail.** In training mode, `BatchNorm1d` normalises with the mean and variance of the current batch, and also
updates running averages of them. In evaluation mode it uses the running averages, so a prediction does not depend on
which other samples are in the batch. A checkpoint without them would restore a model that trains normally but evaluates
wrongly. `train()` and `eval()` set a flag on every layer below. `evaluate` restores each layer's own flag afterwards,
so a layer that was frozen on purpose stays frozen. `fit`, however, puts the whole model in training mode at the start
of every epoch ([LIMITATIONS.md](LIMITATIONS.md#fit-puts-the-whole-model-in-training-mode-every-epoch)).

**Code:** [`src/diffcore/nn/module.py`](../src/diffcore/nn/module.py): `Module.register_buffer`, `Module.train`;
[`src/diffcore/nn/norm.py`](../src/diffcore/nn/norm.py): `BatchNorm1d`;
[`src/diffcore/training.py`](../src/diffcore/training.py): `evaluate`, `fit`.

### Q44. What is in a checkpoint file, and why not use pickle?

A checkpoint is a `.npz` file: a ZIP archive with one array per name, plus a small description with the format version,
shapes and dtypes. Pickle is avoided because loading a pickle file can run arbitrary code. Loading an array file only
reads numbers.

**In detail.** The description is JSON text stored as an array of bytes, so the whole file can be read with pickle
switched off. The loader checks that the description and the arrays agree and rejects anything else. A new file is
written under a temporary name and then renamed, so an interrupted save cannot destroy the previous checkpoint.

When a model loads a checkpoint, all problems are collected and reported in one error: missing names, unexpected names,
wrong shapes and wrong dtypes. Nothing is changed unless everything fits, and values are never converted silently.

**Code:** [`src/diffcore/serialization.py`](../src/diffcore/serialization.py): `save`, `load`, `_read`;
[`src/diffcore/nn/module.py`](../src/diffcore/nn/module.py): `Module.load_state_dict`. Decisions D24, D80 and D90.

### Q45. What must be saved to resume training exactly?

The model alone is not enough. The optimizer's state must be saved too, and so must the position of the learning rate
schedule. With all of these and the same batches, resumed training matches uninterrupted training bit for bit.

**In detail.** Adam's averages and step counter determine the next update. With a fresh Adam, the averages restart at
zero and training continues along a different path. A test covers both sides: 10 steps, save, load into newly built
objects and 10 more steps equal 20 steps without a break, while the same procedure without the optimizer's state does
not. The review confirmed that the tested resumes match bitwise ([Review, What I verified as
sound](../REVIEW.md#what-i-verified-as-sound)).

`Module.save` stores the model and `dc.save(..., kind="optimizer")` the optimizer. The state of a scheduler is available
through its `state_dict()`, but has no file format of its own. The state of the random generators and the position
within an epoch are not saved, so the caller has to reproduce the order of the batches.

**Code:** [`src/diffcore/optim/optimizer.py`](../src/diffcore/optim/optimizer.py): `Optimizer.state_dict`,
`Optimizer.load_state_dict`; [`src/diffcore/optim/lr_scheduler.py`](../src/diffcore/optim/lr_scheduler.py):
`LRScheduler.state_dict`. Test: `tests/integration/test_resume.py::test_resume_is_bitwise_identical`.

## 10. Correctness verification

### Q46. What is the evidence that the gradients are correct?

Four independent kinds: results worked out by hand, finite differences, comparison with PyTorch, and whole models
trained side by side. Each can find errors that the others miss.

**In detail.** Over 51 benchmark cases in float64, the largest relative difference from finite differences is 3.0e-07
and from PyTorch 5.6e-14. In 35 of the 51 cases the gradients are identical to PyTorch's in every element ([Benchmarks,
Gradient accuracy](BENCHMARK_RESULTS.md#gradient-accuracy)). At the level of a model, both frameworks start from the
same weights and see the same batches. At 1 thread, their mean MNIST accuracies differ by at most 0.05 percentage points
([Benchmarks, Conclusions](BENCHMARK_RESULTS.md#conclusions)).

An independent review then ran 298 additional comparisons per dtype, all of which passed, and still reported 26 findings
([Review](../REVIEW.md#summary)). Most of these concerned what surrounds the formulas: state, files, unusual inputs and
measurement. Agreement on ordinary inputs is strong evidence, but not a proof.

**Code:** [`src/diffcore/testing.py`](../src/diffcore/testing.py); the folders `tests/unit`, `tests/gradcheck`,
`tests/reference` and `tests/integration`.

### Q47. What exactly does `gradcheck` do?

It changes each input element by a tiny amount in both directions, measures how every output changes, and compares this
with the gradient from `backward`. It checks every pair of input and output elements. It reports the largest error and
where it occurred.

**In detail.** The analytic side runs one backward pass per output element, each with a 1 in one position (Q8). The
numeric side uses central differences with `eps = 1e-6`. A pair passes if the difference is at most
`1e-6 + 1e-4 * |numeric|`: the first part allows for rounding near zero, and the second scales with the value. Checking
single elements is stricter than checking a sum, in which two errors can cancel.

The checker works on copies of its inputs. The review found an earlier version that left an input slightly changed when
the function raised an error ([Review,
R16](../REVIEW.md#r16--gradcheck-leaks-perturbations-and-misreads-non-leaf-inputs)).

**Code:** [`src/diffcore/testing.py`](../src/diffcore/testing.py): `gradcheck`, `GradcheckResult`. Maths §23.

### Q48. Why use both finite differences and PyTorch as references?

They fail in different ways. Finite differences test the mathematics without any other library, but they are imprecise
and say nothing at kinks. PyTorch is precise and has conventions for kinks, but it can be wrong itself.

**In detail.** Finite differences cannot tell whether the gradient of `relu` at 0 should be 0 or 1. Only an agreed
convention can, and PyTorch supplies it. They also cannot find an error that the forward pass shares, such as a wrong
divisor in the variance: the gradient would be right for the wrong function. Comparing forward values with PyTorch finds
that.

In the other direction, `logsumexp` at large offsets gave the same wrong gradient in both frameworks, so the comparison
passed. A third kind of test found it: a property that must always hold, here that the gradient sums to 1 ([Review,
R11](../REVIEW.md#r11--a-large-common-offset-can-double-the-logsumexp-gradient)).

**Code:** `tests/gradcheck` and `tests/reference`, with the tolerances in
[`src/diffcore/testing.py`](../src/diffcore/testing.py).

### Q49. How good are the tests themselves?

They were measured with a mutation audit: small errors were put into the code on purpose, one at a time, to see whether
a test fails. Of the 89 errors in the first run, 85 were caught. The four that were missed led to new tests, and all 90
are caught now.

**In detail.** Code coverage only shows that a line was executed, not that anyone checked its result. A mutant asks
directly: if this line were wrong, would we know? Typical mutants were a dropped factor 2, a missing transpose, a
flipped sign or a skipped `unbroadcast`. Of the 90 kills reported today, 83 are carried over from the first run, because
the files concerned had not changed ([Mutation audit, 5M follow-up](MUTATION_AUDIT.md#5m-follow-up)).

The result has limits. It covers the listed changes, not all possible errors, and the independent review came after the
audit and still found real problems.

**Code:** the audit is described in [MUTATION_AUDIT.md](MUTATION_AUDIT.md). The new tests are listed in its follow-up
section.

## 11. Performance

### Q50. How much slower than PyTorch is DiffCore, and why?

At 1 thread, an epoch of MNIST training takes 1.34 times as long for the MLP and 2.94 times as long for the CNN. Matrix
products cost about the same in both. The gap comes from the work around them, which is Python and single NumPy calls in
DiffCore and specialised compiled code in PyTorch.

**In detail.** In numbers, an MLP epoch takes 0.578 s against 0.431 s, and a CNN epoch 12.2 s against 4.14 s
([Benchmarks, Headline](BENCHMARK_RESULTS.md#headline)). For single matrix products the ratio is only 0.874 to 1.12,
because both libraries spend the time in BLAS. It is far worse for `relu` (9.58), `softmax` (5.37) and multiplication
(5.04) on large arrays, forward and backward together ([Benchmarks, Op
microbenchmarks](BENCHMARK_RESULTS.md#op-microbenchmarks)).

Three causes are visible in the code. Each op is a separate Python call. Each creates new arrays instead of reusing
memory. And convolution is built from general NumPy operations, with a large temporary array and a Python loop in the
backward pass. The benchmark did not break the CNN's epoch down by op, so how much each cause contributes there is not
measured.

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Function.apply`;
[`src/diffcore/ops/conv.py`](../src/diffcore/ops/conv.py): `Conv2d`; [`benchmarks/ops.py`](../benchmarks/ops.py).

### Q51. What does the autograd engine cost per operation?

About 5 microseconds per node for building the graph and running backward, no matter how deep the graph is. For small
arrays that is more than the arithmetic itself. For large arrays it hardly matters.

**In detail.** Building a node takes 2.52 to 2.68 µs and its backward step 2.34 to 2.66 µs, while the NumPy operation on
100 elements takes 0.472 to 0.505 µs ([Benchmarks, Autograd overhead](BENCHMARK_RESULTS.md#autograd-overhead)). The cost
per node is almost constant, so it is best to use few operations on large arrays: process a whole batch at once instead
of looping over samples.

It may be surprising that DiffCore is faster than PyTorch for forward plus backward in 7 of the 18 op cells at 1 thread,
all of them with small arrays ([Benchmarks, Ops, 1 thread](BENCHMARK_RESULTS.md#ops-1-thread)). PyTorch has fixed costs
per call too, and they can be larger. This does not carry over to training, where DiffCore is slower (Q50).

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Function.apply`, `backward`;
[`benchmarks/autograd_overhead.py`](../benchmarks/autograd_overhead.py): `measure`.

### Q52. Why is the backward pass of a large multiplication or ReLU so expensive?

For reasons that lie below Python. Multiplication creates several large arrays, and the operating system has to supply
fresh memory for them on every call. ReLU chooses between two values for each element, and the processor often guesses
the choice wrong.

**In detail.** The backward pass costs 18.0 times the plain NumPy operation for multiplication and 20.4 times for ReLU
on a large array ([Benchmarks, Op microbenchmarks](BENCHMARK_RESULTS.md#op-microbenchmarks)). A profile looked for the
cause:

- *Multiplication.* When a large array is freed, its memory goes back to the operating system. The next array of that
  size gets new memory, and each page of it must be set up on first use, which is called a *page fault*. Plain NumPy
  with the same number of arrays is almost as slow, so the engine's bookkeeping is not to blame.
- *ReLU.* `np.where` tests a condition for each element. Modern processors guess the outcome in advance to save time,
  and with random signs that guess is often wrong. With the values sorted, the same call is several times faster.

The code was left unchanged, since the obvious shortcuts would give up a correctness guarantee. The measurements are in
[LIMITATIONS.md](LIMITATIONS.md#backward-of-large-element-wise-operations).

**Code:** [`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Mul.backward`;
[`src/diffcore/ops/activation.py`](../src/diffcore/ops/activation.py): `ReLU.backward`;
[`scripts/backward_profile.py`](../scripts/backward_profile.py).

### Q53. Why can more threads make training slower?

Because the matrix products in these models are small. Splitting them over many threads saves little, and all threads
must wait for the slowest one. If there is a thread on every CPU, any other program delays one of them, and with it the
whole product.

**In detail.** OpenBLAS starts one thread per logical CPU by default, 22 on the benchmark machine. In the final run,
this default made a DiffCore epoch 1.28 times (MLP) and 1.99 times (CNN) as long as with 1 thread ([Benchmarks,
Time](BENCHMARK_RESULTS.md#time)). An earlier diagnostic run, on a busier machine, shows why. At 1 thread, a traced MLP
epoch spent 44 ms in BLAS and 78 ms on everything else, so even infinitely fast products could not have halved it. With
22 threads, the BLAS part rose to 183 ms ([Benchmarks, BLAS threads](BENCHMARK_RESULTS.md#blas-threads)).

The remedy is to set `OPENBLAS_NUM_THREADS` to 4 or less *before* Python starts, because OpenBLAS reads it when NumPy is
imported.

**Code:** DiffCore does not set the thread count itself. [`scripts/thread_scaling.py`](../scripts/thread_scaling.py)
measures the effect on any machine, and [`benchmarks/_bench.py`](../benchmarks/_bench.py): `thread_env` sets it for the
benchmarks. Decision D105.

### Q54. How were the benchmarks made comparable?

Both frameworks train the same model from the same weights on the same batches, and hashes prove it. Time and memory are
measured in separate runs, in fresh processes. Everything is reported, including results that look strange.

**In detail.** The comparison trains with the seeds 0, 1 and 2, and each seed sets both the initial weights and the
order of the batches. The headline uses 1 thread, since the default number of threads differs between the libraries (22
and 16). Short operations are timed with 5 warm-up runs and the median of 7 repeats ([Benchmarks,
Methodology](BENCHMARK_RESULTS.md#methodology)). The median is used because a single interruption can spoil a mean.

The hash check was improved after the review, which found that both processes had hashed the *source* weights and not
the weights of the model they then trained ([Review,
R21](../REVIEW.md#r21--the-mnist-equality-check-cannot-detect-a-bad-weight-transfer)). The report itself is generated by
a script from the raw files, so no number in it is typed by hand.

**Code:** [`benchmarks/mnist_compare.py`](../benchmarks/mnist_compare.py): `worker`, `check_identical`,
`parameters_sha256`; [`scripts/make_benchmark_report.py`](../scripts/make_benchmark_report.py).

## 12. GPUs

### Q55. Why does DiffCore not support GPUs?

It is built on NumPy, and NumPy runs on the CPU. NumPy as the only runtime dependency was a founding rule of the
project, since it keeps the code small and easy to install. A GPU would make large models faster but would not make
automatic differentiation easier to understand.

**In detail.** The ideas are the same on both devices. The graph, the topological order, the accumulation and every
derivative in this document would not change. What would change is where arrays live and who computes on them, and that
is a matter of engineering around the engine.

**Code:** [`src/diffcore/tensor.py`](../src/diffcore/tensor.py): `Tensor`, whose data is always a NumPy array.
[LIMITATIONS.md](LIMITATIONS.md#cpu-only-no-gpu).

### Q56. What would it take to add GPU support?

First, a layer between the ops and NumPy, so that the same rule can call either a CPU or a GPU library. Then tensors
would need a device, and the rest of the framework would have to respect it. The backward rules could mostly stay as
they are.

**In detail.** The main parts would be:

1. **An array backend.** The ops call `np.` functions directly. They would have to call the library that owns the array.
   Libraries with a NumPy-like interface for GPU arrays exist, for example CuPy, but using one would end the rule of a
   single dependency.
2. **Devices.** Each tensor needs a device, models need a way to move, and an op whose inputs are on different devices
   must raise an error.
3. **Special cases.** Repeated indices are accumulated with `np.add.at`, windows are built with stride tricks, and
   col2im loops in Python. Each needs a version that runs well on a GPU.
4. **State.** Random numbers, optimizer buffers and checkpoints must work on both devices.
5. **Synchronisation.** GPU work is queued and runs later. Reading a value, as `loss.item()` does, waits for it, so a
   training loop must avoid doing that too often. Timing code must wait as well, or it measures only the queueing.
6. **Tests.** The gradient checks and the PyTorch comparisons would have to run on the GPU too.

**Code:** the places affected most are [`src/diffcore/tensor.py`](../src/diffcore/tensor.py),
[`src/diffcore/ops/index.py`](../src/diffcore/ops/index.py), [`src/diffcore/ops/conv.py`](../src/diffcore/ops/conv.py)
and [`src/diffcore/random.py`](../src/diffcore/random.py).

### Q57. Would a GPU make the MNIST examples much faster?

This was not measured, but for the MLP the gain would probably be small. Its matrices are small, and much of the time is
not spent on matrix products. The CNN has more to gain.

**In detail.** Every operation on a GPU has a fixed cost for starting it, and it pays off only if there is enough work
per call. The Python overhead of the engine would remain in full. The traced MLP epoch gives a rough limit: 44 ms of it
was BLAS and 78 ms everything else ([Benchmarks, BLAS threads](BENCHMARK_RESULTS.md#blas-threads)). If only the matrix
products became infinitely fast, the epoch would still take 78 of 122 ms, which is 1.56 times faster at best. A GPU
could also speed up part of the remaining 78 ms, namely the element-wise operations, but not the Python code between
them. The general rule behind this estimate is called *Amdahl's law*: the part that is not accelerated sets the limit.

**Code:** the models are in [`examples/mnist_mlp.py`](../examples/mnist_mlp.py) and
[`examples/mnist_cnn.py`](../examples/mnist_cnn.py).

## 13. Memory management

### Q58. What does the graph keep in memory, and until when?

Each node keeps the arrays its backward rule needs, and links to its input tensors. `backward` releases the saved
arrays. The tensors of the graph itself disappear only when the last reference to the result, usually `loss`, is gone.

**In detail.** The second part is easy to overlook. After `loss.backward()`, the nodes no longer hold saved arrays, but
`loss` still leads to its node, that node to its inputs, and so on. All intermediate results therefore stay alive as
long as `loss` does. This is the price of being able to draw a graph after backward (D25). In a training loop, the old
graph goes away when the variable `loss` receives its next value, which is after the next forward pass has finished. To
keep a loss for a log, store the number `loss.item()` and not the tensor, because a list of loss tensors keeps every
graph alive.

The amounts can be large: a chain of 100 operations on 1,000,000 elements peaks at 393.0 MiB, since every intermediate
array is kept ([Benchmarks, Autograd overhead](BENCHMARK_RESULTS.md#autograd-overhead)).

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Context.save_for_backward`, `Context.free`,
`Function.parents`.

### Q59. How is it ensured that training does not leak memory?

The graph contains no reference cycles, so Python frees it as soon as the last reference to the loss disappears. Tests
train small models for many steps and check that the previous graph is gone and that peak memory stops growing.

**In detail.** Python counts the references to each object and frees it when the count reaches zero. Objects that refer
to each other in a circle never reach zero and must wait for the garbage collector, which runs at irregular times. In
DiffCore, links point only from results to inputs. Even the version record of Q19 stores the *position* of a tensor and
not the tensor, because a node that referred to its own output would close a circle.

The tests hold a *weak reference* to the previous loss, which observes an object without keeping it alive. The review
confirmed that they pass over 200 steps of an MLP and 50 steps of a CNN ([Review, What I verified as
sound](../REVIEW.md#what-i-verified-as-sound)).

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Function._record_versions`. Tests:
`tests/integration/test_memory_budget.py::test_memory_budget_two_layer_mlp` and
`tests/integration/test_memory_budget.py::test_memory_budget_small_cnn`.

### Q60. Why is the first gradient copied into `.grad`?

Because the array returned by a backward rule may be in use elsewhere. Addition returns the same array for both of its
inputs. Without a copy, two parameters could share one `.grad`, and changing one would change the other.

**In detail.** Later backward passes add to `.grad` in place, which is safe only if the array belongs to that tensor
alone. DiffCore therefore guarantees that `.grad` is always its own writable array, even for a parameter with a single
number (D82). NumPy makes that last case tricky, because adding two arrays of shape `()` returns a plain number instead
of an array. This caused one of the High findings of the review ([Lesson 5](#5-momentum-that-forgot-its-updates)).

The copy costs time for large arrays. It was kept because leaving it out only when it looks unnecessary would depend on
guessing what else uses the array (D108).

**Code:** [`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `_accumulate`;
[`src/diffcore/ops/elementwise.py`](../src/diffcore/ops/elementwise.py): `Add.backward`.

### Q61. How much memory does training use?

The whole process peaks at 248.2 MiB for the MNIST MLP and 257.7 MiB for the CNN at 1 thread. Nearly all of this is
there before the first step: Python, the libraries and the data set. Training itself adds little.

**In detail.** Two different measurements are reported. *RSS* is the memory that the operating system has given to the
process. During training it grows by 0.8 MiB (MLP) and 9.9 MiB (CNN). `tracemalloc` counts what Python and NumPy
allocate, and sees a peak of 2.2 and 12.5 MiB. The first is smaller because memory freed during setup is used again
without RSS growing ([Benchmarks, Memory](BENCHMARK_RESULTS.md#memory)).

The PyTorch process peaks at 542.3 and 556.8 MiB. Before the first step of the MLP, however, it already holds 530.7 MiB,
against 247.4 MiB for DiffCore ([Benchmarks, MNIST, 1 thread](BENCHMARK_RESULTS.md#mnist-1-thread-headline)), since
loading PyTorch itself takes memory. It would be wrong to conclude that DiffCore trains with half the memory. One reason
why the CNN needs more than the MLP is that convolution temporarily expands its input by roughly the number of kernel
entries (Q28).

**Code:** [`benchmarks/_bench.py`](../benchmarks/_bench.py): `monitor_rss`. Decision D102.

## 14. Limitations

### Q62. What can DiffCore not do?

It has no GPU support, no second derivatives, no in-place operations, no float16 and no distributed training. Some layer
options are missing as well, such as dilated or grouped convolution and `BatchNorm2d`. What is missing raises an error
or does not exist, rather than giving a wrong result.

**In detail.** [LIMITATIONS.md](LIMITATIONS.md) gives the reasons for the main omissions, and a workaround where one
exists. float16, for example, would be slower than float32 on a CPU, because the BLAS library has no routines for it. A
grouped convolution can be built from `split`, several `Conv2d` layers and `cat`.

There is one known exception to the rule that problems raise an error. A direct write into a tensor's array between
forward and backward goes unnoticed (Q19).

**Code:** [LIMITATIONS.md](LIMITATIONS.md); an op without a backward rule raises in
[`src/diffcore/autograd.py`](../src/diffcore/autograd.py): `Function.backward`.

### Q63. Why are there no second derivatives?

Backward rules work on plain arrays, and an array has no history. The gradient that comes out cannot be differentiated
again. To support this, every backward rule would have to be written with tensors and be recorded in a graph itself.

**In detail.** PyTorch does this with `create_graph=True`. It would make DiffCore's rules slower and harder to read, for
a feature that ordinary training does not need. What is lost are Hessians, penalties on the size of a gradient, and
methods that differentiate through an optimizer step. For a small problem, second derivatives can be approximated by
taking central differences *of the gradient* in float64. Two gradient computations give the product of the Hessian with
one direction.

**Code:** [`src/diffcore/tensor.py`](../src/diffcore/tensor.py): `Tensor`, whose `grad` is an ndarray. Decision D4.

### Q64. Is there a known inefficiency that was left in on purpose?

Yes. Splitting a tensor into very many pieces makes the backward pass slow, with a cost that grows with the square of
the number of pieces. The gradients are correct. The fix would have changed the core of the engine late in the project,
so it was postponed.

**In detail.** Each piece is an independent slice. Its backward rule creates an array of zeros as large as the *whole*
input and fills in one part. With `n` pieces, `n` such arrays are created and added up. The review counted 16,384 zeros
for a length of 128 and 65,536 for a length of 256: twice the length, four times the work ([Review,
R25](../REVIEW.md#r25--backpropagating-through-many-split-chunks-does-quadratic-work)). A handful of pieces is no
problem. For many, it is better to apply the operation to the whole tensor. Of the 26 findings, this is the only one
that is not fixed (D106).

**Code:** [`src/diffcore/ops/shape.py`](../src/diffcore/ops/shape.py): `split`;
[`src/diffcore/ops/index.py`](../src/diffcore/ops/index.py): `Index.backward`.

### Q65. What do the measurements not show?

All timings come from one laptop, and the accuracy comparison uses three seeds. That is enough to show that the
frameworks behave alike and roughly how their speeds compare. It is not enough for precise ratios on other machines or
for statistical statements about accuracy.

**In detail.** The report lists the main reservations ([Benchmarks, Limitations](BENCHMARK_RESULTS.md#limitations)):

- For one model in one framework, accuracy varies by 8 to 56 of the 10,000 test images between seeds. That is a rough
  range and not a confidence interval.
- The processor reached about 100 °C. At the default thread setting, the last epoch took 1.02 to 1.57 times as long as
  the first. Heat is a possible cause that was not confirmed ([Benchmarks, Time](BENCHMARK_RESULTS.md#time)).
- The accuracies of the final examples, 0.9791 for the MLP and 0.9863 for the CNN, come from one run each ([Benchmarks,
  Final example runs](BENCHMARK_RESULTS.md#final-example-runs-tuned-settings)).
- Gradient accuracy was measured on small random inputs, away from kinks.

**Code:** [`scripts/run_final_measurements.sh`](../scripts/run_final_measurements.sh) records the conditions of a run.

## Lessons learned

Ten things that went wrong or nearly did. The evidence is in the repository, except where an entry says otherwise.

### 1. The documented rule was not PyTorch's rule

- **Situation.** The design said that `clip` should follow PyTorch, and that the gradient passes through on the *closed*
  interval, so also when a value lies exactly on a bound.
- **What happened.** The two halves of that sentence contradicted each other. For scalar bounds, PyTorch 2.16 gives a
  gradient of zero exactly at a bound. For tensor bounds it splits the gradient equally. Tensor bounds were also not
  really supported in DiffCore: the forward pass silently produced an array of Python objects.
- **How it was found.** By measuring. A reference test evaluated both frameworks exactly at the bounds, instead of
  relying on a description of what PyTorch does.
- **Fix.** The rules were fitted to PyTorch's actual output on a grid of all combinations, including nan, and that grid
  became a test. The wrong sentence in the design was corrected, with a note (D57, commit `7b04df2`).
- **Lesson.** If another program is the reference, run it. A statement about its behaviour is only a guess until it has
  been measured, above all at the edges.

### 2. A test that failed only on another machine

- **Situation.** The float32 tests compared DiffCore with PyTorch, with a small tolerance relative to each expected
  value. They passed on the development machine.
- **What happened.** The continuous integration server reported a failure in the bias gradient of a convolution.
- **How it was found.** CI runs on different processors, and those add numbers in a different order. The gradient was a
  sum of positive and negative terms that nearly cancelled. The rounding error depends on the size of the *terms*, while
  the tolerance depended on the much smaller *result*. Both frameworks were as accurate as float32 allows.
- **Fix.** For values that are such sums, the tolerance is now scaled to the largest entry of the array, through one
  shared helper. float64 stayed strict (D65, commit `c187292`). The review later pointed out that this is a rule of
  thumb and not a guaranteed bound, and the description was corrected ([Review, Nits](../REVIEW.md#nits)).
- **Lesson.** A tolerance needs a reason. When a sum cancels, the relative error of the result can be large although
  nothing is wrong. Before loosening a test, find out which of the two it is.

### 3. Tests that passed with broken code

- **Situation.** The test suite had 4222 passing tests when the mutation audit began ([Mutation
  audit](MUTATION_AUDIT.md)).
- **What happened.** Of 89 deliberately planted errors, four went unnoticed: `evaluate` averaging batches of different
  sizes equally, `evaluate` not restoring the training mode after an error, the gradient of `log_softmax` for a single
  number, and max pooling with a 1×1 window and a stride. The audit also found that a checkpoint without a library
  version was accepted, although a test seemed to cover that. The test's file was invalid for a second reason, and that
  was what the loader rejected.
- **How it was found.** By changing one line at a time and running the suite. The survivors are situations that no test
  had thought of, not lines that were never executed.
- **Fix.** One new test for each survivor, a required version field and a corrected test file (commits `1b28dc4` and
  `8eef23b`, D80). All 90 mutants are now caught ([Mutation audit, 5M follow-up](MUTATION_AUDIT.md#5m-follow-up)).
- **Lesson.** A passing test shows something only if it can fail. For a test that expects a rejection, check that the
  rejection happens for the intended reason.

### 4. A checkpoint that returned the wrong array

- **Situation.** Checkpoints are `.npz` files, read through NumPy's own dictionary-like interface.
- **What happened.** A checkpoint with the names `x` and `x.npy`, holding 1 and 2, was loaded as 1 and 1. No error was
  raised ([Review, R1](../REVIEW.md#r1--checkpoint-names-can-silently-select-the-wrong-array), High).
- **How it was found.** An independent reviewer read the two files inside the ZIP archive directly and compared them
  with what `dc.load` returned. NumPy adds `.npy` to the names inside the archive and accepts names with or without it,
  so the two were confused. The existing test used only one of the names.
- **Fix.** DiffCore now reads each member of the archive by its exact name and refuses names that collide, before the
  old file is replaced (D90, commit `17b8319`).
- **Lesson.** Convenient interfaces guess. Where a silent mix-up would be serious, use the exact lower-level operation,
  and test names that almost collide.

### 5. Momentum that forgot its updates

- **Situation.** SGD updates its momentum buffer in place. The tests compared 20 steps with PyTorch for several shapes,
  but not for a parameter that is a single number.
- **What happened.** With weight decay, such a parameter followed 0.8, 0.52, 0.268 instead of 0.8, 0.52, 0.228. The
  stored buffer stayed at 2 instead of becoming 2.92 ([Review,
  R2](../REVIEW.md#r2--scalar-gradients-and-momentum-stop-being-writable-arrays), High).
- **How it was found.** The reviewer compared a scalar parameter with PyTorch. The first two steps agree, so a shorter
  test would have passed.
- **Fix.** NumPy returns a plain number, not an array, when two arrays of shape `()` are added. An in-place update of a
  plain number only changes a local variable. Buffers and gradients are now always created as real arrays, and the shape
  `()` was added to the comparison (D82 and D91, commits `90d9b15` and `17b8319`).
- **Lesson.** Always include the smallest shapes in tests: a scalar, one element, nothing at all. Compare several steps,
  since errors in stored state appear late.

### 6. A gradient that changed after the fact

- **Situation.** To save memory, nodes keep references to their inputs and not copies. There are no in-place operations
  on tensors that require grad (D13), and this was meant to keep the saved values unchanged.
- **What happened.** The framework modified them itself. After an optimizer step, backward on an older result silently
  used the new parameter: the gradient changed from 4 to 2. Changing an index array after the forward pass sent
  gradients to the wrong elements ([Review, R3](../REVIEW.md#r3--backward-reads-mutable-forward-inputs), High).
- **How it was found.** The reviewer ran ordinary steps in an unusual order: forward, backward with `retain_graph=True`,
  optimizer step, backward again.
- **Fix.** Version numbers that detect changed tensors, copies of index arrays and other plain arrays, and a check of
  the whole graph before anything is modified (D81 to D83, commit `90d9b15`; loss arguments followed in `d8f4996`).
- **Lesson.** An assumption that nothing checks will be broken, possibly by one's own code. If a violation gives a wrong
  number and no error, the program should check the assumption itself.

### 7. Error messages that misled the user

- **Situation.** The library had a large automated test suite. It was then also tried by hand, including typical
  mistakes such as wrong shapes or a wrong argument name.
- **What happened.** Multiplying matrices of incompatible shapes showed an internal NumPy message without the shapes.
  Class labels given as floats led to the advice that input and target shapes "must be equal", which points in the wrong
  direction. Passing `dim=` instead of `axis=` gave no hint.
- **How it was found.** By using the library. An automated test can show *that* an error is raised, but not whether a
  person understands it. The notes are in [HANDS_ON_ISSUES.md](HANDS_ON_ISSUES.md).
- **Fix.** Messages now state the shapes, the reason and the correct form, for example "matmul: shapes (2, 3) and (4, 5)
  are incompatible: inner dimensions 3 and 4 differ" (D68 to D71, commit `9b61dc4`). Tests now fix the wording.
- **Lesson.** An error message is part of the interface. Make mistakes on purpose, and read the answers as someone who
  does not know the code.

### 8. More threads, slower training

- **Situation.** By default, OpenBLAS uses every logical CPU, and it seems natural that this is fastest.
- **What happened.** On the 22-CPU laptop the default was the slowest of all settings tested. An MLP epoch took 194 ms
  against 124 ms with 1 thread, and a CNN epoch 1,318 ms against 598 ms ([Benchmarks, BLAS
  threads](BENCHMARK_RESULTS.md#blas-threads)).
- **How it was found.** By timing 1, 2, 4, 8 and the default number of threads in fresh processes, and by tracing how
  much of an epoch is spent in BLAS. The products are small, and every thread waits for the slowest one.
- **Fix.** The code did not change. The benchmarks use 1 thread for the headline and label the other setting with both
  libraries' thread counts, and the documentation advises setting `OPENBLAS_NUM_THREADS` (D105).
- **Lesson.** Parallel work has a cost, and a default is not a recommendation. Measure the actual workload, and report
  the thread count next to every timing.

### 9. A final measurement that had to be repeated

- **Situation.** The final benchmark run was meant to be started once, under controlled conditions, and then reported as
  it was.
- **What happened.** The laptop was running on battery. In addition, all repeated runs of the MNIST comparison used the
  same seed. The spread between them was therefore exactly zero, which showed only that training is deterministic and
  nothing about how much results vary.
- **How it was found.** The run records its own conditions, and the report stated both facts openly. The script had
  printed a warning about the battery and gone on.
- **Fix.** The script now refuses to start on battery unless it is forced, and it records that. Every run has its own
  seed, and the comparison stops if two runs have the same weights or batches. Then everything was measured again. The
  first run is kept in the repository and marked as superseded ([Benchmarks](BENCHMARK_RESULTS.md#benchmark-results),
  D108, commits `9c1940e` and `99f4205`).
- **Lesson.** A condition that matters should stop the run and not just print a warning. Before repeating a measurement,
  ask what differs between the repeats. If nothing does, they carry no information.

### 10. A data set that depends on someone else's server

- **Situation.** MNIST has an original home, yann.lecun.com, which is the obvious place to download it from.
- **What happened.** During planning, those files returned an error 403 or an expired page. The review later showed two
  more weak points. Its own live download stalled, and a second attempt with a time limit failed too ([Review,
  Summary](../REVIEW.md#summary)). And a damaged file in the local cache could go unreported when the other half of its
  image and label pair was missing ([Review, R19](../REVIEW.md#r19--a-corrupt-half-of-the-mnist-cache-can-go-unreported)).
- **How it was found.** By requesting the files before writing the loader, and later by a reviewer who ran the real
  download and tried incomplete caches. The failed requests to the original site were noted during planning only; the
  repository has no record of them.
- **Fix.** The loader downloads the four IDX files from PyTorch's mirror on S3. If that fails, it takes one `mnist.npz`
  from Google Cloud Storage. Every file has a pinned SHA-256 that is checked after the download and on every load (D23,
  D59). The checksums were themselves cross-checked: the MD5s of the IDX files match the list in torchvision, and the
  arrays in the `.npz` equal those in the IDX files. The gap in the cache check is closed, so a damaged file is always
  reported (D99, commit `d8f4996`). What remains is that nobody can promise a mirror will answer: only the one test
  marked `network` tries the real downloads, and `make check` leaves it out.
- **Lesson.** Never depend on one external server for data, and verify what you download.
