# DiffCore ops: conventions and numerical stability

This page records, for every op added in step 2 (lane A) and step 3 (lane A: convolution, pooling,
normalisation), how the forward pass is computed, what the backward rule is, what happens at
non-differentiable points, and which tests prove it. PyTorch
2.16 (CPU, float64) is the reference (D12, D27). The stability table at the end is copied from
`docs/results/ops_stability.json`, which `scripts/ops_stability.py` writes. No value in it was typed by hand.

Test folders: **G** = `tests/gradcheck/` (finite differences, float64), **R** = `tests/reference/`
(torch, float64 and float32), **U** = `tests/unit/` (exact values and errors, no torch).

## Conventions

**Operands and saved arrays (all ops).** `Function.apply` raises `TypeError` for typed scalars, arrays and
results outside float32, float64, int32, int64 and bool, except that float16 becomes float32 with a warning
(D39, D86). When a graph is recorded, raw ndarray operands (including `where` masks) are copied, and the node
keeps the version of every tensor whose memory it saved. If one was written to since (an optimizer step,
`load_state_dict`, an `nn.init` function, or any assignment to `.data`), `backward` raises `RuntimeError` naming the op and the tensor, before any gradient
changes (D81-D83). Writes made directly into an ndarray, such as `t.data[0] = 1` or a change to the source
of `from_numpy`, cannot be seen. Tests: U `test_versioning.py`, `test_dtypes.py`.

### Shape and indexing (`src/diffcore/ops/shape.py`, `src/diffcore/ops/index.py`)

| Op | Forward | Backward | Edge cases and conventions | Tests |
|---|---|---|---|---|
| `swapaxes(x, a1, a2)` | `Transpose` node with the swapping permutation | inverse permutation | torch `transpose(dim0, dim1)` | G `test_ops_shape.py`, R `test_ops_shape_reference.py` |
| `flatten(x, start_dim, end_dim)` | `Reshape` node | reshape back | 0-d input gives `(1,)` (torch). `start_dim > end_dim` raises `ValueError` | G, R as above; U `test_ops_conventions.py` |
| `squeeze(x, axis)` | `Reshape` node | reshape back | **torch semantics**: a listed axis whose size is not 1 is left alone (NumPy would raise) | G, R as above |
| `unsqueeze(x, axis)` | `Reshape` node | reshape back | `axis` in `[-ndim-1, ndim]` | G, R as above |
| `broadcast_to` / `expand` | `np.broadcast_to` | `unbroadcast` (D10) | the result's data is a **read-only view** (torch's `expand` is a view too). `-1` entries are not accepted. Incompatible shapes raise | G (7 broadcasting cases), R, U |
| `cat` / `concatenate` | `np.concatenate` | `np.split` at the input offsets | an empty list or 0-d inputs raise `ValueError`. The same tensor may appear twice. The offsets go through `save_for_backward`, so they are freed after backward | G, R, U |
| `stack` | `np.stack` | `moveaxis` and unpack | the shapes must be equal (`ValueError`) | G, R, U |
| `split(x, size or sections, axis)` | one getitem slice node per chunk | zeros + slice assignment | int size: the last chunk may be smaller. A list must sum to the axis length (`ValueError`). Backward through n chunks costs O(n * size of x), see `docs/LIMITATIONS.md` (D106) | G, R, U |
| `x[index]` | NumPy indexing. Int or bool Tensors in the index are unwrapped | basic index: zeros plus assignment. Advanced index (int arrays, lists, bool masks): `np.add.at`, so **repeated indices accumulate** | basic indexing returns a view of `x.data`, except when integers select a single element: on a vector `x[:1]` is a view but `x[0]` is a 0-d copy. A float index raises `IndexError`. Index arrays, masks and lists are **copied** when a graph is recorded, so changing them afterwards does not redirect the gradient (D82). The copy is saved with `save_for_backward`, so it is freed after backward | G `test_ops_index.py` (20 index kinds), R `test_ops_index_reference.py`, U |

### Reductions (`src/diffcore/ops/reduce.py`)

| Op | Forward | Backward | Edge cases and conventions | Tests |
|---|---|---|---|---|
| `max`, `min` (torch `amax`/`amin`) | `np.max` / `np.min` | `mask * (g / count)`, with `mask = (x == out)` | **ties split the gradient evenly** (D12). A nan in a slice makes the value nan and the gradient nan for the whole slice (torch: `0 * (g / 0)`) | G `test_ops_reduce.py` (all axes, keepdims, Hypothesis), R `test_ops_reduce_reference.py` (ties, nan), U |
| `var(x, axis, correction=1)` | **two-pass** (D14): `sum((x - mean)^2) / (N - correction)` | `2 (x - mean) g / (N - correction)` | `N - correction <= 0` gives inf or nan (torch, NumPy) | G, R (incl. `test_var_with_too_few_elements`), U `test_stability.py::test_var_two_pass` |
| `std` | fused `sqrt(var)` | `(x - mean) g / ((N - c) std)` | **gradient 0 where std = 0** (constant slice, torch's mask) | G, R `test_std_of_constant_slice_has_zero_gradient`, U |
| `logsumexp` | `m + log(sum(exp(x - m)))`, where `m` is the slice max, replaced by 0 when not finite | `g * exp((x - m) - log(sum(exp(x - m))))` | an all -inf slice gives **-inf** (D14), and so does an empty slice. Its gradient is nan, as in torch. A +inf entry gives +inf. **Differs from torch at large offsets** (D85): the gradient always sums to `g` over a finite slice, while torch computes `g * exp(x - out)`, where `out` has rounded the normalisation away (float32 `[1e8, 1e8]`: `[0.5, 0.5]` here, `[1, 1]` in torch 2.16) | G, R `test_logsumexp_infinite_slices`, `test_logsumexp_large_logits`, U `test_logsumexp_gradient_sums_to_the_upstream_gradient` |
| `argmax`, `argmin` (D34) | `np.argmax` / `np.argmin` | none (no graph) | int64 output. The first occurrence wins. A nan counts as the extremum (torch). `axis=None, keepdims=True` gives shape `(1,)*ndim` | R `test_argmax_argmin`, U |

### Elementwise (`src/diffcore/ops/elementwise.py`)

| Op | Forward | Backward | Edge cases and conventions | Tests |
|---|---|---|---|---|
| `a / b` | `np.true_divide` | `g / b` to `a`, `-g ((a / b) / b)` to `b`, both through `unbroadcast` (D10) | the denominator is never squared, so the gradient stays finite whenever it is representable (torch's order of operations) | G `test_ops.py`, R `test_ops_reference.py`, `test_division_gradient_at_extreme_denominators_matches_torch`, U `test_stability.py` |
| `a ** b` | `np.power` | `g b a^(b-1)` to `a`, 0 where `b == 0`; `g out log(a)` to `b`, 0 where `a == 0` and `b >= 0` (D40) | only a **Python** scalar operand is weakly typed. A 0-d Tensor or a NumPy scalar promotes the gradient's intermediates as it does the output | G `test_ops.py`, R `test_ops_reference.py`, `test_power_with_a_float64_exponent_tensor_matches_torch`, U `test_stability.py` |
| `sqrt` | `np.sqrt` | `g / (2 sqrt(x))` | sqrt(0) has an **infinite gradient** and sqrt(x < 0) is nan: reported, not clipped (D12) | G `test_ops_elementwise.py`, R `test_ops_elementwise_reference.py`, U |
| `abs` | `np.abs` | `g * sgn(x)` | **abs'(0) = 0** (D12). The gradient is also 0 at nan (torch's `sgn(nan) = 0`) | G, R `test_abs_including_zero`, U |
| `clip` / `clamp` | scalar bounds: `np.clip`. Two tensor bounds: fused `ClipTensor`, `minimum(maximum(x, min), max)`. One tensor bound: `maximum` / `minimum` | scalar bounds: `g` where `min < x < max` (**open interval**), else 0. Tensor bounds: `x`, `min` and `max` each get a share; see the edge-case column | torch 2.16 (D57). **Scalar bounds: gradient 0 at `x == min` and `x == max`**; nan gets gradient 0. **Tensor bounds: a tie with a bound splits 0.5/0.5** (all to `x` when `min == max`); `min > max` sends everything to `max`; nan in `x` gives `x` the full gradient and the bounds none. Bounds broadcast (D10). `min > max` gives `max` everywhere. Both bounds None raises `ValueError`; a scalar bound mixed with a tensor bound raises `TypeError` (torch) | G `test_clip_and_clamp`, `test_clip_tensor_bounds`; R `test_clip_at_exact_scalar_bounds_matches_torch`, `test_clip_tensor_bounds_full_grid_matches_torch` (grid {0, 0.5, 1, nan}^3), `test_clip_tensor_bounds_broadcasting`; U |
| `maximum`, `minimum` | `np.maximum` / `np.minimum` (nan propagates) | torch's rule: **ties split 0.5/0.5**, the losing side gets 0 | nan gives the full `g` to both sides. Both gradients go through `unbroadcast` (D10) | G (7 broadcasting cases, both orders), R (ties, nan), U |
| `where(cond, a, b)` | `np.where` | `unbroadcast(where(cond, g, 0))` to `a`, the complement to `b`. `cond` gets none | `cond` must be bool (`TypeError`, as torch). Three-way broadcasting | G (6 shape cases), R, U |
| comparisons `< <= > >= == !=` | NumPy, from step 1 (`Tensor._compare`) | none | bool output, no graph, broadcasting, Tensor/ndarray/scalar operands | U `test_comparisons_broadcast_and_record_no_graph` |

### Activations (`src/diffcore/ops/activation.py`)

| Op | Forward | Backward | Edge cases and conventions | Tests |
|---|---|---|---|---|
| `relu` | `np.maximum(x, 0)` (nan propagates) | `g` where `out > 0`, 0 where `out <= 0` | **relu'(0) = 0** (D12). At nan the full `g` passes (torch, D40) | G `test_ops.py`, R `test_ops_reference.py`, U `test_stability.py` |
| `leaky_relu(x, slope)` | `where(x > 0, x, slope x)` | `where(x > 0, g, slope g)` | **gradient at 0 = slope** (D12). nan gives `slope g` | G `test_ops_activation.py`, R `test_ops_activation_reference.py`, U |
| `sigmoid` | **piecewise** (D14) through `z = exp(-\|x\|) <= 1`: `1/(1+z)` for x >= 0, `z/(1+z)` for x < 0 | `g (1 - s) s` (torch) | never overflows. +-1e4 gives exactly 1 and 0 with gradient 0 | G, R (extremes to +-1e4), U |
| `tanh` | `np.tanh` | `g (1 - t^2)` | saturates to +-1 | G, R, U |
| `softmax(x, axis)` | subtract the max (D14) | **full JVP** `s (g - sum(g s))` | logits +-1e4 are finite. A row that is all -inf or contains +inf gives **nan** (torch does the same: `inf - inf`) | G (non-uniform upstream), R (extremes, non-finite rows), U |
| `log_softmax(x, axis)` | `z - log(sum(exp(z)))` with `z = x - max` | **full JVP** `g - exp(out) sum(g)` | -inf entries in a row with a finite max give -inf at those entries and finite values elsewhere (masking works) | G, R, U |

### Linear algebra (`src/diffcore/ops/linalg.py`)

| Op | Forward | Backward | Edge cases and conventions | Tests |
|---|---|---|---|---|
| `matmul(a, b)` | `np.matmul`: 1-D operands are promoted and squeezed, batch dims broadcast | `g b^T`, `a^T g`, reduced with `unbroadcast` over batch dims (D10) | shapes are checked before NumPy runs: differing inner dimensions, batch dimensions that do not broadcast and 0-d operands raise `ValueError` naming both shapes and the reason (D69) | G `test_ops.py`, R `test_ops_reference.py`, U `test_shape_errors.py` |
| `dot(a, b)` | `np.dot` on two 1-D tensors | `g b`, `g a` | anything other than equal-length 1-D tensors raises `ValueError`. Mixed float dtypes promote as in NumPy (torch raises) | G `test_ops_linalg.py`, R `test_ops_linalg_reference.py`, U |

### Functional (`src/diffcore/functional.py`, D16, D19)

All losses take `reduction='mean' | 'sum' | 'none'`; any other value raises `ValueError`. Input/target shape
mismatches raise `ValueError` naming both shapes. Integer targets for `mse_loss`, `l1_loss` or the BCE losses, and
float targets for `nll_loss`, raise `ValueError`. A target of the wrong dtype or shape for `cross_entropy` or
`nll_loss` gets a message naming both valid forms, integer class indices `(N,)` and probabilities `(N, C)` (D68).
Mixed float32/float64 follows NumPy promotion; torch accepts it too.

| Function | Computation | Gradient | Conventions | Tests |
|---|---|---|---|---|
| `mse_loss` | composed: `(x - y)^2`, then reduce | from the ops. The target gets a gradient too | | G `test_functional_gradcheck.py`, R `test_functional_reference.py`, U `test_functional_validation.py` |
| `l1_loss` | composed: `abs(x - y)` | from the ops | **gradient 0 at zero error** (D19, via `abs'(0) = 0`) | G, R, U |
| `binary_cross_entropy` | fused: `-(y max(log p, -100) + (1-y) max(log(1-p), -100))` | input: `g (p - y) / max(p (1-p), eps)` with **eps = float32(1e-12)**. Target: `g (log(1-p) - log p)`, unclamped | each log term is **clamped at -100** (D14, torch). torch stores eps as a float32 constant, and DiffCore uses the same value so float64 gradients at p in {0, 1} match exactly. Inputs outside [0, 1] or nan raise `ValueError` (torch raises) naming the with-logits loss | G, R (incl. p = 0, 1), U |
| `binary_cross_entropy_with_logits` | fused (D14): `(1-y) x + (1 + (pw-1) y)(log1p(exp(-\|x\|)) + max(-x, 0))`, which equals `max(x,0) - x y + log1p(exp(-\|x\|))` without `pos_weight` | input: `g ((1 + (pw-1) y) sigmoid(x) - pw y)`. Target: `g ((pw-1) softplus(-x) - x)` | `pos_weight` broadcasts against the input. It gets **no gradient**: one that requires grad raises `NotImplementedError` (torch raises too). The target shape must equal the input shape | G (4 pos_weight shapes), R (extremes +-1e4), U |
| `cross_entropy`, index targets | **one fused node** on `(N, C)` logits: per-sample `-w[t] log_softmax(x)[i, t]` | `(softmax - onehot) w[t] g`. For mean with no weight that is `(softmax - onehot)/N` (D14) | `'mean'` divides by `sum(w[t])` (torch). Targets outside `[0, C)` raise `IndexError`. Only `(N, C)` input is supported | G, R (incl. logits +-1e4), U |
| `cross_entropy`, probability targets | `-(w y log_softmax(x)).sum(axis=1)` on the fused log_softmax | from the ops. The target gets a gradient | `'mean'` divides by **N**, even with `weight` (torch). One-hot targets give the same value as index targets for `'sum'` | G, R, U |
| `nll_loss` | fused gather: `-w[t] x[i, t]` | scatters `-w[t] g` | the same weighting, range checks and `(N, C)` restriction as cross_entropy | G, R, U |
| `weight` (cross_entropy, nll_loss) | per-class constant `(C,)` | none | one that requires grad raises `NotImplementedError` instead of silently dropping the gradient (rule 6; torch raises) | U |
| `linear(x, w, b)` | `x @ w.T + b` | from matmul, transpose and add (`unbroadcast` for `b`) | any number of leading batch dims, and 1-D `x`. A last dim of `x` other than `in` raises `ValueError` naming the weight shape; `nn.Linear` names itself and `in_features` (D69) | G, R, U |
| `dropout(x, p, training, generator)` | `x * mask / (1 - p)` with `mask = U[0,1) >= p` from D21's generator or `generator` | `g * mask / (1 - p)` | `training=False` or `p = 0` returns `x` itself. `p = 1` gives zeros (`x * 0`). `p` outside [0, 1] raises. torch's random stream is not reproduced (D21): the reference test applies DiffCore's mask with torch's formula | G (fixed generator), R `test_dropout_matches_torch_formula`, U |
| `flatten` | delegates to `dc.flatten` | | | G, R |

### Convolution and pooling (`src/diffcore/ops/conv.py`, D16, D17)

Layout NCHW. `stride` and `padding` are an int or an `(h, w)` pair; `Ho = (H + 2 ph - kh) // sh + 1`
(no `ceil_mode`). Only 4-D floating input is accepted: other ranks, channel or bias mismatches and a
kernel larger than the padded input raise `ValueError`; integer input and non-int stride/padding
(including strings such as `'same'`) raise `TypeError`. The modules `nn.Conv2d`, `nn.MaxPool2d` and
`nn.AvgPool2d` store their arguments as `(h, w)` pairs and call these functions.

| Op | Forward | Backward | Edge cases and conventions | Tests |
|---|---|---|---|---|
| `conv2d(x, weight, bias, stride, padding)` | **one fused `Conv2d` Function** (D17): zero pad, im2col as a strided `sliding_window_view` of shape `(N, C, Ho, Wo, kh, kw)`, one `tensordot` with `weight` `(O, C, kh, kw)` over `(C, kh, kw)`, plus `bias[o]` | weight: `tensordot(g, cols)` over `(N, Ho, Wo)`. bias: `g.sum((0, 2, 3))`. input: **col2im**, a loop over the `kh*kw` kernel offsets only, each one vectorised strided add over the whole batch into a padded buffer, then the padding is cropped | cross-correlation, as torch. Input rows/columns that no window reaches (when `(H + 2p - k)` is not divisible by the stride) get gradient 0. `dilation` and `groups` are not supported: `nn.Conv2d` raises `ValueError` if they are not 1 (D16). Mixed float32/float64 operands follow NumPy promotion. `nn.Conv2d` init is torch's: `kaiming_uniform_(a=sqrt(5))`, i.e. `U(-1/sqrt(fan_in), 1/sqrt(fan_in))` for weight and bias | G `test_ops_conv.py` (stride {1, 2} x padding {0, 1} x odd/even/rectangular sizes, batch 2, several channels; pair arguments, even, 1x1 and non-square kernels), R `test_ops_conv_reference.py` (forward, input, weight and bias gradients, float64 and float32), `test_cnn_reference.py`, U `test_conv.py` (direct-loop definition, hand-computed values, validation) |
| `max_pool2d(x, kernel_size, stride=kernel_size, padding)` | pad with **-inf**, materialise each window's `kh*kw` values, `argmax` per window | col2im of `g` at the saved argmax: per kernel offset, `where(argmax == offset, g, 0)` is added at that offset. Overlapping windows that pick the same element add up | **one argmax per window gets the gradient** (D12), chosen as torch 2.16 does: the **first** maximum in row-major window order on ties; the **last nan** if the window holds nans (the output is nan); the **first in-bounds** element when every in-bounds value is -inf, so padding is never chosen. `padding` must be at most `kernel // 2` per axis (`ValueError`, torch raises too). No `dilation`, `ceil_mode` or `return_indices` | G (distinct values, all strides/paddings/kernels, overlapping windows), R (grid plus 8 tie/nan/inf cases compared exactly), U |
| `avg_pool2d(x, kernel_size, stride=kernel_size, padding)` | zero pad, sum each window of the strided view, divide by `kh*kw` | col2im of `g / (kh*kw)` to every element of every window | `count_include_pad=True` (torch default): padded zeros count in the divisor, so a corner window of a padded input averages over `kh*kw`. Same padding limit as max_pool2d. No `ceil_mode` or `divisor_override` | G, R, U as above |

**Memory note: im2col expands the input by about `kh*kw`.** The window view itself costs nothing: it
is a read-only strided view of the padded input (checked by
`test_conv.py::test_im2col_view_does_not_copy`). The expansion happens when that view is
materialised:

- `conv2d` forward: `tensordot` copies the view into a matrix of `N * Ho * Wo` rows and
  `C * kh * kw` columns, so `N * C * Ho * Wo * kh * kw` elements, about `kh * kw / (sh * sw)` times
  the input. The copy is temporary; the node saves only the view (which keeps the padded input
  alive) and the weight.
- `conv2d` backward: the weight gradient materialises the same matrix again, and the input gradient
  builds `tensordot(weight, g)` with shape `(N, C, kh, kw, Ho, Wo)`, the same number of elements,
  before col2im folds it into an input-sized buffer. The two are never alive together: the second is
  released before the first is built (`test_conv.py::test_backward_holds_one_expanded_matrix_at_a_time`).
- `max_pool2d` forward copies the windows once to take the argmax; the node keeps only the integer
  argmax array, one entry per output element. `avg_pool2d` reduces the strided view directly and
  saves no arrays.

So peak memory for a convolution layer is roughly `kh * kw` times its input, per layer and per
direction. That is the price of doing the contraction as a single BLAS call instead of a Python loop
over output pixels.

### Normalisation (`src/diffcore/functional.py`, D16)

Both are **composed from differentiable primitives** (mean, two-pass var, sub, add, sqrt, div, mul),
so their gradients come from those ops' rules and broadcasting goes through `unbroadcast` (D10).
float64 reference tests therefore use D27's fused tolerance `FLOAT64_FUSED_TOL`.

| Function | Computation | Gradient | Conventions | Tests |
|---|---|---|---|---|
| `batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)` | `(x - mean) / sqrt(var + eps) * weight + bias`. Training: batch mean and **biased** var over axis 0. Eval: the running stats, as constants | from the ops. Running stats get none | training updates each running stat that is not None **in place, outside the graph**: `r = (1 - momentum) r + momentum stat`, with the **unbiased** var `var N / (N - 1)` for `running_var` (torch). Training with `N = 1` raises `ValueError` (torch). Eval needs both running stats (`ValueError`). Only `(N, C)` input. An update into a float32 buffer is rounded to float32 | G `test_norm_gradcheck.py` (train with/without affine and stats, N = 2, eval), R `test_norm_reference.py` (functional, train and eval), U `test_norm.py` (hand-computed values and updates, validation) |
| `nn.BatchNorm1d(C, eps, momentum, affine, track_running_stats)` | `F.batch_norm` with torch's mode rule: batch stats in training, and always when there are no running stats | as above | parameters `weight` (ones), `bias` (zeros). Buffers `running_mean` (zeros), `running_var` (ones) and `num_batches_tracked` (int64 0-d, incremented per training batch), so `state_dict` has torch's keys and loads a torch BatchNorm1d state. `track_running_stats=False` registers the buffers as None (absent from `state_dict`) and eval uses batch stats. `momentum=None` (cumulative average) is not supported (`TypeError`). eval does not disable grad (D11) | R: 5 training steps then eval vs torch, comparing outputs, input and parameter gradients, running stats and `num_batches_tracked` after every step, for affine x track_running_stats x 2 momenta; state_dict keys and dtypes vs torch; loading a torch state_dict. U |
| `layer_norm(x, normalized_shape, weight, bias, eps)` / `nn.LayerNorm` | mean and **biased** var over the last `len(normalized_shape)` axes (keepdims), then the same normalisation and optional affine | from the ops | `normalized_shape` must equal the trailing dims (`ValueError`); `weight`/`bias` must have exactly that shape. Train and eval are identical. `nn.LayerNorm` stores the shape as a tuple; weight ones, bias zeros | G (1 and 2 trailing dims, with and without affine, weight only, bias only), R (1 and 2 trailing dims, affine on/off, 2-D to 4-D input), U |

The whole stack is also checked end to end: `tests/reference/test_cnn_reference.py` runs a CNN
(Conv2d, ReLU, MaxPool2d, Conv2d with pair arguments, AvgPool2d, Flatten, Linear, BatchNorm1d, Tanh,
LayerNorm, Linear, cross-entropy) and torch from copied weights for three SGD-with-momentum steps,
comparing the loss, the input gradient, every parameter gradient, the final weights and running
stats, and the eval-mode output.

## Numerical stability (SPEC 3.3, D14)

Generated by `PYTHONPATH=src python scripts/ops_stability.py`, which writes
`docs/results/ops_stability.json`. The table below is `scripts/ops_stability.py --markdown` applied to
that file. Each case is checked three ways:

- `tests/unit/test_stability.py::test_committed_stability_report_matches_code` re-runs every case
  and compares it with the committed JSON.
- `tests/reference/test_stability_reference.py` compares every case's value and gradient with
  torch, including nan and inf positions.
- The test named in the last column asserts the behaviour directly.

Column `d out[0] / d x` is the gradient of the first output element with respect to the first
input. Column "naive NumPy" is the textbook composition that the fused op replaces, for example
`exp(x) / sum(exp(x))` for softmax or `log(sum(exp(x)))` for logsumexp. "Warnings" lists the NumPy
RuntimeWarnings that DiffCore emitted for the case.

| id | op | dtype | input | DiffCore value | d out[0] / d x | naive NumPy | warnings | test |
|---|---|---|---|---|---|---|---|---|
| `softmax_big_logits` | softmax | float32 | logits +-1e4: [10000, 0, -10000] | [1, 0, 0] | [0, -0, -0] | [nan, 0, 0] | none | `test_softmax_family_big_logits` |
| `softmax_big_logits_f64` | softmax | float64 | logits +-1e4 (float64): [10000, 0, -10000] | [1, 0, 0] | [0, -0, -0] | [nan, 0, 0] | none | `test_softmax_family_big_logits` |
| `log_softmax_big_logits` | log_softmax | float32 | logits +-1e4: [10000, 0, -10000] | [0, -10000, -20000] | [0, 0, 0] | [nan, -inf, -inf] | none | `test_softmax_family_big_logits` |
| `logsumexp_big` | logsumexp | float32 | two logits of 1e4: [10000, 10000] | [10000.69336] | [0.5, 0.5] | [inf] | none | `test_logsumexp_big_and_neg_inf` |
| `logsumexp_all_neg_inf` | logsumexp | float64 | row of all -inf: [-inf, -inf, -inf] | [-inf] | [nan, nan, nan] | [-inf] | none | `test_logsumexp_big_and_neg_inf` |
| `softmax_all_neg_inf` | softmax | float64 | row of all -inf: [-inf, -inf, -inf] | [nan, nan, nan] | [nan, nan, nan] | [nan, nan, nan] | none | `test_softmax_family_non_finite_rows` |
| `log_softmax_partial_neg_inf` | log_softmax | float64 | row with some -inf (masked logits): [-inf, 0, 1] | [-inf, -1.313261688, -0.3132616875] | [1, -0.2689414214, -0.7310585786] | [-inf, -1.313261688, -0.3132616875] | none | `test_softmax_family_non_finite_rows` |
| `sigmoid_big` | sigmoid | float32 | inputs +-1e4: [10000, 0, -10000] | [1, 0.5, 0] | [0, 0, 0] | [1, 0.5, 0] | none | `test_sigmoid_tanh_big_inputs` |
| `tanh_big` | tanh | float32 | inputs +-1e4: [10000, 0, -10000] | [1, 0, -1] | [0, 0, 0] | - | none | `test_sigmoid_tanh_big_inputs` |
| `bce_logits_big` | binary_cross_entropy_with_logits | float32 | logits +-1e4, targets 1, 0, 1: [10000, 0, -10000] ; [1, 0, 1] | [0, 0.6931471825, 10000] | [0, 0, -0] | [nan, 0.6931471825, inf] | none | `test_bce_with_logits_big_logits` |
| `cross_entropy_big` | cross_entropy | float32 | logits [[1e4, 0, -1e4]], target 2: [10000, 0, -10000] | [20000] | [1, 0, -1] | [inf] | none | `test_cross_entropy_big_logits` |
| `bce_prob_edges` | binary_cross_entropy | float64 | p = 0, 1 with the wrong target: [0, 1] ; [1, 0] | [100, 100] | [-1.000000004e+12, 0] | [inf, inf] | none | `test_bce_probability_edges` |
| `log_near_zero` | log | float64 | 0, 1e-300, -1: [0, 1e-300, -1] | [-inf, -690.7755279, nan] | [inf, 0, -0] | - | divide by zero encountered in divide; divide by zero encountered in log; invalid value encountered in log | `test_log_sqrt_near_zero` |
| `sqrt_near_zero` | sqrt | float64 | 0, 1e-300, -1: [0, 1e-300, -1] | [0, 1e-150, nan] | [inf, 0, nan] | - | invalid value encountered in sqrt | `test_log_sqrt_near_zero` |
| `var_large_offset` | var | float64 | 1e9 + [0, 1, 2] (two-pass): [1000000000, 1000000001, 1000000002] | [1] | [-1, 0, 1] | [0] | none | `test_var_two_pass` |
| `exp_overflow` | exp | float32 | exp(89) and exp(710) overflow float32 to inf: [89, 710] | [inf, inf] | [inf, nan] | - | invalid value encountered in multiply; overflow encountered in exp | `test_nan_inf_propagation` |
| `nan_through_relu_max` | relu + max | float64 | nan input: relu passes nan, max returns nan: [nan, 1, 2] | [nan] | [nan, nan, nan] | - | none | `test_nan_inf_propagation` |
| `nan_through_softmax` | softmax | float64 | one nan logit: [nan, 0, 1] | [nan, nan, nan] | [nan, nan, nan] | - | none | `test_nan_inf_propagation` |

Environment of the committed run: Python 3.14.4, NumPy 2.5.5, DiffCore 0.1.0, Linux x86_64 (from
the JSON's `environment` block).

What the table shows:

- **Behaves well where the naive form fails.** softmax, log_softmax, logsumexp, cross_entropy and
  BCE-with-logits stay finite at logits of +-1e4, in float32 and float64. The naive compositions
  give nan or inf. sigmoid and tanh saturate without overflow warnings. The two-pass `var` gives
  1 for `1e9 + [0, 1, 2]`, where `E[x^2] - E[x]^2` gives 0.
- **Clamped, as torch does.** BCE on probabilities caps each log term at -100, so p = 0 with
  target 1 costs 100. Its input gradient is `-1/float32(1e-12)`.
- **Reported, not hidden.** `log(0) = -inf` with gradient inf. `log(-1)` and `sqrt(-1)` are nan,
  and `sqrt(0)` has an infinite gradient (NumPy warns). `exp` overflows to inf and its backward
  gives `0 * inf = nan` for the other elements. An all -inf row gives -inf from logsumexp but nan
  from softmax, and nan gradients from both. nan propagates through relu, max and softmax, values
  and gradients alike. All of these match torch.
- **One deliberate difference from torch.** The float32 `logsumexp_big` gradient is 0.5 per entry, which is
  exact. torch's `exp(x - out)` is off by 2e-4 there, so the reference test compares that gradient with
  torch run in float64 (D85).
- **No global epsilon, no silent clipping** beyond the two torch-defined ones above (the BCE -100
  clamp and its gradient floor).
