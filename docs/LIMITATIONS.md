# Known limitations

What DiffCore does not do, or does slowly, why, and what to do instead. Each number comes from the raw file named
next to it. A missing feature raises an error or does not exist. The one thing DiffCore cannot detect is a write made
directly into a tensor's array (see "No in-place tensor operations").

## Scope

### CPU only, no GPU

- **What.** All arrays are NumPy arrays in main memory. There is no `device` and no `.to()`.
- **Why.** NumPy is the only runtime dependency (SPEC §1), and it runs on the CPU.
- **Workaround.** None inside DiffCore. Keep models small, or train in PyTorch: `state_dict` uses the same names and
  shapes for the shared layers.

### No higher-order derivatives

- **What.** `Tensor.grad` is an ndarray, and backward records no graph. Hessians, gradient penalties and
  differentiating through an optimizer step are not possible.
- **Why.** Backward rules work on arrays, not Tensors, which keeps them short and fast (D4).
- **Workaround.** Take central differences of the gradient, in float64: one extra pair of backward passes gives one
  Hessian-vector product.

### No in-place tensor operations

- **What.** `t += 1` raises when `t` requires grad, and there is no `add_`, `relu_` or `t[i] = v`.
- **Why.** An in-place write can destroy a value that backward still needs (D13).
- **Workaround.** Write `t = t + 1`. To change values outside the graph, assign to `t.data`, as the optimizers do. The
  assignment is counted, so a graph that saved the old values raises instead of giving a wrong gradient (D81). A write
  through the array itself, `t.data[0] = 1`, **cannot be seen**: make it only when no recorded graph needs `t`.

### No float16

- **What.** Tensors hold float32, float64, int32, int64 and bool. float16 input becomes float32 with a warning; other
  dtypes raise `TypeError` (D39, D86).
- **Why.** NumPy has no BLAS for float16, so it would be slower than float32, and its range needs loss scaling.
- **Workaround.** Use float32. Store arrays as float16 on disk if space matters, and convert them on loading.

### Convolution, pooling and normalisation options

- **What.** `conv2d` has no `dilation` and no `groups`, the pools have no `ceil_mode`, and there is no `BatchNorm2d`.
- **Why.** They are outside the scope of SPEC §3. The example CNN needs none of them.
- **Workaround.**
  - *groups*: `dc.split` the channels, apply one `Conv2d` to each part and `dc.cat` the results on axis 1.
  - *dilation*: use a larger kernel, or stack two small ones for the same receptive field.
  - *ceil_mode*: pad the input so that the last window fits.
  - *BatchNorm2d*: move the channels last, normalise `(N * H * W, C)` with `BatchNorm1d`, and move them back:
    `bn(x.transpose((0, 2, 3, 1)).reshape(-1, C)).reshape(N, H, W, C).transpose((0, 3, 1, 2))`.

## Behaviour to know about

### `fit` puts the whole model in training mode every epoch

- **What.** `fit` calls `model.train()` at the start of each epoch, like a standard torch loop. A submodule that you had
  put in eval mode, such as a frozen BatchNorm, goes back to training mode. `evaluate` is different: it restores the
  mode of every module (D94).
- **Why.** `train()` is recursive, in torch too, and `fit` cannot tell a frozen layer from one that was left in eval mode
  by accident.
- **Workaround.** Write the loop yourself and call `frozen.eval()` after `model.train()` (stage 12 of the
  [learning guide](LEARNING_GUIDE.md) has the five lines), or override `train` in the frozen module.

### The `logsumexp` gradient differs from torch at large offsets

- **What.** For float32 `[1e8, 1e8]` DiffCore gives the gradient `[0.5, 0.5]`; torch 2.16 gives `[1, 1]`.
- **Why.** This is deliberate (D85). The gradient is a softmax, so it must sum to 1. torch computes `exp(x - out)`, where
  `out` has already lost the normalisation to rounding. See section 11 of
  [MATHEMATICAL_FOUNDATIONS.md](MATHEMATICAL_FOUNDATIONS.md).
- **Workaround.** None is needed. When comparing with torch at such offsets, run torch in float64.

## Performance

### Python overhead per graph node

- **What.** Every op creates a Python object, checks dtypes and records versions, and backward runs one Python call per
  node. For small arrays this costs more than the arithmetic.
- **Why.** The engine is plain Python, so that it can be read. There is no compiler, no graph fusion and no C core.
- **Workaround.** Use fewer, larger operations: batch the samples, use matrix products instead of loops, and prefer the
  fused losses. Use `no_grad` when no gradient is needed. `benchmarks/autograd_overhead.py` measures the cost on your
  machine.

### Backward of large element-wise operations

- **What.** On a 1024 x 1024 float32 tensor, forward plus backward of `mul` and `relu` takes about 20 times as long as
  the plain NumPy operation. Median time per call and page faults per call, at 1 thread, in a fresh process per cell:

  | Cell | Time, us | Page faults | Time without returning memory, us |
  |---|---|---|---|
  | `np.multiply` | 212 | 0 | 222 |
  | `mul`, forward and backward | 4,374 | 2,020 | 2,067 |
  | the same arrays in plain NumPy | 3,786 | 2,020 | 1,798 |
  | the same without the copies into `.grad` | 3,764 | 2,531 | 1,301 |
  | `np.maximum` | 208 | 0 | 193 |
  | `relu`, forward and backward | 4,242 | 0 | 4,225 |
  | `np.where` of the `relu` backward, alone | 3,458 | 0 | 3,502 |
  | the same call on sorted values | 526 | 0 | 504 |

  Raw data: `docs/results/backward_profile.json`, written by `scripts/backward_profile.py`.
- **Why `mul`.** One call creates six arrays of 4 MiB: the result, a copy of the upstream gradient, two products and
  two copies into `.grad`. When they are freed, the C allocator (glibc) returns memory to the system, and the next call
  has to fault it in again, page by page. That is about half of the time; the rest is computing and copying those
  arrays. Plain NumPy with the same arrays pays nearly
  the same, so the engine's own bookkeeping is not the cause. The copies into `.grad` stay: a backward rule may return
  one array for two inputs, as `add` does, and `.grad` must never share memory (D82). Leaving them out would not remove
  the page faults.
- **Why `relu`.** `np.where` branches on every element. With random signs the CPU guesses the branch wrong about half of
  the time. The same call on the same values in sorted order, with the same memory, takes about a seventh of the time.
  Multiplying by a 0/1 mask has no branch, but it turns an infinite gradient at a zeroed element into nan, where torch
  gives 0 (D12).
- **Workaround.** For the page faults, set `MALLOC_TRIM_THRESHOLD_` and `MALLOC_MMAP_THRESHOLD_` to `1073741824` before
  Python starts (Linux with glibc). The process then keeps up to that much freed memory. There is none for `relu`.

### im2col memory in convolution

- **What.** `conv2d` temporarily expands its input by about `kh * kw / (sh * sw)`: a 5x5 kernel with stride 1 needs about
  25 times the input, in forward and again in backward.
- **Why.** The convolution is one BLAS call on a matrix that holds every window. The alternative is a Python loop over the
  output pixels. See the memory note in [OPS.md](OPS.md).
- **Workaround.** Use smaller batches, smaller kernels (two 3x3 instead of one 5x5) or a larger stride. The expanded
  matrix is temporary, and only one exists at a time (R24).

### Backward through many `split` chunks is quadratic

- **What.** The gradient of each chunk is written into a zero array as large as the whole input, so backward through `n`
  chunks touches `n` times the input. The result is correct; only the cost grows. Measured on an `(n, 64)` float32 tensor,
  split into `n` chunks, as elements allocated / median backward time:

  | Chunks n | `split(x, 1)` | split in two levels | no split |
  |---|---|---|---|
  | 64 | 262,144 / 0.57 ms | 65,536 / 0.58 ms | 0 / 0.02 ms |
  | 256 | 4,194,304 / 2.69 ms | 524,288 / 2.14 ms | 0 / 0.03 ms |
  | 1024 | 67,108,864 / 19.92 ms | 4,194,304 / 8.73 ms | 0 / 0.05 ms |
  | 4096 | 1,073,741,824 / 347.24 ms | 33,554,432 / 40.67 ms | 0 / 0.16 ms |

  Raw data: `docs/results/split_scaling.json`, written by `scripts/split_scaling.py`.
- **Why.** Every chunk is an independent slice node. Writing all chunks into one shared gradient would change how the
  engine accumulates, which is too risky this late in the project (REVIEW R25, deferred in D106).
- **Workaround.** Apply the operation to the whole tensor instead of splitting it. If you need the chunks, split into about
  `sqrt(n)` pieces and split each piece again. A few chunks cost nothing worth avoiding. Indexing one row at a time in a
  loop (`x[0]`, `x[1]`, ...) has the same cost and the same workaround.

### More BLAS threads can make training slower

- **What.** With no thread variable set, OpenBLAS starts one thread per logical CPU. On the 22-CPU laptop used here that
  was the slowest setting:

  | Threads | MLP epoch, ms (IQR) | CNN epoch, ms (IQR) | CPU seconds per second (MLP) |
  |---|---|---|---|
  | 1 | 124 (120-197) | 598 (542-640) | 1.0 |
  | 2 | 107 (96-141) | 545 (542-564) | 2.0 |
  | 4 | 102 (96-138) | 534 (526-549) | 4.0 |
  | 8 | 162 (107-189) | 558 (548-880) | 8.0 |
  | unset (22) | 194 (160-320) | 1318 (1127-1452) | 21.1 |

  Medians of 15 (MLP, 10,000 images) and 9 (CNN, 2,000 images) epochs in 3 fresh processes. Raw data:
  `docs/results/threads/20261223T132044Z.json`, written by `scripts/thread_scaling.py`.
- **Why.** The matrices are small and most of an epoch is not BLAS, so extra threads have little to speed up. When every
  CPU has a BLAS thread, any other process pushes one of them off its CPU, and all the others wait for it. Waiting
  threads spin, which also slows the Python code. D105 has the measurements.
- **Workaround.** Set `OPENBLAS_NUM_THREADS=4` (or fewer) **before** Python starts, because OpenBLAS reads it when NumPy is
  imported. Between 1 and 4 threads the differences are about as large as the noise. On another machine, run
  `scripts/thread_scaling.py`.
