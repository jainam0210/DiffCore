# DiffCore independent review

## Summary

I would hold the release. **26 findings — 5 High, 20 Medium, 1 Low.** I would fix these three first.

1. **R1** — A successful checkpoint round trip can silently substitute one array for another.
2. **R2** — Scalar SGD with weight decay uses stale momentum from the third update onward.
3. **R3** — Changing a parameter or index after forward can silently change the gradient of an existing output.

I reviewed `step6-review` at `8fc502a`. All execution was in a `git archive HEAD` copy at
`/tmp/dc-review`, using `../DiffCore/.venv`, `PYTHONPATH=src` and one BLAS/OpenMP thread.
I used NumPy 2.5.5 and PyTorch 2.16.0+cpu. The benchmark probes used synthetic inputs.
The live MNIST test stalled on the first download and a bounded retry timed out. I verified
the real cached IDX data separately. Live mirror availability remains unverified.

### Status after step 8

**25 of 26 findings are FIXED and 1 is DEFERRED (R25). All 8 nits are FIXED; none was rejected.** The review
text below is unchanged, so it describes the code as it was at `8fc502a`. "Step 8M" is the integration of the
three step-8 lanes. Each finding names the tests that cover its fix.

| Finding | Severity | Title | Status | Fixed in |
|---|---|---|---|---|
| R1 | High | Checkpoint names can silently select the wrong array | FIXED | `17b8319` (D90) |
| R2 | High | Scalar gradients and momentum stop being writable arrays | FIXED | `90d9b15`, `17b8319` (D82, D91) |
| R3 | High | Backward reads mutable forward inputs | FIXED | `90d9b15`, `d8f4996`, and step 8M for loading and initialisers (D81, D82, D95) |
| R4 | High | Resume can truncate the learning rate and momentum to zero | FIXED | `17b8319` (D92) |
| R5 | High | Weighted validation loss depends on batch boundaries | FIXED | `d0f6d4c` (D93) |
| R6 | Medium | Malformed optimizer checkpoints pass validation and fail mid-update | FIXED | `17b8319` (D92) |
| R7 | Medium | A rejected backward can consume a fresh graph | FIXED | `90d9b15` (D83) |
| R8 | Medium | Sharing one grad guard across threads swaps their previous modes | FIXED | `90d9b15` (D84) |
| R9 | Medium | Division backward loses finite gradients | FIXED | `145130a` |
| R10 | Medium | Power backward discards a scalar Tensor's precision | FIXED | `145130a` |
| R11 | Medium | A large common offset can double the logsumexp gradient | FIXED | `145130a` (D85, a deliberate difference from torch) |
| R12 | Medium | Probability BCE accepts invalid targets | FIXED | `d8f4996` (D95) |
| R13 | Medium | Unsupported scalar dtypes bypass Tensor validation | FIXED | `90d9b15` (D86) |
| R14 | Medium | Evaluation reactivates frozen layers | FIXED | `d0f6d4c` (D94) |
| R15 | Medium | Constant targets can produce enormous finite R² values | FIXED | `d8f4996` (D96) |
| R16 | Medium | Gradcheck leaks perturbations and misreads non-leaf inputs | FIXED | `d8f4996` (D97) |
| R17 | Medium | DataLoader bypasses overridden sample logic | FIXED | `d8f4996` (D98) |
| R18 | Medium | Integer conversion can silently turn a large ID into a negative index | FIXED | `90d9b15`, `d8f4996`, and step 8M for one shared check (D86, D98) |
| R19 | Medium | A corrupt half of the MNIST cache can go unreported | FIXED | `d8f4996` (D99) |
| R20 | Medium | The convergence benchmark omits the last update's loss | FIXED | `aa7251b` (D100) |
| R21 | Medium | The MNIST equality check cannot detect a bad weight transfer | FIXED | `aa7251b` (D101) |
| R22 | Medium | Reported MNIST peak RSS misses within-step allocations | FIXED | `aa7251b` (D102) |
| R23 | Medium | The float32 gradient benchmark compares different inputs | FIXED | `aa7251b` (D103) |
| R24 | Medium | Conv2d backward holds two expanded matrices at once | FIXED | `145130a` |
| R25 | Medium | Backpropagating through many split chunks does quadratic work | DEFERRED | D106 |
| R26 | Low | Freed nodes retain auxiliary arrays | FIXED | `145130a`, `d8f4996` (D95) |

## R1 — Checkpoint names can silently select the wrong array

**High** · `src/diffcore/serialization.py:31-55,94-96,117-118`

**Status: FIXED** · `17b8319` (D90) · `tests/unit/test_serialization.py::test_name_with_and_without_npy_suffix_keep_their_own_values`, `test_colliding_names_are_rejected_before_writing`, `test_duplicate_zip_member`

I saved `{"x": np.array(1), "x.npy": np.array(2)}`. Reading the two ZIP members directly gave
`1, 2`. `dc.load` gave `1, 1`. NumPy resolves `npz["x.npy"]` to the raw member for `x`.
Matching shapes and dtypes hide the substitution. The test at `tests/unit/test_serialization.py:76`
uses only one of the two names. A dotted `x.y` also overwrote a nested `{"x": {"y": ...}}`
during flattening. Appending a duplicate ZIP member made the loader silently choose the last one.

**Fix** — Reject duplicate flattened names before replacing the file. Validate unique ZIP members,
strip exactly one suffix and read each exact member with `allow_pickle=False`. Test both values.

## R2 — Scalar gradients and momentum stop being writable arrays

**High** · `src/diffcore/optim/sgd.py:55-67` · `src/diffcore/autograd.py:241-245` · `src/diffcore/optim/optimizer.py:77`

**Status: FIXED** · `90d9b15`, `17b8319` (D82, D91) · `tests/unit/test_optim.py::test_sgd_scalar_parameter_with_momentum_and_weight_decay`, `test_zero_grad_to_zeros_after_two_scalar_backwards`, `tests/unit/test_versioning.py::test_accumulated_gradient_stays_an_owned_writable_array`, shape `()` in tests/reference/test_optim_reference.py

With scalar `p=1`, unit gradient each step, `lr=.1`, `momentum=.5`, `weight_decay=1`, I got
`0.8 → 0.52 → 0.268`. PyTorch and D20 give `0.8 → 0.52 → 0.228` in both precisions, rounded.
Decay produces a NumPy scalar. Updating the local buffer leaves the stored value at `2` instead of
`2.92`. Separately, two backwards on fresh `p*1.` graphs turned `p.grad` into a scalar and
`zero_grad(set_to_none=False)` raised `TypeError`.

**Fix** — Allocate the buffer with `np.array(g, copy=True)` and accumulate into the owned gradient
with `np.add(..., out=t.grad)`. Add shape `()` to `tests/reference/test_optim_reference.py:22`.

## R3 — Backward reads mutable forward inputs

**High** · `src/diffcore/autograd.py:124-126,198-200` · `src/diffcore/ops/elementwise.py:75-83` · `src/diffcore/ops/index.py:43-56`

**Status: FIXED** · `90d9b15`, `d8f4996`, and step 8M for loading and initialisers (D81, D82, D95) · `tests/unit/test_versioning.py::test_optimizer_step_makes_a_retained_graph_stale`, `test_index_is_snapshotted_at_forward`, `test_loading_a_state_dict_between_forward_and_backward_is_rejected`, `test_every_initialiser_bumps_the_version`, `tests/unit/test_functional_validation.py::test_loss_gradient_ignores_later_writes_to_keyword_arrays`

Saved inputs are references. I reproduced two silent errors without writing to a Tensor directly.

- For `p=2`, I ran `y=p*p`, `y.backward(retain_graph=True)`, SGD with `lr=.25`, then
  `zero_grad()` and `y.backward()`. The old output was still 4, but its gradient changed from 4 to 2.
- For `x=[10.,20.,30.]`, `i=[0,0,-1]`, I computed `y=x[i].sum()` and set `i[1]=1`.
  Backward on the original sum of 50 gave `[1,1,1]` instead of `[2,0,1]`.

**Fix** — Snapshot mutable index parts and masks. Track versions of shared tensor storage on
framework writes, including optimizer steps and loads. Check saved versions before backpropagation
and reject stale graphs. Copy external inputs where mutations cannot be tracked.

## R4 — Resume can truncate the learning rate and momentum to zero

**High** · `src/diffcore/optim/optimizer.py:134-135,159-169`

**Status: FIXED** · `17b8319` (D92) · `tests/unit/test_optim.py::test_sgd_resumes_from_integer_defaults_through_a_file`, `test_adam_resumes_from_integer_defaults_through_a_file`

I saved SGD after one step from `[1.]` with gradient 2, `lr=.125` and `momentum=.75`. Reloading
into SGD constructed with `lr=0, momentum=0` restored both as zero. The next identical gradient
left the parameter at `0.75`. Using `0.0` for both defaults restored the checkpoint and yielded
`0.3125`. The constructor's placeholder type controls the cast.

**Fix** — Restore by field semantics. Parse rates and momentum as floats, flags as booleans and
betas as a pair of floats. Test continued updates from integer defaults after a disk round trip.

## R5 — Weighted validation loss depends on batch boundaries

**High** · `src/diffcore/training.py:61-62,88-90,139-147` · `src/diffcore/functional.py:527-528,544-545`

**Status: FIXED** · `d0f6d4c` (D93) · `tests/unit/test_training.py::test_weighted_loss_does_not_depend_on_batches`, `test_zero_weight_batch_does_not_update_the_model`

For fixed logits `[[0,0],[2,0]]`, labels `[0,1]` and class weights `[1,9]`, I got mean
cross-entropy **1.410038** in two singletons and **1.983550** in one batch. The latter matches
the full dataset. With weights `[0,1]` the singleton result was NaN versus **2.126928**.
I reproduced the first error in `fit` with an identity linear layer and zero learning rate.
The helpers multiply batch means by sample count even when index CE or NLL divides by target
weight. The MSE tests added around the mutation audit cannot catch this.

**Fix** — Accumulate the loss numerator and actual denominator for weighted index losses.
Handle zero-weight batches before division. Document the aggregation assumption for custom losses.

## R6 — Malformed optimizer checkpoints pass validation and fail mid-update

**Medium** · `src/diffcore/serialization.py:66-79,161-182` · `src/diffcore/optim/optimizer.py:125-155` · `src/diffcore/optim/adam.py:47-70`

**Status: FIXED** · `17b8319` (D92) · `tests/unit/test_serialization.py::test_malformed_optimizer_state_never_replaces_or_loads`, `tests/unit/test_optim.py::test_damaged_adam_state_is_refused_before_anything_moves`

`dc.save({}, path, kind="optimizer")` replaced my valid file with an empty optimizer. In a
two-parameter Adam checkpoint I removed the second `exp_avg` and set its step to float `1.7`.
Save and load succeeded, truncating the step to 1. The next update moved the first parameter
from 0.9 to 0.8 and advanced both counters before `KeyError('exp_avg')` left the second at 0.9.

**Fix** — Check the required structure before writing. Validate unique integer IDs, group fields,
scalar int64 steps and complete algorithm-specific entries before installing any state. Allow
absent state for parameters that have never received a gradient.

## R7 — A rejected backward can consume a fresh graph

**Medium** · `src/diffcore/autograd.py:278-289,308-309`

**Status: FIXED** · `90d9b15` (D83) · `tests/unit/test_autograd.py::test_graph_with_a_freed_node_is_rejected_before_any_change`

I freed `old=x*x` with `old.backward()` and built `fresh=p*4`. Both orders of the sum raised on
backward. With `fresh+old`, `p.grad` became 4 and `fresh` was freed. With `old+fresh`, the
gradient stayed `None` and `fresh` remained usable. Even a retained output's gradient is
accumulated before the freed check.

**Fix** — Check for previously freed nodes during the existing traversal before changing gradients
or releasing any more nodes. Test both orders and a retained root.

## R8 — Sharing one grad guard across threads swaps their previous modes

**Medium** · `src/diffcore/autograd.py:48-60`

**Status: FIXED** · `90d9b15` (D84) · `tests/unit/test_autograd.py::test_one_guard_used_by_overlapping_threads_restores_each_mode`, `test_one_guard_can_be_reused_and_nested`

Using events, I had A enter a shared `dc.no_grad()` from enabled mode, then B enter it from an
outer disabled block. A exited first and stayed disabled. B exited second and was enabled
inside its outer block. The current mode is thread-local, but the guard's undo stack is shared.

**Fix** — Keep the previous-mode stack thread-local too. Exercise overlapping uses of one guard.

## R9 — Division backward loses finite gradients

**Medium** · `src/diffcore/ops/elementwise.py:95-98`

**Status: FIXED** · `145130a` · `tests/unit/test_stability.py::test_division_gradient_does_not_square_the_denominator`, `tests/reference/test_ops_elementwise_reference.py::test_division_gradient_at_extreme_denominators_matches_torch`

I differentiated `b.detach()/b` in float32. For `b=1e-25` and `1e20` both outputs were 1.
Squaring the denominator produced gradients `-inf` and `-0`. PyTorch gave the representable
derivatives `-1e25` and `-1e-20`.

**Fix** — Compute the denominator term using the quotient, e.g. `-g * ((a / b) / b)`, then
unbroadcast. Add extreme finite cases alongside the sign and broadcasting checks.

## R10 — Power backward discards a scalar Tensor's precision

**Medium** · `src/diffcore/ops/elementwise.py:39-42,133-135`

**Status: FIXED** · `145130a` · `tests/unit/test_stability.py::test_power_gradient_keeps_a_tensor_exponent_dtype`, `tests/reference/test_ops_elementwise_reference.py::test_power_with_a_float64_exponent_tensor_matches_torch`

I used float32 base `[1e-30]`, float64 exponent `-1.` and float64 upstream `[1e-30]`. A
zero-dimensional exponent produced base gradient `[-inf]`. Reshaping the same exponent to
`(1,)` produced the correct `[-1e30]`. Both forwards were float64. Converting `b-1` to a
Python number causes the intermediate power to run in float32.

**Fix** — Preserve the promoted dtype for Tensor operands. Apply weak scalar treatment only when
the original operand was a Python scalar.

## R11 — A large common offset can double the logsumexp gradient

**Medium** · `src/diffcore/ops/reduce.py:165-177` · `docs/OPS.md:35,162`

**Status: FIXED** · `145130a` (D85, a deliberate difference from torch) · `tests/unit/test_stability.py::test_logsumexp_gradient_sums_to_the_upstream_gradient`

For float32 `[1e8,1e8]` I got gradient `[1,1]`. Symmetry and translation by a constant require
`[.5,.5]`. Adding the maximum rounds away `log(2)`, then backward subtracts the rounded output.
PyTorch 2.16 exhibited the same error, so a parity test alone passes.

**Fix** — Add a gradient-sum invariant and document this reference limitation. For finite rows,
normalize the shifted exponentials before adding back the maximum, preserving the specified
nonfinite conventions. Record the resulting difference from PyTorch.

## R12 — Probability BCE accepts invalid targets

**Medium** · `src/diffcore/functional.py:460-470`

**Status: FIXED** · `d8f4996` (D95) · `tests/unit/test_functional_validation.py::test_bce_rejects_targets_outside_the_unit_interval`, `test_bce_accepts_soft_targets_and_endpoints`

Only the prediction is range-checked. With prediction `0.9` and target `2.0`, I got a negative
loss of `-2.091864`. PyTorch rejected that target, `-1` and NaN. D19 requires range errors.

**Fix** — Check the target against both limits of `[0,1]` before computing BCE. Reject NaN and
retain valid soft labels and endpoints.

## R13 — Unsupported scalar dtypes bypass Tensor validation

**Medium** · `src/diffcore/autograd.py:195-212` · `src/diffcore/tensor.py:81-88`

**Status: FIXED** · `90d9b15` (D86) · `tests/unit/test_dtypes.py::test_unsupported_operands_raise`, `test_results_of_unsupported_dtype_raise`

For a tracked float32 `x=[2.]`, `x + np.complex64(1j)` returned a complex64 Tensor with its
graph silently dropped. Adding `np.longdouble(.5)` produced a tracked float128 Tensor here.
Only ndarray arguments go through the D39 check.

**Fix** — Validate typed scalar operands and result arrays against the supported set, retaining
D37's weak promotion for Python scalars. Test scalar and ndarray equivalents.

## R14 — Evaluation reactivates frozen layers

**Medium** · `src/diffcore/training.py:128-144` · `src/diffcore/nn/module.py:203-207`

**Status: FIXED** · `d0f6d4c` (D94) · `tests/unit/test_training.py::test_evaluate_restores_each_modules_own_mode`

I put only the BatchNorm child of `Sequential(BatchNorm1d(1))` in eval mode. After `evaluate`,
the flags changed from `[True, False]` to `[True, True]`. The next batch of ones moved the
frozen running mean to 0.1. Restoring the parent's flag recursively loses the child's setting.

**Fix** — Snapshot each module's mode and restore each flag individually in `finally`. Extend
`tests/unit/test_training.py:219-235` to mixed modes on both success and exception paths.

## R15 — Constant targets can produce enormous finite R² values

**Medium** · `src/diffcore/metrics.py:85-88`

**Status: FIXED** · `d8f4996` (D96) · `tests/unit/test_metrics.py::test_r2_constant_decimal_target_is_nan`

`metrics.r2(np.zeros(3), np.full(3, .1))` returned `-5.1923e31`. The rounded mean differs from
each identical target by one floating-point step, so the zero-denominator check misses D55's NaN.

**Fix** — Check exact equality to the first target before centering. Include a non-binary decimal
in the constant-target test.

## R16 — Gradcheck leaks perturbations and misreads non-leaf inputs

**Medium** · `src/diffcore/testing.py:68-79,93-100,130-139`

**Status: FIXED** · `d8f4996` (D97) · `tests/unit/test_testing.py::test_gradcheck_leaves_inputs_alone_when_fn_raises`, `test_gradcheck_of_a_non_leaf_input`

Checking probability BCE at float64 `p=1` with target 1 raised on the positive perturbation and
left the caller's `p` at `1.000001`. Only gradients are restored in `finally`. With float64
leaf `x=1`, `t=x*2`, checking `lambda a: a*a` on `[t]` reported analytic 0 versus numeric 4
and left `x.grad=8`. Non-leaves normally discard their gradients.

**Fix** — Run both checks on isolated leaf copies of differentiable arguments. Always restore
each perturbed value in `finally`. Test a failing evaluation and a non-leaf with a live parent.

## R17 — DataLoader bypasses overridden sample logic

**Medium** · `src/diffcore/data/dataloader.py:62-68`

**Status: FIXED** · `d8f4996` (D98) · `tests/unit/test_data.py::test_subclass_with_its_own_getitem_is_not_bypassed`

I subclassed `TensorDataset` with `__getitem__` returning `(super().__getitem__(i)[0]+1,)`.
For `np.arange(3)`, direct access began at 1, but the batch was `[0,1,2]`. The fast path
reads the base arrays for every subclass, silently skipping sample transformations.

**Fix** — Vectorize only when the dataset uses the original indexing implementation. Compare
the fallback batch with stacked direct samples from an overriding subclass.

## R18 — Integer conversion can silently turn a large ID into a negative index

**Medium** · `src/diffcore/tensor.py:101-106` · `src/diffcore/data/dataloader.py:86-94`

**Status: FIXED** · `90d9b15`, `d8f4996`, and step 8M for one shared check (D86, D98) · `tests/unit/test_dtypes.py::test_ints_beyond_int64_raise`, `tests/unit/test_data.py::test_uint64_above_int64_max_raises`

Both `dc.tensor(2**64-1)` and loading a uint64 array containing that ID yielded `-1`, a valid
index into the last row. Both paths cast to signed int64 without checking representability.

**Fix** — Range-check unsigned values before conversion and raise on overflow. Test both sides
of the signed maximum while preserving the D58 conversion for representable IDs.

## R19 — A corrupt half of the MNIST cache can go unreported

**Medium** · `src/diffcore/data/mnist.py:121-139` · `docs/DESIGN_DECISIONS.md:534-541`

**Status: FIXED** · `d8f4996` (D99) · `tests/unit/test_mnist.py::test_corrupt_half_is_reported_before_any_fallback`

I cached corrupt `t10k-images-idx3-ubyte.gz`, no labels file and a one-row NPZ pinned to its
fixture digest. Both download settings returned label 7 from the NPZ. Without the NPZ, offline
loading raised `FileNotFoundError`. Both early exits skip the checksum error D59 requires.
The data returned from the NPZ itself was verified.

**Fix** — Verify an existing half-pair before checking the fallback or returning an offline error.
Test both missing partners with and without a valid fallback.

## R20 — The convergence benchmark omits the last update's loss

**Medium** · `benchmarks/optimizers.py:99-114` · `examples/xor.py:61-69,86,127`

**Status: FIXED** · `aa7251b` (D100) · `tests/integration/test_benchmarks.py::test_optimizers_final_loss_is_the_updated_models`, `tests/integration/test_examples.py::test_xor_loss_and_accuracy_describe_the_returned_model`

I ran `train("quadratic", "SGD", 1)`. Its final loss **391.560044** was the initial value.
Re-evaluating after one update gave **108.201561**. A threshold reached on the last step is
invisible. The XOR example also paired the updated model's accuracy with an earlier loss.

**Fix** — Label the initial loss as step zero, evaluate the final model once outside the timer
and include step N in threshold detection. Test a one-step run against an independent forward.

## R21 — The MNIST equality check cannot detect a bad weight transfer

**Medium** · `benchmarks/mnist_compare.py:90-98,122-128,249-252`

**Status: FIXED** · `aa7251b` (D101) · `tests/integration/test_benchmarks.py::test_mnist_worker_hashes_the_model_it_trains`, `test_mnist_driver_fails_when_workers_differ`

Both workers hash and count the DiffCore source state. In a scratch worker I zeroed the first
PyTorch weight matrix immediately after loading. The initial hashes still matched although the
first batch losses differed. The standard copy path worked in the unmodified smoke run.

**Fix** — Hash each constructed model's actual named parameters before the first update, including
names, shapes and dtypes in a common order. Count each model's parameters independently.

## R22 — Reported MNIST peak RSS misses within-step allocations

**Medium** · `benchmarks/mnist_compare.py:93-118,134-136,261`

**Status: FIXED** · `aa7251b` (D102) · `tests/integration/test_benchmarks.py::test_monitor_sees_memory_freed_within_a_step`, `test_mnist_worker_processes_measure_time_or_memory_never_both`

The timed loop samples RSS only after `step` returns. Holding a touched 40 MiB temporary during
one synthetic step gave **116,912,128 bytes** inside the step and a reported peak of
**75,907,072 bytes**. The separate process high-water mark also includes setup, test evaluation
and DiffCore-only tracing. Neither isolates peak training memory.

**Fix** — Separate memory and timing runs. Monitor both training windows externally at a stated
interval, report baseline and sampled maximum, and label process-lifetime high-water marks separately.

## R23 — The float32 gradient benchmark compares different inputs

**Medium** · `benchmarks/grad_accuracy.py:271-284,292-302`

**Status: FIXED** · `aa7251b` (D103) · `tests/integration/test_benchmarks.py::test_grad_accuracy_float32_identity_derivative_control`

Both engines use rounded inputs, constants and cotangent. Finite differences use the original
float64 draws. For seed-zero `add`, backward just copies the cotangent, yet I measured maximum
absolute error `2.97e-8`. Rounding the same draws to float32 before widening for central
differences reduced it to `2.72e-10`.

**Fix** — Use one set of values representable in the row's dtype for all three paths. Keep the
perturbations and finite-difference arithmetic in float64. Add a float32 identity-derivative
control to `tests/integration/test_benchmarks.py:98-109`, which only checks float64 errors.

## R24 — Conv2d backward holds two expanded matrices at once

**Medium** · `src/diffcore/ops/conv.py:162-173` · `docs/OPS.md:111-119`

**Status: FIXED** · `145130a` · `tests/unit/test_conv.py::test_backward_holds_one_expanded_matrix_at_a_time`

`gcols` stays live while the weight contraction materializes the windows. With float32 ones,
input `(4,8,64,64)`, weights `(8,8,5,5)`, padding 2 and both gradients requested, I traced
**27,273,160 bytes** during backward. Releasing `gcols` immediately after col2im in a scratch
control reduced that to **14,226,176 bytes** with bitwise-identical gradients.

**Fix** — End the temporary's lifetime before the weight contraction. Check peak memory with both
gradients enabled alongside the existing view-sharing test.

## R25 — Backpropagating through many split chunks does quadratic work

**Medium** · `src/diffcore/ops/shape.py:239-244` · `src/diffcore/ops/index.py:52-56` · `src/diffcore/autograd.py:306-307`

**Status: DEFERRED** (D106, approved by Jainam) · The fix changes how the engine accumulates gradients,
which is too risky this late in the project. Results are correct; only the cost is quadratic. The measured
scaling and the workaround are in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

I counted `np.zeros` calls during `dc.cat(dc.split(x, 1)).sum().backward()`. Length 128 requested
16,384 zero elements in total. Length 256 requested 65,536. Every slice builds a full parent
gradient and each merge adds another full vector. Peak live storage alone hides that traffic.

**Fix** — Keep the independent slice nodes but scatter basic slice contributions directly into
one owned pending gradient per parent. Test scaling and preserve accumulation on overlapping paths.

## R26 — Freed nodes retain auxiliary arrays

**Low** · `src/diffcore/functional.py:341-348` · `src/diffcore/ops/shape.py:86-91` · `src/diffcore/autograd.py:139-143`

**Status: FIXED** · `145130a`, `d8f4996` (D95) · `tests/unit/test_ops_conventions.py::test_freed_nodes_keep_no_arrays`, `tests/unit/test_functional_validation.py::test_pos_weight_is_released_with_the_graph`

After dropping a temporary BCE-with-logits `pos_weight` and running backward, a weak reference
to its array survived collection until I deleted the loss. The freed node still held
`ctx.pos_weight`. Concatenation likewise stores its offsets outside the tuple cleared by `free()`.

**Fix** — Route both arrays through `save_for_backward` and test release while keeping the output
alive for visualization.

## What I verified as sound

- `python -m pytest -q -m "not network" -p no:cacheprovider` gave **4,227 passed, 13 skipped,
  1 deselected**, including reference, blind and slow tests. The skips covered degenerate
  reductions and an empty stub parameter set.
- I ran **298 additional forward and backward comparisons per dtype** against PyTorch with seed
  621 and random upstream gradients. All passed at `rtol=1e-10, atol=1e-12` for float64
  and `rtol=1e-5, atol=1e-6` for float32. Cases included
  empty and singleton broadcast axes, vector and batched matmul, zero-length contractions,
  unsorted and negative reduction axes with both keepdims settings, repeated and negative indices,
  rectangular strided and padded convolutions, both pools, BatchNorm training, LayerNorm and
  softmax/log-softmax across several axes.
- The suite exercised shared paths, a 200,000-node chain, retained gradients, detach and nested
  grad modes. Weak-reference and allocation tests passed across 200 MLP and 50 CNN steps.
- I traced the reference harness through separate DiffCore and PyTorch leaves with identical
  upstream arrays. The optimizer trajectories cover multiple groups, skipped gradients and
  explicit zeros. The tested float64 model and optimizer resumes matched uninterrupted training
  bitwise. The mutation audit's 90 kills cover the listed changes, including 83 carried forward.
- The reader disables pickle. Tests rejected object arrays, damaged payloads and ordinary shape
  and dtype mismatches. Offline examples exercised save and reload.
- Seeded permutations, batch pairing, tail handling and simulated mirror failures passed. I ran
  `tests/unit/test_mnist.py:303-312` on scratch copies of all four real IDX files with downloads
  disabled. Checksums, split sizes, labels, dtypes and normalization passed.
- I checked the microbenchmark's five warm-ups, calibrated `timeit` repeats, median/IQR,
  separate thread environments and gradient resets. The unmodified one-thread synthetic
  MNIST smoke run completed for both frameworks.

## Nits

- `tests/integration/test_resume.py:31,63-64` — `build()` resets seed 123 to 0, defeating the stated different-initialization control.
  **Status: FIXED** · `17b8319`: the seed is passed on, and the test asserts that the two initialisations differ.
- `tests/reference/conftest.py:25-26` — The largest output magnitude need not bound the summands when they cancel. Describe D65 as a tolerance heuristic.
  **Status: FIXED** · `e1bc222`: D65 and `reduction_tol` now call it a heuristic.
- `src/diffcore/ops/index.py:63-64` and `docs/OPS.md:26` — Qualify the view claim. On a vector, `x[0]` did not share memory with `x`, while `x[:1]` did.
  **Status: FIXED** · `90d9b15` (docstring) and `2115f72` (docs/OPS.md).
- `src/diffcore/ops/activation.py:30-31,122-123` — Mention that ReLU passes the upstream gradient at NaN.
  **Status: FIXED** · `145130a`: documented, with `test_stability.py::test_relu_passes_the_gradient_at_nan`.
- `src/diffcore/viz.py:84-85` — `dc.where(True,x,x)` renders `Where (false: True)`. Label operand zero as the condition.
  **Status: FIXED** · `145130a`, with a case in `tests/unit/test_viz.py`.
- `src/diffcore/training.py:141-142` — Guard these appends with `if named` as in `fit`. All 50 batch outputs stayed alive during my loss-only validation.
  **Status: FIXED** · `d0f6d4c`, with `test_training.py::test_evaluate_keeps_outputs_only_for_metrics`.
- `benchmarks/grad_accuracy.py:72-231` — Compare the case list with D12 before claiming per-op coverage. Even full runs omit `where`, `min`, `split` and `broadcast_to`.
  **Status: FIXED** · `aa7251b` (D103), with `test_benchmarks.py::test_grad_accuracy_covers_d12_or_says_why_not`.
- `scripts/run_mnist_comparison.sh:21-25` — Prefetch ignores `--root`. The Python driver already prefetches using the selected cache.
  **Status: FIXED** · `aa7251b` (D104), with `test_benchmarks.py::test_mnist_script_leaves_the_prefetch_to_the_driver`.
