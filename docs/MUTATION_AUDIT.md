# DiffCore mutation audit

The baseline was commit `90ed9b0d1828ba31046c4921148341dbfd750dc9` on `step5-audit`.
The test run used Python 3.14.4, NumPy 2.5.5, pytest 9.2.0, Hypothesis 6.177.1,
and PyTorch 2.16.0+cpu from `../DiffCore/.venv`. BLAS and OpenMP thread pools were set
to one thread.

The audit started from `git archive HEAD` unpacked into `/tmp/dc-audit`. Each run changed
one source file, executed the command below from the archive, and restored the file.
A `diff -u` against a second extraction verified each restoration before the next mutant.
A final recursive diff verified the full archive. Reference and slow tests were eligible.

```sh
PYTHONPATH=src python -m pytest -x -q -m "not network" -p no:cacheprovider
```

On pristine `HEAD`, pytest reported `4222 passed, 13 skipped, 1 deselected in 41.57s`.

**89 mutants run, 85 killed, 4 survived.**

| Scope | Run | Killed | Survived |
| --- | ---: | ---: | ---: |
| Requested mutations exercised | 60 | 60 | 0 |
| Additional mutations | 29 | 25 | 4 |
| Total | 89 | 85 | 4 |

The MNIST checksum-omission mutant was unrun. The pristine code passed the offline
checksum-rejection tests for cached IDX and NPZ files, a partial IDX pair, and corrupt
downloads. Pytest reported `5 passed in 0.15s` in the focused run.

## Results

`KILLED` records the first failing test emitted by pytest. `SURVIVED` means the run reached
the same pass, skip and deselection counts as the baseline. The first 60 rows cover the
requested mutations exercised. The additional rows include separate checks for backward
rules that the initial list did not exercise.

| Mutant | File:function | Result | First failing test |
| --- | --- | --- | --- |
| Unbroadcast skips the leading-axis sum | `src/diffcore/_broadcast.py:unbroadcast` | KILLED | `tests/blind/round2/test_models.py::test_full_model_matches_torch[cnn]` |
| Unbroadcast skips the singleton-axis keepdims sum | `src/diffcore/_broadcast.py:unbroadcast` | KILLED | `tests/blind/round2/test_normalization.py::test_layer_norm_matches_torch[float32-affine-one-axis]` |
| Add backward drops unbroadcast | `src/diffcore/ops/elementwise.py:Add.backward` | KILLED | `tests/blind/round2/test_models.py::test_full_model_matches_torch[cnn]` |
| Sub backward drops unbroadcast | `src/diffcore/ops/elementwise.py:Sub.backward` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| Mul backward drops unbroadcast | `src/diffcore/ops/elementwise.py:Mul.backward` | KILLED | `tests/blind/round2/test_models.py::test_full_model_matches_torch[eval-mlp]` |
| Div backward drops unbroadcast | `src/diffcore/ops/elementwise.py:Div.backward` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| Div backward flips the denominator gradient sign | `src/diffcore/ops/elementwise.py:Div.backward` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| Pow exponent gradient omits log(base) | `src/diffcore/ops/elementwise.py:Pow.backward` | KILLED | `tests/blind/test_broadcasting.py::test_compatible_shapes[pow]` |
| Matmul omits the transpose of the right operand in backward | `src/diffcore/ops/linalg.py:MatMul.backward` | KILLED | `tests/blind/round2/test_models.py::test_full_model_matches_torch[cnn]` |
| Matmul backward skips unbroadcasting the batch dimensions | `src/diffcore/ops/linalg.py:MatMul.backward` | KILLED | `tests/blind/test_broadcasting.py::test_compatible_shapes[matmul]` |
| Dot backward pairs each gradient with the same operand | `src/diffcore/ops/linalg.py:Dot.backward` | KILLED | `tests/blind/test_shapes_and_indexing.py::test_matmul_and_dot[float64-dot-a_shape5-b_shape5]` |
| Mean backward divides by the total input size | `src/diffcore/ops/reduce.py:Mean.forward` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| Sum/mean backward prepends reduced axes when keepdims=False | `src/diffcore/ops/reduce.py:_expand` | KILLED | `tests/blind/test_losses.py::test_classification_losses[float64-ce-probability-none-function]` |
| Max/min reduction gives every tied extremum the full gradient | `src/diffcore/ops/reduce.py:_Extremum.backward` | KILLED | `tests/blind/test_reductions.py::test_reductions[float64-None-False-max]` |
| Var uses biased variance when correction=1 | `src/diffcore/ops/reduce.py:Var.forward` | KILLED | `tests/blind/test_reductions.py::test_reductions[float64-None-False-var]` |
| Advanced indexing assigns gradients instead of accumulating repeats | `src/diffcore/ops/index.py:Index.backward` | KILLED | `tests/blind/test_shapes_and_indexing.py::test_getitem_scatter_add[float64-repeated-rows]` |
| Cat backward moves split offsets one element forward | `src/diffcore/ops/shape.py:Cat.backward` | KILLED | `tests/blind/test_shapes_and_indexing.py::test_join_ops[float64-cat]` |
| Split advances the next slice start by one extra element | `src/diffcore/ops/shape.py:split` | KILLED | `tests/blind/test_shapes_and_indexing.py::test_split_routes_each_chunk_to_its_slice[float64-split-size]` |
| ReLU uses gradient 1 at zero | `src/diffcore/ops/activation.py:ReLU` | KILLED | `tests/blind/test_elementwise.py::test_unary_ops[float64-relu]` |
| Abs uses gradient 1 at zero | `src/diffcore/ops/elementwise.py:Abs.backward` | KILLED | `tests/blind/test_elementwise.py::test_unary_ops[float64-abs]` |
| Leaky ReLU uses gradient 1 at zero instead of the negative slope | `src/diffcore/ops/activation.py:LeakyReLU.backward` | KILLED | `tests/blind/test_elementwise.py::test_zero_subgradient[leaky_relu]` |
| Scalar clip passes the full gradient at both bounds | `src/diffcore/ops/elementwise.py:Clip.backward` | KILLED | `tests/blind/test_elementwise.py::test_clip_zero_at_scalar_boundaries[float64-bounds0-clip]` |
| Softmax backward uses the elementwise derivative | `src/diffcore/ops/activation.py:Softmax.backward` | KILLED | `tests/blind/test_elementwise.py::test_softmax_extreme_logits[float64-0-softmax]` |
| LogSoftmax backward omits the sum of the upstream gradient | `src/diffcore/ops/activation.py:LogSoftmax.backward` | KILLED | `tests/blind/test_elementwise.py::test_softmax_extreme_logits[float64-0-log_softmax]` |
| LogSumExp uses direct exponentiation without shifting | `src/diffcore/ops/reduce.py:LogSumExp.forward` | KILLED | `tests/blind/test_reductions.py::test_logsumexp_extreme_and_infinite_rows[float64]` |
| Sigmoid uses the naive formula for all inputs | `src/diffcore/ops/activation.py:Sigmoid.forward` | KILLED | `tests/unit/test_stability.py::test_sigmoid_tanh_big_inputs` |
| BCE-with-logits evaluates softplus naively | `src/diffcore/functional.py:BinaryCrossEntropyWithLogits.forward` | KILLED | `tests/blind/test_losses.py::test_bce_with_logits[float64-unweighted-none-function]` |
| Unweighted index-target cross-entropy mean omits division by N | `src/diffcore/functional.py:cross_entropy` | KILLED | `tests/blind/round2/test_models.py::test_full_model_matches_torch[cnn]` |
| Engine overwrites a pending gradient when paths merge | `src/diffcore/autograd.py:backward` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| Engine visits shared nodes once per incoming path | `src/diffcore/autograd.py:_topological_order / backward` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| Engine reverses DFS discovery order instead of using topological order | `src/diffcore/autograd.py:_topological_order` | KILLED | `tests/blind/round2/test_conv.py::test_conv2d_matches_torch[float32-bias-odd-valid-functional]` |
| Engine marks nodes freed but keeps their saved arrays | `src/diffcore/autograd.py:Context.free` | KILLED | `tests/blind/test_autograd.py::test_shared_subgraph_calls_backward_once` |
| Engine ignores retain_grad on non-leaves | `src/diffcore/autograd.py:backward` | KILLED | `tests/blind/test_autograd.py::test_shared_subgraph_calls_backward_once` |
| Engine records gradients inside no_grad | `src/diffcore/autograd.py:Function.apply` | KILLED | `tests/blind/test_autograd.py::test_no_grad_restores_nested_mode` |
| Engine overwrites leaf gradients across backward calls | `src/diffcore/autograd.py:backward` | KILLED | `tests/blind/test_autograd.py::test_retain_graph_and_accumulate` |
| SGD's first momentum buffer is zero instead of the gradient | `src/diffcore/optim/sgd.py:SGD.step` | KILLED | `tests/blind/test_optimizers.py::test_twenty_step_trajectory[float64-momentum]` |
| Nesterov uses only the momentum buffer | `src/diffcore/optim/sgd.py:SGD.step` | KILLED | `tests/blind/test_optimizers.py::test_twenty_step_trajectory[float64-nesterov-decay]` |
| SGD reverses the weight-decay sign | `src/diffcore/optim/sgd.py:SGD.step` | KILLED | `tests/blind/test_optimizers.py::test_twenty_step_trajectory[float64-dampening-decay]` |
| Adam omits both bias corrections | `src/diffcore/optim/adam.py:_adam_step` | KILLED | `tests/blind/test_optimizers.py::test_twenty_step_trajectory[float64-adam]` |
| Adam puts epsilon inside the square root | `src/diffcore/optim/adam.py:_adam_step` | KILLED | `tests/blind/test_optimizers.py::test_twenty_step_trajectory[float64-adam]` |
| AdamW applies weight decay as L2 to the gradient | `src/diffcore/optim/adam.py:AdamW.step` | KILLED | `tests/blind/test_optimizers.py::test_twenty_step_trajectory[float64-adamw]` |
| CosineAnnealingLR uses epoch + 1 | `src/diffcore/optim/lr_scheduler.py:CosineAnnealingLR._lr_at` | KILLED | `tests/blind/test_schedulers.py::test_schedule_and_resume[CosineAnnealingLR]` |
| StepLR uses epoch + 1 | `src/diffcore/optim/lr_scheduler.py:StepLR._lr_at` | KILLED | `tests/blind/test_schedulers.py::test_schedule_and_resume[StepLR]` |
| Conv2d col2im shifts the row offset forward by one | `src/diffcore/ops/conv.py:_col2im` | KILLED | `tests/blind/round2/test_conv.py::test_conv2d_matches_torch[float32-bias-odd-valid-functional]` |
| Conv2d backward ignores the supplied stride | `src/diffcore/ops/conv.py:Conv2d.backward` | KILLED | `tests/blind/round2/test_conv.py::test_conv2d_matches_torch[float32-bias-even-padded-downsample-functional]` |
| Conv2d bias gradient sums channels instead of the batch axis | `src/diffcore/ops/conv.py:Conv2d.backward` | KILLED | `tests/blind/round2/test_conv.py::test_conv2d_matches_torch[float32-bias-odd-valid-functional]` |
| MaxPool2d sends the full gradient to every tied max | `src/diffcore/ops/conv.py:MaxPool2d` | KILLED | `tests/blind/round2/test_pooling.py::test_max_pooling_sends_each_window_gradient_to_one_argmax[float32-functional]` |
| AvgPool2d backward uses the height squared as the divisor | `src/diffcore/ops/conv.py:AvgPool2d.backward` | KILLED | `tests/blind/round2/test_pooling.py::test_pooling_matches_torch[float32-default-stride-avg-functional]` |
| BatchNorm1d normalizes with the unbiased batch variance | `src/diffcore/functional.py:batch_norm` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| BatchNorm1d updates running variance with biased batch variance | `src/diffcore/functional.py:batch_norm` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| BatchNorm1d reverses momentum for both running statistics | `src/diffcore/functional.py:batch_norm` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| LayerNorm normalizes leading axes instead of trailing axes | `src/diffcore/functional.py:layer_norm` | KILLED | `tests/blind/round2/test_normalization.py::test_layer_norm_matches_torch[float32-affine-one-axis]` |
| Dropout training uses an unscaled mask | `src/diffcore/functional.py:dropout` | KILLED | `tests/reference/test_functional_reference.py::test_dropout_matches_torch_formula[float64-0.25]` |
| Dropout still applies its mask in eval mode | `src/diffcore/functional.py:dropout` | KILLED | `tests/blind/round2/test_models.py::test_full_model_matches_torch[eval-mlp]` |
| Module.parameters yields duplicates for shared parameters | `src/diffcore/nn/module.py:Module.parameters` | KILLED | `tests/blind/test_modules.py::test_parameter_buffer_discovery_and_state_copies` |
| Module.state_dict omits buffers | `src/diffcore/nn/module.py:Module.state_dict` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| Checkpoint reader enables pickle | `src/diffcore/serialization.py:_read` | KILLED | `tests/unit/test_serialization.py::test_garbage_bytes` |
| Checkpoint reader skips the metadata dtype check | `src/diffcore/serialization.py:_read` | KILLED | `tests/blind/test_serialization.py::test_load_rejects_invalid_metadata_or_payload[missing-library-version]` |
| DataLoader reuses its first shuffled permutation | `src/diffcore/data/dataloader.py:DataLoader._order` | KILLED | `tests/blind/test_data.py::test_loader_seed_reproduces_each_epoch_and_preserves_pairing` |
| DataLoader ignores drop_last | `src/diffcore/data/dataloader.py:DataLoader.__len__` | KILLED | `tests/blind/test_data.py::test_unshuffled_batches_match_torch[smaller-than-batch-drop-tail]` |
| MNIST skips checksum verification | `src/diffcore/data/mnist.py:_verify` | UNRUN | — |
| Neg backward drops the negative sign | `src/diffcore/ops/elementwise.py:Neg.backward` | KILLED | `tests/blind/test_elementwise.py::test_unary_ops[float64-neg]` |
| Exp backward ignores the upstream gradient | `src/diffcore/ops/elementwise.py:Exp.backward` | KILLED | `tests/blind/test_elementwise.py::test_unary_ops[float64-exp]` |
| Log backward uses the reciprocal of the output instead of the input | `src/diffcore/ops/elementwise.py:Log.backward` | KILLED | `tests/blind/test_elementwise.py::test_unary_ops[float64-log]` |
| Sqrt backward omits the factor of two | `src/diffcore/ops/elementwise.py:Sqrt.backward` | KILLED | `tests/blind/round2/test_normalization.py::test_batch_norm_training_running_stats_and_eval` |
| Tensor clip gives the input the whole gradient at a tie | `src/diffcore/ops/elementwise.py:ClipTensor.backward` | KILLED | `tests/reference/test_ops_elementwise_reference.py::test_clip_tensor_bounds_full_grid_matches_torch[float64]` |
| Maximum backward routes gradients to the smaller operands | `src/diffcore/ops/elementwise.py:Maximum.backward` | KILLED | `tests/blind/test_broadcasting.py::test_compatible_shapes[maximum]` |
| Minimum backward routes gradients to the larger operands | `src/diffcore/ops/elementwise.py:Minimum.backward` | KILLED | `tests/blind/test_broadcasting.py::test_compatible_shapes[minimum]` |
| Where backward sends each branch the other's gradient | `src/diffcore/ops/elementwise.py:Where.backward` | KILLED | `tests/blind/test_broadcasting.py::test_compatible_shapes[where]` |
| Std backward drops the zero-gradient rule for constant slices | `src/diffcore/ops/reduce.py:Std.backward` | KILLED | `tests/reference/test_ops_reduce_reference.py::test_std_of_constant_slice_has_zero_gradient[float64]` |
| LogSumExp backward omits the upstream gradient | `src/diffcore/ops/reduce.py:LogSumExp.backward` | KILLED | `tests/blind/test_reductions.py::test_reductions[float64-None-False-logsumexp]` |
| Reshape backward flattens the gradient in column-major order | `src/diffcore/ops/shape.py:Reshape.backward` | KILLED | `tests/blind/round2/test_models.py::test_full_model_matches_torch[cnn]` |
| Transpose backward reuses the forward permutation | `src/diffcore/ops/shape.py:Transpose.backward` | KILLED | `tests/blind/test_shapes_and_indexing.py::test_shape_ops[float64-transpose]` |
| BroadcastTo backward averages gradients along expanded axes | `src/diffcore/ops/shape.py:BroadcastTo.backward` | KILLED | `tests/blind/test_shapes_and_indexing.py::test_shape_ops[float64-expand]` |
| Stack backward splits the gradient along axis zero | `src/diffcore/ops/shape.py:Stack.backward` | KILLED | `tests/blind/test_shapes_and_indexing.py::test_join_ops[float64-stack]` |
| Clone backward loses the gradient connection to the source | `src/diffcore/ops/shape.py:Clone.backward` | KILLED | `tests/blind/test_autograd.py::test_detach_aliases_and_clone_backpropagates` |
| Sigmoid backward omits the (1 - sigmoid) factor | `src/diffcore/ops/activation.py:Sigmoid.backward` | KILLED | `tests/blind/test_elementwise.py::test_unary_ops[float64-sigmoid]` |
| Tanh backward forgets to square its saved output | `src/diffcore/ops/activation.py:Tanh.backward` | KILLED | `tests/blind/test_elementwise.py::test_unary_ops[float64-tanh]` |
| BCE probability backward drops the target gradient | `src/diffcore/functional.py:BinaryCrossEntropy.backward` | KILLED | `tests/gradcheck/test_functional_gradcheck.py::test_binary_cross_entropy[mean]` |
| Weighted BCE-with-logits omits pos_weight from the target gradient | `src/diffcore/functional.py:BinaryCrossEntropyWithLogits.backward` | KILLED | `tests/gradcheck/test_functional_gradcheck.py::test_binary_cross_entropy_with_logits[(3,)-mean]` |
| Fused cross-entropy backward ignores class weights | `src/diffcore/functional.py:CrossEntropy.backward` | KILLED | `tests/gradcheck/test_functional_gradcheck.py::test_cross_entropy_index_targets[True-mean]` |
| NLL backward ignores class weights | `src/diffcore/functional.py:NLLLoss.backward` | KILLED | `tests/blind/test_losses.py::test_classification_losses[float64-nll-weighted-none-function]` |
| Fit averages batch losses equally even when the last batch is smaller | `src/diffcore/training.py:fit` | KILLED | `tests/unit/test_training.py::test_epoch_loss_is_sample_weighted_mean` |
| Evaluate averages batch losses equally even when the last batch is smaller | `src/diffcore/training.py:evaluate` | SURVIVED | — |
| Evaluate skips restoring training mode when the loss raises | `src/diffcore/training.py:evaluate` | SURVIVED | — |
| Module.load_state_dict silently casts same-shaped arrays | `src/diffcore/nn/module.py:Module.load_state_dict` | KILLED | `tests/blind/test_serialization.py::test_strict_state_load_reports_all_mismatches` |
| Scheduler state directly aliases the internal learning-rate lists | `src/diffcore/optim/lr_scheduler.py:LRScheduler.state_dict` | KILLED | `tests/unit/test_lr_scheduler.py::test_state_dict_round_trip` |
| MNIST validation takes the first 5,000 rows instead of the last | `src/diffcore/data/mnist.py:load_mnist` | KILLED | `tests/unit/test_mnist.py::test_splits_shapes_dtypes_and_order` |
| Scalar LogSoftmax backward passes the upstream gradient through | `src/diffcore/ops/activation.py:LogSoftmax.backward` | SURVIVED | — |
| MaxPool2d backward treats a 1x1 window as unit stride | `src/diffcore/ops/conv.py:MaxPool2d.backward` | SURVIVED | — |

## Tests for surviving mutants

The focused checks described below passed on the pristine archive and failed with their
respective mutants. The original suite determined the totals above.

### Evaluate averages batch losses equally even when the last batch is smaller

Evaluate an identity model with MSE on predictions `[0, 0, 3]` and zero targets using a batch size of 2. The batch losses are 0 and 9, and the test should assert that the returned loss is 3. An equal average of the two batch losses returns 4.5 because it gives the single-example tail batch the same weight as the first two examples.

### Evaluate skips restoring training mode when the loss raises

Start a model and a nested layer in training mode. Call `evaluate` with a loss that confirms both layers are in eval mode and grad recording is disabled, then raises a distinctive exception. Assert that the same exception propagates and that both layers return to training mode with grad recording restored. The mutant propagates the exception while leaving the layers in eval mode.

### Scalar LogSoftmax backward passes the upstream gradient through

Evaluate `log_softmax` on a finite float64 scalar that requires gradients. Assert the output is a scalar zero, then call backward with scalar upstream gradient 3 and assert the input gradient is zero. The one-element normalization always gives log-probability zero, so the mutant's input gradient of 3 fails the test.

### MaxPool2d backward treats a 1x1 window as unit stride

Feed a 3×3 NCHW input through max pooling with a 1×1 kernel and stride 2. Supply distinct upstream values 1, 2, 3 and 4 on the 2×2 output. Assert that the four input corners receive those values in row-major order and every other input gradient is zero. The mutant puts the four values into a contiguous 2×2 block.

## Checkpoint metadata gap on pristine HEAD

Removing only `diffcore_version` from a checkpoint written by `dc.save` still allowed
`dc.load` to read it on pristine `HEAD`. The blind test named `missing-library-version`
also writes dtype names such as `float64`, while the loader expects dtype strings such
as `<f8`. The fixture's dtype mismatch caused pristine `HEAD` to reject the checkpoint
before the test could distinguish whether the version field was required.

The dtype mutation remains killed. The focused unit test
`tests/unit/test_serialization.py::test_metadata_dtype_or_shape_disagrees` also failed
with that mutant. A version-field regression test can start from `dc.save` output and
remove only `diffcore_version`, as the focused probe did.

## Run evidence

The raw pytest logs, mutation diffs, and machine-readable result rows are in
`/tmp/dc-audit-artifacts` for this run. The table and totals were generated from
`results.jsonl` in that directory.

## 5M follow-up

Added on 2026-12-23 on `integrate/step5`, on top of `41f95ff`. The sections above are unchanged
and describe the original run. The four survivors were re-created from the audit's own patches, and the
checksum mutant makes `_verify` return at once. Each one ran in a scratch copy with the audit's
command (`pytest -x -q -m "not network"`, one BLAS thread) against the updated tests.

| Mutant | Original result | Now | First failing test |
| --- | --- | --- | --- |
| Evaluate averages batch losses equally even when the last batch is smaller | SURVIVED | KILLED | `tests/unit/test_training.py::test_evaluate_loss_is_sample_weighted_mean` (new) |
| Evaluate skips restoring training mode when the loss raises | SURVIVED | KILLED | `tests/unit/test_training.py::test_evaluate_restores_modes_when_the_loss_raises` (new) |
| Scalar LogSoftmax backward passes the upstream gradient through | SURVIVED | KILLED | `tests/unit/test_ops_conventions.py::test_log_softmax_of_a_scalar_is_zero_with_zero_gradient` (new) |
| MaxPool2d backward treats a 1x1 window as unit stride | SURVIVED | KILLED | `tests/unit/test_conv.py::test_max_pool2d_1x1_kernel_with_stride_routes_gradient_to_strided_positions` (new) |
| MNIST skips checksum verification | UNRUN | KILLED | `tests/blind/round2/test_mnist.py::test_load_mnist_rejects_valid_idx_with_unpinned_checksum` (existing) |

The checksum mutant needed no new test. It also fails three cases of `tests/unit/test_mnist.py`:
both of `test_corrupt_cached_file_is_rejected`, and
`test_corrupt_cached_half_of_an_idx_pair_is_rejected`.

**Updated totals: 90 mutants run, 90 killed, 0 survived, 0 unrun.**

| Scope | Run | Killed | Survived |
| --- | ---: | ---: | ---: |
| Requested mutations | 61 | 61 | 0 |
| Additional mutations | 29 | 29 | 0 |
| Total | 90 | 90 | 0 |

Of the 85 original kills, only the two in `serialization.py` were run again, because that file and its
blind fixture changed (next section). The other 83 are carried over from the original run.

### Checkpoint metadata gap closed

`dc.load` now requires `diffcore_version` (D80).
`tests/unit/test_serialization.py::test_diffcore_version_is_required` removes only that field from
`dc.save` output. The blind fixture now writes dtype strings such as `<f8`, so
`[missing-library-version]` fails only because the version is missing. Both tests fail against the loader
of `41f95ff`.

That fixture bug was also what first killed "Checkpoint reader skips the metadata dtype check" in the
original table. The mutant is still killed, now by
`tests/blind/test_serialization.py::test_load_rejects_invalid_metadata_or_payload[dtype-mismatch]`.
"Checkpoint reader enables pickle" is still killed as well, first by the `[object-array]` case of the same
test.

### Evidence

Raw rows are in `docs/results/mutation/followup_5M.jsonl`, in the format of `results.jsonl`. Its
`BASELINE` row is the same command on the unmutated code.
