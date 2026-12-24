# Hands-on test: issues and their status

Twelve issues found by using DiffCore by hand, and what became of each. **All 12 are fixed.** Two were rated major
usability problems (I9, I10), one was a major bug (I5), and the other nine were minor.

## How the test was run

Jainam used the library directly instead of through the test suite, and noted what was wrong or confusing, how serious
it was and what would be better. The notes cover three kinds of use:

- **Drawing a graph.** `dc.viz.render(z, ...)` for `z = x*y + x**2`, with and without options (I1 to I4).
- **Running the examples** `linear_regression`, `logistic_regression`, `xor`, `multiclass` and `init_demo`, then reading
  their logs, looking at the plots and checking the state of the repository afterwards (I5 to I8).
- **Making typical mistakes** and reading the error messages: incompatible matrix shapes, float class labels, `+=` on a
  tensor that requires grad, and PyTorch's `dim=` in place of `axis=` (I9 to I12).

The fixes were made on 2026-12-23 in two lanes, one for the library (merge `b6a2a55`) and one for the examples (merge
`90ed9b0`). D-numbers refer to [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md), which gives the reasons and the rejected
alternatives.

## Issues

| Id | Type | Severity | What was done | What happened | Status |
|---|---|---|---|---|---|
| I1 | usability | minor | `dc.viz.render(z, ...)` for `z = x*y + x**2` | Inputs are labelled only "input", so `x` and `y` cannot be told apart | **FIXED** (D73, `663defe`): `dc.tensor(..., name="x")` sets a name, and `render(..., names={"x": x})` names tensors for one drawing |
| I2 | usability | minor | The same graph | The `Pow` node does not show its exponent, so `x**2` and `x**3` look the same | **FIXED** (D74, `663defe`): scalar operands appear on the node, as in "Pow (^2)" |
| I3 | usability | minor | The same graph | The shape of a scalar is printed as "()", which reads as a typo | **FIXED** (D74, `663defe`): it is printed as "scalar" |
| I4 | usability | minor | `dc.viz.render(z, ...)` without options | Values are hidden by default | **FIXED** (D75, `663defe`): the values of small tensors are shown by default |
| I5 | bug | major | Ran `linear_regression`, `logistic_regression`, `xor`, `multiclass` and `init_demo` | Plots are written into the tracked folder `docs/images/`, so running any example changes the repository | **FIXED** (D76, `0e4ea8e`): plots go to `runs/<name>/<stamp>/`, and only `--docs` also copies them to `docs/images/` |
| I6 | usability | minor | Read the epoch logs of `logistic_regression` and `multiclass` | Accuracy is printed with varying precision: "1", "0.995", "0.683333" | **FIXED** (D72, `8e26b77`): metrics are printed with 4 decimals and losses with 4 significant digits |
| I7 | usability | minor | Looked at `xor_boundaries.png` and `multiclass_regions.png` | Tick labels overlap, the XOR colours are not explained, its left title "max \|p − 0.5\| = 3e-08" is cryptic, and the multiclass plot has no legend | **FIXED** (D76, `0e4ea8e`): fewer ticks, a colour bar "P(label 1)", legends, and titles that state the result, such as "p = 0.5 everywhere: no boundary learned" |
| I8 | numerics | minor | `examples/multiclass.py` and `multiclass_loss.png` | The validation loss levels off from about epoch 10 and has spikes at epochs 17 and 44, so choosing 50 epochs was a pick from noise | **FIXED** (D78, `0e4ea8e`): a cosine learning rate schedule, with the learning rate and the number of epochs chosen again by a sweep over 5 seeds on validation data |
| I9 | usability | major | `dc.randn(2,3) @ dc.randn(4,5)` | NumPy's internal error, "mismatch in its core dimension 0 ...", without the shapes | **FIXED** (D69, `9b61dc4`): "matmul: shapes (2, 3) and (4, 5) are incompatible: inner dimensions 3 and 4 differ". `dot` and `Linear` have similar messages; `conv2d` already named the mismatch |
| I10 | usability | major | `nn.CrossEntropyLoss()` with float class labels | "input shape (4, 3) and target shape (4,) must be equal", which points the wrong way | **FIXED** (D68, `9b61dc4`): the message names both valid forms, integer class indices and probabilities, with the shapes they need |
| I11 | usability | minor | `v += 1` on a tensor that requires grad | The message cites "(D13)", an internal decision number | **FIXED** (D71, `9b61dc4`): decision numbers were removed from the error messages |
| I12 | usability | minor | `F.softmax(x, dim=1)`, a PyTorch habit | "got an unexpected keyword argument 'dim'", with no hint | **FIXED** (D70, `9b61dc4`): "softmax() takes axis=, not dim= (DiffCore follows NumPy naming)". Accepting `dim=` as a second name was rejected |

The commit message of `0e4ea8e` calls its decisions D68 to D70. They were renumbered to D76 to D78 when the two lanes
were merged, because both lanes had started at the same number.

## Where the fixes are tested

- Error messages (I9 to I12): `tests/unit/test_shape_errors.py`, `tests/unit/test_functional_validation.py` and
  `tests/unit/test_error_messages.py`.
- Graph drawings (I1 to I4): `tests/unit/test_viz.py`.
- Printed precision (I6): `tests/unit/test_training.py`.
- Examples (I5): `tests/integration/test_examples.py` checks that running them leaves `git status` clean, in a temporary
  repository. The look of the plots (I7) was judged by eye.

What this test taught is in [Technical Q&A, lesson 7](TECHNICAL_QA.md#7-error-messages-that-misled-the-user).
