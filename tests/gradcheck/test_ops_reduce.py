"""Finite-difference gradcheck for max, min, var, std and logsumexp (D12, D14, D27), plus
Hypothesis-driven reduction axes."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import diffcore as dc
from diffcore.testing import gradcheck

RNG = np.random.default_rng(3)


def distinct(shape: tuple[int, ...]) -> dc.Tensor:
    """Values spaced at least 0.1 apart, so no ties sit within +-eps of each other."""
    n = int(np.prod(shape))
    values = RNG.permutation(np.arange(n) * 0.1 - n * 0.05 + RNG.uniform(0, 0.01, n))
    return dc.tensor(values.reshape(shape), dtype=dc.float64, requires_grad=True)


AXES = [None, 0, 1, 2, -1, (0, 2), (1, -1), ()]
OPS = {
    "max": lambda a, axis, k: dc.max(a, axis=axis, keepdims=k),
    "min": lambda a, axis, k: dc.min(a, axis=axis, keepdims=k),
    "max_method": lambda a, axis, k: a.max(axis, k),
    "min_method": lambda a, axis, k: a.min(axis, k),
    "var": lambda a, axis, k: dc.var(a, axis=axis, keepdims=k),
    "var_biased": lambda a, axis, k: a.var(axis, 0, k),
    "var_correction2": lambda a, axis, k: dc.var(a, axis, correction=2, keepdims=k),
    "std": lambda a, axis, k: dc.std(a, axis=axis, keepdims=k),
    "std_biased": lambda a, axis, k: a.std(axis, correction=0, keepdims=k),
    "logsumexp": lambda a, axis, k: dc.logsumexp(a, axis=axis, keepdims=k),
    "logsumexp_method": lambda a, axis, k: a.logsumexp(axis, k),
}
NUMPY = {
    "max": lambda x, axis, k: np.max(x, axis=axis, keepdims=k),
    "min": lambda x, axis, k: np.min(x, axis=axis, keepdims=k),
    "var": lambda x, axis, k: np.var(x, axis=axis, ddof=1, keepdims=k),
    "std": lambda x, axis, k: np.std(x, axis=axis, ddof=1, keepdims=k),
    "logsumexp": lambda x, axis, k: np.log(np.sum(np.exp(x), axis=axis, keepdims=k)),
    "var_biased": lambda x, axis, k: np.var(x, axis=axis, ddof=0, keepdims=k),
    "var_correction2": lambda x, axis, k: np.var(x, axis=axis, ddof=2, keepdims=k),
    "std_biased": lambda x, axis, k: np.std(x, axis=axis, ddof=0, keepdims=k),
}
NUMPY |= {f"{k}_method": NUMPY[k] for k in ("max", "min", "logsumexp")}


@pytest.mark.parametrize("axis", AXES, ids=lambda a: f"axis={a}")
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("name", sorted(OPS))
def test_reduction(name: str, axis: object, keepdims: bool) -> None:
    x = distinct((2, 3, 4))
    correction = {"var": 1, "std": 1, "var_correction2": 2}.get(name, 0)
    axes = range(3) if axis is None else np.atleast_1d(axis)
    n = int(np.prod([x.shape[a] for a in axes]))
    if name.startswith(("var", "std")) and n <= max(correction, 1):
        pytest.skip("N - correction <= 0 or a one-element std: covered in test_stability")
    fn = OPS[name]
    np.testing.assert_allclose(
        fn(x, axis, keepdims).data, NUMPY[name](x.data, axis, keepdims), rtol=1e-12
    )
    assert gradcheck(lambda a: fn(a, axis, keepdims), [x])


def test_reductions_of_0d_and_1d() -> None:
    assert gradcheck(dc.max, [distinct(())])
    assert gradcheck(lambda a: a.min(axis=0), [distinct((5,))])
    assert gradcheck(lambda a: a.logsumexp(), [distinct((5,))])
    assert gradcheck(lambda a: a.var(), [distinct((5,))])
    assert gradcheck(lambda a: a.std(0), [distinct((5,))])


def test_logsumexp_large_inputs_gradcheck() -> None:
    x = dc.tensor(
        [[1000.0, 1000.5, 999.0], [-1000.0, -999.0, -1001.0]], dtype=dc.float64, requires_grad=True
    )
    assert gradcheck(lambda a: dc.logsumexp(a, axis=1), [x])


@st.composite
def shape_and_axis(draw: st.DrawFn) -> tuple[tuple[int, ...], object]:
    shape = tuple(draw(st.lists(st.integers(1, 3), min_size=1, max_size=3)))
    axes = draw(st.lists(st.integers(-len(shape), len(shape) - 1), max_size=len(shape)))
    normalized = {a % len(shape) for a in axes}
    if len(normalized) != len(axes):
        axes = sorted(normalized)
    axis = draw(st.sampled_from([None, tuple(axes)] + ([axes[0]] if axes else [])))
    return shape, axis


@settings(max_examples=40, deadline=None)
@given(shape_and_axis(), st.booleans(), st.sampled_from(["max", "min", "logsumexp", "var"]))
def test_reduction_axes_hypothesis(case: tuple, keepdims: bool, name: str) -> None:
    shape, axis = case
    x = distinct(shape)
    out = OPS[name](x, axis, keepdims)
    if name == "var":
        reduced = x.data.size if axis is None else np.prod([shape[a] for a in np.atleast_1d(axis)])
        if reduced < 2:
            return  # N - correction <= 0
    np.testing.assert_allclose(out.data, NUMPY[name](x.data, axis, keepdims), rtol=1e-12)
    assert gradcheck(lambda a: OPS[name](a, axis, keepdims), [x])
