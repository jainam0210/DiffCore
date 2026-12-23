"""max, min, var, std, logsumexp, argmax and argmin against PyTorch (D12, D14, D27, D34),
including ties, nan, constant slices and all -inf slices."""

import numpy as np
import pytest

import diffcore as dc
from diffcore.testing import FLOAT32_TOL, assert_close

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

RNG = np.random.default_rng(21)
AXES = [None, 0, 1, -1, (0, 2)]
# var/std gradients 2 (x - mean) g / (N - c) carry the mixed-sign sum behind the mean (D65); their
# values sum non-negative squares, and max/min/logsumexp do not cancel.
REDUCED = {name: (0,) for name in ("var", "var_biased", "std", "std_biased")}


def _dim(axis: object, ndim: int) -> object:
    return tuple(range(ndim)) if axis is None else axis


DC = {
    "max": lambda a, axis, k: dc.max(a, axis, k),
    "min": lambda a, axis, k: a.min(axis, k),
    "var": lambda a, axis, k: dc.var(a, axis, keepdims=k),
    "var_biased": lambda a, axis, k: a.var(axis, 0, k),
    "std": lambda a, axis, k: dc.std(a, axis, keepdims=k),
    "std_biased": lambda a, axis, k: a.std(axis, 0, k),
    "logsumexp": lambda a, axis, k: dc.logsumexp(a, axis, k),
}
TORCH = {
    "max": lambda a, axis, k: torch.amax(a, _dim(axis, a.ndim), k),
    "min": lambda a, axis, k: torch.amin(a, _dim(axis, a.ndim), k),
    "var": lambda a, axis, k: torch.var(a, axis, keepdim=k),
    "var_biased": lambda a, axis, k: torch.var(a, axis, correction=0, keepdim=k),
    "std": lambda a, axis, k: torch.std(a, axis, keepdim=k),
    "std_biased": lambda a, axis, k: torch.std(a, axis, correction=0, keepdim=k),
    "logsumexp": lambda a, axis, k: torch.logsumexp(a, _dim(axis, a.ndim), k),
}


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("axis", AXES, ids=lambda a: f"axis={a}")
@pytest.mark.parametrize("name", sorted(DC))
def test_reduction(name: str, axis: object, keepdims: bool, dtype: type, compare) -> None:
    x = RNG.uniform(-3.0, 3.0, (2, 3, 4))
    compare(
        lambda a: DC[name](a, axis, keepdims),
        lambda a: TORCH[name](a, axis, keepdims),
        [x],
        dtype,
        reduced=REDUCED.get(name, ()),
    )


TIES = np.array([[1.0, 3.0, 3.0, 0.0], [2.0, 2.0, 2.0, 2.0], [-1.0, 5.0, -1.0, 4.0]])


@pytest.mark.parametrize("axis", [None, 0, 1])
@pytest.mark.parametrize("name", ["max", "min"])
def test_ties_split_evenly(name: str, axis: object, dtype: type, compare) -> None:
    compare(
        lambda a: DC[name](a, axis, False), lambda a: TORCH[name](a, axis, False), [TIES], dtype
    )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("name", ["max", "min", "logsumexp", "var", "std"])
def test_nan_slice(name: str, dtype: type, compare) -> None:
    x = np.array([[1.0, np.nan, 3.0], [1.0, 2.0, 3.0]])
    compare(
        lambda a: DC[name](a, 1, False),
        lambda a: TORCH[name](a, 1, False),
        [x],
        dtype,
        reduced=REDUCED.get(name, ()),
    )


def test_std_of_constant_slice_has_zero_gradient(dtype: type, compare) -> None:
    x = np.array([[2.0, 2.0, 2.0], [1.0, 2.0, 4.0]])
    compare(lambda a: dc.std(a, 1), lambda a: torch.std(a, 1), [x], dtype, reduced=REDUCED["std"])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_var_with_too_few_elements(dtype: type, compare) -> None:
    """N - correction <= 0: inf/nan values and gradients, as in torch."""
    import warnings

    x = np.array([[1.5], [2.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compare(lambda a: dc.var(a, 1), lambda a: torch.var(a, 1), [x], dtype)
        compare(lambda a: dc.std(a, 1), lambda a: torch.std(a, 1), [x], dtype)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_logsumexp_infinite_slices(dtype: type, compare) -> None:
    x = np.array([[-np.inf, -np.inf, -np.inf], [-np.inf, 0.0, 1.0], [np.inf, 0.0, 1.0]])
    compare(lambda a: dc.logsumexp(a, 1), lambda a: torch.logsumexp(a, 1), [x], dtype)


def test_logsumexp_large_logits(dtype: type, compare) -> None:
    x = np.array([[1e4, 0.0, -1e4], [-1e4, -1e4, -1e4], [1e4, 1e4, 1e4]])
    if dtype == np.float64:
        compare(lambda a: dc.logsumexp(a, 1), lambda a: torch.logsumexp(a, 1), [x], dtype)
        return
    # D85, a deliberate difference: torch's float32 gradient exp(x - out) is off by 2e-5 relative
    # at this offset, because out has rounded part of log(3) away. The value is still compared
    # with torch float32, and the gradient with torch float64 at the float32 tolerance.
    a = dc.tensor(x.astype(dtype), requires_grad=True)
    t = torch.tensor(x, requires_grad=True)
    g = np.array([0.5, -1.25, 2.0])
    out = dc.logsumexp(a, 1)
    assert_close(out, torch.logsumexp(t.detach().float(), 1), **FLOAT32_TOL)
    out.backward(g)
    torch.logsumexp(t, 1).backward(torch.from_numpy(g))
    assert_close(a.grad, t.grad, **FLOAT32_TOL, check_dtype=False)


ARG_INPUTS = {
    "random": RNG.uniform(-1.0, 1.0, (3, 4)),
    "ties": TIES,
    "nan": np.array([[1.0, np.nan, 3.0, np.nan], [0.0, 0.0, -1.0, -1.0], [5.0, 4.0, 5.0, 4.0]]),
}


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("data", sorted(ARG_INPUTS))
@pytest.mark.parametrize("name", ["argmax", "argmin"])
def test_argmax_argmin(name: str, data: str, axis: object, keepdims: bool, dtype: type) -> None:
    x = ARG_INPUTS[data].astype(dtype)
    out = getattr(dc, name)(dc.tensor(x, requires_grad=True), axis, keepdims)
    expected = getattr(torch, name)(torch.from_numpy(x), dim=axis, keepdim=keepdims)
    assert out.dtype == np.int64 and not out.requires_grad and out.is_leaf
    np.testing.assert_array_equal(out.data, expected.numpy())
    assert out.shape == tuple(expected.shape)
