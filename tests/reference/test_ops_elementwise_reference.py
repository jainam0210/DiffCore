"""sqrt, abs, clip/clamp, maximum, minimum and where against PyTorch, including kinks, ties,
nan and broadcasting (D10, D12, D27)."""

import numpy as np
import pytest

import diffcore as dc

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

RNG = np.random.default_rng(31)


def u(shape: tuple[int, ...], low: float = -2.0, high: float = 2.0) -> np.ndarray:
    return RNG.uniform(low, high, shape)


def test_sqrt(dtype: type, compare) -> None:
    compare(dc.sqrt, torch.sqrt, [u((3, 4), 0.1, 4.0)], dtype)
    compare(lambda a: a.sqrt(), torch.sqrt, [u((5,), 1e-6, 1e-3)], dtype)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_sqrt_at_zero_and_negative(dtype: type, compare) -> None:
    """sqrt(0): value 0, gradient inf; sqrt(-1): nan value and gradient (reported, D12)."""
    compare(dc.sqrt, torch.sqrt, [np.array([0.0, 4.0, -1.0])], dtype)


def test_abs_including_zero(dtype: type, compare) -> None:
    x = np.concatenate([u((10,)), [0.0, -0.0, np.nan]])
    compare(dc.abs, torch.abs, [x], dtype)


CLIP_INPUT = np.array([-1.3, -0.49, -0.2, 0.0, 0.69, 0.9, np.nan, 2.0])


@pytest.mark.parametrize(("lo", "hi"), [(-0.5, 0.7), (-0.5, None), (None, 0.7), (0.7, -0.5)])
def test_clip_inside_outside_and_nan(lo, hi, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    compare(lambda a: dc.clip(a, lo, hi), lambda a: torch.clamp(a, lo, hi), [CLIP_INPUT], dtype)
    compare(lambda a: a.clamp(lo, hi), lambda a: a.clamp(lo, hi), [CLIP_INPUT], dtype)


def test_clip_at_exact_bounds_differs_from_torch(dtype: type) -> None:
    """D12 says the gradient is 1 on the closed interval [min, max]. torch 2.16 gives 0 at a
    scalar bound (open interval). This test pins both behaviours so that the discrepancy is
    visible; it is reported for a decision (docs/OPS.md, "Open questions")."""
    x = np.array([-0.5, 0.7, 0.0], dtype=dtype)
    d = dc.tensor(x, requires_grad=True)
    dc.clip(d, -0.5, 0.7).sum().backward()
    t = torch.tensor(x, requires_grad=True)
    torch.clamp(t, -0.5, 0.7).sum().backward()
    np.testing.assert_array_equal(d.grad, [1.0, 1.0, 1.0])  # D12 as written
    np.testing.assert_array_equal(t.grad.numpy(), [0.0, 0.0, 1.0])  # torch 2.16


SHAPES = [
    ((3, 4), (3, 4)),
    ((), (3, 4)),
    ((4,), (3, 4)),
    ((3, 1), (3, 4)),
    ((1, 3, 1), (2, 3, 4)),
    ((2, 1, 4), (1, 3, 1)),
    ((4,), (2, 3, 4)),
]


@pytest.mark.parametrize("shapes", SHAPES, ids=str)
@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_maximum_minimum_broadcasting(name: str, shapes, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    a, b = u(shapes[0]), u(shapes[1])
    compare(getattr(dc, name), getattr(torch, name), [a, b], dtype)
    compare(getattr(dc, name), getattr(torch, name), [b, a], dtype)


@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_maximum_minimum_ties_and_nan(name: str, dtype: type, compare) -> None:
    a = np.array([[1.0, 2.0, 3.0, np.nan], [0.0, -1.0, 5.0, 1.0]])
    b = np.array([[1.0, 1.0, 4.0, 2.0], [0.0, 1.0, np.nan, 1.0]])
    compare(getattr(dc, name), getattr(torch, name), [a, b], dtype)
    compare(getattr(dc, name), getattr(torch, name), [a, np.array([1.0, 2.0, 3.0, 1.0])], dtype)


WHERE_SHAPES = [
    ((3, 4), (3, 4), (3, 4)),
    ((3, 4), (), (3, 4)),
    ((3, 4), (4,), ()),
    ((3, 1), (1, 4), (3, 4)),
    ((2, 1, 4), (3, 1), (1,)),
]


@pytest.mark.parametrize("shapes", WHERE_SHAPES, ids=str)
def test_where_broadcasting(shapes, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    sc, sa, sb = shapes
    cond = RNG.random(sc) > 0.5
    compare(
        lambda a, b: dc.where(dc.tensor(cond), a, b),
        lambda a, b: torch.where(torch.from_numpy(cond), a, b),
        [u(sa), u(sb)],
        dtype,
    )
