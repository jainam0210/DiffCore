"""Finite-difference gradcheck for sqrt, abs, clip/clamp, maximum, minimum and where, with every
broadcasting case they support (D10, D12, D27). Inputs stay away from kinks and ties."""

import numpy as np
import pytest

import diffcore as dc
from diffcore.testing import gradcheck

RNG = np.random.default_rng(4)


def away(shape: tuple[int, ...], low: float = 0.1, high: float = 2.0) -> dc.Tensor:
    """|x| in [low, high] with random signs."""
    mag = RNG.uniform(low, high, shape)
    sign = RNG.choice([-1.0, 1.0], shape)
    return dc.tensor(mag * sign, dtype=dc.float64, requires_grad=True)


def positive(shape: tuple[int, ...]) -> dc.Tensor:
    return dc.tensor(RNG.uniform(0.2, 3.0, shape), dtype=dc.float64, requires_grad=True)


def test_sqrt() -> None:
    assert gradcheck(dc.sqrt, [positive((3, 4))])
    assert gradcheck(lambda a: a.sqrt(), [positive((5,))])
    assert gradcheck(dc.sqrt, [positive(())])


def test_abs() -> None:
    assert gradcheck(dc.abs, [away((3, 4))])
    assert gradcheck(lambda a: a.abs(), [away((5,))])


def clip_input() -> dc.Tensor:
    """Values at least 0.05 away from the bounds -0.5 and 0.7 used below."""
    v = np.array([-1.3, -0.8, -0.45, -0.2, 0.0, 0.3, 0.65, 0.75, 1.1, 2.0, -0.55, 0.5])
    return dc.tensor(v.reshape(3, 4), dtype=dc.float64, requires_grad=True)


@pytest.mark.parametrize(("lo", "hi"), [(-0.5, 0.7), (-0.5, None), (None, 0.7)])
def test_clip_and_clamp(lo: float | None, hi: float | None) -> None:
    x = clip_input()
    np.testing.assert_array_equal(dc.clip(x, lo, hi).data, np.clip(x.data, lo, hi))
    assert gradcheck(lambda a: dc.clip(a, lo, hi), [x])
    assert gradcheck(lambda a: a.clamp(lo, hi), [x])
    assert gradcheck(lambda a: dc.clamp(a, min=lo, max=hi), [x])
    assert gradcheck(lambda a: a.clip(min=lo, max=hi), [x])


@pytest.mark.parametrize(
    ("lo_shape", "hi_shape"),
    [((3, 4), (3, 4)), ((4,), (3, 1)), ((), ()), ((1, 4), None), (None, (3, 1))],
    ids=str,
)
def test_clip_tensor_bounds(lo_shape, hi_shape) -> None:  # type: ignore[no-untyped-def]
    """D57 tensor bounds (broadcast, one- and two-sided): x and every bound get gradients.
    clip_input() keeps x at least 0.05 away from the bounds -0.5 and 0.7, i.e. off the kinks."""
    x = clip_input()
    lo = None if lo_shape is None else dc.full(lo_shape, -0.5, dtype=dc.float64, requires_grad=True)
    hi = None if hi_shape is None else dc.full(hi_shape, 0.7, dtype=dc.float64, requires_grad=True)
    bounds = [b for b in (lo, hi) if b is not None]

    def fn(a: dc.Tensor, *bs: dc.Tensor) -> dc.Tensor:
        it = iter(bs)
        return dc.clip(a, None if lo is None else next(it), None if hi is None else next(it))

    np.testing.assert_array_equal(
        fn(x, *bounds).data,
        np.clip(x.data, None if lo is None else -0.5, None if hi is None else 0.7),
    )
    assert gradcheck(fn, [x, *bounds])


# Broadcasting cases (D10, SPEC 3.1): same shape, scalar-to-tensor, vector-to-matrix,
# singleton dims, multiple singleton dims, new leading dims.
SHAPES = [
    ((3, 4), (3, 4)),
    ((), (3, 4)),
    ((4,), (3, 4)),
    ((3, 1), (3, 4)),
    ((1, 3, 1), (2, 3, 4)),
    ((2, 1, 4), (1, 3, 1)),
    ((4,), (2, 3, 4)),
]


def separated(sa: tuple[int, ...], sb: tuple[int, ...]) -> tuple[dc.Tensor, dc.Tensor]:
    """Two tensors whose broadcast values never come within 0.1 of each other (no ties)."""
    a = dc.tensor(RNG.choice(np.arange(-2.0, 2.01, 0.4), sa), dtype=dc.float64, requires_grad=True)
    b = dc.tensor(RNG.choice(np.arange(-1.8, 2.01, 0.4), sb), dtype=dc.float64, requires_grad=True)
    return a, b


@pytest.mark.parametrize("shapes", SHAPES, ids=str)
@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_maximum_minimum_broadcasting(name: str, shapes: tuple) -> None:
    fn = getattr(dc, name)
    for sa, sb in (shapes, shapes[::-1]):
        a, b = separated(sa, sb)
        np.testing.assert_array_equal(fn(a, b).data, getattr(np, name)(a.data, b.data))
        assert gradcheck(fn, [a, b])
        assert gradcheck(lambda x, y: getattr(x, name)(y), [a, b])


@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_maximum_minimum_with_constants(name: str) -> None:
    fn = getattr(dc, name)
    x = away((3, 4))
    assert gradcheck(lambda a: fn(a, 0.05), [x])
    assert gradcheck(lambda a: fn(0.05, a), [x])
    assert gradcheck(lambda a: fn(a, np.full((4,), 0.05)), [x])


WHERE_SHAPES = [
    ((3, 4), (3, 4), (3, 4)),
    ((3, 4), (), (3, 4)),
    ((3, 4), (4,), ()),
    ((3, 1), (1, 4), (3, 4)),
    ((2, 1, 4), (3, 1), (1,)),
    ((4,), (2, 3, 4), (3, 1)),
]


@pytest.mark.parametrize("shapes", WHERE_SHAPES, ids=str)
def test_where_broadcasting(shapes: tuple) -> None:
    sc, sa, sb = shapes
    cond = dc.tensor(RNG.random(sc) > 0.5)
    a = dc.tensor(RNG.uniform(-2, 2, sa), dtype=dc.float64, requires_grad=True)
    b = dc.tensor(RNG.uniform(-2, 2, sb), dtype=dc.float64, requires_grad=True)
    np.testing.assert_array_equal(dc.where(cond, a, b).data, np.where(cond.data, a.data, b.data))
    assert gradcheck(lambda x, y: dc.where(cond, x, y), [a, b])
    assert gradcheck(lambda x, y: dc.where(cond.data, x, y), [a, b])  # ndarray condition


def test_where_with_constant_branch_and_comparison_condition() -> None:
    x = away((3, 4))
    assert gradcheck(lambda a: dc.where(a > 0, a, 0.0), [x])
    assert gradcheck(lambda a: dc.where(a > 0, 1.5, a * 2), [x])
