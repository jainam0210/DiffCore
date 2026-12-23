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


@pytest.mark.parametrize(("lo", "hi"), [(-0.5, 0.7), (-0.5, None), (None, 0.7), (0.5, 0.5)])
def test_clip_at_exact_scalar_bounds_matches_torch(lo, hi, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    """D57: with scalar bounds torch 2.16 gives gradient 0 at x == min and x == max."""
    x = np.array([-0.5, 0.7, 0.0, 0.5, -0.6, 0.8, np.nan])
    compare(lambda a: dc.clip(a, lo, hi), lambda a: torch.clamp(a, lo, hi), [x], dtype)
    d = dc.tensor(x[:3].astype(dtype), requires_grad=True)
    dc.clip(d, -0.5, 0.7).sum().backward()
    np.testing.assert_array_equal(d.grad, [0.0, 0.0, 1.0])  # the D57 values themselves


_GRID = np.array(np.meshgrid(*[[0.0, 0.5, 1.0, np.nan]] * 3, indexing="ij")).reshape(3, -1)


def test_clip_tensor_bounds_full_grid_matches_torch(dtype: type, compare) -> None:
    """D57: two tensor bounds; x, min and max each range over {0, 0.5, 1, nan}, so the grid
    covers ties with either bound (0.5 split), min == max, min > max and nan anywhere."""
    compare(lambda a, lo, hi: dc.clip(a, lo, hi), torch.clamp, list(_GRID), dtype)
    compare(lambda a, lo: dc.clip(a, lo), lambda a, lo: torch.clamp(a, lo), list(_GRID[:2]), dtype)
    compare(lambda a, hi: a.clamp(max=hi), lambda a, hi: a.clamp(max=hi), list(_GRID[::2]), dtype)


@pytest.mark.parametrize(
    "shapes", [((3, 4), (4,), (3, 1)), ((), (2, 3), (3,)), ((2, 3), (), ())], ids=str
)
def test_clip_tensor_bounds_broadcasting(shapes, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    a, lo, hi = (np.round(u(s), 1) for s in shapes)  # rounding puts some values on the bounds
    lo = np.minimum(lo, -0.5)
    compare(lambda x, mn, mx: dc.clip(x, mn, mx), torch.clamp, [a, lo, hi], dtype)


def test_clip_mixed_scalar_and_tensor_bounds_raise_like_torch() -> None:
    with pytest.raises(TypeError):
        torch.clamp(torch.ones(2), torch.zeros(2), 1.0)
    with pytest.raises(TypeError, match="both"):
        dc.clip(dc.ones(2), dc.zeros(2), 1.0)
    with pytest.raises(TypeError, match="both"):
        dc.clip(dc.ones(2), 0.0, np.ones(2))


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


def test_division_gradient_at_extreme_denominators_matches_torch(dtype: type) -> None:
    """REVIEW R9: float32 b * b is 0 or inf here, although the gradient is representable. Purely
    relative comparison: an atol would hide the 1e-20 entries."""
    b = np.array([1e-25, 1e20, -1e25, 3e-30], dtype)
    a = np.array([1e-25, 1e20, 1e25, -3e-30], dtype)
    d, t = dc.tensor(b, requires_grad=True), torch.tensor(b, requires_grad=True)
    g = np.array([1.0, -2.0, 0.5, 1.5], dtype)
    (dc.tensor(a) / d).backward(g)
    (torch.tensor(a) / t).backward(torch.from_numpy(g))
    assert np.all(np.isfinite(d.grad)) and np.all(d.grad != 0)
    np.testing.assert_allclose(d.grad, t.grad.numpy(), rtol=1e-5 if dtype == np.float32 else 1e-10)


def test_power_with_a_float64_exponent_tensor_matches_torch() -> None:
    """REVIEW R10: float32 base, float64 exponent of shape (1,), float64 upstream gradient. (torch
    does not let a 0-d tensor promote, so the 0-d case is held to the same values.)"""
    a, g = np.array([1e-30], np.float32), np.array([1e-30])
    t = torch.tensor(a, requires_grad=True)
    (t ** torch.tensor([-1.0], dtype=torch.float64)).backward(torch.from_numpy(g))
    for shape in ((), (1,)):
        d = dc.tensor(a, requires_grad=True)
        (d ** dc.tensor(np.full(shape, -1.0))).backward(g)
        assert d.grad.dtype == np.float32
        np.testing.assert_allclose(d.grad, t.grad.numpy(), rtol=1e-5)
