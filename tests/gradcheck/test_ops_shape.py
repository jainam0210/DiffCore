"""Finite-difference gradcheck for the step-2 shape ops (D12, D27)."""

from collections.abc import Callable

import numpy as np
import pytest

import diffcore as dc
from diffcore.testing import gradcheck

RNG = np.random.default_rng(1)


def t(shape: tuple[int, ...]) -> dc.Tensor:
    return dc.tensor(RNG.uniform(-2.0, 2.0, shape), dtype=dc.float64, requires_grad=True)


# Each output is multiplied by a fixed random weight so that every output element carries a
# different gradient (a plain sum would hide a permuted backward).
def weighted(fn: Callable[..., dc.Tensor]) -> Callable[..., dc.Tensor]:
    def wrapped(*xs: dc.Tensor) -> dc.Tensor:
        out = fn(*xs)
        w = np.random.default_rng(7).uniform(0.5, 1.5, out.shape)
        return out * w

    return wrapped


@pytest.mark.parametrize(
    ("shape", "a1", "a2"), [((2, 3), 0, 1), ((2, 3, 4), 0, 2), ((2, 3, 4), -1, 1), ((3,), 0, 0)]
)
def test_swapaxes(shape: tuple[int, ...], a1: int, a2: int) -> None:
    x = t(shape)
    np.testing.assert_array_equal(dc.swapaxes(x, a1, a2).data, np.swapaxes(x.data, a1, a2))
    assert gradcheck(weighted(lambda a: dc.swapaxes(a, a1, a2)), [x])
    assert gradcheck(weighted(lambda a: a.swapaxes(a1, a2)), [x])


@pytest.mark.parametrize(
    ("shape", "start", "end", "expected"),
    [
        ((2, 3, 4), 0, -1, (24,)),
        ((2, 3, 4), 1, -1, (2, 12)),
        ((2, 3, 4), 0, 1, (6, 4)),
        ((2, 3, 4), 1, 1, (2, 3, 4)),
        ((2, 3, 4, 5), 1, 2, (2, 12, 5)),
        ((), 0, -1, (1,)),
    ],
)
def test_flatten(shape: tuple[int, ...], start: int, end: int, expected: tuple[int, ...]) -> None:
    x = t(shape)
    assert dc.flatten(x, start, end).shape == expected
    assert gradcheck(weighted(lambda a: dc.flatten(a, start, end)), [x])
    assert gradcheck(weighted(lambda a: a.flatten(start, end)), [x])


@pytest.mark.parametrize(
    ("shape", "axis", "expected"),
    [
        ((1, 3, 1), None, (3,)),
        ((1, 3, 1), 0, (3, 1)),
        ((1, 3, 1), -1, (1, 3)),
        ((1, 3, 1), (0, 2), (3,)),
        ((1, 3, 1), 1, (1, 3, 1)),  # size 3: no-op, as in torch
        ((1,), None, ()),
    ],
)
def test_squeeze(shape: tuple[int, ...], axis: object, expected: tuple[int, ...]) -> None:
    x = t(shape)
    assert dc.squeeze(x, axis).shape == expected
    assert gradcheck(weighted(lambda a: dc.squeeze(a, axis)), [x])
    assert gradcheck(weighted(lambda a: a.squeeze(axis)), [x])


@pytest.mark.parametrize(
    ("shape", "axis", "expected"),
    [((2, 3), 0, (1, 2, 3)), ((2, 3), 2, (2, 3, 1)), ((2, 3), -1, (2, 3, 1)), ((), 0, (1,))],
)
def test_unsqueeze(shape: tuple[int, ...], axis: int, expected: tuple[int, ...]) -> None:
    x = t(shape)
    assert dc.unsqueeze(x, axis).shape == expected
    assert gradcheck(weighted(lambda a: a.unsqueeze(axis)), [x])


# Broadcasting cases (D10): scalar to tensor, vector to matrix, singleton dims, new leading dims.
BROADCAST = [
    ((), (3, 4)),
    ((4,), (3, 4)),
    ((3, 1), (3, 4)),
    ((1, 3, 1), (2, 3, 4)),
    ((4,), (2, 3, 4)),
    ((2, 1, 4), (5, 2, 3, 4)),
    ((3, 4), (3, 4)),
]


@pytest.mark.parametrize(("shape", "target"), BROADCAST, ids=str)
def test_broadcast_to_and_expand(shape: tuple[int, ...], target: tuple[int, ...]) -> None:
    x = t(shape)
    np.testing.assert_array_equal(dc.broadcast_to(x, target).data, np.broadcast_to(x.data, target))
    assert gradcheck(weighted(lambda a: dc.broadcast_to(a, target)), [x])
    assert gradcheck(weighted(lambda a: a.expand(*target)), [x])
    assert gradcheck(weighted(lambda a: a.broadcast_to(target)), [x])


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_cat_and_concatenate(axis: int) -> None:
    shapes = {0: [(2, 3), (1, 3), (4, 3)], 1: [(2, 1), (2, 3), (2, 2)], -1: [(2, 2), (2, 3)]}
    xs = [t(s) for s in shapes[axis]]
    expected = np.concatenate([x.data for x in xs], axis=axis)
    np.testing.assert_array_equal(dc.cat(xs, axis).data, expected)
    assert gradcheck(weighted(lambda *a: dc.cat(list(a), axis=axis)), xs)
    assert gradcheck(weighted(lambda *a: dc.concatenate(a, axis=axis)), xs)


def test_cat_with_constant_and_repeated_input() -> None:
    x = t((2, 3))
    c = np.ones((1, 3))
    assert gradcheck(weighted(lambda a: dc.cat([a, c, a])), [x])


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -3])
def test_stack(axis: int) -> None:
    xs = [t((2, 3)) for _ in range(3)]
    np.testing.assert_array_equal(
        dc.stack(xs, axis).data, np.stack([x.data for x in xs], axis=axis)
    )
    assert gradcheck(weighted(lambda *a: dc.stack(list(a), axis=axis)), xs)


@pytest.mark.parametrize(
    ("sections", "axis"), [(2, 0), (3, 1), (1, -1), ([1, 3], 0), ([2, 0, 2], 1), (10, 0)]
)
def test_split(sections: int | list[int], axis: int) -> None:
    x = t((4, 4))
    chunks = dc.split(x, sections, axis)
    expected_sizes = (
        sections
        if isinstance(sections, list)
        else [min(sections, 4 - i) for i in range(0, 4, sections)]
    )
    assert [c.shape[axis] for c in chunks] == expected_sizes
    weights = [np.random.default_rng(i).uniform(0.5, 1.5, c.shape) for i, c in enumerate(chunks)]

    def fn(a: dc.Tensor) -> dc.Tensor:
        parts = a.split(sections, axis)
        return dc.cat([(p * w).flatten() for p, w in zip(parts, weights, strict=True)])

    assert gradcheck(fn, [x])
