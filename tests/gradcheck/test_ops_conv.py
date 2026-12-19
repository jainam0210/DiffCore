"""Finite-difference gradcheck (float64, D27) for conv2d, max_pool2d and avg_pool2d (D17).

Grid: stride {1, 2} x padding {0, 1} x odd, even and rectangular spatial sizes, always with
batch 2 and several input and output channels, plus pair arguments, even and non-square kernels
and overlapping pooling windows. gradcheck builds the full Jacobian, so every input, weight and
bias element is checked against every output element."""

import itertools

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore.testing import gradcheck

RNG = np.random.default_rng(17)
STRIDES = [1, 2]
PADDINGS = [0, 1]
SIZES = [(5, 5), (6, 6), (5, 6)]  # odd, even, rectangular (odd x even)
GRID = list(itertools.product(STRIDES, PADDINGS, SIZES))


def t(shape: tuple[int, ...]) -> dc.Tensor:
    return dc.tensor(RNG.standard_normal(shape), dtype=dc.float64, requires_grad=True)


def distinct(shape: tuple[int, ...]) -> dc.Tensor:
    """Values at least 0.01 apart, so no max-pool window has a tie within +-eps (no kink)."""
    n = int(np.prod(shape))
    values = (RNG.permutation(n) - n / 2) * 0.01
    return dc.tensor(values.reshape(shape), dtype=dc.float64, requires_grad=True)


def ids(case: tuple) -> str:
    stride, padding, (h, w) = case
    return f"s{stride}-p{padding}-{h}x{w}"


# ------------------------------------------------------------------ conv2d
@pytest.mark.parametrize("case", GRID, ids=ids)
def test_conv2d_grid(case: tuple) -> None:
    stride, padding, (h, w) = case
    x, weight, bias = t((2, 2, h, w)), t((3, 2, 3, 3)), t((3,))
    assert gradcheck(lambda a, b, c: F.conv2d(a, b, c, stride, padding), [x, weight, bias])


@pytest.mark.parametrize(
    ("kernel", "stride", "padding", "size"),
    [
        ((2, 2), 1, 0, (5, 6)),  # even kernel
        ((3, 2), (2, 1), (1, 0), (6, 5)),  # non-square kernel, pair stride and padding
        ((1, 1), 2, 0, (5, 5)),  # 1x1 kernel
        ((2, 3), (1, 2), (0, 1), (4, 7)),
        ((3, 3), 3, 2, (5, 5)),  # stride larger than the overlap, padding 2
        ((5, 5), 1, 0, (5, 5)),  # kernel covers the whole input: 1x1 output
    ],
    ids=str,
)
def test_conv2d_kernel_shapes_and_pairs(kernel, stride, padding, size) -> None:
    x, weight, bias = t((2, 3, *size)), t((2, 3, *kernel)), t((2,))
    assert gradcheck(lambda a, b, c: F.conv2d(a, b, c, stride, padding), [x, weight, bias])


def test_conv2d_without_bias() -> None:
    x, weight = t((2, 2, 5, 6)), t((3, 2, 3, 3))
    assert gradcheck(lambda a, b: F.conv2d(a, b, None, 2, 1), [x, weight])


def test_conv2d_constant_weight_input_grad_only() -> None:
    x = t((2, 2, 5, 5))
    weight = dc.tensor(RNG.standard_normal((3, 2, 3, 3)), dtype=dc.float64)
    assert gradcheck(lambda a: F.conv2d(a, weight, None, 1, 1), [x])


def test_conv2d_inside_a_composite() -> None:
    """The conv output feeds further ops, so a non-trivial upstream gradient reaches it."""
    x, weight, bias = t((2, 1, 6, 6)), t((2, 1, 3, 3)), t((2,))
    assert gradcheck(
        lambda a, b, c: dc.tanh(F.conv2d(a, b, c, 1, 1)).sum(axis=(2, 3)), [x, weight, bias]
    )


# ------------------------------------------------------------------ pooling
POOL_GRID = [
    (k, s, p, size)
    for k, s, p, size in itertools.product([2, 3], STRIDES + [None], PADDINGS, SIZES)
    if p <= k // 2
]


def pool_ids(case: tuple) -> str:
    k, s, p, (h, w) = case
    return f"k{k}-s{s}-p{p}-{h}x{w}"


@pytest.mark.parametrize("case", POOL_GRID, ids=pool_ids)
def test_max_pool2d_grid(case: tuple) -> None:
    k, s, p, size = case
    x = distinct((2, 3, *size))
    assert gradcheck(lambda a: F.max_pool2d(a, k, s, p), [x])


@pytest.mark.parametrize("case", POOL_GRID, ids=pool_ids)
def test_avg_pool2d_grid(case: tuple) -> None:
    k, s, p, size = case
    x = t((2, 3, *size))
    assert gradcheck(lambda a: F.avg_pool2d(a, k, s, p), [x])


@pytest.mark.parametrize("pool", [F.max_pool2d, F.avg_pool2d], ids=["max", "avg"])
def test_pool_pair_arguments(pool) -> None:
    x = distinct((2, 2, 7, 6))
    assert gradcheck(lambda a: pool(a, (3, 2), (2, 1), (1, 1)), [x])


def test_max_pool2d_overlapping_windows_accumulate() -> None:
    """Stride 1 with a 3x3 kernel: one large value is the argmax of every window containing it,
    and its gradient is the sum of theirs."""
    x = distinct((2, 2, 5, 5))
    x.data[0, 0, 2, 2] = 10.0
    assert gradcheck(lambda a: F.max_pool2d(a, 3, 1, 1), [x])
    out = F.max_pool2d(x, 3, 1, 1)
    out.backward(np.ones(out.shape))
    assert x.grad[0, 0, 2, 2] == 9.0  # the windows at output rows 1..3 x cols 1..3
