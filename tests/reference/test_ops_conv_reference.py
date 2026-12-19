"""conv2d, max_pool2d and avg_pool2d vs torch (D17, D27): forward values, input gradient and,
for conv2d, weight and bias gradients, in float64 and float32, plus max-pool tie, nan and -inf
conventions (D12)."""

import itertools

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore.testing import FLOAT32_TOL, assert_close

torch = pytest.importorskip("torch")
TF = torch.nn.functional

pytestmark = pytest.mark.reference

RNG = np.random.default_rng(31)
SIZES = [(5, 5), (6, 6), (7, 4)]


# ------------------------------------------------------------------ conv2d
@pytest.mark.parametrize(
    ("stride", "padding", "size", "kernel"),
    list(itertools.product([1, 2, (2, 1)], [0, 1, (0, 2)], SIZES, [(3, 3), (2, 3)])),
    ids=str,
)
def test_conv2d_matches_torch(compare, dtype, stride, padding, size, kernel) -> None:
    x = RNG.standard_normal((3, 2, *size))
    w = RNG.standard_normal((4, 2, *kernel))
    b = RNG.standard_normal(4)
    compare(
        lambda a, c, d: F.conv2d(a, c, d, stride, padding),
        lambda a, c, d: TF.conv2d(a, c, d, stride, padding),
        [x, w, b],
        dtype,
    )


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("padding", [0, 1])
def test_conv2d_without_bias_matches_torch(compare, dtype, stride, padding) -> None:
    x, w = RNG.standard_normal((2, 3, 6, 5)), RNG.standard_normal((2, 3, 3, 3))
    compare(
        lambda a, c: F.conv2d(a, c, None, stride, padding),
        lambda a, c: TF.conv2d(a, c, None, stride, padding),
        [x, w],
        dtype,
    )


def test_conv2d_mnist_shape_matches_torch(compare, dtype) -> None:
    """The shape used by the MNIST CNN: (N, 1, 28, 28) with 8 3x3 filters and padding 1."""
    x = RNG.uniform(0, 1, (4, 1, 28, 28))
    w, b = RNG.standard_normal((8, 1, 3, 3)) / 3, RNG.standard_normal(8) / 3
    if dtype is np.float64:
        compare(
            lambda a, c, d: F.conv2d(a, c, d, 1, 1),
            lambda a, c, d: TF.conv2d(a, c, d, 1, 1),
            [x, w, b],
            dtype,
        )
        return
    # float32: forward and input gradient at FLOAT32_TOL. The weight and bias gradients each sum
    # N*Ho*Wo = 3136 products of size ~50 into entries that can cancel to ~0.05, so float32
    # rounding alone leaves absolute errors around 1e-7 * (sum of |terms|) ~ 1e-4 in BOTH
    # frameworks (measured against float64: DiffCore 2.5e-5, torch 6e-5 at worst). For those two
    # gradients atol is therefore FLOAT32 rtol times the gradient's largest entry, not 1e-6.
    arrays = [a.astype(np.float32) for a in (x, w, b)]
    d_in = [dc.tensor(a, requires_grad=True) for a in arrays]
    t_in = [torch.tensor(a, requires_grad=True) for a in arrays]
    out, t_out = F.conv2d(*d_in, 1, 1), TF.conv2d(*t_in, 1, 1)
    assert_close(out, t_out, **FLOAT32_TOL)
    up = RNG.standard_normal(out.shape).astype(np.float32)
    out.backward(up)
    t_out.backward(torch.from_numpy(up))
    assert_close(d_in[0].grad, t_in[0].grad, **FLOAT32_TOL)
    for d, t in zip(d_in[1:], t_in[1:], strict=True):
        scale = float(t.grad.abs().max())
        assert_close(d.grad, t.grad, rtol=FLOAT32_TOL["rtol"], atol=FLOAT32_TOL["rtol"] * scale)


# ------------------------------------------------------------------ pooling
POOL_CASES = [
    (k, s, p, size)
    for k, s, p, size in itertools.product([2, 3, (2, 3)], [None, 1, 2, (1, 2)], [0, 1], SIZES)
    if p <= min(k if isinstance(k, tuple) else (k, k)) // 2
]


@pytest.mark.parametrize(("kernel", "stride", "padding", "size"), POOL_CASES, ids=str)
def test_max_pool2d_matches_torch(compare, dtype, kernel, stride, padding, size) -> None:
    x = RNG.standard_normal((2, 3, *size))
    compare(
        lambda a: F.max_pool2d(a, kernel, stride, padding),
        lambda a: TF.max_pool2d(a, kernel, stride, padding),
        [x],
        dtype,
    )


@pytest.mark.parametrize(("kernel", "stride", "padding", "size"), POOL_CASES, ids=str)
def test_avg_pool2d_matches_torch(compare, dtype, kernel, stride, padding, size) -> None:
    x = RNG.standard_normal((2, 3, *size))
    compare(
        lambda a: F.avg_pool2d(a, kernel, stride, padding),
        lambda a: TF.avg_pool2d(a, kernel, stride, padding),  # count_include_pad=True default
        [x],
        dtype,
    )


inf, nan = np.inf, np.nan


@pytest.mark.parametrize(
    ("window", "kernel", "stride", "padding"),
    [
        ([[1.0, 1.0], [1.0, 1.0]], 2, None, 0),  # tie: first maximum
        ([[0.0, 2.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 2.0]], 2, 1, 0),  # ties, overlapping
        ([[nan, 1.0], [nan, 1.0]], 2, None, 0),  # two nans: the last one
        ([[1.0, nan], [nan, 2.0]], 2, None, 0),
        ([[-inf, -inf], [-inf, -inf]], 2, None, 0),  # all -inf: first element
        ([[-inf, -inf], [-inf, -inf]], 2, 1, 1),  # all -inf with padding: first in-bounds
        ([[-inf, 3.0], [-inf, -inf]], 2, 1, 1),
        ([[inf, inf], [1.0, inf]], 2, 1, 1),
    ],
    ids=[
        "tie",
        "ties-overlap",
        "two-nan",
        "nan-diag",
        "all-neg-inf",
        "neg-inf-padded",
        "neg-inf-mixed",
        "pos-inf",
    ],
)
def test_max_pool2d_argmax_conventions_match_torch(window, kernel, stride, padding) -> None:
    """One argmax per window gets the gradient (D12), chosen exactly as torch chooses it."""
    a = np.array(window)[np.newaxis, np.newaxis]
    x = dc.tensor(a, requires_grad=True)
    tx = torch.tensor(a, requires_grad=True)
    out = F.max_pool2d(x, kernel, stride, padding)
    t_out = TF.max_pool2d(tx, kernel, stride, padding)
    np.testing.assert_array_equal(out.data, t_out.detach().numpy())
    up = np.arange(1.0, out.size + 1).reshape(out.shape)  # distinct, so positions are visible
    out.backward(up)
    t_out.backward(torch.from_numpy(up.copy()))
    np.testing.assert_array_equal(x.grad, tx.grad.numpy())
