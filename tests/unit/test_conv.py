"""conv2d, max_pool2d, avg_pool2d and their modules (D16, D17): exact small values, shapes,
argument validation, module construction and graph behaviour. Numerics against torch are in
tests/reference/test_ops_conv_reference.py; gradients in tests/gradcheck/test_ops_conv.py."""

import math

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn
from diffcore.ops import conv as conv_ops


def naive_conv2d(x, w, b, stride, padding):
    """Direct loop definition of cross-correlation, the reference for exact small cases."""
    (sh, sw), (ph, pw) = stride, padding
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    n, _, hp, wp = xp.shape
    o, _, kh, kw = w.shape
    ho, wo = (hp - kh) // sh + 1, (wp - kw) // sw + 1
    out = np.zeros((n, o, ho, wo))
    for i in range(ho):
        for j in range(wo):
            patch = xp[:, :, i * sh : i * sh + kh, j * sw : j * sw + kw]
            out[:, :, i, j] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3]))
    return out + (0 if b is None else b[:, None, None])


@pytest.mark.parametrize(
    ("stride", "padding"), [((1, 1), (0, 0)), ((2, 1), (1, 2)), ((3, 2), (1, 0))]
)
def test_conv2d_matches_direct_definition(stride, padding) -> None:
    rng = np.random.default_rng(0)
    x, w, b = (
        rng.standard_normal((2, 3, 7, 6)),
        rng.standard_normal((4, 3, 3, 2)),
        rng.standard_normal(4),
    )
    out = F.conv2d(dc.tensor(x), dc.tensor(w), dc.tensor(b), stride, padding)
    np.testing.assert_allclose(
        out.data, naive_conv2d(x, w, b, stride, padding), rtol=1e-12, atol=1e-12
    )


def test_conv2d_hand_computed_value() -> None:
    x = dc.tensor(np.arange(9.0).reshape(1, 1, 3, 3))
    w = dc.tensor(np.array([[[[1.0, 0.0], [0.0, -1.0]]]]))
    out = F.conv2d(x, w, dc.tensor([0.5]))
    # each output is x[i, j] - x[i+1, j+1] + 0.5 = -4 + 0.5
    np.testing.assert_array_equal(out.data, np.full((1, 1, 2, 2), -3.5))
    assert out.dtype == np.float64


def test_conv2d_output_shape_formula_and_dtype() -> None:
    x = dc.zeros(2, 3, 11, 8)
    w = dc.zeros(5, 3, 4, 3)
    out = F.conv2d(x, w, None, (3, 2), (2, 1))
    assert out.shape == (2, 5, (11 + 4 - 4) // 3 + 1, (8 + 2 - 3) // 2 + 1)
    assert out.dtype == np.float32
    assert out.data.flags["C_CONTIGUOUS"]


def test_conv2d_float32_and_mixed_dtypes() -> None:
    x32 = dc.randn(1, 1, 4, 4)
    w64 = dc.tensor(np.ones((1, 1, 2, 2)), dtype=dc.float64, requires_grad=True)
    out = F.conv2d(x32, w64)
    assert out.dtype == np.float64  # NumPy promotion (D5)
    out.backward(np.ones(out.shape))
    assert w64.grad.dtype == np.float64


def test_conv2d_input_gradient_hand_computed() -> None:
    """Upstream ones through a 2x2 all-ones kernel: each input pixel receives one per window
    that covers it, so corners get 1, edges 2 and the centre 4."""
    x = dc.tensor(np.zeros((1, 1, 3, 3)), requires_grad=True)
    w = dc.tensor(np.ones((1, 1, 2, 2)), requires_grad=True)
    b = dc.tensor(np.zeros(1), requires_grad=True)
    F.conv2d(x, w, b).sum().backward()
    np.testing.assert_array_equal(x.grad[0, 0], [[1, 2, 1], [2, 4, 2], [1, 2, 1]])
    np.testing.assert_array_equal(b.grad, [4.0])
    np.testing.assert_array_equal(w.grad, np.zeros((1, 1, 2, 2)))


def test_conv2d_strided_input_rows_not_covered_get_zero_gradient() -> None:
    """With H=6, k=3, stride 2 the last input row lies in no window: its gradient is 0."""
    x = dc.tensor(np.ones((1, 1, 6, 6)), requires_grad=True)
    out = F.conv2d(x, dc.tensor(np.ones((1, 1, 3, 3))), None, 2)
    assert out.shape == (1, 1, 2, 2)
    out.sum().backward()
    np.testing.assert_array_equal(x.grad[0, 0, 5], np.zeros(6))
    np.testing.assert_array_equal(x.grad[0, 0, :, 5], np.zeros(6))


def test_conv2d_no_graph_without_grad_and_under_no_grad() -> None:
    x, w = dc.randn(1, 1, 4, 4), dc.randn(2, 1, 3, 3)
    assert F.conv2d(x, w)._ctx is None
    wg = dc.tensor(w.data, requires_grad=True)
    with dc.no_grad():
        assert not F.conv2d(x, wg).requires_grad
    out = F.conv2d(x, wg)
    assert out.requires_grad and out._ctx.name == "Conv2d"


def test_conv2d_frees_saved_arrays_after_backward() -> None:
    w = dc.tensor(np.ones((1, 1, 2, 2)), requires_grad=True)
    out = F.conv2d(dc.ones(1, 1, 3, 3), w).sum()
    out.backward()
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        out.backward()


@pytest.mark.parametrize(
    ("x_shape", "w_shape", "bias", "kwargs", "error", "match"),
    [
        ((1, 3, 3), (1, 1, 2, 2), None, {}, ValueError, r"4-D input .* \(1, 3, 3\)"),
        ((1, 1, 3, 3), (1, 2, 2), None, {}, ValueError, r"4-D weight"),
        ((1, 2, 3, 3), (1, 3, 2, 2), None, {}, ValueError, r"2 channels"),
        ((1, 1, 3, 3), (2, 1, 2, 2), (3,), {}, ValueError, r"bias must have shape \(2,\)"),
        ((1, 1, 3, 3), (1, 1, 4, 4), None, {}, ValueError, r"larger than the padded input"),
        ((1, 1, 3, 3), (1, 1, 2, 2), None, {"stride": 0}, ValueError, r"stride must be positive"),
        ((1, 1, 3, 3), (1, 1, 2, 2), None, {"padding": -1}, ValueError, r"non-negative"),
        ((1, 1, 3, 3), (1, 1, 2, 2), None, {"stride": 1.5}, TypeError, r"int or a pair"),
        ((1, 1, 3, 3), (1, 1, 2, 2), None, {"padding": "same"}, TypeError, r"int or a pair"),
        ((1, 1, 3, 3), (1, 1, 2, 2), None, {"stride": (1, 2, 3)}, TypeError, r"int or a pair"),
        ((1, 1, 3, 3), (1, 1, 2, 2), None, {"stride": True}, TypeError, r"int or a pair"),
    ],
)
def test_conv2d_validation(x_shape, w_shape, bias, kwargs, error, match) -> None:
    b = None if bias is None else dc.zeros(*bias)
    with pytest.raises(error, match=match):
        F.conv2d(dc.zeros(*x_shape), dc.zeros(*w_shape), b, **kwargs)


def test_conv2d_integer_input_raises() -> None:
    with pytest.raises(TypeError, match="floating"):
        F.conv2d(dc.tensor(np.ones((1, 1, 3, 3), dtype=np.int64)), dc.ones(1, 1, 2, 2))
    with pytest.raises(TypeError, match="floating"):
        F.conv2d(dc.ones(1, 1, 3, 3), dc.tensor(np.ones((1, 1, 2, 2), dtype=np.int64)))


def test_im2col_view_does_not_copy() -> None:
    """D17 memory note: the windows are a strided view; only tensordot materialises them."""
    xp = np.arange(2 * 3 * 6 * 6, dtype=np.float64).reshape(2, 3, 6, 6)
    cols = conv_ops._windows(xp, (3, 3), (1, 1))
    assert cols.shape == (2, 3, 4, 4, 3, 3)
    assert np.shares_memory(cols, xp) and not cols.flags["WRITEABLE"]


# ------------------------------------------------------------------ pooling
def test_max_pool2d_values_and_gradient_hand_computed() -> None:
    x = dc.tensor(
        np.array(
            [
                [
                    [
                        [1.0, 5.0, 2.0, 0.0],
                        [3.0, 4.0, 8.0, 7.0],
                        [0.0, 1.0, 2.0, 3.0],
                        [9.0, 1.0, 4.0, 6.0],
                    ]
                ]
            ]
        ),
        requires_grad=True,
    )
    out = F.max_pool2d(x, 2)
    np.testing.assert_array_equal(out.data[0, 0], [[5.0, 8.0], [9.0, 6.0]])
    out.backward(np.array([[[[10.0, 20.0], [30.0, 40.0]]]]))
    expected = np.zeros((4, 4))
    expected[0, 1], expected[1, 2], expected[3, 0], expected[3, 3] = 10, 20, 30, 40
    np.testing.assert_array_equal(x.grad[0, 0], expected)


def test_max_pool2d_tie_sends_gradient_to_one_element() -> None:
    x = dc.tensor(np.ones((1, 1, 2, 2)), requires_grad=True)
    F.max_pool2d(x, 2).sum().backward()
    np.testing.assert_array_equal(x.grad[0, 0], [[1.0, 0.0], [0.0, 0.0]])  # first maximum


def test_max_pool2d_1x1_kernel_with_stride_routes_gradient_to_strided_positions() -> None:
    x = dc.tensor(np.arange(9.0).reshape(1, 1, 3, 3), requires_grad=True)
    out = F.max_pool2d(x, 1, 2)
    np.testing.assert_array_equal(out.data[0, 0], [[0.0, 2.0], [6.0, 8.0]])
    out.backward(np.array([[[[1.0, 2.0], [3.0, 4.0]]]]))
    np.testing.assert_array_equal(x.grad[0, 0], [[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [3.0, 0.0, 4.0]])


def test_max_pool2d_padding_is_never_chosen() -> None:
    x = dc.tensor(
        -np.ones((1, 1, 2, 2)) * np.array([1.0, 2.0, 3.0, 4.0]).reshape(2, 2), requires_grad=True
    )
    out = F.max_pool2d(x, 2, 1, 1)
    assert out.shape == (1, 1, 3, 3)
    assert np.all(np.isfinite(out.data))
    out.sum().backward()
    assert x.grad.sum() == out.size  # all nine window gradients land on real elements


def test_avg_pool2d_counts_padding_in_divisor() -> None:
    x = dc.tensor(np.ones((1, 1, 2, 2)), requires_grad=True)
    out = F.avg_pool2d(x, 2, 1, 1)
    # corner windows hold one real 1 and three padded zeros: 1/4 (count_include_pad=True)
    np.testing.assert_array_equal(
        out.data[0, 0], [[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]]
    )
    out.sum().backward()
    np.testing.assert_array_equal(x.grad, np.ones((1, 1, 2, 2)))  # 4 windows x 1/4 each


@pytest.mark.parametrize("pool", [F.max_pool2d, F.avg_pool2d], ids=["max", "avg"])
def test_pool_stride_defaults_to_kernel_and_shapes(pool) -> None:
    x = dc.randn(2, 3, 7, 9)
    assert pool(x, 2).shape == (2, 3, 3, 4)
    assert pool(x, (3, 2)).shape == (2, 3, 2, 4)
    assert pool(x, 3, 1, 1).shape == (2, 3, 7, 9)
    assert pool(x, 2).dtype == np.float32


@pytest.mark.parametrize("pool", [F.max_pool2d, F.avg_pool2d], ids=["max", "avg"])
@pytest.mark.parametrize(
    ("args", "error", "match"),
    [
        ((2, None, 2), ValueError, "at most half"),
        (((3, 2), None, (1, 2)), ValueError, "at most half"),
        ((0,), ValueError, "kernel size must be positive"),
        ((2, 0), ValueError, "stride must be positive"),
        ((5,), ValueError, "larger than the padded input"),
        ((2.0,), TypeError, "int or a pair"),
    ],
)
def test_pool_validation(pool, args, error, match) -> None:
    with pytest.raises(error, match=match):
        pool(dc.zeros(1, 1, 4, 4), *args)


@pytest.mark.parametrize("pool", [F.max_pool2d, F.avg_pool2d], ids=["max", "avg"])
def test_pool_rejects_non_4d_and_integer_input(pool) -> None:
    with pytest.raises(ValueError, match="4-D input"):
        pool(dc.zeros(1, 4, 4), 2)
    with pytest.raises(TypeError, match="floating"):
        pool(dc.tensor(np.ones((1, 1, 4, 4), dtype=np.int64)), 2)


# ------------------------------------------------------------------ modules
def test_conv2d_module_shapes_init_and_repr() -> None:
    dc.manual_seed(0)
    conv = nn.Conv2d(3, 16, 5, stride=2, padding=1)
    assert conv.weight.shape == (16, 3, 5, 5) and conv.bias.shape == (16,)
    assert conv.weight.dtype == np.float32 and conv.bias.dtype == np.float32
    assert (conv.kernel_size, conv.stride, conv.padding) == ((5, 5), (2, 2), (1, 1))
    bound = 1 / math.sqrt(3 * 5 * 5)  # torch: kaiming_uniform_(a=sqrt(5)) and U(-b, b) bias
    assert np.abs(conv.weight.data).max() <= bound and np.abs(conv.bias.data).max() <= bound
    assert np.abs(conv.weight.data).max() > 0.9 * bound
    assert [n for n, _ in conv.named_parameters()] == ["weight", "bias"]
    assert conv.num_parameters() == 16 * 3 * 25 + 16
    assert repr(conv) == "Conv2d(3, 16, kernel_size=(5, 5), stride=(2, 2), padding=(1, 1))"
    assert repr(nn.Conv2d(1, 2, (3, 2), bias=False)) == (
        "Conv2d(1, 2, kernel_size=(3, 2), stride=(1, 1), bias=False)"
    )


def test_conv2d_module_forward_matches_functional() -> None:
    conv = nn.Conv2d(2, 3, 3, padding=1)
    x = dc.randn(4, 2, 5, 5)
    out = conv(x)
    assert out.shape == (4, 3, 5, 5)
    np.testing.assert_array_equal(out.data, F.conv2d(x, conv.weight, conv.bias, 1, 1).data)
    out.sum().backward()
    assert conv.weight.grad.shape == conv.weight.shape and conv.bias.grad.shape == (3,)


def test_conv2d_module_without_bias() -> None:
    conv = nn.Conv2d(1, 2, 2, bias=False)
    assert conv.bias is None and list(conv.state_dict()) == ["weight"]
    assert conv(dc.randn(1, 1, 3, 3)).shape == (1, 2, 2, 2)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dilation": 2}, "dilation is not supported"),
        ({"dilation": (1, 2)}, "dilation is not supported"),
        ({"groups": 2}, "groups is not supported"),
        ({"stride": 0}, "must be positive"),
        ({"padding": -1}, "non-negative"),
    ],
)
def test_conv2d_module_rejects_unsupported_arguments(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        nn.Conv2d(2, 2, 3, **kwargs)


def test_conv2d_module_accepts_explicit_defaults() -> None:
    assert nn.Conv2d(1, 1, 3, dilation=(1, 1), groups=1).kernel_size == (3, 3)


def test_conv2d_module_state_dict_round_trip(tmp_path) -> None:
    a, b = nn.Conv2d(2, 3, 3), nn.Conv2d(2, 3, 3)
    a.save(tmp_path / "conv.npz")
    b.load(tmp_path / "conv.npz")
    np.testing.assert_array_equal(a.weight.data, b.weight.data)
    np.testing.assert_array_equal(a.bias.data, b.bias.data)


@pytest.mark.parametrize(
    ("cls", "fn"), [(nn.MaxPool2d, F.max_pool2d), (nn.AvgPool2d, F.avg_pool2d)]
)
def test_pool_modules(cls, fn) -> None:
    pool = cls(2)
    assert (pool.kernel_size, pool.stride, pool.padding) == ((2, 2), (2, 2), (0, 0))
    assert list(pool.parameters()) == [] and pool.state_dict() == {}
    x = dc.randn(2, 3, 6, 6)
    np.testing.assert_array_equal(pool(x).data, fn(x, 2).data)
    assert cls(3, 1, 1)(x).shape == (2, 3, 6, 6)
    name = cls.__name__
    assert repr(cls((3, 2), stride=1, padding=1)) == (
        f"{name}(kernel_size=(3, 2), stride=(1, 1), padding=(1, 1))"
    )
    with pytest.raises(ValueError, match="at most half"):
        cls(2, padding=2)


def test_small_cnn_trains_one_step() -> None:
    dc.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(4, 4, 3),
        nn.ReLU(),
        nn.AvgPool2d(2),
        nn.Flatten(),
        nn.Linear(4, 3),
    )
    x, y = dc.randn(8, 1, 8, 8), dc.tensor(np.arange(8) % 3)
    opt = dc.optim.SGD(model.parameters(), lr=0.1)
    first = F.cross_entropy(model(x), y)
    first.backward()
    assert all(p.grad is not None for p in model.parameters())
    opt.step()
    assert F.cross_entropy(model(x), y).item() < first.item()


def test_backward_holds_one_expanded_matrix_at_a_time() -> None:
    """REVIEW R24: the input gradient's kh*kw-fold temporary dies before the weight gradient
    expands the windows, so the peak stays near one such matrix instead of two."""
    import tracemalloc

    rng = np.random.default_rng(0)
    x_np = rng.standard_normal((4, 8, 64, 64)).astype(np.float32)
    w_np = rng.standard_normal((8, 8, 5, 5)).astype(np.float32)
    expanded = x_np.nbytes * 25

    def run(gx: bool, gw: bool) -> tuple[np.ndarray | None, np.ndarray | None, int]:
        x, w = dc.tensor(x_np, requires_grad=gx), dc.tensor(w_np, requires_grad=gw)
        out = dc.functional.conv2d(x, w, padding=2)
        g = np.ones(out.shape, np.float32)
        tracemalloc.start()
        try:
            out.backward(g)
            return x.grad, w.grad, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    x_both, w_both, peak = run(True, True)
    assert peak < 1.5 * expanded, f"peak {peak} bytes, one expanded matrix is {expanded}"
    np.testing.assert_array_equal(x_both, run(True, False)[0])
    np.testing.assert_array_equal(w_both, run(False, True)[1])
