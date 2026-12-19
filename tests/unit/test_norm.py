"""batch_norm / BatchNorm1d and layer_norm / LayerNorm (D16): exact small values, running-stat
updates, buffers in state_dict, train/eval behaviour and validation. Numerics against torch are
in tests/reference/test_norm_reference.py; gradients in tests/gradcheck/test_norm_gradcheck.py."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn


def test_batch_norm_training_hand_computed() -> None:
    x = dc.tensor(np.array([[1.0, 10.0], [3.0, 10.0], [5.0, 16.0]]))
    rm, rv = np.zeros(2), np.ones(2)
    out = F.batch_norm(x, rm, rv, training=True, momentum=0.5, eps=0.0)
    # column 0: mean 3, biased var 8/3; column 1: mean 12, biased var 8
    expected = np.array(
        [
            [-2 / np.sqrt(8 / 3), -2 / np.sqrt(8)],
            [0.0, -2 / np.sqrt(8)],
            [2 / np.sqrt(8 / 3), 4 / np.sqrt(8)],
        ]
    )
    np.testing.assert_allclose(out.data, expected, rtol=1e-12)
    np.testing.assert_allclose(rm, [1.5, 6.0], rtol=1e-12)  # 0.5 * 0 + 0.5 * mean
    np.testing.assert_allclose(rv, [0.5 + 0.5 * 4.0, 0.5 + 0.5 * 12.0], rtol=1e-12)  # unbiased var


def test_batch_norm_eval_uses_running_stats_and_does_not_update_them() -> None:
    x = dc.tensor(np.array([[2.0, 0.0], [4.0, 1.0]]), requires_grad=True)
    rm, rv = np.array([1.0, -1.0]), np.array([4.0, 0.25])
    w, b = dc.tensor([2.0, 1.0], dtype=dc.float64), dc.tensor([0.5, 0.0], dtype=dc.float64)
    out = F.batch_norm(x, rm, rv, w, b, training=False, eps=0.0)
    np.testing.assert_allclose(out.data, [[1.5, 2.0], [3.5, 4.0]])
    np.testing.assert_array_equal(rm, [1.0, -1.0])
    np.testing.assert_array_equal(rv, [4.0, 0.25])
    out.sum().backward()
    np.testing.assert_allclose(x.grad, [[1.0, 2.0], [1.0, 2.0]])  # weight / sqrt(running_var)


def test_batch_norm_training_without_running_stats() -> None:
    out = F.batch_norm(dc.randn(4, 3), None, None, training=True)
    np.testing.assert_allclose(out.data.mean(axis=0), 0, atol=1e-6)


def test_batch_norm_float32_buffers_with_float64_input() -> None:
    rm = np.zeros(2, dtype=np.float32)
    F.batch_norm(dc.tensor(np.array([[0.0, 1.0], [1.0, 2.0]])), rm, None, training=True)
    assert rm.dtype == np.float32  # updated in place, rounded to the buffer's dtype


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"x": (2, 3, 4)}, ValueError, r"2-D input \(N, C\)"),
        ({"x": (1, 3), "training": True}, ValueError, "more than 1 value per channel"),
        ({"rm": None}, ValueError, "must be given when training=False"),
        ({"rm": np.zeros(4)}, ValueError, r"running_mean must be an ndarray of shape \(3,\)"),
        ({"rv": [1.0, 1.0, 1.0]}, ValueError, "running_var must be an ndarray"),
        ({"w": (4,)}, ValueError, r"weight must have shape \(3,\)"),
        ({"b": (1, 3)}, ValueError, r"bias must have shape \(3,\)"),
    ],
)
def test_batch_norm_validation(kwargs, error, match) -> None:
    x = dc.zeros(*kwargs.get("x", (2, 3)))
    rm = kwargs.get("rm", np.zeros(3))
    rv = kwargs.get("rv", np.ones(3))
    w = dc.ones(*kwargs["w"]) if "w" in kwargs else None
    b = dc.zeros(*kwargs["b"]) if "b" in kwargs else None
    with pytest.raises(error, match=match):
        F.batch_norm(x, rm, rv, w, b, training=kwargs.get("training", False))


def test_batch_norm_integer_input_raises() -> None:
    with pytest.raises(TypeError, match="floating"):
        F.batch_norm(dc.tensor([[1, 2], [3, 4]]), None, None, training=True)


# ------------------------------------------------------------------ BatchNorm1d
def test_batchnorm1d_parameters_buffers_and_state_dict() -> None:
    bn = nn.BatchNorm1d(3)
    assert [n for n, _ in bn.named_parameters()] == ["weight", "bias"]
    assert [n for n, _ in bn.named_buffers()] == [
        "running_mean",
        "running_var",
        "num_batches_tracked",
    ]
    state = bn.state_dict()
    assert list(state) == ["weight", "bias", "running_mean", "running_var", "num_batches_tracked"]
    np.testing.assert_array_equal(state["weight"], np.ones(3, np.float32))
    np.testing.assert_array_equal(state["bias"], np.zeros(3, np.float32))
    np.testing.assert_array_equal(state["running_mean"], np.zeros(3, np.float32))
    np.testing.assert_array_equal(state["running_var"], np.ones(3, np.float32))
    assert (
        state["num_batches_tracked"].dtype == np.int64 and state["num_batches_tracked"].shape == ()
    )
    assert (
        repr(bn) == "BatchNorm1d(3, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)"
    )


def test_batchnorm1d_train_updates_running_stats_eval_freezes_them() -> None:
    dc.manual_seed(0)
    bn = nn.BatchNorm1d(2, momentum=0.25)
    x = dc.tensor(np.array([[0.0, 2.0], [2.0, 6.0]], dtype=np.float32))
    bn(x)
    np.testing.assert_allclose(bn.running_mean, [0.25, 1.0])  # 0.25 * [1, 4]
    np.testing.assert_allclose(bn.running_var, [0.75 + 0.25 * 2.0, 0.75 + 0.25 * 8.0])
    assert int(bn.num_batches_tracked) == 1
    bn(x)
    assert int(bn.num_batches_tracked) == 2
    before = bn.state_dict()
    bn.eval()
    out = bn(dc.tensor(np.array([[1.0, 1.0]], dtype=np.float32)))  # N = 1 is fine in eval
    after = bn.state_dict()
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])
    expected = (1.0 - bn.running_mean) / np.sqrt(bn.running_var + 1e-5)
    np.testing.assert_allclose(out.data[0], expected, rtol=1e-6)


def test_batchnorm1d_buffers_survive_save_and_load(tmp_path) -> None:
    bn = nn.BatchNorm1d(3)
    for _ in range(3):
        bn(dc.randn(5, 3))
    bn.save(tmp_path / "bn.npz")
    fresh = nn.BatchNorm1d(3)
    fresh.load(tmp_path / "bn.npz")
    for name, value in bn.state_dict().items():
        np.testing.assert_array_equal(fresh.state_dict()[name], value)
    assert int(fresh.num_batches_tracked) == 3


def test_batchnorm1d_without_affine_or_running_stats() -> None:
    bn = nn.BatchNorm1d(3, affine=False, track_running_stats=False)
    assert list(bn.parameters()) == [] and bn.state_dict() == {}
    assert bn.running_mean is None and bn.weight is None
    x = dc.randn(4, 3)
    bn.eval()  # no running stats: eval still normalises with batch statistics (torch)
    np.testing.assert_allclose(bn(x).data.mean(axis=0), 0, atol=1e-6)
    with pytest.raises(ValueError, match="more than 1 value"):
        bn(dc.randn(1, 3))


def test_batchnorm1d_gradients_reach_parameters_and_eval_keeps_grad_mode() -> None:
    bn = nn.BatchNorm1d(3)
    bn(dc.randn(4, 3)).sum().backward()
    assert bn.weight.grad.shape == (3,) and bn.bias.grad.shape == (3,)
    np.testing.assert_allclose(bn.bias.grad, [4.0, 4.0, 4.0])
    bn.eval()
    assert bn(dc.randn(2, 3)).requires_grad  # eval() does not disable grad (D11)


def test_batchnorm1d_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        nn.BatchNorm1d(0)
    with pytest.raises(TypeError, match="momentum must be a float"):
        nn.BatchNorm1d(3, momentum=None)


# ------------------------------------------------------------------ layer_norm / LayerNorm
def test_layer_norm_hand_computed() -> None:
    x = dc.tensor(np.array([[1.0, 2.0, 3.0, 6.0]]))
    out = F.layer_norm(x, 4, eps=0.0)
    # mean 3, biased var (4 + 1 + 0 + 9) / 4 = 3.5
    np.testing.assert_allclose(out.data, [[-2, -1, 0, 3] / np.sqrt(3.5)], rtol=1e-12)


@pytest.mark.parametrize(("shape", "axes"), [(4, (-1,)), ((3, 4), (-2, -1))], ids=str)
def test_layer_norm_normalises_trailing_dims(shape, axes) -> None:
    x = dc.tensor(np.random.default_rng(0).standard_normal((2, 3, 4)) * 5 + 2)
    out = F.layer_norm(x, shape, eps=0.0)
    np.testing.assert_allclose(out.data.mean(axis=axes), 0, atol=1e-12)
    np.testing.assert_allclose(out.data.var(axis=axes), 1, rtol=1e-12)


@pytest.mark.parametrize(
    ("x_shape", "shape", "w_shape", "match"),
    [
        ((2, 3), 4, None, "trailing dims"),
        ((2, 3), (2, 3, 1), None, "trailing dims"),
        ((2, 3), (), None, "non-empty"),
        ((2, 3), 3, (2,), r"weight must have shape \(3,\)"),
    ],
)
def test_layer_norm_validation(x_shape, shape, w_shape, match) -> None:
    w = None if w_shape is None else dc.ones(*w_shape)
    with pytest.raises(ValueError, match=match):
        F.layer_norm(dc.zeros(*x_shape), shape, w)


def test_layernorm_module() -> None:
    ln = nn.LayerNorm((3, 4))
    assert ln.normalized_shape == (3, 4)
    assert ln.weight.shape == (3, 4) and ln.weight.dtype == np.float32
    assert list(ln.state_dict()) == ["weight", "bias"]
    assert repr(ln) == "LayerNorm((3, 4), eps=1e-05, elementwise_affine=True)"
    x = dc.randn(2, 3, 4)
    np.testing.assert_array_equal(ln(x).data, F.layer_norm(x, (3, 4), ln.weight, ln.bias).data)
    ln.eval()
    np.testing.assert_array_equal(ln(x).data, F.layer_norm(x, (3, 4), ln.weight, ln.bias).data)
    plain = nn.LayerNorm(4, elementwise_affine=False)
    assert plain.weight is None and plain.state_dict() == {}
    assert nn.LayerNorm(4).normalized_shape == (4,)
    for bad in (0, (3, 0), (), (2.0,)):
        with pytest.raises(ValueError, match="normalized_shape"):
            nn.LayerNorm(bad)
    with pytest.raises(TypeError, match="normalized_shape"):
        nn.LayerNorm(2.5)
