"""Argument validation and exact values of the functional losses, linear and dropout (D16,
D19, D21). No torch."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F

LOSSES = ["mse_loss", "l1_loss", "binary_cross_entropy", "binary_cross_entropy_with_logits"]


@pytest.mark.parametrize("name", LOSSES)
def test_shape_mismatch_names_both_shapes(name: str) -> None:
    with pytest.raises(ValueError, match=r"\(2, 3\).*\(3, 2\)"):
        getattr(F, name)(dc.full((2, 3), 0.5), dc.full((3, 2), 0.5))


@pytest.mark.parametrize("name", LOSSES)
def test_integer_target_raises(name: str) -> None:
    with pytest.raises(ValueError, match="floating"):
        getattr(F, name)(dc.full((2,), 0.5), dc.tensor([0, 1]))


@pytest.mark.parametrize("name", [*LOSSES, "cross_entropy", "nll_loss"])
def test_bad_reduction_raises(name: str) -> None:
    target = dc.tensor([0, 1]) if name in ("cross_entropy", "nll_loss") else dc.full((2, 2), 0.5)
    with pytest.raises(ValueError, match="reduction"):
        getattr(F, name)(dc.full((2, 2), 0.5), target, reduction="avg")


def test_reductions_relate() -> None:
    x, y = dc.tensor([[1.0, 2.0], [3.0, 5.0]]), dc.tensor([[0.0, 2.0], [1.0, 1.0]])
    none = F.mse_loss(x, y, "none")
    np.testing.assert_array_equal(none.data, [[1.0, 0.0], [4.0, 16.0]])
    assert F.mse_loss(x, y, "sum").item() == 21.0
    assert F.mse_loss(x, y).item() == 5.25
    assert F.l1_loss(x, y).item() == 1.75


def test_l1_gradient_zero_at_zero_error() -> None:
    x = dc.tensor([1.0, 2.0, 3.0], dtype=dc.float64, requires_grad=True)
    F.l1_loss(x, dc.tensor([1.0, 1.0, 4.0], dtype=dc.float64), "sum").backward()
    np.testing.assert_array_equal(x.grad, [0.0, 1.0, -1.0])


def test_bce_input_range_checked() -> None:
    for bad in (1.5, -0.1, np.nan):
        with pytest.raises(ValueError, match="between 0 and 1"):
            F.binary_cross_entropy(dc.tensor([bad]), dc.tensor([1.0]))


def test_bce_log_clamp_at_minus_100() -> None:
    loss = F.binary_cross_entropy(
        dc.tensor([0.0, 1.0], dtype=dc.float64), dc.tensor([1.0, 0.0], dtype=dc.float64), "none"
    )
    np.testing.assert_array_equal(loss.data, [100.0, 100.0])


def test_bce_with_logits_pos_weight_checks() -> None:
    x = dc.zeros(2, 3)
    with pytest.raises(ValueError, match="pos_weight"):
        F.binary_cross_entropy_with_logits(x, dc.zeros(2, 3), pos_weight=dc.ones(2))
    with pytest.raises(NotImplementedError, match="not differentiable"):
        F.binary_cross_entropy_with_logits(
            x, dc.zeros(2, 3), pos_weight=dc.ones(3, requires_grad=True)
        )
    with dc.no_grad():  # no graph: a constant in effect
        F.binary_cross_entropy_with_logits(
            x, dc.zeros(2, 3), pos_weight=dc.ones(3, requires_grad=True)
        )


@pytest.mark.parametrize("name", ["cross_entropy", "nll_loss"])
def test_class_target_validation(name: str) -> None:
    fn = getattr(F, name)
    x = dc.zeros(3, 4)
    with pytest.raises(IndexError, match="out of bounds"):
        fn(x, dc.tensor([0, 4, 1]))
    with pytest.raises(IndexError, match="out of bounds"):
        fn(x, dc.tensor([0, -1, 1]))
    with pytest.raises(ValueError, match=r"target shape"):
        fn(x, dc.tensor([0, 1]))
    with pytest.raises(ValueError, match=r"\(N, C\)"):
        fn(dc.zeros(3, 4, 2), dc.tensor([0, 1, 2]))
    with pytest.raises(ValueError, match="integers"):
        fn(x, dc.tensor([True, False, True]))
    with pytest.raises(ValueError, match="weight must have shape"):
        fn(x, dc.tensor([0, 1, 2]), weight=dc.ones(3))
    with pytest.raises(NotImplementedError, match="not differentiable"):
        fn(x, dc.tensor([0, 1, 2]), weight=dc.ones(4, requires_grad=True))


def test_nll_rejects_float_targets() -> None:
    with pytest.raises(ValueError, match="integers"):
        F.nll_loss(dc.zeros(2, 2), dc.zeros(2, 2))


def test_cross_entropy_mean_gradient_is_softmax_minus_onehot_over_n() -> None:
    x = dc.tensor([[1.0, 2.0, 0.5], [0.0, -1.0, 3.0]], dtype=dc.float64, requires_grad=True)
    t = dc.tensor([2, 0])
    F.cross_entropy(x, t).backward()
    expected = (dc.softmax(x, 1).data - np.eye(3)[[2, 0]]) / 2
    np.testing.assert_allclose(x.grad, expected, rtol=1e-14)


def test_cross_entropy_one_hot_targets_equal_index_targets() -> None:
    x = dc.tensor([[1.0, 2.0, 0.5], [0.0, -1.0, 3.0]], dtype=dc.float64)
    w = dc.tensor([1.0, 2.0, 3.0], dtype=dc.float64)
    one_hot = dc.tensor(np.eye(3)[[2, 0]])
    np.testing.assert_allclose(
        F.cross_entropy(x, one_hot, reduction="sum").data,
        F.cross_entropy(x, dc.tensor([2, 0]), reduction="sum").data,
        rtol=1e-14,
    )
    # weighted 'mean' differs: index targets divide by sum(w[t]), probabilities by N (torch)
    by_index = F.cross_entropy(x, dc.tensor([2, 0]), w).item()
    by_probs = F.cross_entropy(x, one_hot, w).item()
    np.testing.assert_allclose(by_index * 4.0, by_probs * 2.0, rtol=1e-14)


def test_linear_shapes() -> None:
    w, b = dc.ones(3, 4), dc.zeros(3)
    assert F.linear(dc.ones(4), w, b).shape == (3,)
    assert F.linear(dc.ones(5, 4), w).shape == (5, 3)
    assert F.linear(dc.ones(2, 5, 4), w, b).shape == (2, 5, 3)


def test_dropout_semantics() -> None:
    x = dc.ones(1000, 50, dtype=dc.float64, requires_grad=True)
    out = F.dropout(x, 0.3, generator=np.random.default_rng(0))
    kept = out.data != 0
    np.testing.assert_allclose(out.data[kept], 1 / 0.7)
    assert abs(kept.mean() - 0.7) < 0.01
    out.sum().backward()
    np.testing.assert_array_equal(x.grad, kept / 0.7)
    assert F.dropout(x, 0.3, training=False) is x
    assert F.dropout(x, 0.0) is x
    np.testing.assert_array_equal(F.dropout(x, 1.0).data, 0.0)
    for p in (-0.1, 1.1):
        with pytest.raises(ValueError, match="between 0 and 1"):
            F.dropout(x, p)


def test_dropout_uses_global_generator() -> None:
    dc.manual_seed(3)
    a = F.dropout(dc.ones(20), 0.5).data
    dc.manual_seed(3)
    b = F.dropout(dc.ones(20), 0.5).data
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("name", "x", "t"),
    [
        ("mse_loss", np.zeros((2, 3)), np.zeros((2, 3), np.int64)),
        ("l1_loss", np.zeros((2, 3)), np.zeros((2, 3), np.int64)),
        ("binary_cross_entropy", np.zeros((2, 3)), np.zeros((2, 3), np.int64)),
        ("binary_cross_entropy", np.zeros((2, 3), np.int64), np.zeros((2, 3))),
        ("binary_cross_entropy_with_logits", np.zeros((2, 3)), np.zeros((2, 3), np.int64)),
        ("nll_loss", np.zeros((2, 3)), np.zeros(2)),
        ("nll_loss", np.zeros(3), np.zeros(1, np.int64)),
        ("cross_entropy", np.zeros((2, 3), np.int64), np.zeros(2, np.int64)),
        ("cross_entropy", np.zeros(3), np.zeros(3)),
    ],
)
def test_every_validation_error_names_both_shapes(name: str, x: np.ndarray, t: np.ndarray) -> None:
    """D19: shape and dtype mismatches raise ValueError naming the input and target shapes."""
    with pytest.raises(ValueError) as excinfo:
        getattr(F, name)(dc.tensor(x), dc.tensor(t))
    assert f"input shape {x.shape}" in str(excinfo.value)
    assert f"target shape {t.shape}" in str(excinfo.value)
