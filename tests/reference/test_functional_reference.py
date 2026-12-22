"""Functional losses, linear, dropout and flatten against torch.nn.functional in float64 and
float32, every reduction (D14, D19, D27)."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F

torch = pytest.importorskip("torch")
TF = torch.nn.functional

pytestmark = pytest.mark.reference

RNG = np.random.default_rng(51)
REDUCTIONS = ["mean", "sum", "none"]


def u(shape: tuple[int, ...], low: float = -2.0, high: float = 2.0) -> np.ndarray:
    return RNG.uniform(low, high, shape)


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("name", ["mse_loss", "l1_loss"])
def test_regression_losses(name: str, reduction: str, dtype: type, compare) -> None:
    x, y = u((4, 3)), u((4, 3))
    y[0, 0] = x[0, 0]  # zero error: l1 gradient 0 there (D19)
    compare(
        lambda a, b: getattr(F, name)(a, b, reduction),
        lambda a, b: getattr(TF, name)(a, b, reduction=reduction),
        [x, y],
        dtype,
    )


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_binary_cross_entropy(reduction: str, dtype: type, compare) -> None:
    p, y = u((4, 3), 0.02, 0.98), u((4, 3), 0.0, 1.0)
    compare(
        lambda a, b: F.binary_cross_entropy(a, b, reduction),
        lambda a, b: TF.binary_cross_entropy(a, b, reduction=reduction),
        [p, y],
        dtype,
    )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_binary_cross_entropy_at_zero_and_one(dtype: type, compare) -> None:
    """Probabilities exactly 0 and 1: log terms clamp at -100 and the gradient denominator at
    1e-12 (torch); target gradients are +-inf, as in torch."""
    p = np.array([0.0, 1.0, 0.0, 1.0, 1e-30, 0.5])
    y = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 0.5])
    compare(
        lambda a, b: F.binary_cross_entropy(a, b, "none"),
        lambda a, b: TF.binary_cross_entropy(a, b, reduction="none"),
        [p, y],
        dtype,
    )


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("pos_weight", [None, (3,), (), (4, 1)], ids=str)
def test_binary_cross_entropy_with_logits(reduction, pos_weight, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    x, y = u((4, 3), -8.0, 8.0), u((4, 3), 0.0, 1.0)
    pw = None if pos_weight is None else u(pos_weight, 0.2, 3.0).astype(dtype)
    compare(
        lambda a, b: F.binary_cross_entropy_with_logits(
            a, b, reduction, None if pw is None else dc.tensor(pw)
        ),
        lambda a, b: TF.binary_cross_entropy_with_logits(
            a, b, reduction=reduction, pos_weight=None if pw is None else torch.from_numpy(pw)
        ),
        [x, y],
        dtype,
    )


@pytest.mark.parametrize("pos_weight", [False, True])
def test_binary_cross_entropy_with_logits_extreme(pos_weight: bool, dtype: type, compare) -> None:
    x = np.array([-1e4, -100.0, -30.0, 0.0, 30.0, 100.0, 1e4])
    y = np.array([0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 0.0])
    pw = np.full(7, 2.5, dtype=dtype) if pos_weight else None
    compare(
        lambda a, b: F.binary_cross_entropy_with_logits(
            a, b, "none", None if pw is None else dc.tensor(pw)
        ),
        lambda a, b: TF.binary_cross_entropy_with_logits(
            a, b, reduction="none", pos_weight=None if pw is None else torch.from_numpy(pw)
        ),
        [x, y],
        dtype,
    )


TARGETS = np.array([0, 2, 1, 2, 2, 0])
WEIGHT = np.array([0.5, 2.0, 1.5])


def _class_case(name: str, reduction: str, use_weight: bool, dtype: type, compare, x) -> None:  # type: ignore[no-untyped-def]
    w = WEIGHT.astype(dtype) if use_weight else None
    compare(
        lambda a: getattr(F, name)(
            a, dc.tensor(TARGETS), None if w is None else dc.tensor(w), reduction
        ),
        lambda a: getattr(TF, name)(
            a,
            torch.from_numpy(TARGETS),
            weight=None if w is None else torch.from_numpy(w),
            reduction=reduction,
        ),
        [x],
        dtype,
    )


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("use_weight", [False, True])
def test_cross_entropy_index_targets(
    reduction: str, use_weight: bool, dtype: type, compare
) -> None:
    _class_case("cross_entropy", reduction, use_weight, dtype, compare, u((6, 3), -4.0, 4.0))


def test_cross_entropy_extreme_logits(dtype: type, compare) -> None:
    x = np.array(
        [
            [1e4, 0.0, -1e4],
            [-1e4, 1e4, 0.0],
            [0.0, 0.0, 0.0],
            [1e4, 1e4, -1e4],
            [-1e4, -1e4, -1e4],
            [5.0, -5.0, 0.0],
        ]
    )
    for reduction in REDUCTIONS:
        _class_case("cross_entropy", reduction, True, dtype, compare, x)


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("use_weight", [False, True])
def test_cross_entropy_probability_targets(reduction, use_weight, dtype: type, compare) -> None:  # type: ignore[no-untyped-def]
    x = u((5, 3), -4.0, 4.0)
    y = np.random.default_rng(3).dirichlet(np.ones(3), 5)
    y[0] = [0.0, 1.0, 0.0]  # one-hot row
    w = WEIGHT.astype(dtype) if use_weight else None
    compare(
        lambda a, b: F.cross_entropy(a, b, None if w is None else dc.tensor(w), reduction),
        lambda a, b: TF.cross_entropy(
            a, b, weight=None if w is None else torch.from_numpy(w), reduction=reduction
        ),
        [x, y],
        dtype,
    )


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("use_weight", [False, True])
def test_nll_loss(reduction: str, use_weight: bool, dtype: type, compare) -> None:
    _class_case("nll_loss", reduction, use_weight, dtype, compare, u((6, 3), -4.0, 0.0))


@pytest.mark.parametrize("x_shape", [(4,), (5, 4), (2, 5, 4)])
def test_linear(x_shape: tuple[int, ...], dtype: type, compare) -> None:
    # The value and every gradient are sums of mixed-sign products (D65).
    reduced = ("out", 0, 1, 2)
    compare(F.linear, TF.linear, [u(x_shape), u((3, 4)), u((3,))], dtype, reduced=reduced)
    compare(F.linear, TF.linear, [u(x_shape), u((3, 4))], dtype, reduced=reduced)


@pytest.mark.parametrize("p", [0.0, 0.25, 0.75, 1.0])
def test_dropout_matches_torch_formula(p: float, dtype: type, compare) -> None:
    """torch's random stream cannot be reproduced (D21), so the DiffCore mask is applied to the
    torch input with torch's own formula ``x * mask / (1 - p)``."""
    x = u((50, 4))
    mask = F.dropout(dc.ones(50, 4, dtype=dtype), p, generator=np.random.default_rng(4)).data != 0
    scale = mask.astype(dtype) / (1.0 - p) if p < 1 else np.zeros_like(mask, dtype)
    compare(
        lambda a: F.dropout(a, p, generator=np.random.default_rng(4)),
        lambda a: a * torch.from_numpy(scale),
        [x],
        dtype,
    )


def test_dropout_eval_and_p0_are_identity(dtype: type, compare) -> None:
    x = u((3, 4))
    compare(
        lambda a: F.dropout(a, 0.5, training=False),
        lambda a: TF.dropout(a, 0.5, training=False),
        [x],
        dtype,
    )
    compare(lambda a: F.dropout(a, 0.0), lambda a: TF.dropout(a, 0.0), [x], dtype)


def test_flatten(dtype: type, compare) -> None:
    compare(lambda a: F.flatten(a, 1), lambda a: torch.flatten(a, 1), [u((2, 3, 4))], dtype)
