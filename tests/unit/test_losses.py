"""Loss modules (D19) are thin wrappers over ``functional``. A spy checks that every argument is
forwarded; numerics are compared with torch in tests/reference/test_nn_reference.py."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn

PENDING_A = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="pending lane A: functional loss is a stub"
)
W = dc.tensor([0.5, 2.0])

CASES = [
    (lambda r: nn.MSELoss(r), "mse_loss", lambda r: {"reduction": r}),
    (lambda r: nn.L1Loss(reduction=r), "l1_loss", lambda r: {"reduction": r}),
    (lambda r: nn.BCELoss(r), "binary_cross_entropy", lambda r: {"reduction": r}),
    (
        lambda r: nn.BCEWithLogitsLoss(r),
        "binary_cross_entropy_with_logits",
        lambda r: {"reduction": r, "pos_weight": None},
    ),
    (
        lambda r: nn.BCEWithLogitsLoss(r, pos_weight=W),
        "binary_cross_entropy_with_logits",
        lambda r: {"reduction": r, "pos_weight": W},
    ),
    (
        lambda r: nn.CrossEntropyLoss(reduction=r),
        "cross_entropy",
        lambda r: {"weight": None, "reduction": r},
    ),
    (
        lambda r: nn.CrossEntropyLoss(W, r),
        "cross_entropy",
        lambda r: {"weight": W, "reduction": r},
    ),
    (lambda r: nn.NLLLoss(reduction=r), "nll_loss", lambda r: {"weight": None, "reduction": r}),
    (lambda r: nn.NLLLoss(W, r), "nll_loss", lambda r: {"weight": W, "reduction": r}),
]


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize(("make", "fn", "kwargs"), CASES, ids=lambda v: str(v))
def test_loss_forwards_every_argument(
    monkeypatch: pytest.MonkeyPatch, make, fn: str, kwargs, reduction: str
) -> None:
    calls = []
    sentinel = dc.zeros(())

    def spy(*a, **k):
        calls.append((a, k))
        return sentinel

    monkeypatch.setattr(F, fn, spy)
    x, y = dc.ones(2, 2), dc.zeros(2, 2)
    assert make(reduction)(x, y) is sentinel
    assert len(calls) == 1
    (args, kw) = calls[0]
    assert args == (x, y)
    assert kw.keys() == kwargs(reduction).keys()
    for k, v in kwargs(reduction).items():
        assert kw[k] is v or kw[k] == v


@pytest.mark.parametrize(
    "cls",
    [nn.MSELoss, nn.L1Loss, nn.BCELoss, nn.BCEWithLogitsLoss, nn.CrossEntropyLoss, nn.NLLLoss],
)
def test_invalid_reduction_raises(cls) -> None:
    with pytest.raises(ValueError, match="reduction must be one of"):
        cls(reduction="avg")


def test_defaults_repr_and_no_state() -> None:
    loss = nn.CrossEntropyLoss(weight=W)
    assert loss.reduction == "mean"
    assert repr(loss) == "CrossEntropyLoss(reduction='mean')"
    assert loss.state_dict() == {}  # weight is a plain attribute, not a buffer
    assert loss.weight is W


@PENDING_A
def test_mse_loss_module_value() -> None:
    out = nn.MSELoss()(dc.tensor([1.0, 3.0]), dc.tensor([0.0, 0.0]))
    np.testing.assert_allclose(out.item(), 5.0)


@PENDING_A
def test_cross_entropy_module_value() -> None:
    logits = dc.tensor([[0.0, 0.0]], dtype=dc.float64)
    out = nn.CrossEntropyLoss()(logits, dc.tensor([1]))
    np.testing.assert_allclose(out.item(), np.log(2.0))
