"""Loss function and module parity with CPU PyTorch."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference

LOSS_MODULES = {
    "mse_loss": "MSELoss",
    "l1_loss": "L1Loss",
    "binary_cross_entropy": "BCELoss",
    "binary_cross_entropy_with_logits": "BCEWithLogitsLoss",
    "cross_entropy": "CrossEntropyLoss",
    "nll_loss": "NLLLoss",
}


def loss_pair(name, api, reduction, options=None, reference_options=None):
    kwargs = {"reduction": reduction, **(options or {})}
    torch_kwargs = {"reduction": reduction, **(reference_options or {})}
    if api == "module":
        module = LOSS_MODULES[name]
        return getattr(nn, module)(**kwargs), getattr(torch.nn, module)(**torch_kwargs)

    def actual(x, y):
        return getattr(F, name)(x, y, **kwargs)

    def expected(x, y):
        return getattr(torch.nn.functional, name)(x, y, **torch_kwargs)

    return actual, expected


@pytest.mark.parametrize("api", ["function", "module"])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("name", ["mse_loss", "l1_loss", "binary_cross_entropy"])
def test_pointwise_losses(name, api, reduction, dtype, tensor_pair, compare_vjp):
    """D14, D19: pointwise loss reductions and VJPs include exact L1 ties and BCE endpoints."""
    if name == "binary_cross_entropy":
        values = [[0.0, 0.2, 0.7], [0.3, 0.65, 1.0]]
        targets = [[1.0, 0.4, 0.0], [0.2, 1.0, 0.0]]
    else:
        values = [[-1.0, 1.0, 2.0], [0.0, -2.0, 2.0]]
        targets = [[1.0, 1.0, 0.5], [2.0, 1.0, -0.5]]
    x, tx = tensor_pair(np.array(values, dtype=dtype))
    y, ty = tensor_pair(
        np.array(targets, dtype=dtype), requires_grad=name != "binary_cross_entropy"
    )
    actual, expected = loss_pair(name, api, reduction)
    compare_vjp(actual(x, y), expected(tx, ty), [(x, tx), (y, ty)])
    if name == "l1_loss":
        assert x.grad[0, 1] == y.grad[0, 1] == 0


@pytest.mark.parametrize("api", ["function", "module"])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "pos-weight"])
def test_bce_with_logits(api, reduction, weighted, dtype, tensor_pair, compare_vjp):
    """D14, D19: extreme logits stay stable and positive weights broadcast over the batch."""
    logits = [[1e4, -1e4, 0.0], [-0.7, 0.3, 2.1]]
    targets = [[0.0, 1.0, 0.5], [1.0, 0.0, 0.2]]
    x, tx = tensor_pair(np.array(logits, dtype=dtype))
    y, ty = tensor_pair(np.array(targets, dtype=dtype), requires_grad=False)
    options, torch_options = {}, {}
    if weighted:
        weight, torch_weight = tensor_pair(
            np.array([0.5, 2.0, 1.5], dtype=dtype), requires_grad=False
        )
        options["pos_weight"] = weight
        torch_options["pos_weight"] = torch_weight
    actual, expected = loss_pair(
        "binary_cross_entropy_with_logits", api, reduction, options, torch_options
    )
    compare_vjp(actual(x, y), expected(tx, ty), [(x, tx)], fused=True)


@pytest.mark.parametrize("api", ["function", "module"])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize(
    ("name", "probabilities", "weighted"),
    [
        pytest.param("cross_entropy", False, False, id="ce-index"),
        pytest.param("cross_entropy", False, True, id="ce-index-weighted"),
        pytest.param("cross_entropy", True, False, id="ce-probability"),
        pytest.param("cross_entropy", True, True, id="ce-probability-weighted"),
        pytest.param("nll_loss", False, False, id="nll"),
        pytest.param("nll_loss", False, True, id="nll-weighted"),
    ],
)
def test_classification_losses(
    name, probabilities, weighted, api, reduction, dtype, tensor_pair, compare_vjp
):
    """D14, D19: class weights and reduction denominators agree for index and soft targets."""
    logits = np.array([[1e4, 1e4 - 1, -1e4], [-1e4, 1e4, 0.5], [-0.4, 0.2, 1.7]], dtype=dtype)
    if name == "nll_loss":
        logits = np.log(np.array([[0.2, 0.4, 0.4], [0.1, 0.7, 0.2], [0.5, 0.3, 0.2]], dtype=dtype))
    x, tx = tensor_pair(logits)
    targets = (
        np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5], [0.15, 0.35, 0.5]], dtype=dtype)
        if probabilities
        else np.array([0, 1, 0], dtype=np.int64)
    )
    y, ty = tensor_pair(targets, requires_grad=False)
    options, torch_options = {}, {}
    if weighted:
        weight, torch_weight = tensor_pair(
            np.array([1.0, 0.2, 2.0], dtype=dtype), requires_grad=False
        )
        options["weight"] = weight
        torch_options["weight"] = torch_weight
    actual, expected = loss_pair(name, api, reduction, options, torch_options)
    compare_vjp(actual(x, y), expected(tx, ty), [(x, tx)], fused=name == "cross_entropy")


@pytest.mark.parametrize(
    ("name", "target"),
    [
        ("mse_loss", np.zeros((2, 4), dtype=np.float64)),
        ("mse_loss", np.zeros((2, 1), dtype=np.float64)),
        ("l1_loss", np.zeros((2, 4), dtype=np.float64)),
        ("l1_loss", np.zeros((2, 1), dtype=np.float64)),
        ("binary_cross_entropy", np.zeros((2, 4), dtype=np.float64)),
        ("binary_cross_entropy_with_logits", np.zeros((2, 4), dtype=np.float64)),
        ("cross_entropy", np.zeros((2, 2), dtype=np.float64)),
        ("nll_loss", np.zeros((2, 2), dtype=np.int64)),
        ("cross_entropy", np.zeros(2, dtype=np.float64)),
        ("nll_loss", np.zeros(2, dtype=np.float64)),
    ],
    ids=[
        "mse-shape",
        "mse-broadcastable",
        "l1-shape",
        "l1-broadcastable",
        "bce-shape",
        "logits-shape",
        "ce-shape",
        "nll-shape",
        "ce-dtype",
        "nll-dtype",
    ],
)
def test_loss_mismatch_reports_both_shapes(name, target):
    """D19: a loss reports both input and target shapes when validation rejects either."""
    x = dc.tensor(np.full((2, 3), 0.5))
    with pytest.raises(ValueError) as excinfo:
        getattr(F, name)(x, dc.tensor(target.copy()))
    message = str(excinfo.value)
    for shape in (x.shape, target.shape):
        compact = message.replace(" ", "")
        assert any(str(form).replace(" ", "") in compact for form in (shape, list(shape)))


@pytest.mark.parametrize("name", ["cross_entropy", "nll_loss"])
@pytest.mark.parametrize("invalid_class", [-1, 3], ids=["negative", "at-class-count"])
def test_class_index_out_of_range(name, invalid_class):
    """D19: negative and past-the-end class indices are rejected."""
    x = dc.tensor(np.zeros((2, 3), dtype=np.float64))
    target = dc.tensor([1, invalid_class])
    with pytest.raises((ValueError, IndexError)):
        getattr(F, name)(x, target)
