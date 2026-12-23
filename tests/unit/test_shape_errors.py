"""Shape-mismatch messages of matmul, dot, linear, Linear and conv2d (D69): DiffCore names the
shapes and the dimensions at fault before NumPy can answer with a gufunc signature."""

import re
from itertools import product

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn

INNER = "inner dimensions {} and {} differ"
BATCH = "batch dimensions {} and {} do not broadcast"
ZERO_D = "0-d operands are not allowed (use * to multiply by a scalar)"


@pytest.mark.parametrize(
    ("a", "b", "reason"),
    [
        ((2, 3), (4, 5), INNER.format(3, 4)),
        ((3,), (4, 5), INNER.format(3, 4)),
        ((2, 3), (4,), INNER.format(3, 4)),
        ((3,), (4,), INNER.format(3, 4)),
        ((3,), (7, 4, 5), INNER.format(3, 4)),
        ((7, 2, 3), (4,), INNER.format(3, 4)),
        ((7, 2, 3), (7, 4, 5), INNER.format(3, 4)),
        ((2, 3, 4), (5, 4, 2), BATCH.format((2,), (5,))),
        ((6, 2, 3, 4), (5, 4, 2), BATCH.format((6, 2), (5,))),
        ((2, 1, 3, 4), (3, 5, 4, 2), BATCH.format((2, 1), (3, 5))),
        ((2, 3), (), ZERO_D),
        ((), (2, 3), ZERO_D),
    ],
)
def test_matmul_names_shapes_and_reason(a, b, reason: str) -> None:
    message = f"matmul: shapes {a} and {b} are incompatible: {reason}"
    x, y = dc.ones(*a), dc.ones(*b)
    for call in (lambda: x @ y, lambda: dc.matmul(x, y), lambda: x.matmul(y), lambda: x.data @ y):
        with pytest.raises(ValueError) as excinfo:
            call()
        assert str(excinfo.value) == message


def test_matmul_by_a_python_scalar_points_to_multiplication() -> None:
    with pytest.raises(ValueError, match=re.escape(ZERO_D)):
        dc.ones(2, 3) @ 2.0


def test_matmul_check_accepts_exactly_what_numpy_accepts() -> None:
    """The check must neither reject a valid product nor let NumPy's own error through."""
    shapes = [s for n in range(4) for s in product((0, 1, 2, 3), repeat=n)]
    for a, b in product(shapes, shapes):
        x, y = np.ones(a), np.ones(b)
        try:
            expected = np.matmul(x, y).shape
        except ValueError:
            with pytest.raises(ValueError, match=r"^matmul: shapes .* are incompatible: "):
                dc.matmul(x, y)
        else:
            assert dc.matmul(x, y).shape == expected, (a, b)


def test_dot_uses_the_same_wording() -> None:
    message = "dot: shapes (3,) and (4,) are incompatible: sizes 3 and 4 differ"
    with pytest.raises(ValueError, match=re.escape(message)):
        dc.dot(dc.ones(3), dc.ones(4))


@pytest.mark.parametrize("shape", [(5, 3), (3,), (2, 5, 3), (4, 3)])
def test_linear_layer_names_itself_and_the_expected_size(shape: tuple[int, ...]) -> None:
    message = (
        "Linear(in_features=4, out_features=2): expected input of shape (..., 4), "
        f"got last dimension 3 (input shape {shape})"
    )
    for x in (dc.ones(*shape), np.ones(shape, np.float32)):
        with pytest.raises(ValueError, match=re.escape(message)):
            nn.Linear(4, 2)(x)


def test_linear_layer_rejects_0d_input() -> None:
    with pytest.raises(ValueError, match=re.escape("got a 0-d input (input shape ())")):
        nn.Linear(4, 2)(dc.tensor(1.0))


def test_the_failing_layer_of_a_model_can_be_identified() -> None:
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(6, 2))
    with pytest.raises(ValueError, match=re.escape("Linear(in_features=6, out_features=2)")):
        model(dc.ones(5, 4))


def test_functional_linear_names_the_weight_as_the_caller_passed_it() -> None:
    message = "linear: expected input of shape (..., 4) for weight shape (2, 4), got shape (5, 3)"
    with pytest.raises(ValueError, match=re.escape(message)):
        F.linear(dc.ones(5, 3), dc.ones(2, 4))
    with pytest.raises(ValueError, match=re.escape("got shape ()")):
        F.linear(dc.tensor(1.0), dc.ones(2, 4))


def test_conv2d_names_input_and_weight_channels() -> None:
    message = "conv2d: input has 1 channels but weight shape (4, 3, 3, 3) expects 3"
    with pytest.raises(ValueError, match=re.escape(message)):
        nn.Conv2d(3, 4, 3)(dc.ones(1, 1, 8, 8))
