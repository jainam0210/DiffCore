"""leaky_relu, sigmoid, tanh, softmax and log_softmax against PyTorch, including kinks, extreme
logits and non-finite rows (D12, D14, D27)."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F

torch = pytest.importorskip("torch")
TF = torch.nn.functional

pytestmark = pytest.mark.reference

RNG = np.random.default_rng(41)


def u(shape: tuple[int, ...], low: float = -3.0, high: float = 3.0) -> np.ndarray:
    return RNG.uniform(low, high, shape)


@pytest.mark.parametrize("slope", [0.01, 0.2, -0.3])
def test_leaky_relu_including_zero(slope: float, dtype: type, compare) -> None:
    x = np.concatenate([u((10,)), [0.0, -0.0, np.nan]])
    compare(lambda a: F.leaky_relu(a, slope), lambda a: TF.leaky_relu(a, slope), [x], dtype)


EXTREME = np.array([-1e4, -800.0, -100.0, -30.0, -1.0, 0.0, 1.0, 30.0, 100.0, 800.0, 1e4])


@pytest.mark.parametrize("name", ["sigmoid", "tanh"])
def test_sigmoid_tanh(name: str, dtype: type, compare) -> None:
    compare(getattr(dc, name), getattr(torch, name), [u((3, 4), -8.0, 8.0)], dtype)
    compare(getattr(F, name), getattr(torch, name), [EXTREME], dtype)


@pytest.mark.parametrize("axis", [-1, 0, 1])
@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_softmax_family(name: str, axis: int, dtype: type, compare) -> None:
    # The backward JVPs g - sum(g * s) and g - s * sum(g) contain a mixed-sign sum (D65).
    compare(
        lambda a: getattr(F, name)(a, axis=axis),
        lambda a: getattr(TF, name)(a, dim=axis),
        [u((2, 3, 4))],
        dtype,
        reduced=(0,),
    )
    compare(
        lambda a: getattr(a, name)(axis),
        lambda a: getattr(torch, name)(a, axis),
        [u((3, 4, 2))],
        dtype,
        reduced=(0,),
    )


@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_softmax_family_extreme_logits(name: str, dtype: type, compare) -> None:
    x = np.array([[1e4, 0.0, -1e4], [-1e4, -1e4, -1e4], [1e4, 1e4 - 1, 0.0], [5.0, 5.0, 5.0]])
    compare(lambda a: getattr(dc, name)(a, 1), lambda a: getattr(torch, name)(a, 1), [x], dtype)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_softmax_family_non_finite_rows(name: str, dtype: type, compare) -> None:
    x = np.array([[np.inf, 0.0, 1.0], [-np.inf, -np.inf, 0.0], [np.nan, 0.0, 1.0]])
    compare(lambda a: getattr(dc, name)(a, 1), lambda a: getattr(torch, name)(a, 1), [x], dtype)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_softmax_all_neg_inf_row(dtype: type, compare) -> None:
    x = np.array([[-np.inf, -np.inf, -np.inf], [0.0, 1.0, 2.0]])
    compare(lambda a: dc.softmax(a, 1), lambda a: torch.softmax(a, 1), [x], dtype)
    compare(lambda a: dc.log_softmax(a, 1), lambda a: torch.log_softmax(a, 1), [x], dtype)
