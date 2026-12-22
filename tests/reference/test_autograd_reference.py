"""Composite graphs against PyTorch: shared nodes and a 2-layer MLP with MSE (D27)."""

import numpy as np
import pytest

import diffcore as dc

torch = pytest.importorskip("torch")
from diffcore.testing import FLOAT64_TOL, assert_close  # noqa: E402

pytestmark = pytest.mark.reference


def test_x_times_x_plus_x(dtype: type, compare) -> None:
    x = np.array([-1.5, 0.0, 2.0, 3.0])
    compare(lambda a: a * a + a, lambda a: a * a + a, [x], dtype)


def test_shared_subexpression(dtype: type, compare) -> None:
    x = np.array([[0.5, -1.0], [1.5, 2.0]])

    def f(a):  # type: ignore[no-untyped-def]
        h = (a * 2).exp()
        return (h * h + h / (a * a + 1)).sum(axis=0)

    compare(f, f, [x], dtype)


def test_two_layer_mlp_mse_forward_backward(dtype: type, compare) -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, 5)).astype(dtype)
    y = rng.standard_normal((16, 2)).astype(dtype)
    w1 = rng.standard_normal((8, 5)) * 0.5
    b1 = rng.standard_normal(8) * 0.1
    w2 = rng.standard_normal((2, 8)) * 0.5
    b2 = rng.standard_normal(2) * 0.1

    def dc_mlp(w1_, b1_, w2_, b2_):  # type: ignore[no-untyped-def]
        h = (dc.tensor(x) @ w1_.T + b1_).relu()
        return ((h @ w2_.T + b2_ - dc.tensor(y)) ** 2).mean()

    def torch_mlp(w1_, b1_, w2_, b2_):  # type: ignore[no-untyped-def]
        h = torch.relu(torch.from_numpy(x) @ w1_.T + b1_)
        return torch.nn.functional.mse_loss(h @ w2_.T + b2_, torch.from_numpy(y))

    # Passes at the strict single-op tolerances; D27's looser fused tolerance is not needed. Every
    # parameter gradient is a sum over the batch of mixed-sign terms (D65 in float32).
    compare(dc_mlp, torch_mlp, [w1, b1, w2, b2], dtype, reduced=(0, 1, 2, 3))


def test_gradient_accumulation_matches_torch() -> None:
    a = np.array([1.0, -2.0, 3.0])
    x = dc.tensor(a, dtype=dc.float64, requires_grad=True)
    t = torch.tensor(a, requires_grad=True)
    for _ in range(3):
        (x * x).sum().backward()
        (t * t).sum().backward()
    assert_close(x.grad, t.grad, **FLOAT64_TOL)
