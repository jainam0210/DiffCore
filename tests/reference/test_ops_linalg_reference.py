"""dot against PyTorch in float64 and float32 (D27)."""

import numpy as np
import pytest

import diffcore as dc

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference


@pytest.mark.parametrize("n", [1, 7, 100])
def test_dot(n: int, dtype: type, compare) -> None:
    rng = np.random.default_rng(n)
    a, b = rng.uniform(-2, 2, n), rng.uniform(-2, 2, n)
    # The value is a sum of n mixed-sign products (D65); the gradients are elementwise.
    compare(dc.dot, torch.dot, [a, b], dtype, reduced=("out",))
    compare(lambda x, y: x.dot(y), lambda x, y: x.dot(y), [a, b], dtype, reduced=("out",))
