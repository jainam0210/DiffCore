"""SPEC 3.1 broadcasting cases: every binary op routes gradients through unbroadcast (D10)."""

from collections.abc import Callable

import numpy as np
import pytest

import diffcore as dc
from diffcore.testing import gradcheck

RNG = np.random.default_rng(1)


def t(shape: tuple[int, ...]) -> dc.Tensor:
    """Positive values so div and pow are smooth."""
    return dc.tensor(RNG.uniform(0.5, 2.0, shape), dtype=dc.float64, requires_grad=True)


OPS: dict[str, Callable[[dc.Tensor, dc.Tensor], dc.Tensor]] = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "pow": lambda a, b: a**b,
}

CASES = {
    "scalar_to_tensor": ((), (3, 4)),
    "tensor_to_scalar": ((3, 4), ()),
    "vector_to_matrix": ((4,), (3, 4)),
    "column_to_matrix": ((3, 1), (3, 4)),
    "multiple_singleton_dims": ((1, 3, 1), (2, 3, 4)),
    "both_sides_singletons": ((2, 1, 4), (1, 3, 1)),
    "new_leading_dims": ((4,), (2, 3, 4)),
    "new_leading_and_singleton": ((3, 1), (2, 3, 4)),
    "size_one_vector": ((1,), (2, 3)),
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("op", sorted(OPS))
def test_broadcast_gradients(op: str, case: str) -> None:
    shape_a, shape_b = CASES[case]
    a, b = t(shape_a), t(shape_b)
    np.testing.assert_allclose(OPS[op](a, b).data, OPS[op](a.data, b.data))  # type: ignore[arg-type]
    assert gradcheck(OPS[op], [a, b])
    assert gradcheck(OPS[op], [b, a])  # broadcast on the other side


def test_bias_broadcasting_in_linear() -> None:
    x = dc.tensor(RNG.standard_normal((8, 5)), dtype=dc.float64)
    w, b = t((3, 5)), t((3,))
    out = x @ w.T + b
    assert out.shape == (8, 3)
    out.sum().backward()
    np.testing.assert_allclose(b.grad, np.full(3, 8.0))  # bias grad sums over the batch
    w.grad = b.grad = None
    assert gradcheck(lambda w_, b_: (x @ w_.T + b_).sum(axis=0), [w, b])


def test_python_scalar_broadcast() -> None:
    x = t((2, 3))
    for fn in OPS.values():
        assert gradcheck(lambda a, fn=fn: fn(a, 1.5), [x])
        assert gradcheck(lambda a, fn=fn: fn(1.5, a), [x])  # type: ignore[arg-type]


@pytest.mark.parametrize("op", sorted(OPS))
@pytest.mark.parametrize(
    ("shape_a", "shape_b"), [((2, 3), (4,)), ((2, 3), (3, 2)), ((5, 1, 3), (2, 4))]
)
def test_incompatible_shapes_raise(op: str, shape_a, shape_b) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        OPS[op](t(shape_a), t(shape_b))
