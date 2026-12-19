"""gradcheck catches wrong rules and reports useful diagnostics; assert_close semantics (D27)."""

import numpy as np
import pytest

import diffcore as dc
from diffcore.autograd import Context, Function
from diffcore.testing import GradcheckError, assert_close, gradcheck


class WrongSquare(Function):
    """x**2 with a deliberately wrong backward (3x instead of 2x)."""

    @staticmethod
    def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
        ctx.save_for_backward(a)
        return a * a

    @staticmethod
    def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        (a,) = ctx.saved_tensors
        return (g * 3 * a,)


def _x() -> dc.Tensor:
    return dc.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=dc.float64, requires_grad=True)


def test_gradcheck_passes_correct_rule_and_reports_errors() -> None:
    x = _x()
    result = gradcheck(lambda t: t * t, [x])
    assert result and result.passed
    assert result.max_abs_error < 1e-6
    assert x.grad is None  # restored


def test_gradcheck_detects_wrong_rule_with_diagnostics() -> None:
    x = _x()
    result = gradcheck(WrongSquare.apply, [x], raise_exception=False)
    assert not result
    w = result.worst
    assert w["input_index"] == 0
    assert w["element_index"] == (1, 1)  # largest |x| gives the largest error: 3*3 vs 2*3
    assert w["output_index"] == (1, 1)
    assert w["analytic"] == pytest.approx(9.0)
    assert w["numeric"] == pytest.approx(6.0, rel=1e-6)
    assert w["abs_error"] == pytest.approx(3.0, rel=1e-6)
    assert w["rel_error"] == pytest.approx(0.5, rel=1e-6)
    with pytest.raises(GradcheckError, match=r"FAILED.*input 0 element \(1, 1\)"):
        gradcheck(WrongSquare.apply, [x])


def test_gradcheck_restores_existing_grads() -> None:
    x = _x()
    x.grad = np.full((2, 2), 7.0)
    gradcheck(lambda t: t.sum(), [x])
    np.testing.assert_array_equal(x.grad, np.full((2, 2), 7.0))


def test_gradcheck_requires_float64_and_grad_inputs() -> None:
    with pytest.raises(TypeError, match="float64"):
        gradcheck(lambda t: t * 2, [dc.tensor([1.0], requires_grad=True)])
    with pytest.raises(ValueError, match="requires_grad"):
        gradcheck(lambda t: t * 2, [dc.tensor([1.0], dtype=dc.float64)])


def test_gradcheck_with_constant_and_scalar_inputs() -> None:
    x = _x()
    c = dc.tensor([[2.0, 3.0], [4.0, 5.0]], dtype=dc.float64)
    assert gradcheck(lambda a, b, s: a * b + s, [x, c, 1.5])


def test_gradcheck_output_independent_of_input() -> None:
    x = _x()
    y = dc.tensor([1.0, 2.0], dtype=dc.float64)
    assert gradcheck(lambda a, b: b * 2, [x, y])


def test_assert_close() -> None:
    assert_close(dc.tensor([1.0, 2.0]), np.array([1.0, 2.0], np.float32), rtol=0, atol=0)
    with pytest.raises(AssertionError, match="dtype"):
        assert_close(dc.tensor([1.0]), np.array([1.0]), rtol=0, atol=0)
    assert_close(dc.tensor([1.0]), np.array([1.0]), rtol=0, atol=0, check_dtype=False)
    with pytest.raises(AssertionError, match="shape"):
        assert_close(np.ones(2), np.ones(3), rtol=0, atol=0)
    with pytest.raises(AssertionError):
        assert_close(np.ones(2), np.ones(2) + 1e-3, rtol=1e-5, atol=1e-6)
    assert_close(np.array([np.nan]), np.array([np.nan]), rtol=0, atol=0)
