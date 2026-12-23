"""Numerical stability (SPEC 3.3, D14): logits of +-1e4, inputs near 0 for log and sqrt, all -inf
rows, nan/inf propagation. Every value quoted in the docs/OPS.md stability table comes from
docs/results/ops_stability.json (scripts/ops_stability.py); the last test keeps that file in
step with the code."""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F

ROOT = Path(__file__).resolve().parents[2]
BIG = [1e4, 0.0, -1e4]


def leaf(values: object, dtype: object = dc.float32) -> dc.Tensor:
    return dc.tensor(values, dtype=dtype, requires_grad=True)


def first_output_grad(out: dc.Tensor, x: dc.Tensor) -> np.ndarray:
    seed = np.zeros(out.shape, out.dtype)
    seed.flat[0] = 1
    out.backward(seed)
    assert x.grad is not None
    return x.grad


@pytest.mark.parametrize("dtype", [dc.float32, dc.float64])
def test_softmax_family_big_logits(dtype: object) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no overflow warnings either
        x = leaf(BIG, dtype)
        s = dc.softmax(x)
        np.testing.assert_array_equal(s.data, [1.0, 0.0, 0.0])
        assert np.all(np.isfinite(first_output_grad(s, x)))
        x = leaf(BIG, dtype)
        ls = dc.log_softmax(x)
        np.testing.assert_array_equal(ls.data, [0.0, -1e4, -2e4])
        np.testing.assert_array_equal(first_output_grad(ls, x), [0.0, 0.0, 0.0])
        x = leaf([BIG, [-1e4, -1e4, -1e4]], dtype)
        assert np.all(np.isfinite(dc.softmax(x, 1).data))
        np.testing.assert_allclose(dc.softmax(x, 1).data[1], [1 / 3] * 3, rtol=1e-6)


def test_logsumexp_big_and_neg_inf() -> None:
    x = leaf([1e4, 1e4], dc.float64)
    out = dc.logsumexp(x)
    np.testing.assert_allclose(out.item(), 1e4 + np.log(2), rtol=1e-15)
    out.backward()
    # normalised before the offset 1e4 is added back (D85), so only exp and log round
    np.testing.assert_allclose(x.grad, [0.5, 0.5], rtol=1e-15)
    x = leaf([[-np.inf, -np.inf], [0.0, -np.inf]], dc.float64)
    out = dc.logsumexp(x, axis=1)
    np.testing.assert_array_equal(out.data, [-np.inf, 0.0])  # -inf, not nan (D14)
    out.backward(np.ones(2))
    assert np.all(np.isnan(x.grad[0]))  # torch gives nan too (reference test)
    np.testing.assert_array_equal(x.grad[1], [1.0, 0.0])
    np.testing.assert_array_equal(dc.logsumexp(dc.zeros(0, dtype=dc.float64)).data, -np.inf)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_softmax_family_non_finite_rows() -> None:
    x = dc.tensor([[-np.inf, -np.inf, -np.inf], [-np.inf, 0.0, 1.0], [np.inf, 0.0, 1.0]])
    s = dc.softmax(x, 1).data
    assert np.all(np.isnan(s[0])) and np.all(np.isnan(s[2]))  # torch: nan as well
    np.testing.assert_allclose(s[1], [0.0, 1 / (1 + np.e), np.e / (1 + np.e)], rtol=1e-6)
    ls = dc.log_softmax(x, 1).data
    assert ls[1, 0] == -np.inf and np.all(np.isfinite(ls[1, 1:]))


def test_sigmoid_tanh_big_inputs() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for dtype in (dc.float32, dc.float64):
            x = leaf(BIG + [-800.0, 800.0], dtype)
            s = dc.sigmoid(x)
            np.testing.assert_array_equal(s.data, [1.0, 0.5, 0.0, 0.0, 1.0])
            s.backward(np.ones(5, dtype))
            np.testing.assert_array_equal(x.grad, [0.0, 0.25, 0.0, 0.0, 0.0])
            np.testing.assert_array_equal(dc.tanh(dc.tensor(BIG, dtype=dtype)).data, [1, 0, -1])


def test_bce_with_logits_big_logits() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, y = leaf(BIG), dc.tensor([0.0, 1.0, 1.0])
        loss = F.binary_cross_entropy_with_logits(x, y, "none")
        np.testing.assert_allclose(loss.data, [1e4, np.log(2), 1e4], rtol=1e-6)
        loss.backward(np.ones(3, np.float32))
        np.testing.assert_array_equal(x.grad, [1.0, -0.5, -1.0])


def test_cross_entropy_big_logits() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = leaf([BIG, BIG])
        loss = F.cross_entropy(x, dc.tensor([2, 0]))
        assert loss.item() == 1e4  # (2e4 + 0) / 2
        loss.backward()
        np.testing.assert_array_equal(x.grad, [[0.5, 0.0, -0.5], [0.0, 0.0, 0.0]])


def test_bce_probability_edges() -> None:
    p = leaf([0.0, 1.0, 0.0, 1.0], dc.float64)
    y = dc.tensor([1.0, 0.0, 0.0, 1.0], dtype=dc.float64)
    loss = F.binary_cross_entropy(p, y, "none")
    np.testing.assert_array_equal(loss.data, [100.0, 100.0, 0.0, 0.0])  # log clamped at -100
    loss.backward(np.ones(4))
    eps = float(np.float32(1e-12))  # torch's float32 epsilon
    np.testing.assert_array_equal(p.grad, [-1 / eps, 1 / eps, 0.0, 0.0])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_log_sqrt_near_zero() -> None:
    """Reported, not clipped (D12, D14): no epsilon is added anywhere."""
    x = leaf([0.0, 1e-300, -1.0], dc.float64)
    out = dc.log(x)
    assert out.data[0] == -np.inf and np.isnan(out.data[2])
    np.testing.assert_allclose(out.data[1], np.log(1e-300))
    out.backward(np.ones(3))
    assert x.grad[0] == np.inf and x.grad[2] == -1.0
    np.testing.assert_allclose(x.grad[1], 1e300, rtol=1e-15)  # 1/1e-300 is 1e300 within 1 ulp
    x = leaf([0.0, 1e-300, -1.0], dc.float64)
    out = dc.sqrt(x)
    np.testing.assert_array_equal(out.data[:2], [0.0, 1e-150])
    assert np.isnan(out.data[2])
    out.backward(np.ones(3))
    assert x.grad[0] == np.inf and np.isnan(x.grad[2])
    np.testing.assert_allclose(x.grad[1], 0.5e150)


def test_var_two_pass() -> None:
    x = leaf([1e9, 1e9 + 1, 1e9 + 2], dc.float64)
    out = dc.var(x)
    assert out.item() == 1.0  # E[x^2] - E[x]^2 would give 0 here
    out.backward()
    np.testing.assert_array_equal(x.grad, [-1.0, 0.0, 1.0])
    assert dc.std(x).item() == 1.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_nan_inf_propagation() -> None:
    x = leaf([np.nan, 1.0, -np.inf, np.inf], dc.float64)
    np.testing.assert_array_equal(dc.relu(x).data, [np.nan, 1.0, 0.0, np.inf])
    np.testing.assert_array_equal(dc.sigmoid(x).data, [np.nan, 1 / (1 + np.exp(-1.0)), 0, 1])
    np.testing.assert_array_equal(dc.tanh(x).data, [np.nan, np.tanh(1.0), -1.0, 1.0])
    np.testing.assert_array_equal(dc.abs(x).data, [np.nan, 1.0, np.inf, np.inf])
    np.testing.assert_array_equal(dc.clip(x, -1.0, 1.0).data, [np.nan, 1.0, -1.0, 1.0])
    np.testing.assert_array_equal(dc.maximum(x, 0.0).data, [np.nan, 1.0, 0.0, np.inf])
    assert np.isnan(dc.max(x).item()) and np.isnan(dc.min(x).item())
    assert np.isnan(dc.sum(x).item()) and np.isnan(dc.var(x).item())
    assert np.all(np.isnan(dc.softmax(x).data))
    assert dc.argmax(x).item() == 0  # nan counts as the maximum (torch)
    np.testing.assert_array_equal(dc.exp(dc.tensor([89.0, 710.0])).data, [np.inf, np.inf])
    np.testing.assert_array_equal(
        dc.exp(dc.tensor([89.0, 709.0], dtype=dc.float64)).data, np.exp([89.0, 709.0])
    )
    y = leaf([np.nan, 1.0], dc.float64)
    dc.max(dc.relu(y)).backward()
    assert np.all(np.isnan(y.grad))  # nan in the slice: nan gradient for the slice (torch)


def _load_script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "ops_stability", ROOT / "scripts" / "ops_stability.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def _same(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        if isinstance(x, str) or isinstance(y, str):
            if x != y:
                return False
        elif not np.isclose(x, y, rtol=1e-6, atol=0.0):  # libm may differ by ulps across CPUs
            return False
    return True


def test_committed_stability_report_matches_code() -> None:
    """docs/OPS.md copies docs/results/ops_stability.json; rerunning the script's cases must
    reproduce every committed value (hard rule 4: no fabricated numbers)."""
    script = _load_script()
    committed = json.loads((ROOT / "docs" / "results" / "ops_stability.json").read_text())
    by_id = {c["id"]: c for c in committed["cases"]}
    assert sorted(by_id) == sorted(c.id for c in script.CASES)
    for case in script.CASES:
        fresh, old = script.run_case(case), by_id[case.id]
        for key in ("value", "grad_of_first_output", "naive_value"):
            assert _same(fresh.get(key, []), old.get(key, [])), (case.id, key)
        assert fresh["test"] == old["test"]
        test_name = fresh["test"].split("::")[1]
        assert test_name in globals(), f"{case.id} names a missing test {test_name}"


# ----------------------------------------------------------- extreme but representable gradients
@pytest.mark.parametrize("b", [1e-25, 1e20, -1e25, 3e-30])
def test_division_gradient_does_not_square_the_denominator(b: float) -> None:
    """REVIEW R9: with a == b the gradient is -1/b, but b * b leaves the float32 range."""
    x = leaf([b])
    (x.detach() / x).backward()
    np.testing.assert_allclose(x.grad, [-1.0 / b], rtol=1e-6)


@pytest.mark.parametrize("shape", [(), (1,)])
def test_power_gradient_keeps_a_tensor_exponent_dtype(shape: tuple[int, ...]) -> None:
    """REVIEW R10: a 0-d float64 exponent promotes like a 1-d one; float32 a**-2 overflows."""
    x = leaf([1e-30])
    y = x ** dc.tensor(np.full(shape, -1.0))
    assert y.dtype == np.float64
    y.backward(np.array([1e-30]))
    np.testing.assert_allclose(x.grad, [-1e30], rtol=1e-6)
    x = leaf([1e-30])
    (x ** np.float64(-1.0)).backward(np.array([1e-30]))  # a typed scalar is strong too
    np.testing.assert_allclose(x.grad, [-1e30], rtol=1e-6)


def test_python_scalars_stay_weak_in_power_gradients() -> None:
    from diffcore.ops.elementwise import Pow

    x = np.array([0.5, 2.0], np.float32)
    for args, needs in (
        ((x, 3.0), (True, False)),
        ((2, x), (False, True)),
        ((2.0, x), (False, True)),
    ):
        node = Pow()
        out = Pow.forward(node, *args)
        node.needs_input_grad = needs
        grads = [g for g in Pow.backward(node, np.ones_like(out)) if g is not None]
        assert [g.dtype for g in grads] == [np.float32]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("offset", [0.0, 1e4, -1e4, 1e8, -1e8, 1e15, 1e30, -1e30])
def test_logsumexp_gradient_sums_to_the_upstream_gradient(dtype: type, offset: float) -> None:
    """REVIEW R11, D85: the gradient is g * softmax(x), so it sums to g whatever the offset, and
    equal entries share it equally. torch 2.16 gives [1, 1] for float32 [1e8, 1e8]."""
    x = leaf(np.array([[0.0, 0.0], [0.0, -np.inf], [0.0, -3.0]]) + offset, dtype)
    g = np.array([1.0, 3.0, -2.0], dtype)
    dc.logsumexp(x, axis=1).backward(g)
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(x.grad.sum(axis=1), g, rtol=8 * eps)
    np.testing.assert_allclose(x.grad[0], [0.5, 0.5], rtol=4 * eps)
    np.testing.assert_array_equal(x.grad[1], [3.0, 0.0])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_logsumexp_gradient_of_non_finite_slices_is_unchanged() -> None:
    inf, nan = np.inf, np.nan
    x = leaf(
        [[inf, 0.0, 1000.0], [-inf, -inf, -inf], [nan, 0.0, 1.0], [inf, inf, -inf]], dc.float64
    )
    dc.logsumexp(x, axis=1).backward(np.ones(4))
    np.testing.assert_array_equal(x.grad, [[nan, 0, 0], [nan] * 3, [nan] * 3, [nan, nan, 0]])


def test_relu_passes_the_gradient_at_nan() -> None:
    x = leaf([np.nan, -1.0, 0.0, 2.0])
    dc.relu(x).backward(np.full(4, 3.0, np.float32))
    np.testing.assert_array_equal(x.grad, [3.0, 0.0, 0.0, 3.0])
