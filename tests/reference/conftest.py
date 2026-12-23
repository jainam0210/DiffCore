"""Shared helpers for torch reference tests (D27, D65). torch is imported lazily so this file never
breaks collection when the ``ref`` extra is absent; each test module calls importorskip."""

from collections.abc import Callable, Collection, Sequence
from typing import Any

import numpy as np
import pytest

import diffcore as dc
from diffcore.testing import FLOAT32_TOL, FLOAT64_TOL, assert_close

TOLERANCES = {np.float64: FLOAT64_TOL, np.float32: FLOAT32_TOL}


def reduction_tol(expected: Any, tol: dict[str, float]) -> dict[str, float]:
    """D65: a tolerance heuristic for float32 values that are sums of mixed-sign terms.

    Summing n float32 terms in a different order (NumPy vs torch, AVX2 vs AVX-512, one BLAS
    kernel vs another) changes the result by up to a few ulps of ``sum(|terms|)``, not of the
    result. When the terms cancel, an entry can be small next to that sum: the CI failure that
    led to this rule was a conv2d bias gradient of -0.0553 summing 84 terms with
    ``sum(|terms|) = 64.9``, where both frameworks were within 0.2 ulp of 64.9 (1.4e-6) of the
    exact value, yet D27's per-entry allowance was 1e-6 + 1e-5 * 0.0553 = 1.55e-6. So for such
    values atol is scaled to the array's largest finite entry, ``rtol * max|expected|``, which
    stands in for ``sum(|terms|)``. This is a heuristic, not an error bound: when the terms cancel
    in every entry, the largest output can be far smaller than the summands. It is never tighter
    than ``tol``'s own atol. Any other dtype gets ``tol`` unchanged, so float64 keeps D27's
    exact tolerances. Use it only for sums (conv, linear, matmul and dot, sum/mean/var/std,
    avg_pool, batch_norm and layer_norm); elementwise ops keep FLOAT32_TOL."""
    if isinstance(expected, dc.Tensor):
        e = expected.data
    elif hasattr(expected, "detach"):  # a torch tensor
        e = expected.detach().numpy()
    else:
        e = np.asarray(expected)
    if e.dtype != np.float32:
        return tol
    finite = np.abs(e[np.isfinite(e)])
    scale = float(finite.max()) if finite.size else 0.0
    return {"rtol": tol["rtol"], "atol": max(tol["atol"], tol["rtol"] * scale)}


def compare_with_torch(
    dc_fn: Callable[..., dc.Tensor],
    torch_fn: Callable[..., Any],
    arrays: Sequence[np.ndarray],
    dtype: type,
    seed: int = 0,
    tol: dict[str, float] | None = None,
    reduced: Collection[int | str] = (),
) -> None:
    """Run both frameworks on identical inputs and an identical random upstream gradient;
    compare forward values (including dtype) and every input gradient.

    ``reduced`` names the comparisons that are sums of mixed-sign terms: ``"out"`` for the
    forward value and input indices for gradients. In float32 those use :func:`reduction_tol`."""
    import torch

    tol = tol or TOLERANCES[dtype]

    def check(name: int | str, actual: Any, expected: Any) -> None:
        assert_close(actual, expected, **(reduction_tol(expected, tol) if name in reduced else tol))

    arrays = [np.asarray(a, dtype=dtype) for a in arrays]
    dc_in = [dc.tensor(a, requires_grad=True) for a in arrays]
    t_in = [torch.tensor(a, requires_grad=True) for a in arrays]
    out = dc_fn(*dc_in)
    t_out = torch_fn(*t_in)
    check("out", out, t_out)
    upstream = np.random.default_rng(seed).standard_normal(out.shape).astype(out.dtype)
    out.backward(upstream)
    t_out.backward(torch.from_numpy(upstream.copy()))
    for i, (d, t) in enumerate(zip(dc_in, t_in, strict=True)):
        assert d.grad is not None, f"input {i}: DiffCore produced no gradient"
        check(i, d.grad, t.grad)


@pytest.fixture
def compare() -> Callable[..., None]:
    """The :func:`compare_with_torch` helper (a fixture because conftest is not importable
    under ``--import-mode=importlib``)."""
    return compare_with_torch


@pytest.fixture(name="reduction_tol")
def reduction_tol_fixture() -> Callable[..., dict[str, float]]:
    """The :func:`reduction_tol` helper, for tests that call ``assert_close`` directly."""
    return reduction_tol


@pytest.fixture(params=[np.float64, np.float32], ids=["float64", "float32"])
def dtype(request: pytest.FixtureRequest) -> type:
    return request.param
