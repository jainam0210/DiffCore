"""Shared helpers for torch reference tests (D27). torch is imported lazily so this file never
breaks collection when the ``ref`` extra is absent; each test module calls importorskip."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

import diffcore as dc
from diffcore.testing import FLOAT32_TOL, FLOAT64_TOL, assert_close

TOLERANCES = {np.float64: FLOAT64_TOL, np.float32: FLOAT32_TOL}


def compare_with_torch(
    dc_fn: Callable[..., dc.Tensor],
    torch_fn: Callable[..., Any],
    arrays: Sequence[np.ndarray],
    dtype: type,
    seed: int = 0,
    tol: dict[str, float] | None = None,
) -> None:
    """Run both frameworks on identical inputs and an identical random upstream gradient;
    compare forward values (including dtype) and every input gradient."""
    import torch

    tol = tol or TOLERANCES[dtype]
    arrays = [np.asarray(a, dtype=dtype) for a in arrays]
    dc_in = [dc.tensor(a, requires_grad=True) for a in arrays]
    t_in = [torch.tensor(a, requires_grad=True) for a in arrays]
    out = dc_fn(*dc_in)
    t_out = torch_fn(*t_in)
    assert_close(out, t_out, **tol)
    upstream = np.random.default_rng(seed).standard_normal(out.shape).astype(out.dtype)
    out.backward(upstream)
    t_out.backward(torch.from_numpy(upstream.copy()))
    for i, (d, t) in enumerate(zip(dc_in, t_in, strict=True)):
        assert d.grad is not None, f"input {i}: DiffCore produced no gradient"
        assert_close(d.grad, t.grad, **tol)


@pytest.fixture
def compare() -> Callable[..., None]:
    """The :func:`compare_with_torch` helper (a fixture because conftest is not importable
    under ``--import-mode=importlib``)."""
    return compare_with_torch


@pytest.fixture(params=[np.float64, np.float32], ids=["float64", "float32"])
def dtype(request: pytest.FixtureRequest) -> type:
    return request.param
