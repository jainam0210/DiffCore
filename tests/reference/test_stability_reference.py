"""Every case of scripts/ops_stability.py (the source of the docs/OPS.md stability table)
against PyTorch: values and the gradient of the first output element, nan/inf positions
included (SPEC 3.3, D14, D27)."""

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import diffcore as dc
from diffcore.testing import FLOAT32_TOL, FLOAT64_TOL, assert_close

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

_SPEC = importlib.util.spec_from_file_location(
    "ops_stability", Path(__file__).resolve().parents[2] / "scripts" / "ops_stability.py"
)
SCRIPT = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = SCRIPT  # dataclasses resolve annotations through sys.modules
_SPEC.loader.exec_module(SCRIPT)
CASES = {c.id: c for c in SCRIPT.CASES}
# D85: at this offset torch's float32 gradient exp(x - out) is off by 2e-4 relative, because out
# has rounded log(2) away. DiffCore's is compared with torch's own float64 gradient instead.
FLOAT64_GRADIENT = {"logsumexp_big"}


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_stability_case_matches_torch(case_id: str) -> None:
    case = CASES[case_id]
    tol = FLOAT64_TOL if case.dtype == "float64" else FLOAT32_TOL
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        xs = [dc.tensor(v, dtype=case.dtype, requires_grad=True) for v in case.inputs]
        ts = [
            torch.tensor(v, dtype=getattr(torch, case.dtype), requires_grad=True)
            for v in case.inputs
        ]
        out, t_out = case.dc_fn(*xs), case.torch_fn(torch, *ts)
        assert_close(out, t_out, **tol)
        seed = np.zeros(out.shape, out.dtype)
        seed.flat[0] = 1
        out.backward(seed)
        t_out.backward(torch.from_numpy(seed.copy()))
    if case_id in FLOAT64_GRADIENT:
        ts = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in case.inputs]
        case.torch_fn(torch, *ts).backward(torch.from_numpy(seed.astype(np.float64)))
    for x, t in zip(xs, ts, strict=True):
        assert_close(x.grad, t.grad, **tol, check_dtype=case_id not in FLOAT64_GRADIENT)
