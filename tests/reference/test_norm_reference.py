"""BatchNorm1d / batch_norm and LayerNorm / layer_norm vs torch (D16, D27) with copied weights.

Both layers are composed from several differentiable ops (mean, two-pass var, sub, add, sqrt, div,
mul), so float64 uses D27's fused multi-step tolerance FLOAT64_FUSED_TOL; float32 uses
FLOAT32_TOL. Every value compared derives from a batch or feature mean of mixed-sign terms, and the
parameter gradients are sums over the batch, so in float32 every comparison goes through D65's
``reduction_tol``."""

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn
from diffcore.testing import FLOAT32_TOL, FLOAT64_FUSED_TOL, assert_close

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

TOL = {np.float64: FLOAT64_FUSED_TOL, np.float32: FLOAT32_TOL}
RNG = np.random.default_rng(41)


def to_dtype(module: nn.Module, dtype: type) -> nn.Module:
    """Cast parameters and floating buffers (layers default to float32)."""
    for mod in module.modules():
        for name, p in list(mod._parameters.items()):
            setattr(mod, name, nn.Parameter(p.data.astype(dtype)))
        for name, b in list(mod._buffers.items()):
            if b is not None and b.dtype.kind == "f":
                mod._buffers[name] = b.astype(dtype)
    return module


def randomise_affine(module: nn.Module, t_module: "torch.nn.Module", dtype: type) -> None:
    """Non-trivial weight and bias (defaults are ones and zeros), copied into torch."""
    if module.weight is None:
        return
    shape = module.weight.shape
    module.weight = nn.Parameter(RNG.uniform(0.5, 1.5, shape).astype(dtype))
    module.bias = nn.Parameter(RNG.standard_normal(shape).astype(dtype))
    with torch.no_grad():
        t_module.weight.copy_(torch.from_numpy(module.weight.data))
        t_module.bias.copy_(torch.from_numpy(module.bias.data))


def torch_dtype(dtype: type) -> "torch.dtype":
    return torch.float64 if dtype is np.float64 else torch.float32


def step(module, t_module, x_np, tol, reduction_tol) -> None:
    """One forward and backward with identical input and upstream gradient; compare output,
    input gradient and parameter gradients, then clear the gradients."""
    x = dc.tensor(x_np, requires_grad=True)
    tx = torch.tensor(x_np, requires_grad=True)
    out, t_out = module(x), t_module(tx)
    assert_close(out, t_out, **reduction_tol(t_out, tol))
    up = RNG.standard_normal(out.shape).astype(x_np.dtype)
    out.backward(up)
    t_out.backward(torch.from_numpy(up))
    assert_close(x.grad, tx.grad, **reduction_tol(tx.grad, tol))
    for name, p in module.named_parameters():
        t_grad = dict(t_module.named_parameters())[name].grad
        assert_close(p.grad, t_grad, **reduction_tol(t_grad, tol))
    module.zero_grad()
    t_module.zero_grad()


def assert_buffers_match(module, t_module, tol, reduction_tol) -> None:
    t_buffers = dict(t_module.named_buffers())
    assert sorted(dict(module.named_buffers())) == sorted(t_buffers)
    for name, b in module.named_buffers():
        if b.dtype.kind == "f":
            assert_close(b, t_buffers[name], **reduction_tol(t_buffers[name], tol))
        else:
            assert b.dtype == np.int64 and int(b) == int(t_buffers[name])


# ------------------------------------------------------------------ BatchNorm1d
@pytest.mark.parametrize("momentum", [0.1, 0.3])
@pytest.mark.parametrize(
    ("affine", "track"), [(True, True), (False, True), (True, False), (False, False)]
)
def test_batchnorm1d_five_training_steps_then_eval(
    dtype, momentum, affine, track, reduction_tol
) -> None:
    """Five training steps (outputs, all gradients, running stats and num_batches_tracked after
    each), then eval mode, which uses the running stats (or batch stats without them)."""
    bn = to_dtype(
        nn.BatchNorm1d(4, momentum=momentum, affine=affine, track_running_stats=track), dtype
    )
    t_bn = torch.nn.BatchNorm1d(4, momentum=momentum, affine=affine, track_running_stats=track)
    t_bn = t_bn.to(torch_dtype(dtype))
    randomise_affine(bn, t_bn, dtype)
    tol = TOL[dtype]
    for _ in range(5):
        x = (RNG.standard_normal((6, 4)) * RNG.uniform(0.5, 3.0, 4) + RNG.normal(0, 2, 4)).astype(
            dtype
        )
        step(bn, t_bn, x, tol, reduction_tol)
        assert_buffers_match(bn, t_bn, tol, reduction_tol)
    bn.eval()
    t_bn.eval()
    for batch in (6, 1):  # eval accepts a single sample
        x = RNG.standard_normal((batch, 4)).astype(dtype)
        if batch == 1 and not track:
            continue  # without running stats eval uses batch stats, which need N > 1
        step(bn, t_bn, x, tol, reduction_tol)
        assert_buffers_match(bn, t_bn, tol, reduction_tol)  # eval never updates the stats


def test_batchnorm1d_state_dict_keys_match_torch() -> None:
    for kwargs in ({}, {"affine": False}, {"track_running_stats": False}):
        bn, t_bn = nn.BatchNorm1d(3, **kwargs), torch.nn.BatchNorm1d(3, **kwargs)
        assert list(bn.state_dict()) == list(t_bn.state_dict()), kwargs
        for name, value in bn.state_dict().items():
            t_value = t_bn.state_dict()[name].numpy()
            assert value.shape == t_value.shape and value.dtype == t_value.dtype, name
            np.testing.assert_array_equal(value, t_value)


def test_batchnorm1d_loads_a_torch_state_dict() -> None:
    t_bn = torch.nn.BatchNorm1d(3).double()
    t_bn.train()
    for _ in range(3):
        t_bn(torch.randn(5, 3, dtype=torch.float64))
    bn = to_dtype(nn.BatchNorm1d(3), np.float64)
    bn.load_state_dict({k: v.numpy() for k, v in t_bn.state_dict().items()})
    bn.eval()
    t_bn.eval()
    x = RNG.standard_normal((4, 3))
    assert_close(bn(dc.tensor(x)), t_bn(torch.from_numpy(x)).detach(), **FLOAT64_FUSED_TOL)
    assert int(bn.num_batches_tracked) == 3


@pytest.mark.parametrize("training", [True, False])
def test_functional_batch_norm_matches_torch(compare, dtype, training, reduction_tol) -> None:
    rm, rv = RNG.standard_normal(3), RNG.uniform(0.5, 2.0, 3)
    rm_t, rv_t = torch.tensor(rm.astype(dtype)), torch.tensor(rv.astype(dtype))
    rm_d, rv_d = rm.astype(dtype), rv.astype(dtype)
    compare(
        lambda x, w, b: F.batch_norm(x, rm_d, rv_d, w, b, training, 0.2, 1e-3),
        lambda x, w, b: torch.nn.functional.batch_norm(x, rm_t, rv_t, w, b, training, 0.2, 1e-3),
        [RNG.standard_normal((5, 3)) * 2, RNG.uniform(0.5, 1.5, 3), RNG.standard_normal(3)],
        dtype,
        tol=TOL[dtype],
        reduced=("out", 0, 1, 2),
    )
    # updated in place in training, untouched in eval
    assert_close(rm_d, rm_t, **reduction_tol(rm_t, TOL[dtype]))
    assert_close(rv_d, rv_t, **reduction_tol(rv_t, TOL[dtype]))


# ------------------------------------------------------------------ LayerNorm
@pytest.mark.parametrize(
    ("x_shape", "normalized_shape"),
    [((5, 4), 4), ((2, 3, 4), 4), ((2, 3, 4), (3, 4)), ((2, 2, 3, 4), (3, 4)), ((3, 4), (3, 4))],
    ids=str,
)
@pytest.mark.parametrize("affine", [True, False])
def test_layernorm_matches_torch(dtype, x_shape, normalized_shape, affine, reduction_tol) -> None:
    ln = to_dtype(nn.LayerNorm(normalized_shape, elementwise_affine=affine), dtype)
    t_ln = torch.nn.LayerNorm(normalized_shape, elementwise_affine=affine).to(torch_dtype(dtype))
    randomise_affine(ln, t_ln, dtype)
    x = (RNG.standard_normal(x_shape) * 3 + 1).astype(dtype)
    step(ln, t_ln, x, TOL[dtype], reduction_tol)
    ln.eval()
    t_ln.eval()
    step(ln, t_ln, x, TOL[dtype], reduction_tol)  # eval is identical: no running stats


def test_functional_layer_norm_matches_torch(compare, dtype) -> None:
    compare(
        lambda x, w, b: F.layer_norm(x, (2, 3), w, b, 1e-3),
        lambda x, w, b: torch.nn.functional.layer_norm(x, (2, 3), w, b, 1e-3),
        [
            RNG.standard_normal((4, 2, 3)),
            RNG.uniform(0.5, 1.5, (2, 3)),
            RNG.standard_normal((2, 3)),
        ],
        dtype,
        tol=TOL[dtype],
        reduced=("out", 0, 1, 2),
    )
