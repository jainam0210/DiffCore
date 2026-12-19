"""nn.init (D18): torch formulas, checked analytically on large draws."""

import math

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn
from diffcore.nn import init

# Sample statistics on 250k draws: the sample std has relative standard error ~1/sqrt(2N) =
# 0.14%, so 1% relative tolerance is > 7 sigma and still catches any wrong formula factor.
SHAPE = (500, 500)
REL = 0.01


def _param(shape=SHAPE, dtype=np.float64) -> nn.Parameter:
    return nn.Parameter(np.zeros(shape, dtype=dtype))


@pytest.mark.parametrize(
    ("name", "param", "expected"),
    [
        ("linear", None, 1.0),
        ("conv2d", None, 1.0),
        ("conv_transpose3d", None, 1.0),
        ("sigmoid", None, 1.0),
        ("tanh", None, 5.0 / 3),
        ("relu", None, math.sqrt(2.0)),
        ("leaky_relu", None, math.sqrt(2.0 / (1 + 0.01**2))),
        ("leaky_relu", 0.2, math.sqrt(2.0 / (1 + 0.2**2))),
        ("leaky_relu", 0, math.sqrt(2.0)),
        ("selu", None, 0.75),
    ],
)
def test_calculate_gain(name: str, param, expected: float) -> None:
    assert init.calculate_gain(name, param) == pytest.approx(expected, rel=1e-15)


def test_calculate_gain_errors() -> None:
    with pytest.raises(ValueError, match="unsupported nonlinearity"):
        init.calculate_gain("swish")
    with pytest.raises(ValueError, match="not a valid number"):
        init.calculate_gain("leaky_relu", "big")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a valid number"):
        init.calculate_gain("leaky_relu", True)


def test_fans_follow_torch() -> None:
    assert init._fans(_param((3, 5))) == (5, 3)
    assert init._fans(_param((8, 4, 3, 2))) == (4 * 6, 8 * 6)
    with pytest.raises(ValueError, match="fewer than 2 dimensions"):
        init.xavier_uniform_(_param((5,)))
    with pytest.raises(ValueError, match="fewer than 2 dimensions"):
        init.kaiming_normal_(_param(()))


def test_uniform_and_normal_statistics() -> None:
    dc.manual_seed(0)
    u = init.uniform_(_param(), -2.0, 4.0).data
    assert u.min() >= -2.0 and u.max() < 4.0
    assert u.mean() == pytest.approx(1.0, abs=0.02)
    assert u.std() == pytest.approx(6 / math.sqrt(12), rel=REL)
    n = init.normal_(_param(), 3.0, 0.5).data
    assert n.mean() == pytest.approx(3.0, abs=0.005)
    assert n.std() == pytest.approx(0.5, rel=REL)


def test_constant_zeros_ones() -> None:
    p = _param((2, 3))
    assert np.all(init.constant_(p, 2.5).data == 2.5)
    assert np.all(init.zeros_(p).data == 0.0)
    assert np.all(init.ones_(p).data == 1.0)


@pytest.mark.parametrize("shape", [(400, 600), (64, 32, 5, 5)])
@pytest.mark.parametrize("gain", [1.0, 2.0])
def test_xavier(shape: tuple[int, ...], gain: float) -> None:
    dc.manual_seed(1)
    fan_in, fan_out = init._fans(_param(shape))
    a = gain * math.sqrt(6.0 / (fan_in + fan_out))
    u = init.xavier_uniform_(_param(shape), gain=gain).data
    assert np.abs(u).max() <= a and np.abs(u).max() > 0.99 * a
    assert u.std() == pytest.approx(a / math.sqrt(3), rel=REL)
    n = init.xavier_normal_(_param(shape), gain=gain).data
    assert n.std() == pytest.approx(gain * math.sqrt(2.0 / (fan_in + fan_out)), rel=REL)


@pytest.mark.parametrize("mode", ["fan_in", "fan_out"])
@pytest.mark.parametrize(
    ("nonlinearity", "a"), [("relu", 0.0), ("leaky_relu", 0.0), ("leaky_relu", 0.3), ("tanh", 0.0)]
)
@pytest.mark.parametrize("shape", [(300, 800), (64, 32, 5, 5)])
def test_kaiming(mode: str, nonlinearity: str, a: float, shape: tuple[int, ...]) -> None:
    dc.manual_seed(2)
    fan_in, fan_out = init._fans(_param(shape))
    fan = fan_in if mode == "fan_in" else fan_out
    std = init.calculate_gain(nonlinearity, a) / math.sqrt(fan)
    u = init.kaiming_uniform_(_param(shape), a=a, mode=mode, nonlinearity=nonlinearity).data
    bound = math.sqrt(3.0) * std
    assert np.abs(u).max() <= bound and np.abs(u).max() > 0.99 * bound
    assert u.std() == pytest.approx(std, rel=REL)
    n = init.kaiming_normal_(_param(shape), a=a, mode=mode, nonlinearity=nonlinearity).data
    assert n.std() == pytest.approx(std, rel=REL)
    assert abs(n.mean()) < 0.01 * std


def test_kaiming_bad_mode() -> None:
    with pytest.raises(ValueError, match="mode must be"):
        init.kaiming_uniform_(_param((2, 2)), mode="fan_avg")


def test_kaiming_zero_fan_raises() -> None:
    with pytest.raises(ValueError, match="fan_in == 0"):
        init.kaiming_normal_(_param((3, 0)))


def test_initialisers_keep_identity_dtype_and_build_no_graph() -> None:
    p = _param((10, 10), dtype=np.float32)
    data = p.data
    for fn in (init.xavier_uniform_, init.xavier_normal_, init.kaiming_uniform_, init.normal_):
        assert fn(p) is p
        assert p.data is data and p.dtype == np.float32
        assert p.is_leaf and p.grad is None


def test_global_seed_and_explicit_generator_determinism() -> None:
    dc.manual_seed(7)
    a = init.normal_(_param((4, 4))).data.copy()
    dc.manual_seed(7)
    b = init.normal_(_param((4, 4))).data.copy()
    np.testing.assert_array_equal(a, b)
    g1, g2 = np.random.default_rng(5), np.random.default_rng(5)
    c = init.kaiming_uniform_(_param((4, 4)), generator=g1).data
    dc.manual_seed(99)  # the global stream must not matter when a generator is passed
    d = init.kaiming_uniform_(_param((4, 4)), generator=g2).data
    np.testing.assert_array_equal(c, d)
