"""nn.init vs torch.nn.init (D18). Random streams differ (D21), so the gains are compared exactly
and the initialisers by the statistics of large draws."""

import math

import numpy as np
import pytest

import diffcore as dc
from diffcore import nn
from diffcore.nn import init

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

# ~250k samples per draw: the sample std has a relative standard error of about 0.14%, and the
# max |x| of a uniform draw is within ~1e-5 of the bound. 1% relative is > 7 sigma, yet any wrong
# formula factor (sqrt(2), sqrt(3), fan_in vs fan_out) is far outside it.
REL = 0.01
SHAPES = [(500, 500), (40, 25, 15, 15)]

GAINS = [
    ("linear", None),
    ("conv1d", None),
    ("conv2d", None),
    ("conv3d", None),
    ("conv_transpose1d", None),
    ("conv_transpose2d", None),
    ("conv_transpose3d", None),
    ("sigmoid", None),
    ("tanh", None),
    ("relu", None),
    ("leaky_relu", None),
    ("leaky_relu", 0.2),
    ("leaky_relu", 0),
    ("selu", None),
]


@pytest.mark.parametrize(("name", "param"), GAINS)
def test_calculate_gain_equals_torch(name: str, param) -> None:
    assert init.calculate_gain(name, param) == torch.nn.init.calculate_gain(name, param)


@pytest.mark.parametrize("shape", SHAPES)
def test_fans_equal_torch(shape: tuple[int, ...]) -> None:
    expected = torch.nn.init._calculate_fan_in_and_fan_out(torch.empty(shape))
    assert init._fans(nn.Parameter(np.zeros(shape))) == expected


def _pair(dc_fn, t_fn, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    dc.manual_seed(0)
    torch.manual_seed(0)
    d = dc_fn(nn.Parameter(np.zeros(shape))).data
    t = t_fn(torch.empty(shape, dtype=torch.float64)).numpy()
    return d, t


CASES = {
    "uniform": (
        lambda p: init.uniform_(p, -0.5, 1.5),
        lambda t: torch.nn.init.uniform_(t, -0.5, 1.5),
    ),
    "normal": (lambda p: init.normal_(p, 0.3, 2.0), lambda t: torch.nn.init.normal_(t, 0.3, 2.0)),
    "xavier_uniform": (
        lambda p: init.xavier_uniform_(p, gain=1.7),
        lambda t: torch.nn.init.xavier_uniform_(t, gain=1.7),
    ),
    "xavier_normal": (
        lambda p: init.xavier_normal_(p, gain=1.7),
        lambda t: torch.nn.init.xavier_normal_(t, gain=1.7),
    ),
}
for _mode in ("fan_in", "fan_out"):
    for _nl, _a in (("relu", 0.0), ("leaky_relu", 0.0), ("leaky_relu", math.sqrt(5)), ("tanh", 0)):
        for _kind in ("uniform", "normal"):
            CASES[f"kaiming_{_kind}-{_mode}-{_nl}-{_a:.2f}"] = (
                lambda p, k=_kind, m=_mode, n=_nl, a=_a: getattr(init, f"kaiming_{k}_")(
                    p, a=a, mode=m, nonlinearity=n
                ),
                lambda t, k=_kind, m=_mode, n=_nl, a=_a: getattr(torch.nn.init, f"kaiming_{k}_")(
                    t, a=a, mode=m, nonlinearity=n
                ),
            )


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("case", sorted(CASES))
def test_initialiser_statistics_match_torch(case: str, shape: tuple[int, ...]) -> None:
    d, t = _pair(*CASES[case], shape)
    scale = t.std()
    np.testing.assert_allclose(d.std(), scale, rtol=REL)
    assert abs(d.mean() - t.mean()) < REL * scale + 0.01 * abs(t.mean())
    if "uniform" in case:
        np.testing.assert_allclose(d.min(), t.min(), rtol=REL, atol=REL * scale)
        np.testing.assert_allclose(d.max(), t.max(), rtol=REL, atol=REL * scale)


def test_constant_fills_equal_torch() -> None:
    for d_fn, t_fn in (
        (lambda p: init.constant_(p, 0.25), lambda t: torch.nn.init.constant_(t, 0.25)),
        (init.zeros_, torch.nn.init.zeros_),
        (init.ones_, torch.nn.init.ones_),
    ):
        d, t = _pair(d_fn, t_fn, (3, 4))
        np.testing.assert_array_equal(d, t)
