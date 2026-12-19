"""Step-2 shape ops against PyTorch in float64 and float32 (D27 tolerances)."""

import numpy as np
import pytest

import diffcore as dc

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.reference

RNG = np.random.default_rng(11)


def u(shape: tuple[int, ...]) -> np.ndarray:
    return RNG.uniform(-2.0, 2.0, shape)


CASES = {
    "swapaxes": ((2, 3, 4), lambda x: dc.swapaxes(x, 0, 2), lambda x: torch.transpose(x, 0, 2)),
    "swapaxes_method": ((2, 3), lambda x: x.swapaxes(1, 0), lambda x: x.swapaxes(1, 0)),
    "flatten_all": ((2, 3, 4), dc.flatten, torch.flatten),
    "flatten_mid": ((2, 3, 4, 5), lambda x: x.flatten(1, 2), lambda x: x.flatten(1, 2)),
    "flatten_0d": ((), dc.flatten, torch.flatten),
    "squeeze_all": ((1, 3, 1), dc.squeeze, torch.squeeze),
    "squeeze_axis": ((1, 3, 1), lambda x: x.squeeze(-1), lambda x: x.squeeze(-1)),
    "squeeze_tuple": ((1, 3, 1), lambda x: x.squeeze((0, 2)), lambda x: x.squeeze((0, 2))),
    "squeeze_non_unit_noop": ((2, 3), lambda x: x.squeeze(0), lambda x: x.squeeze(0)),
    "unsqueeze": ((2, 3), lambda x: x.unsqueeze(1), lambda x: x.unsqueeze(1)),
    "unsqueeze_neg": ((2, 3), lambda x: dc.unsqueeze(x, -1), lambda x: x.unsqueeze(-1)),
    "expand": ((3, 1), lambda x: x.expand(2, 3, 4), lambda x: x.expand(2, 3, 4)),
    "broadcast_to": ((4,), lambda x: dc.broadcast_to(x, (3, 4)), lambda x: x.broadcast_to((3, 4))),
    "broadcast_scalar": ((), lambda x: x.broadcast_to((2, 2)), lambda x: x.broadcast_to((2, 2))),
    "split_int": (
        (5, 3),
        lambda x: dc.cat([c.flatten() for c in x.split(2)]) * dc.arange(15.0).reshape(15),
        lambda x: torch.cat([c.flatten() for c in x.split(2)]) * torch.arange(15.0),
    ),
    "split_list": (
        (3, 5),
        lambda x: dc.cat([c.sum(axis=1) * (i + 1) for i, c in enumerate(x.split([1, 3, 1], 1))]),
        lambda x: torch.cat([c.sum(1) * (i + 1) for i, c in enumerate(x.split([1, 3, 1], 1))]),
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_unary_shape_ops(name: str, dtype: type, compare) -> None:
    shape, dc_fn, t_fn = CASES[name]
    compare(dc_fn, t_fn, [u(shape)], dtype)


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_cat(axis: int, dtype: type, compare) -> None:
    shapes = {
        0: [(2, 3), (1, 3), (4, 3)],
        1: [(2, 1), (2, 3), (2, 2)],
        -1: [(2, 2), (2, 3), (2, 1)],
    }
    arrays = [u(s) for s in shapes[axis]]
    compare(lambda *xs: dc.cat(list(xs), axis), lambda *xs: torch.cat(xs, axis), arrays, dtype)
    compare(lambda *xs: dc.concatenate(xs, axis), lambda *xs: torch.cat(xs, axis), arrays, dtype)


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_stack(axis: int, dtype: type, compare) -> None:
    arrays = [u((2, 3)) for _ in range(3)]
    compare(lambda *xs: dc.stack(list(xs), axis), lambda *xs: torch.stack(xs, axis), arrays, dtype)
