"""Shape, indexing and linear-algebra cases with nonuniform upstream gradients."""

import numpy as np
import pytest

import diffcore as dc

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference


@pytest.mark.parametrize(
    ("op", "a_shape", "b_shape"),
    [
        ("matmul", (3,), (3,)),
        ("matmul", (2, 3), (3, 4)),
        ("matmul", (3,), (2, 3, 4)),
        ("matmul", (2, 4, 3), (3,)),
        ("matmul", (2, 1, 4, 3), (1, 5, 3, 2)),
        ("dot", (3,), (3,)),
    ],
)
def test_matmul_and_dot(op, a_shape, b_shape, dtype, tensor_pair, compare_vjp):
    """D10, D12: both VJPs respect vector promotion and broadcasted matmul batch dimensions."""
    a, ta = tensor_pair(np.linspace(-0.8, 0.9, np.prod(a_shape), dtype=dtype).reshape(a_shape))
    b, tb = tensor_pair(np.linspace(0.7, -0.5, np.prod(b_shape), dtype=dtype).reshape(b_shape))
    compare_vjp(getattr(dc, op)(a, b), getattr(torch, op)(ta, tb), [(a, ta), (b, tb)])


@pytest.mark.parametrize(
    ("dc_op", "torch_op"),
    [
        pytest.param(lambda x: x.T, lambda x: x.permute(2, 1, 0), id="T"),
        pytest.param(lambda x: x.transpose(1, 2, 0), lambda x: x.permute(1, 2, 0), id="transpose"),
        pytest.param(lambda x: x.swapaxes(0, -1), lambda x: x.swapaxes(0, -1), id="swapaxes"),
        pytest.param(lambda x: x.reshape((-1, 2)), lambda x: x.reshape(-1, 2), id="reshape"),
        pytest.param(
            lambda x: x.swapaxes(0, -1).view(4, -1),
            lambda x: x.swapaxes(0, -1).reshape(4, -1),
            id="view-noncontiguous",
        ),
        pytest.param(lambda x: x.flatten(1, -1), lambda x: x.flatten(1, -1), id="flatten"),
        pytest.param(lambda x: x.squeeze(), lambda x: x.squeeze(), id="squeeze-all"),
        pytest.param(lambda x: x.squeeze(1), lambda x: x.squeeze(1), id="squeeze-axis"),
        pytest.param(lambda x: x.unsqueeze(-2), lambda x: x.unsqueeze(-2), id="unsqueeze"),
        pytest.param(lambda x: x.expand((5, 2, 3, 4)), lambda x: x.expand(5, 2, 3, 4), id="expand"),
        pytest.param(
            lambda x: dc.broadcast_to(x, (2, 3, 4)),
            lambda x: torch.broadcast_to(x, (2, 3, 4)),
            id="broadcast_to",
        ),
    ],
)
def test_shape_ops(dc_op, torch_op, dtype, tensor_pair, compare_vjp):
    """D10, D12, D35: compare shape changes and their VJPs, including expanded axes."""
    x, tx = tensor_pair(np.arange(8, dtype=dtype).reshape(2, 1, 4))
    compare_vjp(dc_op(x), torch_op(tx), [(x, tx)])


@pytest.mark.parametrize("name", ["cat", "concatenate", "stack"])
def test_join_ops(name, dtype, tensor_pair, compare_vjp):
    """D9, D12: repeated tensors in a join receive contributions from each occurrence."""
    x, tx = tensor_pair(np.arange(6, dtype=dtype).reshape(2, 3))
    y, ty = tensor_pair(np.arange(6, 12, dtype=dtype).reshape(2, 3))
    torch_name = "cat" if name == "concatenate" else name
    compare_vjp(
        getattr(dc, name)([x, y, x], axis=-1),
        getattr(torch, torch_name)([tx, ty, tx], dim=-1),
        [(x, tx), (y, ty)],
    )


@pytest.mark.parametrize("sections", [2, [1, 3, 1]], ids=["split-size", "section-sizes"])
def test_split_routes_each_chunk_to_its_slice(
    sections, dtype, tensor_pair, compare_vjp, assert_close
):
    """D9, D12: split supports chunk sizes and section lists, including an unused output."""
    x, tx = tensor_pair(np.arange(10, dtype=dtype).reshape(2, 5))
    pieces = x.split(sections, axis=-1)
    torch_pieces = tx.split(sections, dim=-1)
    assert len(pieces) == len(torch_pieces) == 3
    for piece, torch_piece in zip(pieces, torch_pieces, strict=True):
        assert_close(piece.data, torch_piece.detach().numpy())
    actual = dc.cat([pieces[-1] * 4, pieces[0]], axis=1)
    expected = torch.cat([torch_pieces[-1] * 4, torch_pieces[0]], dim=1)
    compare_vjp(actual, expected, [(x, tx)])
    widths = [piece.shape[1] for piece in torch_pieces]
    np.testing.assert_array_equal(x.grad[:, widths[0] : -widths[-1]], 0)


@pytest.mark.parametrize(
    "index",
    [
        pytest.param((slice(1, None), None, -1, slice(None, None, 2)), id="basic"),
        pytest.param(np.array([2, 0, 2, 2]), id="repeated-rows"),
        pytest.param((np.array([2, 0, 2]), np.array([1, 0, 1]), slice(None)), id="paired-indices"),
        pytest.param(np.array([[True, False], [True, True], [False, True]]), id="boolean-mask"),
    ],
)
def test_getitem_scatter_add(index, dtype, tensor_pair, compare_vjp):
    """D12: basic and advanced indexing scatter the VJP and accumulate repeated indices."""
    x, tx = tensor_pair(np.arange(24, dtype=dtype).reshape(3, 2, 4))
    compare_vjp(x[index], tx[index], [(x, tx)])


def test_negative_slice_step(tensor_pair, compare_vjp):
    """D12: reverse NumPy slices scatter gradients back in the original order."""
    x, tx = tensor_pair(np.arange(12, dtype=np.float64).reshape(3, 4))
    # torch indexing does not accept negative slice steps.
    compare_vjp(x[::-1, ::-2], tx.flip((0, 1))[:, ::2], [(x, tx)])
