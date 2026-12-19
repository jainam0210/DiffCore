"""Public backward semantics and the documented Function node contract."""

from concurrent.futures import ThreadPoolExecutor
from weakref import ref

import numpy as np
import pytest

import diffcore as dc
from diffcore.autograd import Context, Function, backward

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.reference


def test_shared_subgraph_calls_backward_once(tensor_pair, compare_vjp):
    """D8, D9, D37: the Function node sees the total upstream gradient exactly once."""
    calls = []
    contexts = []
    saved_refs = []

    class Square(Function):
        @staticmethod
        def forward(ctx, x):
            contexts.append(ctx)
            saved = x.copy()
            saved_refs.append(ref(saved))
            ctx.save_for_backward(saved)
            return x * x

        @staticmethod
        def backward(ctx, grad_out):
            calls.append((ctx, grad_out.copy()))
            (x,) = ctx.saved_tensors
            return (2 * x * grad_out,)

    x, tx = tensor_pair(np.array([2.0, -3.0]))
    shared = Square.apply(x)
    shared.retain_grad()
    other = shared + x
    node = shared._ctx
    assert isinstance(node, Square) and isinstance(node, Context)
    assert node is contexts[0]
    assert len(node.parents) == 1 and node.parents[0] is x
    assert tuple(node.needs_input_grad) == (True,)
    assert saved_refs[0]() is not None
    name = node.name

    torch_shared = tx.square()
    torch_shared.retain_grad()
    compare_vjp(other * 3 + shared * -2, (torch_shared + tx) * 3 - torch_shared * 2, [(x, tx)])

    assert len(calls) == 1 and calls[0][0] is node
    np.testing.assert_array_equal(calls[0][1], [0.25, 1.75])
    np.testing.assert_array_equal(shared.grad, torch_shared.grad.numpy())
    assert other.grad is None
    assert node.freed and node.name == name and node.parents[0] is x
    assert saved_refs[0]() is None


def test_backward_rejects_bad_gradient_from_rule():
    """D9: a returned gradient must have the exact corresponding input shape."""

    class WrongShape(Function):
        @staticmethod
        def forward(ctx, x):
            return x.copy()

        @staticmethod
        def backward(ctx, grad_out):
            return (grad_out.reshape(1, -1),)

    x = dc.tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises((AssertionError, RuntimeError, ValueError)):
        WrongShape.apply(x).backward(np.ones(2, dtype=np.float32))


def test_retain_graph_and_accumulate(tensor_pair, assert_close):
    """D9, D37: repeated backward accumulates at leaves and retained intermediates until freeing."""
    x, tx = tensor_pair(np.array([0.5, -1.5]))
    x.retain_grad()
    tx.retain_grad()
    u = x * x
    tu = tx * tx
    u.retain_grad()
    tu.retain_grad()
    y = (u * x + x).sum()
    ty = (tu * tx + tx).sum()
    for keep in (True, True, False):
        y.backward(retain_graph=keep)
        ty.backward(retain_graph=keep)
        assert_close(x.grad, tx.grad.numpy())
        assert_close(u.grad, tu.grad.numpy())
        assert u._ctx.freed is (not keep)
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        y.backward()


def test_freed_node_without_saved_arrays():
    """D9, D37: even a freed addition node with no saved arrays rejects a second backward."""
    x = dc.tensor(3.0, requires_grad=True)
    y = x + x
    y.backward()
    assert x.grad == 2
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        y.backward()


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_implicit_single_element_upstream(shape, tensor_pair, assert_close):
    """D9, D37: implicit upstream ones work for any one-element shape."""
    x, tx = tensor_pair(np.full(shape, 1.5, dtype=np.float64))
    (x * x + x).backward()
    (tx * tx + tx).backward()
    assert_close(x.grad, tx.grad.numpy())


@pytest.mark.parametrize(
    "gradient",
    [None, np.ones((1, 2), dtype=np.float64), np.ones(2, dtype=np.int64)],
    ids=["missing", "wrong-shape", "nonfloating"],
)
def test_invalid_upstream_is_rejected(gradient):
    """D9: upstream is mandatory for multiple elements and must match shape and be floating."""
    x = dc.tensor([1.0, 2.0], requires_grad=True)
    y = x * x
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        y.backward(gradient)
    assert x.grad is None


def test_backward_casts_to_leaf_dtype(tensor_pair, assert_close):
    """D5, D9: mixed floating precision casts each stored gradient to its leaf dtype."""
    a, ta = tensor_pair(np.array([1.0, 2.0], dtype=np.float32))
    b, tb = tensor_pair(np.array([3.0, 4.0], dtype=np.float64))
    (a * b).sum().backward()
    (ta * tb).sum().backward()
    assert_close(a.grad, ta.grad.numpy())
    assert_close(b.grad, tb.grad.numpy())


def test_backward_skips_constant_operand(tensor_pair, assert_close):
    """D9, D37: public backward computes a VJP only for differentiable operands."""
    x, tx = tensor_pair(np.array([0.5, 1.5]))
    frozen, tfrozen = tensor_pair(np.array([4.0, 2.0]), requires_grad=False)
    output = x * frozen
    assert tuple(output._ctx.needs_input_grad) == (True, False)
    upstream = np.array([-3.0, 2.0])
    backward(output, upstream)
    (tx * tfrozen).backward(torch.tensor(upstream, device="cpu"))
    assert_close(x.grad, tx.grad.numpy())
    assert frozen.grad is tfrozen.grad is None


def test_detach_aliases_and_clone_backpropagates(tensor_pair, compare_vjp):
    """D4, D9, D37: detach aliases data without a graph while clone copies and propagates."""
    x, tx = tensor_pair(np.array([2.0, 3.0]))
    y = x * 2
    ty = tx * 2
    detached = y.detach()
    cloned = y.clone()
    assert np.shares_memory(detached.data, y.data)
    assert detached.is_leaf and not detached.requires_grad
    assert not np.shares_memory(cloned.data, y.data)
    assert cloned.requires_grad and not cloned.is_leaf
    compare_vjp(cloned * detached, ty.clone() * ty.detach(), [(x, tx)])
    assert detached.grad is None and y.grad is None
    with pytest.raises(RuntimeError):
        detached.backward(np.ones(2))
    with pytest.raises(RuntimeError):
        detached.retain_grad()


def test_no_grad_restores_nested_mode(tensor_pair, compare_vjp):
    """D11, D37: nested contexts and the decorator skip nodes and restore the enclosing flag."""
    x, tx = tensor_pair(np.array([2.0, 4.0]))

    @dc.no_grad()
    def inference(a):
        return a * a

    with dc.no_grad():
        assert not dc.is_grad_enabled()
        output = x * x
        assert output._ctx is None and not output.requires_grad
        with dc.enable_grad():
            assert dc.is_grad_enabled()
            output = x * x
            assert output._ctx is not None
            assert inference(x)._ctx is None
            with dc.set_grad_enabled(False):
                assert (x + 2)._ctx is None
        assert not dc.is_grad_enabled()
        with dc.set_grad_enabled(True):
            assert (x + 2)._ctx is not None
        assert not dc.is_grad_enabled()
    assert dc.is_grad_enabled()
    compare_vjp(output, tx * tx, [(x, tx)])


def test_grad_mode_is_thread_local():
    """D11: a worker retains its default grad mode while the calling thread disables it."""
    x = dc.tensor(2.0, requires_grad=True)

    def worker():
        return dc.is_grad_enabled(), (x * x).requires_grad

    with dc.no_grad(), ThreadPoolExecutor(max_workers=1) as pool:
        assert not dc.is_grad_enabled()
        assert pool.submit(worker).result(timeout=5) == (True, True)


def test_function_apply_keeps_weak_scalar_and_skips_bool_node():
    """D5, D37: forward sees a Python scalar unchanged, and boolean outputs create no node."""

    class Threshold(Function):
        @staticmethod
        def forward(ctx, x, cutoff):
            assert type(cutoff) is float
            return x > cutoff

    x = dc.tensor([1.0, 2.0], requires_grad=True)
    result = Threshold.apply(x, 1.5)
    np.testing.assert_array_equal(result.data, [False, True], strict=True)
    assert result._ctx is None and not result.requires_grad


def test_operation_without_backward_raises():
    """D12: asking for a VJP through an unsupported operation raises NotImplementedError."""

    class ForwardOnly(Function):
        @staticmethod
        def forward(ctx, x):
            return x.copy()

    x = dc.tensor(3.0, requires_grad=True)
    with pytest.raises(NotImplementedError):
        ForwardOnly.apply(x).backward()


@pytest.mark.slow
def test_backward_accepts_100000_nodes():
    """D9: a graph of depth 100,000 backpropagates without Python recursion."""
    leaf = dc.tensor(0.0, dtype=np.float64, requires_grad=True)
    output = leaf
    for _ in range(100_000):
        output = output + 1.0
    output.backward()
    assert output.item() == 100_000 and leaf.grad == 1
