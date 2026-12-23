"""Backward engine and grad mode (D8, D9, D11): hand-derived gradients, graph structure, errors."""

import gc
import threading
import weakref

import numpy as np
import pytest

import diffcore as dc
from diffcore.autograd import Context, Function, backward


def f64(data, requires_grad: bool = True) -> dc.Tensor:  # type: ignore[no-untyped-def]
    return dc.tensor(data, dtype=dc.float64, requires_grad=requires_grad)


# ------------------------------------------------------------------ hand-derived gradients
def test_x_times_x_plus_x() -> None:
    x = f64(3.0)
    z = x * x + x
    z.backward()
    assert z.item() == 12.0
    assert x.grad == 7.0  # 2x + 1


def test_polynomial_and_product_rule() -> None:
    x, y = f64(2.0), f64(-3.0)
    z = x * y + x**2 - y / x  # dz/dx = y + 2x + y/x^2 ; dz/dy = x - 1/x
    z.backward()
    assert x.grad == pytest.approx(-3.0 + 4.0 + (-3.0) / 4.0)
    assert y.grad == pytest.approx(2.0 - 0.5)


def test_nested_exp_log() -> None:
    x = f64(0.7)
    z = (x * 2).exp().log() * 3  # = 6x
    z.backward()
    assert x.grad == pytest.approx(6.0)


def test_shared_node_used_twice() -> None:
    x = f64([1.0, 2.0])
    h = x * 3  # shared intermediate
    z = (h * h + h).sum()  # dz/dx = (2h + 1) * 3
    z.backward()
    np.testing.assert_allclose(x.grad, (2 * np.array([3.0, 6.0]) + 1) * 3)


def test_diamond_branching() -> None:
    x = f64(1.5)
    a = x.exp()
    b = a * 2
    c = a * a
    z = b + c  # 2e^x + e^{2x}
    z.backward()
    assert x.grad == pytest.approx(2 * np.exp(1.5) + 2 * np.exp(3.0))


def test_shared_node_backward_runs_once() -> None:
    calls = []

    class Counted(Function):
        @staticmethod
        def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
            return a * 1.0

        @staticmethod
        def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
            calls.append(g.copy())
            return (g,)

    x = f64([1.0, 2.0])
    h = Counted.apply(x)
    (h + h * 2 + h * h).sum().backward()
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], 3 + 2 * np.array([1.0, 2.0]))


def test_same_parameter_in_two_layers() -> None:
    w = f64([[0.5, -1.0], [2.0, 1.0]])
    x = f64([[1.0, 2.0]], requires_grad=False)
    y = (x @ w @ w).sum()
    y.backward()
    # d/dw sum(x w w) = x^T (1 w^T) + (x w)^T 1
    one = np.ones((1, 2))
    expected = x.data.T @ (one @ w.data.T) + (x.data @ w.data).T @ one
    np.testing.assert_allclose(w.grad, expected)


def test_matmul_hand_derived() -> None:
    a = f64([[1.0, 2.0], [3.0, 4.0]])
    b = f64([[5.0], [6.0]])
    (a @ b).sum().backward()
    np.testing.assert_allclose(a.grad, [[5.0, 6.0], [5.0, 6.0]])
    np.testing.assert_allclose(b.grad, [[4.0], [6.0]])


def test_reductions_hand_derived() -> None:
    x = f64([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    (x.sum(axis=0) * f64([1.0, 2.0, 3.0], False)).sum().backward()
    np.testing.assert_allclose(x.grad, [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    x.grad = None
    x.mean().backward()
    np.testing.assert_allclose(x.grad, np.full((2, 3), 1 / 6))


# ------------------------------------------------------------------ upstream gradients
def test_explicit_upstream_gradient() -> None:
    x = f64([1.0, 2.0, 3.0])
    y = x * x
    y.backward(np.array([1.0, 0.5, 2.0]))
    np.testing.assert_allclose(x.grad, [2.0, 2.0, 12.0])


def test_upstream_gradient_as_tensor_and_cast() -> None:
    x = dc.tensor([1.0, 2.0], requires_grad=True)  # float32
    (x * 2).backward(dc.tensor([1.0, 1.0], dtype=dc.float64))
    assert x.grad.dtype == np.float32
    np.testing.assert_array_equal(x.grad, [2.0, 2.0])


def test_non_scalar_without_gradient_raises() -> None:
    x = f64([1.0, 2.0])
    with pytest.raises(RuntimeError, match="implicitly"):
        (x * 2).backward()


def test_one_element_non_scalar_defaults_to_ones() -> None:
    x = f64([[2.0]])
    (x * 3).backward()
    np.testing.assert_array_equal(x.grad, [[3.0]])


def test_gradient_shape_must_match_exactly() -> None:
    x = f64([1.0, 2.0])
    with pytest.raises(RuntimeError, match="shape"):
        (x * 2).backward(np.ones((1, 2)))
    with pytest.raises(RuntimeError, match="shape"):
        (x * 2).backward(np.ones(3))


def test_gradient_must_be_floating() -> None:
    x = f64([1.0, 2.0])
    with pytest.raises(TypeError, match="floating"):
        (x * 2).backward(np.array([1, 1]))


def test_backward_on_tensor_without_grad_raises() -> None:
    with pytest.raises(RuntimeError, match="does not require grad"):
        dc.tensor(1.0).backward()
    with pytest.raises(RuntimeError):
        (dc.tensor([1.0]) * 2).sum().backward()


def test_backward_function_form() -> None:
    x = f64(2.0)
    backward(x * x)
    assert x.grad == 4.0


# ------------------------------------------------------------------ accumulation, retain, detach
def test_gradients_accumulate_across_calls() -> None:
    x = f64([1.0, 2.0])
    (x * 3).sum().backward()
    (x * x).sum().backward()
    np.testing.assert_allclose(x.grad, [3.0 + 2.0, 3.0 + 4.0])
    x.grad = None  # zero_grad equivalent for a bare tensor
    (x * 3).sum().backward()
    np.testing.assert_allclose(x.grad, [3.0, 3.0])


def test_leaf_grad_is_independent_copy() -> None:
    x = f64([1.0, 2.0])
    y = f64([3.0, 4.0])
    (x + y).sum().backward()
    assert not np.shares_memory(x.grad, y.grad)
    assert x.grad.flags.writeable
    x.grad[0] = 100.0
    assert y.grad[0] == 1.0


def test_non_leaf_grad_only_with_retain_grad() -> None:
    x = f64([1.0, 2.0])
    h = x * 2
    k = x * 3
    h.retain_grad()
    x.retain_grad()  # no-op on leaves
    (h * h + k).sum().backward()
    np.testing.assert_allclose(h.grad, 2 * h.data)
    assert k.grad is None
    np.testing.assert_allclose(x.grad, 2 * h.data * 2 + 3)


def test_retain_grad_requires_grad() -> None:
    with pytest.raises(RuntimeError):
        dc.tensor([1.0]).retain_grad()


def test_detach_blocks_gradient() -> None:
    x = f64(2.0)
    y = x * x
    z = y.detach() * x + y
    z.backward()
    assert x.grad == pytest.approx(4.0 + 4.0)  # d/dx(c*x + x^2) with c = 4


def test_constant_inputs_get_no_grad() -> None:
    x = f64([1.0, 2.0])
    c = f64([3.0, 4.0], requires_grad=False)
    (x * c).sum().backward()
    assert c.grad is None


# ------------------------------------------------------------------ graph freeing
def test_second_backward_without_retain_graph_raises() -> None:
    x = f64(2.0)
    y = x * x
    y.backward()
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        y.backward()


def test_second_backward_raises_even_without_saved_arrays() -> None:
    x = f64(2.0)
    y = x + 1
    y.backward()
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        y.backward()


def test_retain_graph_allows_second_backward() -> None:
    x = f64(2.0)
    y = x * x
    y.backward(retain_graph=True)
    y.backward()
    assert x.grad == 8.0


def test_reusing_freed_subgraph_raises() -> None:
    x = f64(2.0)
    h = x * x
    h.backward()
    with pytest.raises(RuntimeError, match="retain_graph"):
        (h * 3).backward()


@pytest.mark.parametrize("freed_first", [True, False])
@pytest.mark.parametrize("retain_root", [True, False])
def test_graph_with_a_freed_node_is_rejected_before_any_change(
    freed_first: bool, retain_root: bool
) -> None:
    """REVIEW R7: whichever operand holds the freed node, nothing is accumulated or freed (D83)."""
    x, p = f64(3.0), f64(2.0)
    old = x * x
    old.backward()
    fresh = p * 4
    out = old + fresh if freed_first else fresh + old
    if retain_root:
        out.retain_grad()
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        out.backward()
    assert p.grad is None and out.grad is None and x.grad == 6.0
    assert not fresh._ctx.freed and not out._ctx.freed
    fresh.backward()
    assert p.grad == 4.0


def test_freed_graph_keeps_parent_links() -> None:
    x = f64(2.0)
    y = x * x
    y.backward()
    assert y._ctx is not None and y._ctx.freed
    assert len(y._ctx.parents) == 2 and all(p is x for p in y._ctx.parents)
    assert y._ctx.name == "Mul"


def test_op_without_backward_rule_raises_not_implemented() -> None:
    class NoGrad(Function):
        @staticmethod
        def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
            return a + 0

    x = f64([1.0])
    y = NoGrad.apply(x)
    assert y.requires_grad
    with pytest.raises(NotImplementedError, match="NoGrad has no backward rule"):
        y.sum().backward()


def test_backward_rule_returning_wrong_shape_raises() -> None:
    class BadShape(Function):
        @staticmethod
        def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
            return a.sum()

        @staticmethod
        def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
            return (g,)  # should be broadcast to the input shape

    with pytest.raises(RuntimeError, match="BadShape.backward returned a gradient of shape"):
        BadShape.apply(f64([1.0, 2.0])).backward()


# ------------------------------------------------------------------ grad mode
def test_no_grad_builds_no_graph() -> None:
    x = f64([1.0, 2.0])
    with dc.no_grad():
        assert not dc.is_grad_enabled()
        y = x * 2 + 1
    assert dc.is_grad_enabled()
    assert not y.requires_grad and y.is_leaf


def test_no_grad_decorator_and_nesting() -> None:
    x = f64(1.0)

    @dc.no_grad()
    def infer(t: dc.Tensor) -> dc.Tensor:
        with dc.enable_grad():
            inner = t * 2
        assert inner.requires_grad
        return t * 3

    out = infer(x)
    assert not out.requires_grad
    assert dc.is_grad_enabled()


def test_no_grad_decorator_is_reentrant() -> None:
    @dc.no_grad()
    def recurse(n: int) -> bool:
        if n:
            recurse(n - 1)
        return dc.is_grad_enabled()

    assert recurse(3) is False
    assert dc.is_grad_enabled()


def test_set_grad_enabled_as_function_and_context() -> None:
    try:
        dc.set_grad_enabled(False)
        assert not dc.is_grad_enabled()
    finally:
        dc.set_grad_enabled(True)
    assert dc.is_grad_enabled()
    with dc.set_grad_enabled(False):
        assert not dc.is_grad_enabled()
        with dc.set_grad_enabled(True):
            assert dc.is_grad_enabled()
        assert not dc.is_grad_enabled()
    assert dc.is_grad_enabled()


def test_set_grad_enabled_decorator_does_not_change_mode_at_decoration() -> None:
    @dc.set_grad_enabled(False)
    def f() -> bool:
        return dc.is_grad_enabled()

    assert dc.is_grad_enabled()
    assert f() is False
    assert dc.is_grad_enabled()


def test_grad_mode_restored_after_exception() -> None:
    with pytest.raises(ZeroDivisionError), dc.no_grad():
        1 / 0  # noqa: B018
    assert dc.is_grad_enabled()


def test_grad_mode_is_thread_local() -> None:
    seen = []

    def worker() -> None:
        seen.append(dc.is_grad_enabled())

    with dc.no_grad():
        t = threading.Thread(target=worker)
        t.start()
        t.join()
    assert seen == [True]


def test_one_guard_used_by_overlapping_threads_restores_each_mode() -> None:
    """REVIEW R8: A enters (enabled), B enters from its own disabled block, A leaves, B leaves."""
    guard = dc.no_grad()
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen: dict[str, bool] = {}

    def a() -> None:
        with guard:
            a_in.set()
            assert b_in.wait(5)
        seen["a"] = dc.is_grad_enabled()
        a_out.set()

    def b() -> None:
        assert a_in.wait(5)
        with dc.no_grad():
            with guard:
                b_in.set()
                assert a_out.wait(5)
            seen["b"] = dc.is_grad_enabled()

    threads = [threading.Thread(target=a), threading.Thread(target=b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert seen == {"a": True, "b": False}


@pytest.mark.parametrize("make", [dc.no_grad, lambda: dc.set_grad_enabled(False)])
def test_one_guard_can_be_reused_and_nested(make) -> None:  # type: ignore[no-untyped-def]
    guard = make()
    try:
        for _ in range(2):
            with guard:
                with dc.enable_grad(), guard:
                    assert not dc.is_grad_enabled()
                assert not dc.is_grad_enabled()
            assert dc.is_grad_enabled()
    finally:
        dc.set_grad_enabled(True)


def test_set_grad_enabled_object_entered_in_another_thread() -> None:
    guard = dc.set_grad_enabled(False)
    seen = []

    def worker() -> None:
        with guard:
            seen.append(dc.is_grad_enabled())
        seen.append(dc.is_grad_enabled())

    try:
        t = threading.Thread(target=worker)
        t.start()
        t.join(10)
        with guard:
            seen.append(dc.is_grad_enabled())
        seen.append(dc.is_grad_enabled())
    finally:
        dc.set_grad_enabled(True)
    assert seen == [False, True, False, True]


# ------------------------------------------------------------------ deep graphs and memory
def test_depth_100000_chain() -> None:
    x = f64(1.0)
    y = x
    for _ in range(100_000):
        y = y * 1.0 + 0.0  # two nodes per step: depth 200,000
    y.backward()
    assert x.grad == 1.0
    ref = weakref.ref(y)
    del y
    gc.collect()
    assert ref() is None  # deallocating the deep chain did not overflow the stack


def test_graph_freed_by_refcount_after_backward() -> None:
    x = f64([1.0, 2.0])
    loss = (x * x).sum()
    ref = weakref.ref(loss)
    node_ref = weakref.ref(loss._ctx)
    loss.backward()
    del loss
    assert ref() is None and node_ref() is None  # no reference cycles: freed without gc


def test_saved_tensors_after_free_raise() -> None:
    x = f64([1.0, 2.0])
    y = x * x
    y.sum().backward()
    with pytest.raises(RuntimeError, match="retain_graph=True"):
        _ = y._ctx.saved_tensors


def test_backward_must_return_one_gradient_per_input() -> None:
    class TooFew(Function):
        @staticmethod
        def forward(ctx: Context, a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return a + b

        @staticmethod
        def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
            return (g,)

    with pytest.raises(RuntimeError, match="must return a tuple of 2 gradients"):
        TooFew.apply(f64(1.0), f64(2.0)).backward()


def test_function_without_forward_raises() -> None:
    class Empty(Function):
        pass

    with pytest.raises(NotImplementedError, match="Empty.forward"):
        Empty.apply(f64(1.0))


def test_none_gradient_leaves_input_grad_unset() -> None:
    class StopGrad(Function):
        @staticmethod
        def forward(ctx: Context, a: np.ndarray) -> np.ndarray:
            return a * 1.0

        @staticmethod
        def backward(ctx: Context, g: np.ndarray) -> tuple[np.ndarray | None, ...]:
            return (None,)

    x = f64([1.0, 2.0])
    h = x * 2  # requires grad, but receives no gradient from StopGrad
    StopGrad.apply(h).sum().backward()
    assert x.grad is None
