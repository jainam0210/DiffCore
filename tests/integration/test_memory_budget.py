"""D28 memory budget: 200 training steps of a hand-written 2-layer MLP built only from step-1
ops must not keep old graphs alive or grow peak memory."""

import tracemalloc
import weakref

import numpy as np

import diffcore as dc


def test_memory_budget_two_layer_mlp() -> None:
    rng = np.random.default_rng(0)
    # Sizes keep the graph's arrays (~130 KB per hidden activation) dominant over the one-time
    # ~9 KB of interpreter/NumPy warm-up allocations seen between steps 20 and 100, which would
    # otherwise exceed 10% of a toy-sized peak. A graph retained per step would add hundreds of
    # KB per step and fail immediately.
    x = dc.tensor(rng.standard_normal((256, 64)), dtype=dc.float32)
    y = dc.tensor(rng.standard_normal((256, 1)), dtype=dc.float32)
    w1 = dc.tensor(rng.standard_normal((64, 128)) * 0.1, dtype=dc.float32, requires_grad=True)
    b1 = dc.zeros(128, requires_grad=True)
    w2 = dc.tensor(rng.standard_normal((128, 1)) * 0.1, dtype=dc.float32, requires_grad=True)
    b2 = dc.zeros(1, requires_grad=True)
    params = [w1, b1, w2, b2]
    lr = 0.05

    losses = np.empty(200)  # preallocated so the harness itself does not grow
    prev_loss: weakref.ref[dc.Tensor] | None = None
    prev_node: weakref.ref[object] | None = None
    peak_at_20 = 0
    tracemalloc.start()
    try:
        for step in range(1, 201):
            loss = (((x @ w1 + b1).relu() @ w2 + b2 - y) ** 2).mean()
            # (a) the previous iteration's loss and its graph are unreachable (refcount, no gc)
            if prev_loss is not None and prev_node is not None:
                assert prev_loss() is None, f"step {step}: previous loss tensor still alive"
                assert prev_node() is None, f"step {step}: previous graph node still alive"
            loss.backward()
            with dc.no_grad():
                for p in params:
                    p.data -= lr * p.grad  # optimizer-style update outside the graph (D13)
                    p.grad = None
            losses[step - 1] = loss.item()
            prev_loss, prev_node = weakref.ref(loss), weakref.ref(loss._ctx)
            if step == 20:
                peak_at_20 = tracemalloc.get_traced_memory()[1]
        peak_at_200 = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # (b) peak traced memory after step 200 is within 10% of the peak after step 20
    assert peak_at_200 <= 1.10 * peak_at_20, (peak_at_20, peak_at_200)
    assert losses[-1] < 0.5 * losses[0]  # it actually trained
