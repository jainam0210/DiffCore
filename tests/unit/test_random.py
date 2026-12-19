"""Global generator and seeding (D21)."""

import numpy as np

import diffcore as dc


def test_manual_seed_reproduces_draws() -> None:
    dc.manual_seed(123)
    a = dc.randn(5).data
    b = dc.rand(3, dtype=dc.float64).data
    dc.manual_seed(123)
    np.testing.assert_array_equal(dc.randn(5).data, a)
    np.testing.assert_array_equal(dc.rand(3, dtype=dc.float64).data, b)


def test_manual_seed_keeps_generator_identity() -> None:
    gen = dc.random.get_generator()
    returned = dc.manual_seed(7)
    assert returned is gen is dc.random.get_generator()
    first = gen.random()
    dc.manual_seed(7)
    assert gen.random() == first


def test_explicit_generator_is_used_and_global_untouched() -> None:
    dc.manual_seed(0)
    expected_global = dc.random.get_generator().random()
    dc.manual_seed(0)
    g1 = np.random.default_rng(99)
    g2 = np.random.default_rng(99)
    np.testing.assert_array_equal(dc.rand(4, generator=g1).data, dc.rand(4, generator=g2).data)
    np.testing.assert_array_equal(
        dc.randint(10, size=3, generator=np.random.default_rng(1)).data,
        dc.randint(10, size=3, generator=np.random.default_rng(1)).data,
    )
    assert dc.random.get_generator().random() == expected_global


def test_different_seeds_differ() -> None:
    dc.manual_seed(1)
    a = dc.randn(8).data
    dc.manual_seed(2)
    assert not np.array_equal(a, dc.randn(8).data)
