"""The package-wide random number generator (D21).

All random draws in DiffCore (initialisers, ``rand``/``randn``/``randint``, dropout masks,
DataLoader shuffling without its own seed, synthetic data) use this one PCG64 generator or an
explicitly passed ``np.random.Generator``. The legacy ``np.random.seed`` state is never used.
DiffCore cannot reproduce torch's random streams: reference tests copy weights and inputs.
"""

from __future__ import annotations

import numpy as np

__all__ = ["manual_seed", "get_generator"]

# Seeded from OS entropy until manual_seed is called (NumPy convention).
_GENERATOR = np.random.Generator(np.random.PCG64())


def manual_seed(seed: int) -> np.random.Generator:
    """Reseed the global generator in place and return it (torch ``manual_seed``).

    The generator object keeps its identity, so references obtained earlier from
    :func:`get_generator` see the new stream.
    """
    _GENERATOR.bit_generator.state = np.random.PCG64(seed).state
    return _GENERATOR


def get_generator() -> np.random.Generator:
    """Return the global ``np.random.Generator`` used by every DiffCore random draw."""
    return _GENERATOR
