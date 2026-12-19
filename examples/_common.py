"""Small helpers shared by the examples: output locations, optional plotting, run directories.

Every example writes its run record (plus any saved model) to ``runs/<example>/<UTC timestamp>/``
(``runs/`` is gitignored, D60) and its plots to ``docs/images/``; development runs of the MNIST
examples (``--limit``, ``--skip-test``, ``--synthetic``) put their plots in the run directory
instead, so only full runs produce the figures the docs quote. Plotting needs matplotlib (the
``viz`` extra); without it the examples still train and report, and only skip the figures.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
RUNS = ROOT / "runs"


def run_dir(name: str) -> Path:
    """Create and return ``runs/<name>/<UTC timestamp>/``."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = RUNS / name / stamp
    path.mkdir(parents=True, exist_ok=True)
    return path


def pyplot() -> Any | None:
    """``matplotlib.pyplot`` on the non-interactive Agg backend, or None if not installed."""
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed (pip install -e '.[viz]'): skipping plots")
        return None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(fig: Any, filename: str, folder: Path | None = None) -> Path:
    """Save ``fig`` as ``<folder>/<filename>`` (default ``docs/images/``), close it and return the
    path."""
    import matplotlib.pyplot as plt

    folder = IMAGES if folder is None else folder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    fig.savefig(path, dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return path


def grid_over(points: np.ndarray, steps: int = 200, margin: float = 0.5) -> tuple[np.ndarray, ...]:
    """A ``steps x steps`` grid covering ``points`` (N, 2) plus ``margin``: returns ``(xx, yy,
    flat)`` where ``flat`` is the float32 ``(steps*steps, 2)`` array of grid points."""
    lo, hi = points.min(axis=0) - margin, points.max(axis=0) + margin
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], steps), np.linspace(lo[1], hi[1], steps))
    flat = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
    return xx, yy, flat
