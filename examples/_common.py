"""Small helpers shared by the examples: run directories, the ``--docs`` flag, optional plotting.

Every example writes everything it produces (run record, saved model, plots) to
``runs/<example>/<UTC timestamp>/``; ``runs/`` is gitignored (D60), so running an example leaves
the repository clean. ``--docs`` additionally copies the plots into the tracked ``docs/images/``,
for regenerating the documentation figures on purpose. Plotting needs matplotlib (the ``viz``
extra); without it the examples still train and report, and only skip the figures.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
RUNS = ROOT / "runs"

# Class colours (blue, orange, aqua), distinguishable under colour-vision deficiency; every
# scatter also varies the marker, so a class is never identified by colour alone.
CLASS_COLORS = ("#257de0", "#f47230", "#00b894")
CLASS_MARKERS = ("o", "s", "^")


def add_docs_flag(parser: argparse.ArgumentParser) -> None:
    """Add ``--docs``: also copy this run's plots into ``docs/images/``."""
    parser.add_argument(
        "--docs", action="store_true", help="also copy the plots into docs/images/ (tracked)"
    )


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


def _shown(path: Path) -> Path:
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def save_figure(fig: Any, filename: str, folder: Path, docs: bool = False) -> Path:
    """Save ``fig`` as ``<folder>/<filename>`` (the run directory), close it and return the path.
    With ``docs`` the file is also copied to ``docs/images/``."""
    import matplotlib.pyplot as plt

    path = folder / filename
    fig.savefig(path, dpi=120, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {_shown(path)}")
    if docs:
        IMAGES.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, IMAGES / filename)
        print(f"copied to {_shown(IMAGES / filename)}")
    return path


def grid_over(points: np.ndarray, steps: int = 200, margin: float = 0.5) -> tuple[np.ndarray, ...]:
    """A ``steps x steps`` grid covering ``points`` (N, 2) plus ``margin``: returns ``(xx, yy,
    flat)`` where ``flat`` is the float32 ``(steps*steps, 2)`` array of grid points."""
    lo, hi = points.min(axis=0) - margin, points.max(axis=0) + margin
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], steps), np.linspace(lo[1], hi[1], steps))
    flat = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
    return xx, yy, flat


def style_plane(ax: Any, tick_step: float) -> None:
    """Axes of an (x1, x2) plane: equal scales and a tick every ``tick_step`` on both axes."""
    from matplotlib.ticker import MultipleLocator

    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MultipleLocator(tick_step))
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.set(xlabel="x1", ylabel="x2")


def shade_probability(ax: Any, xx: np.ndarray, yy: np.ndarray, prob: np.ndarray) -> Any:
    """Shade P(label 1) from blue (0) through near-white (0.5) to red (1); returns the contour set
    for ``probability_colorbar``. The 11 bands put 0.5 in the middle of the neutral one, so a
    model that predicts 0.5 everywhere is not split into two colours by rounding noise."""
    return ax.contourf(xx, yy, prob, levels=np.linspace(0, 1, 12), cmap="RdBu_r", alpha=0.6)


def probability_colorbar(fig: Any, shading: Any, ax: Any) -> None:
    """The colorbar that explains ``shade_probability``; ``ax`` is one axes or a list of them."""
    fig.colorbar(shading, ax=ax, label="P(label 1)", ticks=[0, 0.25, 0.5, 0.75, 1], format="%.2f")


def scatter_labels(ax: Any, x: np.ndarray, y: np.ndarray, colors: tuple, size: float) -> None:
    """Scatter ``x`` (N, 2) with one colour, marker and legend entry per integer label in ``y``."""
    for label, color in enumerate(colors):
        points = x[y == label]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=size,
            color=color,
            marker=CLASS_MARKERS[label],
            edgecolor="k",
            linewidth=0.4,
            label=f"label {label}",
        )


# Labels 0 and 1 drawn over shade_probability: the same blue-to-red sense as the shading.
BINARY_COLORS = ("#257de0", "#ec4647")
