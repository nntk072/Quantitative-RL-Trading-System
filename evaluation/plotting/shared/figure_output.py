"""Thesis figure output: one type scale, one print size, one colour set, one save path.

Every plotting function is decorated with :func:`thesis_style`, which applies :data:`THESIS_RC`
while the figure is built. Sizes are named constants rather than literals, and :func:`figure_size`
keeps every figure at one of two print widths so the same point size prints at the same scale.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import ParamSpec, TypeVar

import matplotlib
from cycler import cycler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

FORMATS = ("png", "pdf", "svg")
PUBLISH_DPI = 200

# Okabe-Ito colour set: eight colours that stay distinct under the common colour-vision deficiencies.
OKABE_ITO = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#000000",
)

# Type scale in points. Modules name these instead of writing literal sizes.
SUPTITLE_SIZE = 12
WATERMARK_SIZE = 18
TITLE_SIZE = 11
LABEL_SIZE = 10
TICK_SIZE = 9
LEGEND_SIZE = 9
NOTE_SIZE = 8
DENSE_SIZE = 7

# Print widths in inches. A figure wider than 8 in is set to the full width; narrower ones to the
# column width. Heights follow each figure's aspect ratio, with a floor so panels keep their titles.
COLUMN_WIDTH_IN = 6.5
FULL_WIDTH_IN = 9.0
MIN_HEIGHT_IN = 2.8

THESIS_RC: dict[str, object] = {
    "font.size": LABEL_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 6,
    "axes.labelsize": LABEL_SIZE,
    "axes.labelpad": 4,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#444444",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.facecolor": "#ffffff",
    "axes.prop_cycle": cycler(color=list(OKABE_ITO)),
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "xtick.major.pad": 3,
    "ytick.major.pad": 3,
    "legend.fontsize": LEGEND_SIZE,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#cccccc",
    "legend.borderaxespad": 0.6,
    "figure.titlesize": SUPTITLE_SIZE,
    "figure.titleweight": "bold",
    "figure.facecolor": "#ffffff",
    "figure.constrained_layout.use": True,
    "grid.color": "#e6e6e6",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}

P = ParamSpec("P")
R = TypeVar("R")


def figure_size(width: float, height: float) -> tuple[float, float]:
    """Scale a figure to its print width, keeping its aspect ratio.

    Args:
        width: Natural width in inches, as the plotting code would draw it.
        height: Natural height in inches.

    Returns:
        ``(width, height)`` in print inches.

    Raises:
        ValueError: If either dimension is not positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"figure dimensions must be positive; got {width} x {height}")
    target = COLUMN_WIDTH_IN if width <= 8.0 else FULL_WIDTH_IN
    return target, max(MIN_HEIGHT_IN, height * target / width)


def thesis_style(func: Callable[P, R]) -> Callable[P, R]:
    """Build the wrapped plotting function's figures and text under :data:`THESIS_RC`.

    Args:
        func: Plotting function to wrap.

    Returns:
        The wrapped function, with the same signature.
    """

    @functools.wraps(func)
    def styled(*args: P.args, **kwargs: P.kwargs) -> R:
        """Call the plotting function with the thesis style active.

        Args:
            *args: Positional arguments for the plotting function.
            **kwargs: Keyword arguments for the plotting function.

        Returns:
            Whatever the plotting function returns.
        """
        with plt.rc_context(THESIS_RC):
            return func(*args, **kwargs)

    return styled


def save_figure(
    fig: Figure,
    path: Path | str,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = PUBLISH_DPI,
) -> list[Path]:
    """Write one figure in each requested format, then close it.

    The suffix of ``path`` is replaced by each format's suffix, so ``cells.png`` with
    ``formats=("png", "pdf")`` writes ``cells.png`` and ``cells.pdf``.

    Args:
        fig: Figure to write. It is closed after saving.
        path: Output path; its suffix is replaced per format.
        formats: Subset of ``("png", "pdf", "svg")``. Must not be empty.
        dpi: Resolution for raster output; vector formats ignore it.

    Returns:
        The written paths, in the order of ``formats``.

    Raises:
        ValueError: If ``formats`` is empty or names an unknown format.
    """
    unknown = [name for name in formats if name not in FORMATS]
    if not formats or unknown:
        plt.close(fig)
        raise ValueError(f"formats must be a non-empty subset of {FORMATS}; got {list(formats)}")
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with plt.rc_context(THESIS_RC):
        for name in formats:
            target = base.with_suffix(f".{name}")
            fig.savefig(target, dpi=dpi, bbox_inches="tight", format=name)
            written.append(target)
    plt.close(fig)
    return written


__all__ = [
    "DENSE_SIZE",
    "FORMATS",
    "LABEL_SIZE",
    "LEGEND_SIZE",
    "NOTE_SIZE",
    "OKABE_ITO",
    "PUBLISH_DPI",
    "SUPTITLE_SIZE",
    "THESIS_RC",
    "TICK_SIZE",
    "TITLE_SIZE",
    "WATERMARK_SIZE",
    "figure_size",
    "save_figure",
    "thesis_style",
]
