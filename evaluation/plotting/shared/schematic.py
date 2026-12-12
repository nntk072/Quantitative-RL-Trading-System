"""Box-and-arrow primitives for schematic figures (flows, layouts, timelines of steps)."""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from evaluation.plotting.shared.figure_output import (
    NOTE_SIZE,
    OKABE_ITO,
    THESIS_RC,
    figure_size,
    thesis_style,
)
from evaluation.plotting.shared.labels import header_label

BOX_FILL = "#ffffff"
EDGE = "#555555"


@dataclass(frozen=True)
class Node:
    """A labelled box in axes coordinates (0 to 1 on both axes)."""

    x: float
    y: float
    w: float
    h: float
    text: str
    color: str = BOX_FILL
    size: float = NOTE_SIZE
    wrap: int = 20

    @property
    def center(self) -> tuple[float, float]:
        """Centre of the box.

        Returns:
            The (x, y) point at the middle of the box.
        """
        return self.x + self.w / 2, self.y + self.h / 2


@thesis_style
def canvas(width: float, height: float, title: str | None = None) -> tuple[Figure, Axes]:
    """Create a blank axes covering the unit square with the thesis style.

    Args:
        width: Figure width in inches.
        height: Figure height in inches.
        title: Optional title above the axes.

    Returns:
        The figure and its axes, with coordinates running from 0 to 1 on both axes.
    """
    with plt.rc_context(THESIS_RC):
        fig, ax = plt.subplots(figsize=figure_size(width, height))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if title:
        ax.set_title(title)
    return fig, ax


@thesis_style
def draw_node(ax: Axes, node: Node) -> None:
    """Draw one box with its wrapped label.

    Args:
        ax: Axes to draw on.
        node: Box to draw, with its position, size, colour and text.
    """
    ax.add_patch(
        FancyBboxPatch(
            (node.x, node.y),
            node.w,
            node.h,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            fc=node.color,
            ec=EDGE,
            lw=0.8,
        )
    )
    ax.text(
        *node.center,
        textwrap.fill(header_label(node.text), node.wrap),
        ha="center",
        va="center",
        fontsize=node.size,
        linespacing=1.25,
    )


def draw_arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Draw one arrow between two points in axes coordinates.

    Args:
        ax: Axes to draw on.
        start: Arrow tail as (x, y) in axes coordinates from 0 to 1.
        end: Arrow head as (x, y) in axes coordinates from 0 to 1.
    """
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": EDGE, "lw": 0.9})


def draw_chain(ax: Axes, nodes: Sequence[Node]) -> None:
    """Draw every node, linking each to the next one to its right at mid-height.

    Args:
        ax: Axes to draw on.
        nodes: Boxes in left-to-right order.
    """
    for node in nodes:
        draw_node(ax, node)
    for left, right in zip(nodes[:-1], nodes[1:], strict=True):
        draw_arrow(ax, (left.x + left.w, left.center[1]), (right.x, right.center[1]))


@thesis_style
def draw_caption(ax: Axes, text: str, *, y: float = 0.02, wrap: int = 150) -> None:
    """Draw a centred caption under a schematic.

    Args:
        ax: Axes to draw on.
        text: Caption text; it is wrapped to the given width.
        y: Height of the caption in axes coordinates.
        wrap: Maximum characters per line before wrapping.
    """
    ax.text(0.5, y, textwrap.fill(text, wrap), ha="center", fontsize=NOTE_SIZE, color=EDGE)


def status_colour(index: int) -> str:
    """Okabe-Ito colour for a status index, wrapping around the palette.

    Args:
        index: Status number; any integer, wrapped to the palette length.

    Returns:
        The colour as a hex string.
    """
    return OKABE_ITO[index % len(OKABE_ITO)]
