"""Schematic figures for the documentation set, drawn from the documented structure.

Each builder returns a figure; the caller publishes it with a figure manifest and records
the source document. Flow steps follow the cited concept docs and AGENTS.md. Layout
constants stay local to this module.
"""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from evaluation.plotting.shared.figure_output import (
    FIGURE_RC,
    NOTE_SIZE,
    OKABE_ITO,
    figure_size,
    figure_style,
)
from evaluation.plotting.shared.schematic import (
    EDGE,
    Node,
    canvas,
    draw_arrow,
    draw_caption,
    draw_chain,
    draw_node,
)

BLUE, YELLOW, GREEN, ORANGE = OKABE_ITO[5], OKABE_ITO[1], OKABE_ITO[2], OKABE_ITO[3]
WHITE = "#ffffff"


@figure_style
def architecture_figure() -> Figure:
    """Conceptual package layout; the generated dependency graph is authoritative.

    Returns:
        Matplotlib ``Figure`` drawing the conceptual package layout with boxes and arrows.
    """
    fig, ax = canvas(
        11.5,
        5.0,
        "Package layout (conceptual; the generated dependency graph lists the actual imports)",
    )
    ax.set_ylim(-0.08, 1.0)
    width = 0.13
    xs = [0.01, 0.18, 0.35, 0.52, 0.69, 0.86]
    for node in [
        Node(xs[0], 0.80, width, 0.11, "configuration", BLUE),
        Node(xs[1], 0.80, width, 0.11, "market_data", BLUE),
        Node(xs[2], 0.80, width, 0.11, "features", BLUE),
        Node(xs[4], 0.80, width, 0.11, "simulation", BLUE),
        *[
            Node(x, 0.52, width, 0.11, text)
            for x, text in zip(
                xs,
                ["decisioning", "models", "learning", "training", "evaluation", "artifacts"],
                strict=True,
            )
        ],
        Node(xs[2], 0.22, width, 0.11, "compute"),
        Node(xs[3], 0.22, width, 0.11, "experiments"),
        Node(xs[4], 0.22, width, 0.11, "reports"),
        Node(xs[0], 0.04, width, 0.11, "live", YELLOW),
        Node(xs[1], 0.04, width + 0.06, 0.11, "integrations / mt5", YELLOW),
    ]:
        draw_node(ax, node)
    draw_arrow(ax, (xs[0] + width, 0.855), (xs[1], 0.855))
    draw_arrow(ax, (xs[1] + width, 0.855), (xs[2], 0.855))
    for index in range(5):
        draw_arrow(ax, (xs[index] + width, 0.575), (xs[index + 1], 0.575))
    draw_arrow(ax, (xs[2] + width / 2, 0.80), (xs[2] + width / 2, 0.63))
    draw_arrow(ax, (xs[4] + width / 2, 0.63), (xs[4] + width / 2, 0.80))
    draw_arrow(ax, (xs[2] + width / 2, 0.33), (xs[2] + width / 2, 0.52))
    draw_arrow(ax, (xs[3] + width / 2, 0.33), (xs[3] + width / 2, 0.52))
    draw_arrow(ax, (xs[4] + width / 2, 0.52), (xs[4] + width / 2, 0.33))
    draw_arrow(ax, (xs[0] + width, 0.095), (xs[1], 0.095))
    draw_caption(
        ax,
        "Arrows show the intended layering: features to learning, compute to learning, "
        "experiments to training, evaluation to simulation and reports.",
        y=-0.05,
    )
    return fig


@figure_style
def trade_lifecycle_figure() -> Figure:
    """Trade lifecycle flowchart from docs/concepts/trade_lifecycle.md.

    Returns:
        Matplotlib ``Figure`` drawing the trade lifecycle flowchart.
    """
    fig, ax = canvas(8.0, 7.0, "Trade lifecycle")
    ax.set_ylim(-0.06, 1.0)
    bw, bh, cx = 0.26, 0.065, 0.5
    main = [
        (0.95, "observation"),
        (0.86, "policy action (intent)"),
        (0.77, "eligibility and action decoding"),
        (0.68, "resolve stop, target and size"),
        (0.59, "account and risk guardrails"),
        (0.50, "quote and fill (approved)"),
        (0.41, "position open"),
        (0.32, "advance market to next decision bar"),
    ]
    nodes = [Node(cx - bw / 2, y - bh / 2, bw, bh, text, wrap=26) for y, text in main]
    for node in nodes:
        draw_node(ax, node)
    for upper, lower in zip(nodes[:-1], nodes[1:], strict=True):
        draw_arrow(ax, (cx, upper.y), (cx, lower.y + lower.h))
    draw_node(ax, Node(cx - bw / 2, 0.22 - bh / 2, bw, bh, "stop or target reached?", wrap=26))
    draw_arrow(ax, (cx, nodes[-1].y), (cx, 0.22 + bh / 2))
    draw_node(ax, Node(0.03, 0.66, 0.22, 0.08, "reject: no position change", ORANGE, wrap=24))
    draw_arrow(ax, (cx - bw / 2, 0.77), (0.14, 0.74))
    draw_arrow(ax, (cx - bw / 2, 0.59), (0.14, 0.66))
    ax.text(0.17, 0.80, "ineligible", fontsize=NOTE_SIZE, color=EDGE)
    ax.text(0.17, 0.62, "rejected", fontsize=NOTE_SIZE, color=EDGE)
    draw_node(
        ax,
        Node(
            0.03, 0.48, 0.22, 0.08, "return next observation, reward, diagnostics", wrap=24, size=8
        ),
    )
    draw_arrow(ax, (0.14, 0.66), (0.14, 0.56))
    draw_node(
        ax,
        Node(
            0.03,
            0.04,
            0.30,
            0.08,
            "no: update protection and remaining size, then loop to policy action",
            size=8,
            wrap=28,
        ),
    )
    draw_node(
        ax,
        Node(
            0.37,
            0.04,
            0.26,
            0.08,
            "partial target: reduce size, realize partial PnL",
            size=8,
            wrap=30,
        ),
    )
    draw_node(
        ax,
        Node(
            0.69,
            0.04,
            0.28,
            0.08,
            "full exit: close position, reconcile costs and PnL",
            GREEN,
            size=8,
            wrap=32,
        ),
    )
    draw_arrow(ax, (cx - 0.03, 0.22 - bh / 2), (0.18, 0.12))
    draw_arrow(ax, (cx, 0.22 - bh / 2), (0.50, 0.12))
    draw_arrow(ax, (cx + 0.03, 0.22 - bh / 2), (0.83, 0.12))
    draw_arrow(ax, (0.37, 0.08), (0.33, 0.08))
    for x, text in ((0.18, "no"), (0.52, "partial"), (0.84, "full exit")):
        ax.text(x, 0.14, text, fontsize=NOTE_SIZE, color=EDGE)
    draw_caption(
        ax,
        "Rejections record the reason and return the next observation; the stop/target branches are alternatives.",
        y=-0.03,
    )
    return fig


@figure_style
def observation_to_order_figure() -> Figure:
    """Causal observation to proposed, then accepted or rejected, order (observations_and_actions.md).

    Returns:
        Matplotlib ``Figure`` drawing the flow from causal observation to a proposed order and its
        accepted or rejected outcome.
    """
    fig, ax = canvas(
        11.5,
        3.8,
        "From causal data to a proposed order",
    )
    steps = [
        "timestamped market data",
        "causal features",
        "observation branches and masks",
        "policy distribution",
        "decode schema action",
        "proposed intent",
        "eligibility, execution and risk checks",
    ]
    width, step, y, height = 0.12, 0.14, 0.56, 0.26
    xs = [0.01 + index * step for index in range(len(steps))]
    main = [
        Node(x, y, width, height, text, size=8, wrap=15) for x, text in zip(xs, steps, strict=True)
    ]
    draw_chain(ax, main)
    draw_node(ax, Node(xs[2], 0.86, width, 0.09, "account and open position", size=8, wrap=15))
    draw_arrow(ax, (xs[2] + width / 2, 0.86), (xs[2] + width / 2, y + height))
    last = xs[-1]
    draw_node(
        ax,
        Node(
            last - 0.22, 0.14, 0.16, 0.2, "approved: fill, update account", GREEN, size=8, wrap=15
        ),
    )
    draw_node(
        ax,
        Node(last - 0.03, 0.14, width, 0.2, "rejected: no order, reason recorded", size=8, wrap=15),
    )
    draw_arrow(ax, (last + width / 2, y), (last + width / 2 - 0.03, 0.34))
    draw_arrow(ax, (last + width / 2 - 0.05, y), (last - 0.14, 0.34))
    ax.text(last + width / 2 + 0.01, 0.42, "rejected", fontsize=NOTE_SIZE, color=EDGE)
    ax.text(last - 0.19, 0.42, "accepted", fontsize=NOTE_SIZE, color=EDGE)
    draw_caption(
        ax,
        "The account changes only after the environment accepts the intent and processes its execution path.",
    )
    return fig


@figure_style
def htf_alignment_figure() -> Figure:
    """Higher-timeframe values become visible only after their bar closes (no backward fill).

    Returns:
        Matplotlib ``Figure`` illustrating forward-only higher-timeframe alignment.
    """
    with plt.rc_context(FIGURE_RC):
        fig, ax = plt.subplots(figsize=figure_size(11.0, 2.6))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    for k in range(4):
        ax.add_patch(Rectangle((k, 0.9), 1.0, 0.45, fc=BLUE, ec=EDGE, lw=0.6))
        ax.text(
            k + 0.5, 1.12, f"M1 {10 + k:02d}:00-{10 + k:02d}:59", ha="center", fontsize=NOTE_SIZE
        )
    ax.add_patch(Rectangle((0, 0.2), 2.0, 0.45, fc=GREEN, ec=EDGE, lw=0.6))
    ax.text(1.0, 0.42, "H1 bar 09:00 (available from 10:00)", ha="center", fontsize=NOTE_SIZE)
    ax.add_patch(Rectangle((2, 0.2), 2.0, 0.45, fc=YELLOW, ec=EDGE, lw=0.6))
    ax.text(3.0, 0.42, "H1 bar 10:00 (available from 11:00)", ha="center", fontsize=NOTE_SIZE)
    for x, label in ((0.0, "10:00"), (1.0, "10:30 decision"), (2.0, "11:00 H1 closes")):
        ax.plot([x, x], [0.12, 1.36], color="#999999", lw=0.6, ls=":")
        ax.text(x, 0.02, label, ha="center", fontsize=NOTE_SIZE)
    ax.text(
        2.0,
        1.45,
        "H1 values become visible only after the bar closes (no backward fill)",
        ha="center",
        fontsize=NOTE_SIZE,
    )
    ax.set_title("Higher-timeframe alignment: forward only")
    return fig


@figure_style
def reverification_flow_figure() -> Figure:
    """Artifact admission and reverification: what is written, and what is left unchanged.

    Returns:
        Matplotlib ``Figure`` drawing the artifact reverification flow.
    """
    fig, ax = canvas(
        11.5, 3.4, "Artifact admission and reverification (what changed, and what did not)"
    )
    xs = [0.01 + index * 0.2 for index in range(5)]
    texts = [
        ("run ends: attempt status failed (validator)", ORANGE),
        ("artifact validator re-run on the same attempt", WHITE),
        ("original attempt record left unchanged", WHITE),
        ("separate record written under reports/attempt_reverifications/", WHITE),
        ("admitted or refused (CLI exit status 0 or 1)", GREEN),
    ]
    nodes = [
        Node(x, 0.34, 0.17, 0.36, text, colour, size=8, wrap=24)
        for x, (text, colour) in zip(xs, texts, strict=True)
    ]
    draw_chain(ax, nodes)
    draw_caption(
        ax,
        "The reverification writes a separate record; the original attempt record is not edited.",
    )
    return fig


ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "docs/_static/figures"
SVG_RC = {"svg.hashsalt": "qrl-schematic", "svg.fonttype": "none"}

PUBLISHED: dict[str, Callable[[], Figure]] = {
    "architecture-overview": architecture_figure,
    "trade-lifecycle": trade_lifecycle_figure,
    "observation-to-order": observation_to_order_figure,
    "higher-timeframe-alignment": htf_alignment_figure,
    "artifact-reverification": reverification_flow_figure,
}


def render_svg(builder: Callable[[], Figure]) -> bytes:
    """Return the SVG bytes of one schematic; the output is byte-identical across runs.

    Args:
        builder: Zero-argument callable that returns a Matplotlib ``Figure``.

    Returns:
        SVG document as bytes. Rendering uses fixed style settings and omits the date metadata, so
        repeated runs produce identical bytes. The figure is closed after rendering.
    """
    figure = builder()
    buffer = io.BytesIO()
    with plt.rc_context(SVG_RC):
        figure.savefig(buffer, format="svg", metadata={"Date": None})
    plt.close(figure)
    return buffer.getvalue()


def main(argv: list[str] | None = None, *, directory: Path = FIGURE_DIR) -> int:
    """Write the published schematics (--write) or fail when a committed SVG has drifted (--check).

    Args:
        argv: Command-line arguments to parse. ``None`` reads ``sys.argv[1:]``. Exactly one of
            ``--write`` (write the SVG files) or ``--check`` (compare against the committed files)
            is required.
        directory: Keyword-only directory that holds the SVG files. Defaults to ``FIGURE_DIR``.

    Returns:
        ``0`` when the SVG files were written or are current. ``1`` when ``--check`` finds a
        committed SVG that is missing or differs; the drifted paths are printed.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write the SVG files")
    mode.add_argument("--check", action="store_true", help="fail if committed SVG files differ")
    args = parser.parse_args(argv)
    drifted: list[str] = []
    for name, builder in PUBLISHED.items():
        target = directory / f"{name}.svg"
        content = render_svg(builder)
        if args.write:
            directory.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        elif not target.is_file() or target.read_bytes() != content:
            drifted.append(str(target))
    if args.check and drifted:
        print("Schematic figures are out of date; run schematic_diagrams --write:")
        print("\n".join(f"- {path}" for path in drifted))
        return 1
    print(f"{len(PUBLISHED)} schematic figures {'written' if args.write else 'are current'}.")
    return 0


__all__ = [
    "PUBLISHED",
    "architecture_figure",
    "htf_alignment_figure",
    "main",
    "observation_to_order_figure",
    "render_svg",
    "reverification_flow_figure",
    "trade_lifecycle_figure",
]


if __name__ == "__main__":
    sys.exit(main())
