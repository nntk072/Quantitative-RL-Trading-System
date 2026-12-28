"""Draw the four trained policies side by side as one comparison figure.

Each column is one model. Each row is one stage, from the observation inputs down to the parameter count. Shapes
are written as sequence length by channels. Icons name the kind of module, dashed outlines mark an input or head a
model does not have, and hatching marks higher-timeframe streams whose history is masked. The account vector enters
the latent after its own 32-value layer, so it gets a band of its own beside the market path. The sizes come from the
architecture description that the export script reads from the checkpoints, so the figure follows the reconciled
counts and does not need the checkpoints to be redrawn.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

FIGURE_WIDTH_IN = 5.6
GUTTER_IN = 0.66
COLUMN_GAP_IN = 0.08
RIGHT_MARGIN_IN = 0.04
TOP_MARGIN_IN = 0.06
BAND_GAP_IN = 0.11
BOX_GAP_IN = 0.05
HEADER_IN = 0.40
PARAMETER_IN = 0.40
LEGEND_IN = 0.24
ICON_IN = 0.18
PAD_IN = 0.05
CORNER_IN = 0.05
TEXT_PT = 6.7
TITLE_PT = 8.0
SUBTITLE_PT = 6.4
LINE_IN = TEXT_PT * 1.22 / 72
ACCOUNT_SHARE = 0.58
# Band heights in inches, from the top of the figure downwards. The input and head bands hold stacked boxes.
ROWS: tuple[tuple[str, float], ...] = (
    ("input", 1.00),
    ("encoder", 0.40),
    ("fusion", 0.42),
    ("account", 0.36),
    ("latent", 0.42),
    ("trunks", 0.57),
    ("heads", 1.02),
)
ROW_LABELS = {
    "input": "Inputs",
    "encoder": "Encoder",
    "fusion": "Fusion",
    "account": "Account",
    "latent": "Latent",
    "trunks": "Trunks",
    "heads": "Heads",
    "parameters": "Parameters",
}
HEADERS = {
    "P": ("P · Price only", "No setup candidates"),
    "A": ("A · Single stream", "Setup candidates"),
    "B": ("B · Cross-timeframe", "Higher timeframes masked"),
    "C": ("C · Cross-timeframe", "Higher timeframes complete"),
}
FILLS = {
    "input": "#EEF2F8",
    "account": "#E7F2EC",
    "encoder": "#E8F1E2",
    "fusion": "#FBEEDD",
    "latent": "#F3EAF3",
    "trunk": "#E9E8F6",
    "head": "#E7EEF8",
    "absent": "#FFFFFF",
    "masked": "#F4F4F4",
}
EDGES = {
    "input": "#3E5C80",
    "account": "#2E6E55",
    "encoder": "#4A7A3E",
    "fusion": "#9A6418",
    "latent": "#7A4A76",
    "trunk": "#4F4A8C",
    "head": "#2F5C8A",
    "absent": "#9A9A9A",
}
ENCODER_BAR = "#4A7A3E"
HEAD_BAR = "#4F4A8C"
HATCH_COLOUR = "#CFCFCF"
RC = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "hatch.linewidth": 0.35,
    "pdf.fonttype": 42,
}


def _column_width() -> float:
    """Return the width of one model column in inches."""
    return (FIGURE_WIDTH_IN - GUTTER_IN - RIGHT_MARGIN_IN - 3 * COLUMN_GAP_IN) / 4


def _layout() -> tuple[dict[str, tuple[float, float]], float]:
    """Return the top and bottom depth of every band, measured downwards, and the figure height."""
    bands: dict[str, tuple[float, float]] = {}
    depth = TOP_MARGIN_IN
    bands["header"] = (depth, depth + HEADER_IN)
    depth += HEADER_IN + BAND_GAP_IN
    for name, height in ROWS:
        bands[name] = (depth, depth + height)
        depth += height + BAND_GAP_IN
    bands["parameters"] = (depth, depth + PARAMETER_IN)
    depth += PARAMETER_IN + BAND_GAP_IN
    bands["legend"] = (depth, depth + LEGEND_IN)
    depth += LEGEND_IN
    return bands, depth + 0.02


class _Sheet:
    """Draw boxes, text, icons, arrows and bars in inches, measured downwards from the top edge."""

    def __init__(self, axis: Any, height: float) -> None:
        self.axis = axis
        self.height = height

    def y(self, depth: float) -> float:
        """Convert a depth below the top edge to the vertical axis coordinate."""
        return self.height - depth

    def box(
        self,
        x: float,
        depth: float,
        width: float,
        height: float,
        kind: str,
        *,
        dashed: bool = False,
        hatched: bool = False,
    ) -> None:
        """Draw a rounded box. Hatched boxes mark masked history and dashed boxes mark absent parts."""
        face = FILLS["masked"] if hatched else FILLS[kind]
        edge = EDGES[kind]
        bottom = self.y(depth + height)
        self.axis.add_patch(
            FancyBboxPatch(
                (x, bottom),
                width,
                height,
                boxstyle=f"round,pad=0,rounding_size={CORNER_IN}",
                linewidth=0.6,
                edgecolor=edge,
                facecolor=face,
                linestyle=(0, (2.2, 1.6)) if dashed else "-",
                zorder=1,
            )
        )
        if hatched:
            self.axis.add_patch(
                Rectangle(
                    (x, bottom),
                    width,
                    height,
                    facecolor="none",
                    edgecolor=HATCH_COLOUR,
                    hatch="////",
                    linewidth=0,
                    zorder=1.5,
                )
            )

    def text(
        self,
        x: float,
        depth: float,
        lines: Sequence[tuple[str, str]],
        *,
        align: str = "left",
        size: float = TEXT_PT,
        italic: bool = False,
    ) -> None:
        """Write lines of text centred vertically on a depth, each line given as (text, weight)."""
        count = len(lines)
        for index, (content, weight) in enumerate(lines):
            offset = ((count - 1) / 2 - index) * LINE_IN
            self.axis.text(
                x,
                self.y(depth) + offset,
                content,
                ha=align,
                va="center",
                fontsize=size,
                fontweight=weight,
                style="italic" if italic else "normal",
                zorder=3,
            )

    def card(
        self,
        x: float,
        depth: float,
        width: float,
        height: float,
        kind: str,
        lines: Sequence[tuple[str, str]],
        *,
        icon: str | None = None,
        icon_slot: bool = True,
        dashed: bool = False,
        hatched: bool = False,
    ) -> None:
        """Draw a box with its text and, when given, an icon to the left of the text.

        Text starts after the icon slot in every box of a column, so the labels share one left edge. A card
        without a slot, such as the narrow account card, starts its text at the padding instead.
        """
        self.box(x, depth, width, height, kind, dashed=dashed, hatched=hatched)
        if icon is not None:
            self.icon(
                icon, x + PAD_IN, self.y(depth + height / 2) - ICON_IN / 2, ICON_IN, EDGES[kind]
            )
        text_x = x + PAD_IN + ICON_IN + 0.05 if icon_slot else x + PAD_IN
        self.text(text_x, depth + height / 2, lines)

    def icon(self, kind: str, x: float, y: float, size: float, colour: str) -> None:
        """Draw one icon in a square with its lower-left corner at (x, y)."""
        axis = self.axis
        line = {"color": colour, "lw": 0.5, "solid_capstyle": "round", "zorder": 4}
        dot = {"color": colour, "linewidths": 0, "zorder": 5}
        if kind == "series":
            u = np.array([0.0, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 1.0])
            v = np.array([0.25, 0.60, 0.40, 0.82, 0.50, 0.72, 0.30, 0.55])
            axis.plot(x + u * size, y + v * size, **line)
        elif kind == "streams":
            wave = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
            shape = np.array([0.0, 1.0, -0.5, 1.0, 0.0])
            for level, bump in ((0.80, 0.12), (0.50, -0.10), (0.20, 0.08)):
                axis.plot(x + wave * size, y + (level + bump * shape) * size, **line)
        elif kind == "tcn":
            u = np.linspace(0.06, 0.94, 6)
            levels = (0.10, 0.50, 0.90)
            for row, (low, high) in enumerate(zip(levels, levels[1:], strict=False)):
                step = 1 if row == 0 else 2
                for i in range(len(u)):
                    for j in {i, i + step}:
                        if j < len(u):
                            axis.plot(
                                [x + u[i] * size, x + u[j] * size],
                                [y + low * size, y + high * size],
                                color=colour,
                                lw=0.3,
                                zorder=4,
                            )
            for level in levels:
                axis.scatter(x + u * size, np.full(len(u), y + level * size), s=2.0, **dot)
        elif kind == "attention":
            nodes = np.array([[0.5, 0.92], [0.10, 0.38], [0.90, 0.38], [0.28, 0.06], [0.72, 0.06]])
            for a in range(len(nodes)):
                for b in range(a + 1, len(nodes)):
                    axis.plot(
                        x + nodes[[a, b], 0] * size,
                        y + nodes[[a, b], 1] * size,
                        color=colour,
                        lw=0.3,
                        zorder=4,
                    )
            axis.scatter(x + nodes[:, 0] * size, y + nodes[:, 1] * size, s=3.5, **dot)
        elif kind == "readout":
            xs = x + np.array([0.06, 0.26, 0.46, 0.66]) * size
            axis.scatter(
                xs,
                np.full(4, y + 0.5 * size),
                s=5,
                facecolors="none",
                edgecolors=colour,
                linewidths=0.4,
                zorder=4,
            )
            axis.scatter([x + 0.90 * size], [y + 0.5 * size], s=9, **dot)
        elif kind == "gauge":
            centre = (x + 0.5 * size, y + 0.28 * size)
            axis.add_patch(
                Arc(
                    centre,
                    0.86 * size,
                    0.86 * size,
                    theta1=0,
                    theta2=180,
                    edgecolor=colour,
                    linewidth=0.5,
                    zorder=4,
                )
            )
            angle = math.radians(55)
            tip = (
                centre[0] + 0.36 * size * math.cos(angle),
                centre[1] + 0.36 * size * math.sin(angle),
            )
            axis.plot([centre[0], tip[0]], [centre[1], tip[1]], **line)
            axis.scatter([centre[0]], [centre[1]], s=3, **dot)
        elif kind == "vector":
            for k in range(6):
                axis.add_patch(
                    Rectangle(
                        (x + (0.03 + k * 0.16) * size, y + 0.32 * size),
                        0.12 * size,
                        0.36 * size,
                        facecolor=colour if k >= 4 else "none",
                        edgecolor=colour,
                        linewidth=0.4,
                        zorder=4,
                    )
                )
        elif kind == "tanh":
            u = np.linspace(0, 1, 60)
            axis.plot(x + u * size, y + (0.5 + 0.40 * np.tanh(3.0 * (u - 0.5))) * size, **line)
            axis.plot(
                [x, x + size], [y + 0.5 * size] * 2, color=colour, lw=0.25, alpha=0.5, zorder=3
            )
        elif kind == "categorical":
            for k, height in enumerate((0.34, 0.86, 0.52, 0.24)):
                axis.add_patch(
                    Rectangle(
                        (x + (0.08 + k * 0.22) * size, y),
                        0.15 * size,
                        height * size,
                        facecolor=colour if k == 1 else "none",
                        edgecolor=colour,
                        linewidth=0.4,
                        zorder=4,
                    )
                )
        elif kind == "gaussian":
            u = np.linspace(0, 1, 60)
            axis.plot(
                x + u * size,
                y + (0.08 + 0.84 * np.exp(-(((u - 0.5) / 0.16) ** 2))) * size,
                **line,
            )
            axis.plot(
                [x, x + size], [y + 0.08 * size] * 2, color=colour, lw=0.25, alpha=0.5, zorder=3
            )
        else:
            raise ValueError(f"unknown icon {kind!r}")

    def arrow(self, x: float, start: float, end: float) -> None:
        """Draw a short downward arrow between two depths at one horizontal position."""
        self.axis.add_patch(
            FancyArrowPatch(
                (x, self.y(start)),
                (x, self.y(end)),
                arrowstyle="-|>",
                mutation_scale=4,
                linewidth=0.5,
                color="#4A4A4A",
                shrinkA=0,
                shrinkB=0,
                zorder=5,
            )
        )

    def bar(
        self,
        x: float,
        depth: float,
        width: float,
        height: float,
        parts: Sequence[tuple[float, str]],
    ) -> None:
        """Draw a horizontal bar split into parts whose widths follow their values."""
        total = sum(value for value, _ in parts)
        left = x
        for value, colour in parts:
            part = width * value / total
            self.axis.add_patch(
                Rectangle(
                    (left, self.y(depth + height)),
                    part,
                    height,
                    facecolor=colour,
                    edgecolor="none",
                    zorder=2,
                )
            )
            left += part


def _draw_inputs(
    sheet: _Sheet,
    x: float,
    width: float,
    bands: dict[str, tuple[float, float]],
    model: dict[str, Any],
) -> None:
    """Draw the one-minute stream above the higher-timeframe streams, or a dashed box when there are none."""
    top, bottom = bands["input"]
    box = (bottom - top - BOX_GAP_IN) / 2
    streams = model["streams"]
    one_minute = streams[0]
    higher = streams[1:]
    masked = bool(higher) and not all(stream["history_available"] for stream in higher)
    sheet.card(
        x,
        top,
        width,
        box,
        "input",
        [
            ("One-minute stream", "bold"),
            (f"{one_minute['window_bars']} × {one_minute['columns']}", "normal"),
        ],
        icon="series",
    )
    depth = top + box + BOX_GAP_IN
    if higher:
        windows = [stream["window_bars"] for stream in higher]
        shape = f"{min(windows)}–{max(windows)} × {higher[0]['columns']}"
        state = "masked" if masked else "complete"
        sheet.card(
            x,
            depth,
            width,
            box,
            "input",
            [(f"{len(higher)} higher timeframes", "bold"), (f"{shape}, {state}", "normal")],
            icon="streams",
            hatched=masked,
        )
    else:
        sheet.card(
            x,
            depth,
            width,
            box,
            "absent",
            [("Higher timeframes", "bold"), ("none", "normal")],
            dashed=True,
        )


def _draw_column(
    sheet: _Sheet,
    x: float,
    width: float,
    model: dict[str, Any],
    bands: dict[str, tuple[float, float]],
    maximum: int,
) -> None:
    """Draw one model as a column of stages, with its header, its arrows and its parameter bar."""
    centre = x + width / 2
    higher = bool(model["streams"][1:])
    setup = model["candidate_count"] > 0
    title, subtitle = HEADERS[model["model"]]
    header_top, _ = bands["header"]
    sheet.text(centre, header_top + 0.13, [(title, "bold")], align="center", size=TITLE_PT)
    sheet.text(
        centre,
        header_top + 0.30,
        [(subtitle, "normal")],
        align="center",
        size=SUBTITLE_PT,
        italic=True,
    )

    _draw_inputs(sheet, x, width, bands, model)

    top, bottom = bands["encoder"]
    if higher:
        sheet.card(
            x,
            top,
            width,
            bottom - top,
            "encoder",
            [("9 TCN branches", "bold"), ("one per stream", "normal")],
            icon="tcn",
        )
    else:
        sheet.card(
            x,
            top,
            width,
            bottom - top,
            "encoder",
            [("Temporal CNN", "bold"), ("4 blocks", "normal"), ("dilations 1–8", "normal")],
            icon="tcn",
        )

    top, bottom = bands["fusion"]
    if higher:
        sheet.card(
            x,
            top,
            width,
            bottom - top,
            "fusion",
            [
                ("Attention fusion", "bold"),
                ("1 layer, 4 heads", "normal"),
                ("masked mean pool", "normal"),
            ],
            icon="attention",
        )
    else:
        sheet.card(
            x,
            top,
            width,
            bottom - top,
            "fusion",
            [("Last valid step", "bold"), ("linear → 128", "normal")],
            icon="readout",
        )

    top, bottom = bands["account"]
    account_width = width * ACCOUNT_SHARE
    sheet.card(
        x,
        top,
        account_width,
        bottom - top,
        "account",
        [("Account MLP", "bold"), (f"{model['account_coordinates']} → 32", "normal")],
        icon_slot=False,
    )

    top, bottom = bands["latent"]
    sheet.card(
        x,
        top,
        width,
        bottom - top,
        "latent",
        [("Latent, 160", "bold"), ("128 market", "normal"), ("32 account", "normal")],
        icon="vector",
    )

    top, bottom = bands["trunks"]
    trunk = (bottom - top - BOX_GAP_IN) / 2
    for index, name in enumerate(("Policy trunk", "Value trunk")):
        sheet.card(
            x,
            top + index * (trunk + BOX_GAP_IN),
            width,
            trunk,
            "trunk",
            [(name, "bold"), ("256 → 128, tanh", "normal")],
            icon="tanh",
        )

    top, bottom = bands["heads"]
    head = 0.27
    stacked = bottom - top - 2 * BOX_GAP_IN - 2 * head
    first = top
    second = top + head + BOX_GAP_IN
    third = second + head + BOX_GAP_IN
    if setup:
        sheet.card(
            x,
            first,
            width,
            head,
            "head",
            [("Setup logits, 109", "bold"), ("sample → embed 32", "normal")],
            icon="categorical",
        )
        sheet.card(
            x,
            second,
            width,
            head,
            "head",
            [("Execution body", "bold"), ("160 → 128 → 128", "normal")],
        )
        sheet.card(
            x,
            third,
            width,
            stacked,
            "head",
            [
                ("Continuous, 3", "bold"),
                ("linear mean, log σ", "normal"),
                ("stop mode 4 · exit 2", "normal"),
            ],
            icon="gaussian",
        )
    else:
        sheet.card(
            x,
            first,
            width,
            head,
            "absent",
            [("No setup head", "bold"), ("no candidates", "normal")],
            dashed=True,
        )
        sheet.card(
            x,
            second,
            width,
            head,
            "absent",
            [("No execution body", "bold"), ("no continuous action", "normal")],
            dashed=True,
        )
        sheet.card(
            x,
            third,
            width,
            stacked,
            "head",
            [("Discrete, 3", "bold"), ("flat · long · short", "normal")],
            icon="categorical",
        )

    _draw_arrows(sheet, x, width, bands)

    top, _ = bands["parameters"]
    total = model["policy_parameters"]
    encoder = model["encoder_parameters"]
    sheet.text(x, top + 0.11, [(f"{total / 1e6:.2f} M parameters", "bold")])
    sheet.bar(
        x,
        top + 0.19,
        width * total / maximum,
        0.10,
        [(encoder, ENCODER_BAR), (total - encoder, HEAD_BAR)],
    )
    sheet.text(x, top + 0.36, [(f"{encoder / total:.0%} encoder", "normal")], size=6.3, italic=True)


def _draw_arrows(
    sheet: _Sheet, x: float, width: float, bands: dict[str, tuple[float, float]]
) -> None:
    """Draw the data path of one column.

    The fusion output runs down the right side of the account row, and the account output joins the latent from
    the left, so the two inputs of the latent vector are separate arrows.
    """
    centre = x + width / 2
    sheet.arrow(centre, bands["input"][1], bands["encoder"][0])
    sheet.arrow(centre, bands["encoder"][1], bands["fusion"][0])
    sheet.arrow(x + 0.82 * width, bands["fusion"][1], bands["latent"][0])
    sheet.arrow(x + 0.28 * width, bands["account"][1], bands["latent"][0])
    sheet.arrow(centre, bands["latent"][1], bands["trunks"][0])
    sheet.arrow(centre, bands["trunks"][1], bands["heads"][0])


def _draw_legend(sheet: _Sheet, bands: dict[str, tuple[float, float]]) -> None:
    """Draw the key for the outlines, the hatching and the parameter bars."""
    top, _ = bands["legend"]
    depth = top + 0.12
    swatch = 0.22
    x = GUTTER_IN
    sheet.box(x, depth - 0.07, swatch, 0.14, "input")
    sheet.text(x + swatch + 0.05, depth, [("present", "normal")], size=6.4)
    x += 0.80
    sheet.box(x, depth - 0.07, swatch, 0.14, "absent", dashed=True)
    sheet.text(x + swatch + 0.05, depth, [("absent", "normal")], size=6.4)
    x += 0.80
    sheet.box(x, depth - 0.07, swatch, 0.14, "input", hatched=True)
    sheet.text(x + swatch + 0.05, depth, [("history masked", "normal")], size=6.4)
    x += 1.15
    sheet.bar(x, depth - 0.07, swatch, 0.14, [(1.0, ENCODER_BAR)])
    sheet.text(x + swatch + 0.05, depth, [("encoder parameters", "normal")], size=6.4)
    x += 1.35
    sheet.bar(x, depth - 0.07, swatch, 0.14, [(1.0, HEAD_BAR)])
    sheet.text(x + swatch + 0.05, depth, [("heads", "normal")], size=6.4)


def _draw_row_labels(sheet: _Sheet, bands: dict[str, tuple[float, float]]) -> None:
    """Write the stage name to the left of each band."""
    for name, label in ROW_LABELS.items():
        top, bottom = bands[name]
        sheet.axis.text(
            GUTTER_IN - 0.08,
            sheet.y((top + bottom) / 2),
            label,
            ha="right",
            va="center",
            fontsize=6.8,
            style="italic",
            color="#444444",
        )


def draw_policy_architecture(models: Sequence[dict[str, Any]], path: Path) -> None:
    """Write the comparison figure of the given models to a PDF file.

    Each model is a mapping with its letter ``model``, its ``encoder_parameters`` and ``policy_parameters``, its
    trade-setup ``candidate_count`` (zero for the price-only policy), its ``account_coordinates``, and its
    ``streams`` in observation order, the one-minute stream first. Each stream has ``timeframe``, ``columns``,
    ``window_bars`` and ``history_available``.
    """
    bands, height = _layout()
    width = _column_width()
    maximum = max(model["policy_parameters"] for model in models)
    with plt.rc_context(RC):
        figure = plt.figure(figsize=(FIGURE_WIDTH_IN, height))
        axis = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        axis.set_xlim(0, FIGURE_WIDTH_IN)
        axis.set_ylim(0, height)
        axis.axis("off")
        sheet = _Sheet(axis, height)
        for index, model in enumerate(models):
            left = GUTTER_IN + index * (width + COLUMN_GAP_IN)
            _draw_column(sheet, left, width, model, bands, maximum)
        _draw_row_labels(sheet, bands)
        _draw_legend(sheet, bands)
        figure.savefig(path)
        plt.close(figure)
