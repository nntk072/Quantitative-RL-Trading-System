"""Display names, plain-language descriptions and candle sketches of the entry ideas, for the trade-idea report.

Keyed by the setup family as the replay names it. Sketch prices run on a 0..100 scale and are schematic.
"""

from __future__ import annotations

from dataclasses import dataclass

from evaluation.plotting.shared.labels import RUN_LABELS

GREEN, RED, AMBER = "#1a8a5a", "#c0392b", "#8a5a00"

DISPLAY_NAMES: dict[str, str] = {
    key: RUN_LABELS[key]
    for key in (
        "po3",
        "order_block",
        "standard_deviation",
        "fvg_retest",
        "ifvg_retest",
        "ifvg_unretested",
    )
}

DESCRIPTIONS: dict[str, str] = {
    "po3": "Power of 3: a liquidity sweep, then an inverted fair value gap in the opposite direction confirms distribution. "
    "The gap must still be active. A sweep alone is never a signal.",
    "order_block": "Order block (demand or supply zone): the last opposite candle before a displacement that closes beyond the "
    "previous swing. The zone is dead once a candle body goes beyond its far edge. Signal: price leaves the zone, "
    "comes back to touch it, and a later candle closes beyond the touching candle and back outside the zone.",
    "standard_deviation": "Swing retracement: price closes 0.5 to 0.786 of the way back along the last confirmed impulse leg. "
    "Despite its name it is a Fibonacci-style pullback, not a statistical band.",
    "fvg_retest": "Fair value gap (three-candle imbalance): price comes back into the gap, then a later candle closes beyond the "
    "touching candle and clear of the gap. The signal is that confirmation, so the touch can be several bars earlier.",
    "ifvg_retest": "Inverted gap: a gap that price closed through. Price returns to it from the other side, then a later candle "
    "closes beyond the touching candle.",
    "ifvg_unretested": "Inverted gap at the confirming close: a candle body closes through the gap and no retest is awaited.",
}


@dataclass(frozen=True)
class Sketch:
    """Schematic of one idea: the candle sketch and its annotations.

    Candles are (open, high, low, close); zones are (low, high, label, first candle); lines are (value, label, colour);
    entry is (candle, price); caption is the one-line explanation.
    """

    candles: tuple[tuple[float, float, float, float], ...]
    zones: tuple[tuple[float, float, str, int], ...]
    lines: tuple[tuple[float, str, str], ...]
    entry: tuple[int, float] | None
    caption: str


SKETCHES: dict[str, Sketch] = {
    "fvg_retest": Sketch(
        candles=(
            (30, 36, 27, 34),
            (34, 39, 32, 37),
            (37, 60, 36, 58),
            (58, 66, 52, 64),
            (64, 70, 62, 67),
            (67, 68, 55, 57),
            (57, 58, 46, 49),
            (49, 62, 47, 61),
        ),
        zones=((39, 52, "gap (candle 2 to 4)", 2),),
        lines=((28, "stop below the idea", RED), (72, "target: next real level", GREEN)),
        entry=(7, 61),
        caption="Fast move leaves a gap; price returns into it; a later candle closes above the touching candle.",
    ),
    "ifvg_unretested": Sketch(
        candles=(
            (70, 74, 66, 68),
            (68, 69, 60, 62),
            (62, 63, 40, 42),
            (42, 48, 34, 36),
            (36, 40, 28, 32),
            (32, 46, 30, 44),
            (44, 68, 42, 66),
        ),
        zones=((48, 60, "old bearish gap, now closed through", 1),),
        lines=((28, "stop", RED), (80, "target: next real level", GREEN)),
        entry=(6, 66),
        caption="A bearish gap is closed through by a candle body: it flips. Entry at that close, no retest awaited.",
    ),
    "ifvg_retest": Sketch(
        candles=(
            (70, 74, 66, 68),
            (68, 69, 60, 62),
            (62, 63, 40, 42),
            (42, 48, 34, 36),
            (36, 68, 34, 66),
            (66, 69, 58, 60),
            (60, 62, 50, 53),
            (53, 70, 52, 68),
        ),
        zones=((48, 60, "inverted gap, now support", 1),),
        lines=((32, "stop", RED), (82, "target: next real level", GREEN)),
        entry=(7, 68),
        caption="After the flip, price comes back to the gap from above; a later candle closes above the touching candle.",
    ),
    "order_block": Sketch(
        candles=(
            (46, 52, 44, 50),
            (50, 58, 48, 55),
            (55, 56, 44, 46),
            (46, 72, 45, 70),
            (70, 80, 66, 76),
            (76, 77, 62, 64),
            (64, 65, 52, 55),
            (55, 70, 53, 68),
        ),
        zones=((44, 56, "last down candle: order block", 2),),
        lines=(
            (40, "stop", RED),
            (82, "target: next real level", GREEN),
            (58, "swing high that was broken", AMBER),
        ),
        entry=(7, 68),
        caption="Last opposite candle before a displacement that breaks the swing high; return to it; confirmation close.",
    ),
    "po3": Sketch(
        candles=(
            (52, 58, 46, 55),
            (55, 59, 48, 50),
            (50, 56, 45, 53),
            (53, 55, 44, 47),
            (47, 48, 26, 30),
            (30, 44, 28, 42),
            (42, 62, 41, 60),
        ),
        zones=((45, 52, "gap closed through: turn confirmed", 3),),
        lines=(
            (44, "range low, swept", AMBER),
            (24, "stop below the sweep", RED),
            (78, "target: next real level", GREEN),
        ),
        entry=(6, 60),
        caption="Range, then a sweep below it (manipulation), then a gap closed through in the other direction (distribution).",
    ),
    "standard_deviation": Sketch(
        candles=(
            (22, 28, 18, 26),
            (26, 40, 24, 38),
            (38, 54, 36, 52),
            (52, 70, 50, 68),
            (68, 72, 60, 62),
            (62, 63, 50, 52),
            (52, 54, 38, 40),
            (40, 48, 36, 46),
        ),
        zones=((27, 45, "0.5 to 0.786 back along the leg", 0),),
        lines=((16, "stop below the leg", RED), (72, "target: leg high", GREEN)),
        entry=(7, 46),
        caption="Despite its name: a pullback 50 to 78.6% back along the last impulse leg, then a close in the leg's direction.",
    ),
}
