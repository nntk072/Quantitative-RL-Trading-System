"""Named, overlapping entry-idea signals for the shared trading policy.

Multiple ideas may be active on one bar. Direct directional policies may use
the signals as context; categorical setup-action policies also use the exact
per-idea, per-timeframe flags to mask ineligible setup choices. ``NO_TRADE``
remains available in either case.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd

from decisioning.trade_setup import TRADE_SETUP_IDEAS

_TIMEFRAMES = ("M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1")
_TIMEFRAME_CODES = dict(zip((1, 3, 5, 10, 15, 30, 60, 240, 1440), _TIMEFRAMES, strict=False))
ENTRY_IDEA_NAMES = TRADE_SETUP_IDEAS
_TIMEFRAME_RANK = {timeframe: rank for rank, timeframe in enumerate(_TIMEFRAMES)}


class _FeatureRowLike(Protocol):
    """Minimal row interface shared by pandas rows and the env's numpy view."""

    def get(self, key: str, default: Any = ...) -> Any:
        """Read a named feature and return a fallback when it is absent.

        Args:
            key: Feature name to look up.
            default: Value returned when the feature is absent.

        Returns:
            Feature value or the supplied default.
        """
        ...

    def __getitem__(self, key: str) -> Any:
        """Return the value stored under ``key``.

        Args:
            key: Feature name to look up.

        Returns:
            The feature value.
        """
        ...

    def __iter__(self) -> Iterator[str]:
        """Iterate over the feature names in the row.

        Returns:
            Iterator over the feature names.
        """
        ...

    def __contains__(self, key: object) -> bool:
        """Return whether ``key`` is a feature name in the row.

        Args:
            key: Feature name to test.

        Returns:
            ``True`` when the row has the feature.
        """
        ...


_EntryIdeaRow = Mapping[str, Any] | pd.Series | _FeatureRowLike


def _matching_positions(columns: Any, suffix: str) -> list[int]:
    """Return the positions of columns equal to ``suffix`` or ending in ``_<suffix>``.

    Args:
        columns: Column labels, in frame order.
        suffix: Column stem to match, with or without a timeframe prefix.

    Returns:
        Matching column positions, in column order.
    """
    return [
        position
        for position, column in enumerate(columns)
        if str(column) == suffix or str(column).endswith(f"_{suffix}")
    ]


def _positive_any_positions(frame: pd.DataFrame, positions: list[int]) -> pd.Series:
    """Return a mask that is true where any selected column is positive.

    Non-numeric and missing values count as zero.

    Args:
        frame: Feature frame.
        positions: Column positions to combine.

    Returns:
        Boolean series indexed like ``frame``; all ``False`` when ``positions`` is empty.
    """
    if not positions:
        return pd.Series(False, index=frame.index)
    values = [
        pd.to_numeric(frame.iloc[:, position], errors="coerce").fillna(0.0).gt(0.0)
        for position in positions
    ]
    if len(values) == 1:
        return values[0]
    return pd.concat(values, axis=1).any(axis=1)


def _positive_any(frame: pd.DataFrame, suffix: str) -> pd.Series:
    """Return a mask that is true where any column matching ``suffix`` is positive.

    Args:
        frame: Feature frame.
        suffix: Column stem, matched with or without a timeframe prefix.

    Returns:
        Boolean series indexed like ``frame``.
    """
    return _positive_any_positions(frame, _matching_positions(frame.columns, suffix))


def _timeframe_signal(frame: pd.DataFrame, suffix: str, timeframe: str) -> pd.Series:
    """Read one timeframe's event without pooling it with the other windows.

    Args:
        frame: Feature frame.
        suffix: Column stem of the event, without timeframe prefix.
        timeframe: Timeframe label; ``"M1"`` reads the unprefixed column.

    Returns:
        Boolean series indexed like ``frame``. For IFVG confirmations, an unprefixed column is
        attributed to the timeframe named by its confirmation timeframe code when that column
        exists.
    """
    prefix = "" if timeframe == "M1" else f"{timeframe}_"
    positions = [
        position
        for position, column in enumerate(frame.columns)
        if str(column) == f"{prefix}{suffix}"
    ]
    signal = _positive_any_positions(frame, positions)
    if suffix.startswith("ifvg_") and suffix.endswith("_confirmed"):
        bare_positions = [
            position for position, column in enumerate(frame.columns) if str(column) == suffix
        ]
        if bare_positions:
            code_positions = _matching_positions(
                frame.columns,
                f"{suffix.removesuffix('_confirmed')}_confirmation_tf_code",
            )
            if code_positions:
                if timeframe == "M1":
                    signal &= ~_positive_any_positions(frame, bare_positions)
                expected_code = next(
                    code for code, tf_name in _TIMEFRAME_CODES.items() if tf_name == timeframe
                )
                code_values = pd.to_numeric(
                    frame.iloc[:, code_positions[0]], errors="coerce"
                ).fillna(0.0)
                if expected_code == 1:
                    signal |= _positive_any_positions(frame, bare_positions) & code_values.isin(
                        [0, expected_code]
                    )
                else:
                    signal |= _positive_any_positions(frame, bare_positions) & code_values.eq(
                        expected_code
                    )
            elif timeframe == "M1":
                signal |= _positive_any_positions(frame, bare_positions)
    return signal


def _po3_direction(frame: pd.DataFrame, side: str, timeframe: str | None = None) -> pd.Series:
    """Require a distribution armed by an IFVG from the active PO3 leg.

    A sweep or manipulation flag alone is context, never an entry idea. The
    PO3 IFVG state is only armed by a gap confirmation after that setup's
    sweep, and the gap must still be active on the entry bar.

    Args:
        frame: Feature frame.
        side: ``"long"`` or ``"short"``.
        timeframe: Timeframe to read; ``None`` pools every timeframe's PO3 columns.

    Returns:
        Boolean series indexed like ``frame``.
    """
    distribution_sign = 1.0 if side == "long" else -1.0
    active_distribution = _positive_any(frame, "po3_distribution_after_ifvg")
    gap_side = "bull" if side == "long" else "bear"
    active_gap = _positive_any(frame, f"ifvg_{gap_side}_active")
    signals = pd.Series(False, index=frame.index)
    for position, raw_column in enumerate(frame.columns):
        column = str(raw_column)
        if column != "po3_distribution_direction" and not column.endswith(
            "_po3_distribution_direction"
        ):
            continue
        if timeframe is not None:
            expected = (
                "po3_distribution_direction"
                if timeframe == "M1"
                else f"{timeframe}_po3_distribution_direction"
            )
            if column != expected:
                continue
        prefix = column.removesuffix("po3_distribution_direction")
        direction = pd.to_numeric(frame.iloc[:, position], errors="coerce")
        active_column = f"{prefix}po3_distribution"
        active_positions = [
            active_position
            for active_position, active_name in enumerate(frame.columns)
            if str(active_name) == active_column
        ]
        active = _positive_any_positions(frame, active_positions)
        if not active_positions:
            active = direction.notna() & direction.ne(0.0)
        signals |= active & (direction * distribution_sign > 0.0)
    if timeframe is not None:
        distribution_column = (
            "po3_distribution_after_ifvg"
            if timeframe == "M1"
            else f"{timeframe}_po3_distribution_after_ifvg"
        )
        gap_column = (
            f"ifvg_{gap_side}_active"
            if timeframe == "M1"
            else f"{timeframe}_ifvg_{gap_side}_active"
        )
        active_distribution = _positive_any(frame, distribution_column)
        active_gap = _positive_any(frame, gap_column)
    return signals & active_distribution & active_gap


def build_entry_idea_features(
    features: pd.DataFrame, timeframes: Sequence[str] = _TIMEFRAMES
) -> pd.DataFrame:
    """Add overlapping multi-hot idea flags used as context and setup eligibility.

    Several ideas can be active on one row. Flags are emitted per idea and side, per timeframe, and
    as counts and overlap indicators.

    Args:
        features: Feature frame with the source event columns.
        timeframes: Timeframes whose per-timeframe idea flags are emitted.

    Returns:
        Float frame indexed like ``features`` with the ``entry_idea_*`` columns. It does not include
        the input columns.

    Raises:
        ValueError: If a requested timeframe is not a supported entry-idea timeframe.
    """
    requested = {str(timeframe).upper() for timeframe in timeframes}
    unsupported = sorted(requested - set(_TIMEFRAMES))
    if unsupported:
        raise ValueError(f"unsupported entry-idea timeframes: {unsupported}")
    selected_timeframes = [timeframe for timeframe in _TIMEFRAMES if timeframe in requested]
    columns: dict[str, pd.Series] = {
        "entry_idea_po3_long": _po3_direction(features, "long").astype("float64"),
        "entry_idea_po3_short": _po3_direction(features, "short").astype("float64"),
    }
    for side, source_side in (("long", "bull"), ("short", "bear")):
        columns[f"entry_idea_order_block_{side}"] = _positive_any(
            features, f"ob_{source_side}_retest"
        ).astype("float64")
        columns[f"entry_idea_fvg_retest_{side}"] = _positive_any(
            features, f"fvg_retest_{source_side}"
        ).astype("float64")
        columns[f"entry_idea_ifvg_retest_{side}"] = _positive_any(
            features, f"ifvg_retest_{source_side}"
        ).astype("float64")
        # A confirmed body close through an IFVG is the distinct unretested
        # reaction idea; it does not require a later zone retest.
        columns[f"entry_idea_ifvg_unretested_{side}"] = _positive_any(
            features, f"ifvg_{source_side}_confirmed"
        ).astype("float64")
        columns[f"entry_idea_standard_deviation_{side}"] = _positive_any(
            features, f"standard_deviation_entry_{side}"
        ).astype("float64")
        for timeframe in selected_timeframes:
            timeframe_ideas = {
                "po3": _po3_direction(features, side, timeframe),
                "order_block": _timeframe_signal(features, f"ob_{source_side}_retest", timeframe),
                "standard_deviation": _timeframe_signal(
                    features, f"standard_deviation_entry_{side}", timeframe
                ),
                "fvg_retest": _timeframe_signal(features, f"fvg_retest_{source_side}", timeframe),
                "ifvg_retest": _timeframe_signal(features, f"ifvg_retest_{source_side}", timeframe),
                "ifvg_unretested": _timeframe_signal(
                    features, f"ifvg_{source_side}_confirmed", timeframe
                ),
            }
            for idea, values in timeframe_ideas.items():
                columns[f"entry_idea_{idea}_{timeframe}_{side}"] = values.astype("float64")
            columns[f"entry_idea_overlap_{timeframe}_{side}"] = (
                pd.concat([values.astype("float64") for values in timeframe_ideas.values()], axis=1)
                .sum(axis=1)
                .ge(2)
                .astype("float64")
            )
    ideas = pd.DataFrame(columns, index=features.index)
    summary = pd.DataFrame(
        {
            "entry_idea_long_count": ideas[
                [f"entry_idea_{idea}_long" for idea in ENTRY_IDEA_NAMES]
            ].sum(axis=1),
            "entry_idea_short_count": ideas[
                [f"entry_idea_{idea}_short" for idea in ENTRY_IDEA_NAMES]
            ].sum(axis=1),
        },
        index=features.index,
    )
    summary["entry_idea_overlap_long"] = summary["entry_idea_long_count"].ge(2).astype("float64")
    summary["entry_idea_overlap_short"] = summary["entry_idea_short_count"].ge(2).astype("float64")
    ideas = pd.concat([ideas, summary], axis=1)
    return ideas


def _expand_row_value(value: Any) -> tuple[Any, ...]:
    """Normalize a scalar or vector-valued mapping entry to a tuple.

    Args:
        value: Scalar, pandas Series, list, tuple, NumPy array, or ``None``.

    Returns:
        Values in the original order, or an empty tuple for ``None``.
    """
    if value is None:
        return ()
    if isinstance(value, pd.Series):
        return tuple(value.tolist())
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(value)
    return (value,)


def _row_values(row: _EntryIdeaRow | _EntryIdeaRowSnapshot, column: str) -> Sequence[Any]:
    """Return the values stored under ``column`` in an entry-idea row.

    Args:
        row: Row snapshot, pandas Series, or mapping-like feature row.
        column: Exact column name.

    Returns:
        Every value stored under that name; several when a Series has duplicate labels. Empty when
        the column is absent.
    """
    if isinstance(row, _EntryIdeaRowSnapshot):
        return row.values_by_name.get(column, ())
    if isinstance(row, pd.Series):
        return [
            row.iloc[position] for position, name in enumerate(row.index) if str(name) == column
        ]
    return _expand_row_value(row.get(column))


def _row_items(
    row: _EntryIdeaRow | _EntryIdeaRowSnapshot,
) -> Sequence[tuple[str, Any]]:
    """Return ``(name, value)`` pairs for every entry in an entry-idea row.

    Args:
        row: Row snapshot, pandas Series, or mapping-like feature row.

    Returns:
        Pairs with names converted to strings, in row order.
    """
    if isinstance(row, _EntryIdeaRowSnapshot):
        return row.items
    if isinstance(row, pd.Series):
        return tuple((str(name), row.iloc[position]) for position, name in enumerate(row.index))
    return tuple((str(name), row[name]) for name in row)


class _EntryIdeaRowSnapshot:
    """One-call index of row values that preserves duplicate Series columns."""

    __slots__ = ("items", "values_by_name")

    def __init__(self, row: _EntryIdeaRow) -> None:
        """Cache row items and values while preserving duplicate Series columns.

        Args:
            row: Mapping or pandas Series whose values will be queried.
        """
        self.items = tuple(_row_items(row))
        grouped: dict[str, list[Any]] = {}
        if isinstance(row, pd.Series):
            for name, value in self.items:
                grouped.setdefault(name, []).append(value)
        else:
            for name in dict.fromkeys(name for name, _value in self.items):
                grouped[name] = list(_row_values(row, name))
        self.values_by_name = {name: tuple(values) for name, values in grouped.items()}


def _row_first_value(row: _EntryIdeaRow | _EntryIdeaRowSnapshot, column: str) -> Any:
    """Return the first non-missing value stored under ``column``.

    Args:
        row: Row snapshot, pandas Series, or mapping-like feature row.
        column: Exact column name.

    Returns:
        The first non-missing value, or ``None`` when there is none.
    """
    for value in _row_values(row, column):
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        return value
    return None


def _row_positive(row: _EntryIdeaRow | _EntryIdeaRowSnapshot, column: str) -> bool:
    """Return whether any value stored under ``column`` is a finite positive number.

    Args:
        row: Row snapshot, pandas Series, or mapping-like feature row.
        column: Exact column name.

    Returns:
        ``True`` when at least one value converts to a finite float above zero.
    """
    for value in _row_values(row, column):
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number) and number > 0.0:
            return True
    return False


def _timeframe_for_column(column: str) -> str:
    """Return the timeframe encoded in a column name prefix.

    Args:
        column: Column name, such as ``"H1_ifvg_bull_active"``.

    Returns:
        The leading timeframe label, or ``"M1"`` when the name has no timeframe prefix.
    """
    for timeframe in _TIMEFRAMES:
        if column.startswith(f"{timeframe}_"):
            return timeframe
    return "M1"


def zone_contexts(
    row: _EntryIdeaRow | _EntryIdeaRowSnapshot,
    ideas: list[str],
    timeframes: Mapping[str, list[str]],
    side: str,
) -> list[dict[str, Any]]:
    """Return the live zones on the trade side that belong to each active idea.

    A zone is kept when its family's active flag is set on the row and its bounds are finite
    with low not above high. A po3 idea reports its FVG and IFVG from the confirmation timeframe.

    Args:
        row: Feature row holding the zone columns.
        ideas: Setup ids to check, in input order.
        timeframes: Timeframes to check for each setup id; M1 when a setup has none.
        side: ``"long"`` or ``"short"``, which picks the bull or bear zones.

    Returns:
        One dict per live zone, with idea, family, timeframe, side, low and high.
    """
    zone_families = {
        "po3": ("fvg", "ifvg"),
        "order_block": ("ob",),
        "standard_deviation": (),
        # Keep gap families separate in the trade context so plots can show
        # the exact active FVG or IFVG tied to the selected idea.
        "fvg_retest": ("fvg",),
        "ifvg_retest": ("ifvg",),
        "ifvg_unretested": ("ifvg",),
    }
    source_side = "bull" if side == "long" else "bear"
    contexts: list[dict[str, Any]] = []
    for idea in ideas:
        if idea == "po3":
            tf_by_code = {
                1: "M1",
                3: "M3",
                5: "M5",
                10: "M10",
                15: "M15",
                30: "M30",
                60: "H1",
                240: "H4",
                1440: "D1",
            }
            try:
                code = int(float(_row_first_value(row, "po3_ifvg_confirmation_tf_code")))
                low = float(_row_first_value(row, "po3_ifvg_low"))
                high = float(_row_first_value(row, "po3_ifvg_high"))
                confirmation_value = _row_first_value(row, "po3_ifvg_time_ns")
                confirmation_time = None if pd.isna(confirmation_value) else int(confirmation_value)
            except (TypeError, ValueError):
                code, low, high, confirmation_time = 0, np.nan, np.nan, None
            if code in tf_by_code and np.isfinite(low + high) and low <= high:
                try:
                    origin_value = _row_first_value(row, "po3_ifvg_fvg_origin_time_ns")
                    origin_time = None if pd.isna(origin_value) else int(origin_value)
                except (TypeError, ValueError):
                    origin_time = None
                timeframe = tf_by_code[code]
                contexts.extend(
                    [
                        {
                            "idea": idea,
                            "family": "fvg",
                            "timeframe": timeframe,
                            "side": source_side,
                            "low": low,
                            "high": high,
                            "start_time_ns": origin_time,
                        },
                        {
                            "idea": idea,
                            "family": "ifvg",
                            "timeframe": timeframe,
                            "side": source_side,
                            "low": low,
                            "high": high,
                            "start_time_ns": confirmation_time,
                        },
                    ]
                )
                continue
        for timeframe in timeframes.get(idea, ["M1"]):
            tf = str(timeframe).upper()
            for family in zone_families[idea]:
                prefix = "" if tf == "M1" and family in {"ob", "ifvg"} else f"{tf}_"
                stem = f"{family}_{source_side}"
                active = _row_positive(row, f"{prefix}{stem}_active")
                if not active:
                    continue
                lows = _row_values(row, f"{prefix}{stem}_low")
                highs = _row_values(row, f"{prefix}{stem}_high")
                for zone_index in range(max(len(lows), len(highs))):
                    if not lows or not highs:
                        continue
                    try:
                        low_value = float(lows[min(zone_index, len(lows) - 1)])
                        high_value = float(highs[min(zone_index, len(highs) - 1)])
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(low_value + high_value) or low_value > high_value:
                        continue
                    contexts.append(
                        {
                            "idea": idea,
                            "family": family,
                            "timeframe": tf,
                            "side": source_side,
                            "low": low_value,
                            "high": high_value,
                        }
                    )
    return contexts


def setup_zone_bounds(
    row: Any, idea: str, timeframe: str, direction: int
) -> tuple[float, float] | None:
    """Return the price range of the zone behind a setup.

    Args:
        row: Feature row at the decision bar.
        idea: Entry idea of the setup.
        timeframe: Timeframe of the setup.
        direction: 1 for long and -1 for short.

    Returns:
        ``(low, high)`` of the live zones linked to the setup, or None.
    """
    if idea not in TRADE_SETUP_IDEAS:
        return None
    side = "long" if direction == 1 else "short"
    zones = zone_contexts(row, [idea], {idea: [timeframe]}, side)
    if not zones:
        return None
    return min(z["low"] for z in zones), max(z["high"] for z in zones)


def _po3_timeframes(row: _EntryIdeaRow | _EntryIdeaRowSnapshot, side: str) -> set[str]:
    """Return the timeframes whose PO3 distribution is armed on the chosen side.

    A timeframe qualifies through a distribution direction that matches ``side`` or through an
    active IFVG on that side, and only when a ``po3_distribution_after_ifvg`` flag is positive.

    Args:
        row: Row snapshot, pandas Series, or mapping-like feature row.
        side: ``"long"`` or ``"short"``.

    Returns:
        Timeframe labels; empty when no armed distribution exists.
    """
    if not any(
        (name == "po3_distribution_after_ifvg" or name.endswith("_po3_distribution_after_ifvg"))
        and _row_positive({name: value}, name)
        for name, value in _row_items(row)
    ):
        return set()
    distribution_sign = 1.0 if side == "long" else -1.0
    timeframes: set[str] = set()
    for name, value in _row_items(row):
        suffix = "po3_distribution_direction"
        if name != suffix and not name.endswith(f"_{suffix}"):
            continue
        try:
            direction = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(direction) or direction * distribution_sign <= 0.0:
            continue
        timeframes.add(_timeframe_for_column(name))
    gap_suffix = f"ifvg_{'bull' if side == 'long' else 'bear'}_active"
    for name, value in _row_items(row):
        if (name == gap_suffix or name.endswith(f"_{gap_suffix}")) and _row_positive(
            {name: value}, name
        ):
            timeframes.add(_timeframe_for_column(name))
    return timeframes


_ENTRY_IDEA_SCHEMA_CACHE: dict[int, tuple[Mapping[str, int], _FeatureRowEntryIndex]] = {}
_ENTRY_IDEA_SCHEMA_CACHE_LIMIT = 64


class _FeatureRowEntryIndex:
    """Precomputed column indices for O(1) entry_idea_context on FeatureRow."""

    __slots__ = (
        "entry_idea_flag_idx",
        "gap_idx_tf",
        "ifvg_active_idx_tf",
        "ifvg_conf_tf_code_idx",
        "ifvg_confirmed_idx",
        "po3_dist_after_ifvg_idx",
        "po3_dist_dir_idx_tf",
        "source_idx_tf",
    )

    def __init__(self, col_to_idx: Mapping[str, int]) -> None:
        """Index entry-idea, gap-reaction, and PO3 columns once per schema.

        Args:
            col_to_idx: Mapping from feature column name to array column index.
        """
        self.po3_dist_after_ifvg_idx = tuple(
            idx
            for col, idx in col_to_idx.items()
            if col == "po3_distribution_after_ifvg" or col.endswith("_po3_distribution_after_ifvg")
        )
        self.po3_dist_dir_idx_tf = tuple(
            (idx, _timeframe_for_column(col))
            for col, idx in col_to_idx.items()
            if col == "po3_distribution_direction" or col.endswith("_po3_distribution_direction")
        )
        self.ifvg_active_idx_tf: dict[str, tuple[tuple[int, str], ...]] = {}
        self.ifvg_conf_tf_code_idx: dict[str, int | None] = {}
        self.ifvg_confirmed_idx: dict[str, int | None] = {}
        for source_side in ("bull", "bear"):
            gap_suf = f"ifvg_{source_side}_active"
            self.ifvg_active_idx_tf[source_side] = tuple(
                (idx, _timeframe_for_column(col))
                for col, idx in col_to_idx.items()
                if col == gap_suf or col.endswith(f"_{gap_suf}")
            )
            self.ifvg_conf_tf_code_idx[source_side] = col_to_idx.get(
                f"ifvg_{source_side}_confirmation_tf_code"
            )
            self.ifvg_confirmed_idx[source_side] = col_to_idx.get(f"ifvg_{source_side}_confirmed")

        self.entry_idea_flag_idx: dict[tuple[str, str], int | None] = {}
        self.source_idx_tf: dict[tuple[str, str], tuple[tuple[int, str], ...]] = {}
        self.gap_idx_tf: dict[tuple[str, str], tuple[tuple[int, str], ...]] = {}
        for side in ("long", "short"):
            source_side = "bull" if side == "long" else "bear"
            source_suffixes = {
                "order_block": (f"ob_{source_side}_retest",),
                "standard_deviation": (f"standard_deviation_entry_{side}",),
                "fvg_retest": (f"fvg_retest_{source_side}",),
                "ifvg_retest": (f"ifvg_retest_{source_side}",),
                "ifvg_unretested": (f"ifvg_{source_side}_confirmed",),
            }
            for idea in ENTRY_IDEA_NAMES:
                self.entry_idea_flag_idx[(idea, side)] = col_to_idx.get(f"entry_idea_{idea}_{side}")
                if idea != "po3":
                    sufs = source_suffixes[idea]
                    self.source_idx_tf[(idea, side)] = tuple(
                        (idx, _timeframe_for_column(col))
                        for suf in sufs
                        for col, idx in col_to_idx.items()
                        if col == suf or col.endswith(f"_{suf}")
                    )
            for label, suf in (
                ("FVG", f"fvg_retest_{source_side}"),
                ("IFVG", f"ifvg_retest_{source_side}"),
            ):
                self.gap_idx_tf[(label, side)] = tuple(
                    (idx, _timeframe_for_column(col))
                    for col, idx in col_to_idx.items()
                    if col == suf or col.endswith(f"_{suf}")
                )


def _get_feature_row_entry_index(col_to_idx: Mapping[str, int]) -> _FeatureRowEntryIndex:
    """Return a cached ``_FeatureRowEntryIndex`` for ``col_to_idx``.

    Args:
        col_to_idx: Mapping from feature column name to array column index.

    Returns:
        Cached column-index table for fast entry-idea context extraction.
    """
    key = id(col_to_idx)
    cached = _ENTRY_IDEA_SCHEMA_CACHE.get(key)
    if cached is not None and cached[0] is col_to_idx:
        return cached[1]
    built = _FeatureRowEntryIndex(col_to_idx)
    if len(_ENTRY_IDEA_SCHEMA_CACHE) >= _ENTRY_IDEA_SCHEMA_CACHE_LIMIT:
        _ENTRY_IDEA_SCHEMA_CACHE.pop(next(iter(_ENTRY_IDEA_SCHEMA_CACHE)))
    _ENTRY_IDEA_SCHEMA_CACHE[key] = (col_to_idx, built)
    return built


def _entry_idea_context_fast(
    row: Any,
    side: str,
    *,
    include_zones: bool,
) -> dict[str, Any]:
    """Build ``entry_idea_context`` directly from a ``FeatureRow`` value array.

    Args:
        row: FeatureRow instance exposing ``_values`` and ``_col_to_idx``.
        side: Normalized trade side (``"long"`` or ``"short"``).
        include_zones: Whether to include source zone metadata.

    Returns:
        Entry-idea context dictionary matching ``entry_idea_context``.
    """
    vals = row._values
    idx_obj = _get_feature_row_entry_index(row._col_to_idx)
    source_side = "bull" if side == "long" else "bear"
    ideas: list[str] = []
    timeframes: dict[str, list[str]] = {}
    for idea in ENTRY_IDEA_NAMES:
        flag_idx = idx_obj.entry_idea_flag_idx[(idea, side)]
        if flag_idx is None:
            continue
        flag_val = float(vals[flag_idx])
        if not (math.isfinite(flag_val) and flag_val > 0.0):
            continue
        ideas.append(idea)
        if idea == "po3":
            if any(
                math.isfinite(v := float(vals[i])) and v > 0.0
                for i in idx_obj.po3_dist_after_ifvg_idx
            ):
                dist_sign = 1.0 if side == "long" else -1.0
                active_tfs = {
                    tf
                    for i, tf in idx_obj.po3_dist_dir_idx_tf
                    if math.isfinite(d := float(vals[i])) and d * dist_sign > 0.0
                }
                for i, tf in idx_obj.ifvg_active_idx_tf[source_side]:
                    v = float(vals[i])
                    if math.isfinite(v) and v > 0.0:
                        active_tfs.add(tf)
            else:
                active_tfs = set()
        else:
            active_tfs = {
                tf
                for i, tf in idx_obj.source_idx_tf[(idea, side)]
                if math.isfinite(v := float(vals[i])) and v > 0.0
            }
        if idea == "ifvg_unretested":
            conf_idx = idx_obj.ifvg_confirmed_idx[source_side]
            if conf_idx is not None and math.isfinite(cv := float(vals[conf_idx])) and cv > 0.0:
                code_idx = idx_obj.ifvg_conf_tf_code_idx[source_side]
                if code_idx is not None:
                    code_val = float(vals[code_idx])
                    code = int(code_val) if math.isfinite(code_val) else 0
                else:
                    code = 0
                if code in _TIMEFRAME_CODES:
                    if code != 1:
                        active_tfs.discard("M1")
                    active_tfs.add(_TIMEFRAME_CODES[code])
        timeframes[idea] = sorted(active_tfs) or ["M1"]

    gap_reactions: dict[str, list[str]] = {}
    for label in ("FVG", "IFVG"):
        active_tfs = {
            tf
            for i, tf in idx_obj.gap_idx_tf[(label, side)]
            if math.isfinite(v := float(vals[i])) and v > 0.0
        }
        if label == "IFVG":
            conf_idx = idx_obj.ifvg_confirmed_idx[source_side]
            if conf_idx is not None and math.isfinite(cv := float(vals[conf_idx])) and cv > 0.0:
                code_idx = idx_obj.ifvg_conf_tf_code_idx[source_side]
                if code_idx is not None:
                    code_val = float(vals[code_idx])
                    code = int(code_val) if math.isfinite(code_val) else 0
                else:
                    code = 0
                if code in _TIMEFRAME_CODES:
                    active_tfs.add(_TIMEFRAME_CODES[code])
                elif code == 0:
                    active_tfs.add("M1")
        if active_tfs:
            gap_reactions[label] = sorted(active_tfs)

    active_timeframes = [
        timeframe
        for values in timeframes.values()
        for timeframe in values
        if timeframe in _TIMEFRAME_RANK
    ]
    stop_timeframe_floor = (
        max(active_timeframes, key=_TIMEFRAME_RANK.__getitem__) if active_timeframes else "M1"
    )
    standard_deviation_timeframes = sorted(
        timeframes.get("standard_deviation", []), key=_TIMEFRAME_RANK.__getitem__
    )
    return {
        "ideas": ideas,
        "timeframes": timeframes,
        "stop_timeframe_floor": stop_timeframe_floor,
        "standard_deviation_timeframes": standard_deviation_timeframes,
        "gap_reactions": gap_reactions,
        "zones": zone_contexts(row, ideas, timeframes, side) if include_zones else [],
    }


def entry_idea_context(
    row: _EntryIdeaRow,
    direction: int,
    *,
    include_zones: bool = False,
) -> dict[str, Any]:
    """Return idea names and source timeframes present for the chosen side.

    Args:
        row: Feature row for one decision bar.
        direction: Signed trade direction: 1 for long and -1 for short.
        include_zones: Whether to also return the zone geometry behind each idea.

    Returns:
        Mapping with ``ideas``, ``timeframes`` (idea to timeframe labels), ``stop_timeframe_floor``
        (the highest active timeframe, ``"M1"`` when none), ``standard_deviation_timeframes``,
        ``gap_reactions`` and ``zones``. All are empty or ``"M1"`` when ``direction`` is neither 1
        nor -1.
    """
    side = "long" if int(direction) == 1 else "short" if int(direction) == -1 else ""
    if not side:
        return {
            "ideas": [],
            "timeframes": {},
            "stop_timeframe_floor": "M1",
            "standard_deviation_timeframes": [],
            "gap_reactions": {},
            "zones": [],
        }

    if hasattr(row, "_col_to_idx") and hasattr(row, "_values"):
        return _entry_idea_context_fast(row, side, include_zones=include_zones)

    row_lookup = _EntryIdeaRowSnapshot(row)
    source_side = "bull" if side == "long" else "bear"
    source_suffixes = {
        "order_block": (f"ob_{source_side}_retest",),
        "standard_deviation": (f"standard_deviation_entry_{side}",),
        "fvg_retest": (f"fvg_retest_{source_side}",),
        "ifvg_retest": (f"ifvg_retest_{source_side}",),
        "ifvg_unretested": (f"ifvg_{source_side}_confirmed",),
    }
    ideas: list[str] = []
    timeframes: dict[str, list[str]] = {}
    for idea in ENTRY_IDEA_NAMES:
        if not _row_positive(row_lookup, f"entry_idea_{idea}_{side}"):
            continue
        ideas.append(idea)
        active_tfs = (
            _po3_timeframes(row_lookup, side)
            if idea == "po3"
            else {
                _timeframe_for_column(str(column))
                for suffix in source_suffixes[idea]
                for column, value in _row_items(row_lookup)
                if (column == suffix or column.endswith(f"_{suffix}"))
                and _row_positive({column: value}, column)
            }
        )
        if idea == "ifvg_unretested" and _row_positive(row_lookup, f"ifvg_{source_side}_confirmed"):
            try:
                code = int(
                    float(_row_first_value(row_lookup, f"ifvg_{source_side}_confirmation_tf_code"))
                )
            except (TypeError, ValueError):
                code = 0
            if code in _TIMEFRAME_CODES:
                if code != 1:
                    active_tfs.discard("M1")
                active_tfs.add(_TIMEFRAME_CODES[code])
        timeframes[idea] = sorted(active_tfs) or ["M1"]
    gap_reactions: dict[str, list[str]] = {}
    for label, suffixes in (
        ("FVG", (f"fvg_retest_{source_side}",)),
        ("IFVG", (f"ifvg_retest_{source_side}",)),
    ):
        active_tfs = {
            _timeframe_for_column(str(column))
            for suffix in suffixes
            for column, value in _row_items(row_lookup)
            if (column == suffix or column.endswith(f"_{suffix}"))
            and _row_positive({column: value}, column)
        }
        if label == "IFVG" and _row_positive(row_lookup, f"ifvg_{source_side}_confirmed"):
            try:
                code = int(
                    float(_row_first_value(row_lookup, f"ifvg_{source_side}_confirmation_tf_code"))
                )
            except (TypeError, ValueError):
                code = 0
            if code in _TIMEFRAME_CODES:
                active_tfs.add(_TIMEFRAME_CODES[code])
            elif code == 0:
                active_tfs.add("M1")
        if active_tfs:
            gap_reactions[label] = sorted(active_tfs)
    active_timeframes = [
        timeframe
        for values in timeframes.values()
        for timeframe in values
        if timeframe in _TIMEFRAME_RANK
    ]
    stop_timeframe_floor = (
        max(active_timeframes, key=_TIMEFRAME_RANK.__getitem__) if active_timeframes else "M1"
    )
    standard_deviation_timeframes = sorted(
        timeframes.get("standard_deviation", []), key=_TIMEFRAME_RANK.__getitem__
    )
    return {
        "ideas": ideas,
        "timeframes": timeframes,
        "stop_timeframe_floor": stop_timeframe_floor,
        "standard_deviation_timeframes": standard_deviation_timeframes,
        "gap_reactions": gap_reactions,
        "zones": zone_contexts(row_lookup, ideas, timeframes, side) if include_zones else [],
    }


__all__ = ["ENTRY_IDEA_NAMES", "build_entry_idea_features", "entry_idea_context"]
