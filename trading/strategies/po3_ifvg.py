"""PO3-after-gap and independent structure ideas as entry contexts."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from trading.column_schema import suffix_columns

from .feature_row_contract import FeatureRow
from .strategy_contract import TradingStrategy, columns_matching


class PO3IFVGStrategy(TradingStrategy):
    """Require a post-sweep IFVG for PO3, with OB/SD/FVG ideas independent.

    A liquidity sweep alone is never an entry signal. PO3 becomes eligible
    only after the active setup has a confirmed IFVG and the gap remains live.
    Order-block reactions, swing retracements, and FVG/IFVG retests are
    separate ideas and can qualify independently.
    """

    name = "po3_ifvg"
    required_features = (
        "asian_high",
        "asian_low",
        "sweep_high",
        "sweep_low",
        "po3_manipulation_low",
        "po3_manipulation_high",
        "po3_manipulation_end",
        "po3_distribution",
        "ifvg_bull_low",
        "ifvg_bull_high",
        "ifvg_bear_low",
        "ifvg_bear_high",
    )
    raw_columns = (
        "asian_high",
        "asian_low",
        "sweep_high_level",
        "sweep_low_level",
        "po3_manipulation_high",
        "po3_manipulation_low",
        "ifvg_bull_low",
        "ifvg_bull_high",
        "ifvg_bear_low",
        "ifvg_bear_high",
        "ifvg_bull_origin",
        "ifvg_bear_origin",
        "last_swing_high",
        "last_swing_low",
    )

    def __init__(
        self,
        *,
        enforce_gate: bool = True,
        require_asian_context: bool = True,
        require_price_retest: bool | None = None,
        entry_mode: str = "legacy",
        candidate_max_age_bars: int = 5,
        variant_id: str = "po3_ifvg_legacy",
    ):
        """Configure the entry mode, gates, and unbound column caches.

        Args:
            enforce_gate: Whether ``validate_entry`` requires a qualified setup.
            require_asian_context: Whether the Asian-range context is required.
            require_price_retest: In legacy mode, whether IFVG entries need a
                retest (``True``, the default when ``None``) or may enter inside
                a live zone. An FVG entry is always a retest. Either gap may sit
                on any timeframe. In other modes it must agree with
                ``entry_mode`` (retest only for ``confirmed_retest``) or be ``None``.
            entry_mode: ``legacy``, ``confirmed_first_eligible``,
                ``confirmed_retest`` or ``preconfirmation_exploratory``.
            candidate_max_age_bars: Maximum age in bars of an IFVG retest
                candidate; must be at least 1.
            variant_id: Identifier recorded for this variant.

        Raises:
            ValueError: If ``entry_mode`` is unsupported,
                ``candidate_max_age_bars`` is below 1, or
                ``require_price_retest`` conflicts with a non-legacy ``entry_mode``.
        """
        allowed_modes = {
            "legacy",
            "confirmed_first_eligible",
            "confirmed_retest",
            "preconfirmation_exploratory",
        }
        if entry_mode not in allowed_modes:
            raise ValueError(f"unsupported PO3/IFVG entry mode: {entry_mode!r}")
        if int(candidate_max_age_bars) < 1:
            raise ValueError("candidate_max_age_bars must be positive for PO3/IFVG modes")
        expected_retest = entry_mode == "confirmed_retest"
        if (entry_mode != "legacy" and require_price_retest is not None) and bool(
            require_price_retest
        ) != expected_retest:
            raise ValueError(
                "strategy.ifvg.require_price_retest conflicts with "
                f"strategy.entry.mode={entry_mode!r}"
            )
        self.enforce_gate = enforce_gate
        self.require_asian_context = require_asian_context
        self.entry_mode = entry_mode
        self.variant_id = str(variant_id)
        self.candidate_max_age_bars = int(candidate_max_age_bars)
        self.require_price_retest = (
            (True if require_price_retest is None else bool(require_price_retest))
            if entry_mode == "legacy"
            else expected_retest
        )
        self._sweep_low: tuple[str, ...] | None = None
        self._sweep_high: tuple[str, ...] | None = None
        self._swing_low: tuple[str, ...] | None = None
        self._swing_high: tuple[str, ...] | None = None
        self._ifvg_bull_confirmed: tuple[str, ...] | None = None
        self._ifvg_bear_confirmed: tuple[str, ...] | None = None

    def bind_columns(self, columns: Iterable[object]) -> None:
        """Resolve sweep and swing columns once for the step loop.

        Args:
            columns: Column labels of the feature frame the environment will serve.
        """
        self._sweep_low = columns_matching(columns, "sweep_low")
        self._sweep_high = columns_matching(columns, "sweep_high")
        self._swing_low = columns_matching(columns, "swing_low_event")
        self._swing_high = columns_matching(columns, "swing_high_event")
        self._ifvg_bull_confirmed = columns_matching(columns, "ifvg_bull_confirmed")
        self._ifvg_bear_confirmed = columns_matching(columns, "ifvg_bear_confirmed")

    def validate_entry(self, *, direction: int, row: pd.Series) -> bool:
        """Sweep or protected swing on this side when the gate is enforced.

        Args:
            direction: Signed trade direction: 1 for long and -1 for short.
            row: Feature row of the decision bar.

        Returns:
            True when the gate is off, else whether ``entry_setup`` matches ``direction``.
        """
        if not self.enforce_gate:
            return True
        return self.entry_setup(row, direction)

    def sl_reference(self, *, direction: int, row: FeatureRow | pd.Series) -> float | None:
        """Return the manipulation low for longs or high for shorts.

        Returns the raw reference level; the environment validates geometry
        against the entry price and rejects invalid stops.

        Args:
            direction: Signed trade direction: 1 for long and -1 for short.
            row: Feature row of the decision bar.

        Returns:
            The manipulation low for a long, else the manipulation high; ``None`` when not finite.
        """
        col = "po3_manipulation_low" if direction == 1 else "po3_manipulation_high"
        level = float(row.get(col, np.nan))
        return level if np.isfinite(level) else None

    def target_candidates(self, *, direction: int, row: pd.Series) -> dict[str, float]:
        """Named structural targets; the TP resolver validates each side.

        Args:
            direction: Signed trade direction: 1 for long and -1 for short.
            row: Feature row of the decision bar.

        Returns:
            Mode name mapped to a level (NaN when missing): liquidity at the
            sweep level and the previous-day extreme on the profit side.
        """

        def _get(col: str) -> float:
            """Read a finite level from the row.

            Args:
                col: Level column name.

            Returns:
                The value, or NaN when not finite.
            """
            value = float(row.get(col, np.nan))
            return value if np.isfinite(value) else np.nan

        if direction == 1:
            return {
                "buyside_liquidity": _get("sweep_high_level"),
                "previous_day_high_low": _get("prev_day_high"),
            }
        return {
            "sellside_liquidity": _get("sweep_low_level"),
            "previous_day_high_low": _get("prev_day_low"),
        }

    def entry_liquidity(self, row: pd.Series, direction: int) -> bool:
        """Swept, or within one ATR of the sweep or manipulation level.

        Args:
            row: Feature row of the decision bar.
            direction: Signed trade direction: 1 for long and -1 for short.

        Returns:
            True for a sweep on the side, or a manipulation-level distance of
            at most one ATR (inclusive); False for any other ``direction``.
        """
        if direction == 1:
            return _flag(row, "sweep_low") or _within_atr(row, "manipulation_low_distance_atr")
        if direction == -1:
            return _flag(row, "sweep_high") or _within_atr(row, "manipulation_high_distance_atr")
        return False

    def entry_gap(self, row: pd.Series, direction: int) -> bool:
        """A live gap on any timeframe.

        When retests are configured, require their confirmation flags. With
        retests disabled, a still-live matching FVG or IFVG is sufficient.
        The PO3 path separately requires an IFVG armed by the current setup.

        Args:
            row: Feature row of the decision bar.
            direction: Signed trade direction: 1 for long and -1 for short.

        Returns:
            True when a matching retest flag (retests required) or live-gap
            flag (retests off) is set on any timeframe; False for any other
            ``direction``.
        """
        if direction == 1:
            if self.require_price_retest:
                return _any(row, "ifvg_retest_bull") or _any(row, "fvg_retest_bull")
            return _any(row, "ifvg_bull_active") or _any(row, "fvg_bull_active")
        if direction == -1:
            if self.require_price_retest:
                return _any(row, "ifvg_retest_bear") or _any(row, "fvg_retest_bear")
            return _any(row, "ifvg_bear_active") or _any(row, "fvg_bear_active")
        return False

    def context_direction(self, row: pd.Series) -> int:
        """Long on a sell-side sweep or a confirmed swing low. Short mirrors it.

        Fair-value gaps and inverse gaps stay on the row for the network.
        They do not have to be true for the side to be offered. A sweep on
        both sides, or a swing confirmation on both sides, offers nothing.

        Args:
            row: Feature row of the decision bar.

        Returns:
            ``1`` long, ``-1`` short, or ``0`` when no side, or both, qualify.
            The rule depends on ``entry_mode``.
        """
        if self.entry_mode == "confirmed_first_eligible":
            return self._confirmed_ifvg_direction(row)
        if self.entry_mode == "confirmed_retest":
            confirmed = self._confirmed_ifvg_direction(row)
            if confirmed != 0:
                return 0  # The retest, if any, must occur on a later candle.
            return self._retest_direction(row)
        if self.entry_mode == "preconfirmation_exploratory":
            return self._fvg_candidate_direction(row)

        return self._independent_idea_direction(row)

    def entry_setup(self, row: pd.Series, direction: int) -> bool:
        """True when a qualified PO3 or independent idea matches the side.

        Args:
            row: Feature row of the decision bar.
            direction: Signed trade direction: 1 for long and -1 for short.

        Returns:
            True when ``context_direction`` equals a non-zero ``direction``.
        """
        return self.context_direction(row) == direction and direction != 0

    def _independent_idea_direction(self, row: pd.Series) -> int:
        """Resolve simultaneous, independent long/short idea contexts.

        A side qualifies on a ready PO3 setup, an order-block retest, a
        standard-deviation entry, or a gap flag (retest or live per
        ``require_price_retest``).

        Args:
            row: Feature row of the decision bar.

        Returns:
            ``1`` or ``-1`` when exactly one side qualifies, else ``0``.
        """
        po3_long = self._po3_ready(row, 1)
        po3_short = self._po3_ready(row, -1)
        if self.require_price_retest:
            long_gap = _any(row, "fvg_retest_bull") or _any(row, "ifvg_retest_bull")
            short_gap = _any(row, "fvg_retest_bear") or _any(row, "ifvg_retest_bear")
        else:
            long_gap = _any(row, "fvg_bull_active") or _any(row, "ifvg_bull_active")
            short_gap = _any(row, "fvg_bear_active") or _any(row, "ifvg_bear_active")
        long_idea = (
            po3_long
            or _any(row, "ob_bull_retest")
            or _any(row, "standard_deviation_entry_long")
            or long_gap
        )
        short_idea = (
            po3_short
            or _any(row, "ob_bear_retest")
            or _any(row, "standard_deviation_entry_short")
            or short_gap
        )
        return 0 if long_idea == short_idea else (1 if long_idea else -1)

    @staticmethod
    def _po3_ready(row: pd.Series, direction: int) -> bool:
        """PO3 requires a same-leg post-IFVG distribution and a live IFVG.

        Args:
            row: Feature row of the decision bar.
            direction: Signed trade direction: 1 for long and -1 for short.

        Returns:
            True when the after-IFVG distribution flag is set, a distribution
            direction on any timeframe matches ``direction``, and the matching
            IFVG is active.
        """
        if not _any(row, "po3_distribution_after_ifvg"):
            return False
        expected_sign = float(direction)
        matching_distribution = False
        for column in _columns(row, "po3_distribution_direction"):
            try:
                value = float(row.get(column, np.nan))
            except (TypeError, ValueError):
                continue
            if np.isfinite(value) and value * expected_sign > 0.0:
                matching_distribution = True
                break
        side = "bull" if direction == 1 else "bear"
        return matching_distribution and _any(row, f"ifvg_{side}_active")

    def _confirmed_ifvg_direction(self, row: pd.Series) -> int:
        """Return the distribution direction on a bar with a confirmed IFVG.

        Args:
            row: Feature row of the decision bar.

        Returns:
            Sign of ``po3_distribution_direction`` when ``po3_ifvg_confirmed``
            is set, else ``0``.
        """
        confirmed = _flag(row, "po3_ifvg_confirmed")
        direction = float(row.get("po3_distribution_direction", 0.0) or 0.0)
        if not confirmed or not np.isfinite(direction):
            return 0
        return int(np.sign(direction))

    def _retest_direction(self, row: pd.Series) -> int:
        """Return the side of a single in-age IFVG retest that matches the leg.

        Args:
            row: Feature row of the decision bar.

        Returns:
            ``1`` or ``-1`` when exactly one side has a retest within the age
            limit and it matches the sign of ``po3_distribution_direction``
            (which requires the after-IFVG flag); otherwise ``0``.
        """
        if not _flag(row, "po3_distribution_after_ifvg"):
            return 0
        direction = float(row.get("po3_distribution_direction", 0.0) or 0.0)
        if not np.isfinite(direction) or direction == 0.0:
            return 0
        bull = _any(row, "ifvg_retest_bull") and self._candidate_age_ok(row, "bull")
        bear = _any(row, "ifvg_retest_bear") and self._candidate_age_ok(row, "bear")
        retest_direction = 0 if bull == bear else (1 if bull else -1)
        return retest_direction if retest_direction == int(np.sign(direction)) else 0

    def _candidate_age_ok(self, row: pd.Series, side: str) -> bool:
        """Return whether any IFVG age column for ``side`` is within the age limit.

        Args:
            row: Feature row of the decision bar.
            side: ``bull`` or ``bear``.

        Returns:
            True when some finite age lies in ``[1, candidate_max_age_bars]`` (inclusive).
        """
        names = columns_matching(row.index, f"ifvg_{side}_age")
        if not names:
            return False
        for name in names:
            try:
                age = float(row.get(name, -1.0))
            except (TypeError, ValueError):
                continue
            if np.isfinite(age) and 1.0 <= age <= self.candidate_max_age_bars:
                return True
        return False

    @staticmethod
    def _fvg_candidate_direction(row: pd.Series) -> int:
        """Return the side of an FVG retest flag when exactly one side is set.

        Args:
            row: Feature row of the decision bar.

        Returns:
            ``1`` for a bullish retest only, ``-1`` for a bearish one only, else ``0``.
        """
        bull = _any(row, "fvg_retest_bull")
        bear = _any(row, "fvg_retest_bear")
        return 0 if bull == bear else (1 if bull else -1)

    def sl_candidates(self, *, direction: int, row: pd.Series) -> list[tuple[str, float]]:
        """Structural SL ladder for trader ``sl_anchor`` selection.

        Args:
            direction: Signed trade direction: 1 for long and -1 for short.
            row: Feature row of the decision bar.

        Returns:
            ``(name, price)`` finite stop levels: swing, manipulation, sweep
            and session extremes, live IFVG and FVG zone edges and origins, and,
            outside legacy mode, the IFVG far edge and through-zone extreme.
            Empty for any other ``direction``.
        """
        if direction == 1:
            cols = (
                "last_swing_low",
                "po3_manipulation_low",
                "sweep_low_level",
                "asian_low",
                "london_low",
            )
        elif direction == -1:
            cols = (
                "last_swing_high",
                "po3_manipulation_high",
                "sweep_high_level",
                "asian_high",
                "london_high",
            )
        else:
            return []
        out: list[tuple[str, float]] = []
        for col in cols:
            if col not in row.index:
                continue
            level = float(row.get(col, np.nan))
            if np.isfinite(level):
                out.append((col, level))
        if direction == 1:
            out.extend(
                _gap_stops(
                    row, active="ifvg_bull_active", area="ifvg_bull_low", origin="ifvg_bull_origin"
                )
            )
            out.extend(
                _gap_stops(
                    row, active="fvg_bull_active", area="fvg_bull_low", origin="fvg_bull_origin"
                )
            )
        else:
            out.extend(
                _gap_stops(
                    row, active="ifvg_bear_active", area="ifvg_bear_high", origin="ifvg_bear_origin"
                )
            )
            out.extend(
                _gap_stops(
                    row, active="fvg_bear_active", area="fvg_bear_high", origin="fvg_bear_origin"
                )
            )
        if self.entry_mode != "legacy":
            edge = float(row.get("po3_ifvg_low" if direction == 1 else "po3_ifvg_high", np.nan))
            through = float(row.get("po3_ifvg_through_zone_extreme", np.nan))
            if np.isfinite(edge):
                out.append(("ifvg_far_edge", edge))
            if np.isfinite(through):
                out.append(("ifvg_through_zone_extreme", through))
        return out


def _flag(row: pd.Series, col: str) -> bool:
    """Return whether the numeric flag column ``col`` is strictly positive.

    Args:
        row: Feature row.
        col: Flag column name; a missing or NaN value counts as off.

    Returns:
        True when ``row[col] > 0``.
    """
    return float(row.get(col, 0.0) or 0.0) > 0.0


def _columns(row: pd.Series, stem: str) -> list[str]:
    """``stem`` itself and the same stem on any timeframe prefix.

    Args:
        row: Feature row whose index lists the columns.
        stem: Column name or suffix.

    Returns:
        Matching column names in index order.
    """
    return list(suffix_columns(row.index, (stem,)))


def _any(row: pd.Series, stem: str) -> bool:
    """Return whether the flag is on for ``stem`` on any timeframe prefix.

    Args:
        row: Feature row.
        stem: Flag column name or suffix.

    Returns:
        True when any matching column is strictly positive.
    """
    return any(_flag(row, col) for col in _columns(row, stem))


def _prefixed(col: str, stem: str, other: str) -> str:
    """Swap the ``stem`` suffix of ``col`` for ``other``, keeping any timeframe prefix.

    Args:
        col: Column name equal to ``stem`` or ending with it.
        stem: Suffix to replace.
        other: Replacement suffix.

    Returns:
        ``other`` when ``col == stem``, else ``col`` with ``stem`` replaced by ``other``.
    """
    if col == stem:
        return other
    return col[: -len(stem)] + other


def _gap_stops(row: pd.Series, *, active: str, area: str, origin: str) -> list[tuple[str, float]]:
    """Stop under a live gap, and under candle 1 of the 1-2-3 that left it.

    Shorts use the upper edge and candle 1's high. A zone that is not active
    on that timeframe is skipped, including a filled gap whose price was
    forward-filled.

    Args:
        row: Feature row.
        active: Active-flag column stem.
        area: Zone-edge column stem.
        origin: Candle-1 origin column stem.

    Returns:
        ``(column, price)`` pairs for finite edge and origin levels of active
        zones, edges in sorted column order.
    """
    found: list[tuple[str, float]] = []
    for col in sorted(_columns(row, area)):
        if not _flag(row, _prefixed(col, area, active)):
            continue
        level = float(row.get(col, np.nan))
        if np.isfinite(level):
            found.append((col, level))
        origin_col = _prefixed(col, area, origin)
        origin_level = float(row.get(origin_col, np.nan))
        if np.isfinite(origin_level):
            found.append((origin_col, origin_level))
    return found


def _within_atr(row: pd.Series, col: str) -> bool:
    """Return whether a distance column, in ATR units, is within one ATR.

    Args:
        row: Feature row.
        col: Distance column name.

    Returns:
        True when the value is finite and ``abs(value) <= 1.0``.
    """
    value = float(row.get(col, np.nan))
    return bool(np.isfinite(value) and abs(value) <= 1.0)
