"""Settings and shared inputs of the trade-idea report.

Every value is read from ``evaluation.trade_idea_report`` plus the session, cost and risk blocks of the
resolved config. The defaults in ``config/base/default.yaml`` are the v103 study's settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig

from market_data.loading.market_data_ingestion import run_pipeline

STOP_RULES = ("swing", "zone_edge", "gap_candle")


def wall_clock(index: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """Naive wall-clock labels of tz-aware timestamps.

    Args:
        index: Tz-aware timestamps.
        tz: Zone whose wall-clock labels are kept.

    Returns:
        Naive timestamps with the wall-clock labels of tz.
    """
    return pd.DatetimeIndex(pd.DatetimeIndex(index).tz_convert(tz)).tz_localize(None)


def hhmm(text: str) -> int:
    """Minutes after midnight of an ``HH:MM`` label.

    Args:
        text: Time label in HH:MM form.

    Returns:
        Minutes after midnight.
    """
    hours, minutes = str(text).split(":")
    return int(hours) * 60 + int(minutes)


@dataclass(frozen=True)
class TradeIdeaSettings:
    """Trade-idea report settings, read from the resolved configuration."""

    stop_rule: str
    ideas: tuple[str, ...]
    timeframes: tuple[str, ...]
    report_years: tuple[int, ...]
    periods: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    wall_clock_tz: str
    session_tz: str
    session_start: str
    session_end: str
    signal_skip_minutes: int
    day_close: str
    min_stop_atr: float
    max_stop_atr: float
    max_trades_per_day: int
    pause_minutes_after_trade: int
    random_entry_draws: int
    bootstrap_draws: int
    random_seed: int
    context_bars: int
    pause_rules: tuple[tuple[str, int, int], ...]
    after_loss_windows_minutes: tuple[int, int]
    chart_overlays_off: tuple[str, ...]
    sample_per_year: int
    sample_order: dict[int, tuple[str, ...]]
    evidence_note: str

    @classmethod
    def from_config(cls, cfg: DictConfig) -> TradeIdeaSettings:
        """Build the settings from the resolved configuration.

        Args:
            cfg: Resolved configuration with an ``evaluation.trade_idea_report`` section.

        Returns:
            The settings built from the configuration.

        Raises:
            ValueError: If ``stop_rule`` is not a supported rule.
        """
        section = cfg.evaluation.trade_idea_report
        if str(section.stop_rule) not in STOP_RULES:
            raise ValueError(f"evaluation.trade_idea_report.stop_rule must be one of {STOP_RULES}")
        periods = {
            str(name): (pd.Timestamp(str(lo)), pd.Timestamp(str(hi)))
            for name, (lo, hi) in section.periods.items()
        }
        if not periods:
            raise ValueError("evaluation.trade_idea_report.periods must name at least one period")
        return cls(
            stop_rule=str(section.stop_rule),
            ideas=tuple(str(x) for x in section.ideas),
            timeframes=tuple(str(x) for x in section.timeframes),
            report_years=tuple(int(x) for x in section.report_years),
            periods=periods,
            wall_clock_tz=str(section.wall_clock_tz),
            session_tz=str(cfg.session.tz),
            session_start=str(cfg.session.start),
            session_end=str(cfg.session.end),
            signal_skip_minutes=int(section.signal_skip_minutes),
            day_close=str(section.day_close),
            min_stop_atr=float(section.min_stop_atr),
            max_stop_atr=float(section.max_stop_atr),
            max_trades_per_day=int(section.max_trades_per_day),
            pause_minutes_after_trade=int(section.pause_minutes_after_trade),
            random_entry_draws=int(section.random_entry_draws),
            bootstrap_draws=int(section.bootstrap_draws),
            random_seed=int(section.random_seed),
            context_bars=int(section.context_bars),
            pause_rules=tuple(
                (str(label), int(after_any), int(after_loss))
                for label, after_any, after_loss in section.pause_rules
            ),
            after_loss_windows_minutes=(
                int(section.after_loss_windows_minutes[0]),
                int(section.after_loss_windows_minutes[1]),
            ),
            chart_overlays_off=tuple(str(x) for x in section.chart_overlays_off),
            sample_per_year=int(section.sample_orders.per_year),
            sample_order={
                int(year): tuple(str(tf) for tf in tfs)
                for year, tfs in section.sample_orders.order_by_year.items()
            },
            evidence_note=str(section.evidence_note),
        )

    @property
    def signal_window(self) -> tuple[int, int]:
        """Session minutes, in ``session_tz``, in which a signal may be traded: [start + skip, end).

        Returns:
            Start and end of the signal window, in session minutes after midnight.
        """
        return hhmm(self.session_start) + self.signal_skip_minutes, hhmm(self.session_end)

    @property
    def bars_end(self) -> pd.Timestamp:
        """Wall-clock end of the latest period; bars after it are not loaded.

        Returns:
            Wall-clock end of the latest period.
        """
        return max(hi for _, hi in self.periods.values())

    def in_period(self, wall: pd.DatetimeIndex, name: str) -> NDArray[Any]:
        """Wall-clock dates in period ``name``; the end date is exclusive.

        Args:
            wall: Wall-clock timestamps.
            name: Period name.

        Returns:
            Boolean mask, True where a timestamp falls in the period.
        """
        lo, hi = self.periods[name]
        return np.asarray((wall >= lo) & (wall < hi), dtype=bool)

    def in_any_period(self, wall: pd.DatetimeIndex) -> NDArray[Any]:
        """Mask of wall-clock times inside any configured period.

        Args:
            wall: Wall-clock timestamps.

        Returns:
            Boolean array, True where a timestamp falls in any period.
        """
        mask = np.zeros(len(wall), dtype=bool)
        for name in self.periods:
            mask |= self.in_period(wall, name)
        return mask


def load_m1_bars(cfg: DictConfig, settings: TradeIdeaSettings) -> pd.DataFrame:
    """Primary-source M1 bars, de-duplicated and cut at the latest period end (wall clock).

    Args:
        cfg: Resolved configuration.
        settings: Trade-idea settings with the periods and wall-clock zone.

    Returns:
        Primary-source M1 bars, cut at the latest period end.
    """
    bars = run_pipeline(cfg)[str(cfg.data.primary)]["M1"].sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    return bars[
        wall_clock(pd.DatetimeIndex(bars.index), settings.wall_clock_tz) < settings.bars_end
    ]
