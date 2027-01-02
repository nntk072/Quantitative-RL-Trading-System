"""Settings and shared inputs of the trade-idea report.

Report values come from ``evaluation.trade_idea_report`` and the session block of the resolved config.
The study's periods, exposed period, report years, sample orders and evidence note come from a
registered study file (``TradeIdeaStudy.from_yaml``), so a new study adds a file instead of editing the config.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from market_data.loading.market_data_ingestion import run_pipeline

STOP_RULES = ("swing", "zone_edge", "gap_candle")
STUDY_SCHEMA = "trade-idea-periods-v1"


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
class TradeIdeaStudy:
    """Registered study inputs: the periods, the exposed period and the report layout that reads them."""

    periods: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    exposed_period: str
    report_years: tuple[int, ...]
    sample_per_year: int
    sample_order: dict[int, tuple[str, ...]]
    evidence_note: str

    @classmethod
    def from_yaml(cls, path: Path, period: str | None = None) -> TradeIdeaStudy:
        """Read and validate a registered study file, optionally narrowed to one period.

        Args:
            path: Study YAML with ``schema_version: trade-idea-periods-v1``.
            period: Name of the only period to keep; ``None`` keeps every period.

        Returns:
            The study, or the study narrowed to ``period``.

        Raises:
            ValueError: If the schema, a period, the exposed period or the report years are invalid.
        """
        raw = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(path), resolve=True))
        if raw.get("schema_version") != STUDY_SCHEMA:
            raise ValueError(f"{path}: schema_version must be {STUDY_SCHEMA!r}")
        periods = {
            str(name): (pd.Timestamp(str(lo)), pd.Timestamp(str(hi)))
            for name, (lo, hi) in raw["periods"].items()
        }
        for name, (lo, hi) in periods.items():
            if hi <= lo:
                raise ValueError(f"{path}: period {name} must end after it starts")
        if str(raw["exposed_period"]) not in periods:
            raise ValueError(f"{path}: exposed_period must name one of {sorted(periods)}")
        if not raw["report_years"]:
            raise ValueError(f"{path}: report_years must name at least one year")
        orders = raw["sample_orders"]
        study = cls(
            periods=periods,
            exposed_period=str(raw["exposed_period"]),
            report_years=tuple(int(year) for year in raw["report_years"]),
            sample_per_year=int(orders["per_year"]),
            sample_order={
                int(year): tuple(str(tf) for tf in tfs)
                for year, tfs in orders["order_by_year"].items()
            },
            evidence_note=str(raw["evidence_note"]),
        )
        return study if period is None else study.restricted_to(period)

    def restricted_to(self, name: str) -> TradeIdeaStudy:
        """This study with only period ``name``; its report years and sample orders follow that period.

        Args:
            name: Period to keep.

        Returns:
            The narrowed study. ``exposed_period`` and ``evidence_note`` are unchanged.

        Raises:
            ValueError: If ``name`` is not a period of this study, or no report year falls in it.
        """
        if name not in self.periods:
            raise ValueError(
                f"period {name!r} is not in the study; it defines {sorted(self.periods)}"
            )
        lo, hi = self.periods[name]
        spanned = set(range(lo.year, (hi - pd.Timedelta(days=1)).year + 1))
        years = tuple(year for year in self.report_years if year in spanned)
        if not years:
            raise ValueError(f"period {name} spans none of the report years {self.report_years}")
        return replace(
            self,
            periods={name: (lo, hi)},
            report_years=years,
            sample_order={year: tfs for year, tfs in self.sample_order.items() if year in years},
        )


@dataclass(frozen=True)
class TradeIdeaSettings:
    """Trade-idea report settings, read from the resolved configuration."""

    stop_rule: str
    ideas: tuple[str, ...]
    timeframes: tuple[str, ...]
    report_years: tuple[int, ...]
    periods: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    exposed_period: str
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
    def from_config(cls, cfg: DictConfig, study: TradeIdeaStudy) -> TradeIdeaSettings:
        """Build the settings from the resolved configuration and the registered study.

        Args:
            cfg: Resolved configuration with an ``evaluation.trade_idea_report`` section.
            study: Registered study inputs, already narrowed when the run covers one period.

        Returns:
            The settings built from the configuration and the study.

        Raises:
            ValueError: If ``stop_rule`` is not a supported rule.
        """
        section = cfg.evaluation.trade_idea_report
        if str(section.stop_rule) not in STOP_RULES:
            raise ValueError(f"evaluation.trade_idea_report.stop_rule must be one of {STOP_RULES}")
        return cls(
            stop_rule=str(section.stop_rule),
            ideas=tuple(str(x) for x in section.ideas),
            timeframes=tuple(str(x) for x in section.timeframes),
            report_years=study.report_years,
            periods=study.periods,
            exposed_period=study.exposed_period,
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
            sample_per_year=study.sample_per_year,
            sample_order=study.sample_order,
            evidence_note=study.evidence_note,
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

    def period_slug(self, name: str) -> str:
        """Folder and file stem of a period: its lower-case name and the year it starts in.

        Args:
            name: Period name.

        Returns:
            For example ``test2026`` for a TEST period that starts in 2026.
        """
        return f"{name.lower()}{self.periods[name][0].year}"

    def period_label(self, name: str) -> str:
        """Plain-language name of a period with its dates; the config's end date is exclusive.

        Args:
            name: Period name.

        Returns:
            Name and inclusive dates, for example ``test period, 2026-01-02 to 2026-10-16``.
        """
        lo, hi = self.periods[name]
        return f"{name.lower()} period, {lo:%Y-%m-%d} to {hi - pd.Timedelta(days=1):%Y-%m-%d}"

    def period_note(self, name: str) -> str | None:
        """Evidence note for the exposed period, and no note for the others.

        Args:
            name: Period name.

        Returns:
            ``evidence_note`` when ``name`` is the exposed period, otherwise ``None``.
        """
        return self.evidence_note if name == self.exposed_period else None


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
