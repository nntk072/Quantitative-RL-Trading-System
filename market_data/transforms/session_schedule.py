"""Configured session calendar loading for causal market-data consumers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from configuration.paths import repository_root
from market_data.futures.calendar import VenueCalendar, load_venue_calendar


def scheduled_session_close_map(cfg: DictConfig | None) -> dict[str, str]:
    """Load date-specific NY close times from the resolved data configuration.

    Args:
        cfg: Run configuration; ``data.session_schedule_file`` names the CSV schedule. Relative
            paths resolve against the repository root.

    Returns:
        Mapping of ``session_date`` to ``scheduled_ny_close_broker_time``; empty when ``cfg`` is
        ``None`` or no schedule file is configured.

    Raises:
        FileNotFoundError: If the configured schedule file does not exist.
        ValueError: If the schedule lacks the ``session_date`` or ``scheduled_ny_close_broker_time``
            column.
    """
    if cfg is None:
        return {}
    schedule_value = OmegaConf.select(cfg, "data.session_schedule_file")
    if not schedule_value:
        return {}
    schedule_path = Path(str(schedule_value)).expanduser()
    if not schedule_path.is_absolute():
        schedule_path = repository_root(__file__) / schedule_path
    if not schedule_path.is_file():
        raise FileNotFoundError(f"configured session schedule is missing: {schedule_path}")
    schedule = pd.read_csv(schedule_path, dtype=str)
    required = {"session_date", "scheduled_ny_close_broker_time"}
    if not required.issubset(schedule.columns):
        raise ValueError(
            f"session schedule missing columns: {sorted(required - set(schedule.columns))}"
        )
    return dict(
        zip(
            schedule["session_date"].astype(str),
            schedule["scheduled_ny_close_broker_time"].astype(str),
            strict=True,
        )
    )


def load_futures_session_calendar(path: str | Path) -> VenueCalendar:
    """Load the separate versioned venue-calendar contract used by futures data.

    This adapter intentionally does not read ``data.session_schedule_file``; that
    setting retains its broker-clock NY-close schema and legacy behavior.

    Args:
        path: CSV path accepted by the venue-calendar loader.

    Returns:
        The validated versioned venue calendar.

    Raises:
        FileNotFoundError: If the calendar file is missing.
        ValueError: If its contents do not satisfy the venue-calendar contract.
    """
    return load_venue_calendar(path)
