"""Session-level feature assembly after normalized indicators are built."""

from __future__ import annotations

from typing import Any

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from features.context.session_levels import (
    prev_ny_high_low,
    previous_labeled_session_ohlc,
    prior_period_high_low,
    range_quadrants,
    session_ohlc,
)
from features.pipeline.stage_nodes import StageRunner, new_columns, select_columns
from features.technical.indicators import vwap_level
from market_data.transforms.activity import activity_series

# Range names whose high and low the session stage creates itself; any other quadrant range reads
# the high and low columns already in the matrix.
_SESSION_OWN_RANGES: frozenset[str] = frozenset({"yesterday", "lastweek"})


def _session_incoming(feature_config: Any, features: pd.DataFrame) -> pd.DataFrame:
    """Return the matrix columns the session stage reads from the matrix built before it.

    Only quadrant ranges other than the stage's own prior-period ranges read the matrix, so only their
    high and low columns are needed.

    Args:
        feature_config: The ``features`` configuration node.
        features: Feature frame before the session stage.

    Returns:
        A copy of the needed columns that the frame carries, possibly none.
    """
    if not bool(getattr(feature_config, "include_session_ohlc", False)):
        return select_columns(features, ())
    ranges = [
        str(name)
        for name in list(feature_config.sessions.get("quadrant_ranges", ["yesterday", "lastweek"]))
    ]
    names = [
        f"{name}_{side}"
        for name in ranges
        if name not in _SESSION_OWN_RANGES
        for side in ("high", "low")
    ]
    return select_columns(features, names)


def _session_params(feature_config: Any, cfg: DictConfig | None) -> dict[str, Any]:
    """Return the configuration values the session stage reads, as JSON-serializable values.

    Args:
        feature_config: The ``features`` configuration node.
        cfg: Run configuration, or None.

    Returns:
        The session mapping, the three switches and the source clock model.
    """
    sessions = getattr(feature_config, "sessions", None)
    return {
        "sessions": OmegaConf.to_container(sessions, resolve=True)
        if sessions is not None
        else None,
        "include_session_ohlc": bool(getattr(feature_config, "include_session_ohlc", False)),
        "include_previous_session_pd": bool(
            getattr(feature_config, "include_previous_session_pd", False)
        ),
        "vwap_session": bool(getattr(feature_config, "vwap_session", False)),
        "source_clock_model": str(
            (
                OmegaConf.select(cfg, "data.timestamp_clock", default="native")
                if cfg is not None
                else None
            )
            or "native"
        ),
    }


def append_session_features(
    primary: pd.DataFrame,
    features: pd.DataFrame,
    cfg: DictConfig | None,
    feature_config: Any,
    *,
    stages: StageRunner | None = None,
) -> pd.DataFrame:
    """Add configured session levels and prior-session context.

    The source clock is resolved independently of the running-session feature
    flag because previous-session context can be enabled on its own. The stage is one node: its
    columns are computed from the primary bars, its configuration and the quadrant inputs it reads
    from ``features``, and they are appended in the order the stage has always appended them.

    Args:
        primary: Primary-instrument M1 bars.
        features: Feature matrix built so far; it is not modified.
        cfg: Run configuration; ``data.timestamp_clock`` selects the source clock model, or ``None``
            for native.
        feature_config: Feature configuration; ``include_session_ohlc``,
            ``include_previous_session_pd`` and ``sessions`` are read. ``None`` skips the stage.
        stages: Stage runner; the direct computation when omitted.

    Returns:
        ``features`` with the requested session OHLC, prior day and week high/low, previous NY
        range,
        range quadrant, and previous-session columns appended.
    """
    if feature_config is None:
        return features
    runner = StageRunner() if stages is None else stages
    incoming = _session_incoming(feature_config, features)
    added = runner.run(
        "M1.session",
        index=features.index,
        sources={"bars": primary, "incoming": incoming},
        params=_session_params(feature_config, cfg),
        compute=lambda: new_columns(
            _session_columns(primary, incoming.copy(), cfg, feature_config), incoming
        ),
    )
    return pd.concat([features, added], axis=1)


def _session_columns(
    primary: pd.DataFrame,
    features: pd.DataFrame,
    cfg: DictConfig | None,
    feature_config: Any,
) -> pd.DataFrame:
    """Append the configured session blocks to a working frame, as the stage always has.

    Args:
        primary: Tabular data used for the primary.
        features: Working frame holding the quadrant inputs the stage reads.
        cfg: Run configuration used by this operation.
        feature_config: Feature config used by the operation.

    Returns:
        The working frame with the session columns appended.
    """
    source_clock_model = str(
        (
            OmegaConf.select(cfg, "data.timestamp_clock", default="native")
            if cfg is not None
            else None
        )
        or "native"
    )
    if bool(getattr(feature_config, "include_session_ohlc", False)):
        session_config = feature_config.sessions
        session_timezone = str(session_config.get("tz", "America/Chicago"))
        for name in ("asian", "london", "ny"):
            window = session_config[name]
            features = pd.concat(
                [
                    features,
                    session_ohlc(
                        primary,
                        str(window["start"]),
                        str(window["end"]),
                        session_tz=session_timezone,
                        prefix=f"{name}_ct",
                        source_clock_model=source_clock_model,
                    ),
                ],
                axis=1,
            )

        yesterday = prior_period_high_low(
            primary, freq="D", tz=session_timezone, source_clock_model=source_clock_model
        )
        last_week = prior_period_high_low(
            primary, freq="W", tz=session_timezone, source_clock_model=source_clock_model
        )
        ny_window = session_config["ny"]
        previous_ny = prev_ny_high_low(
            primary,
            start_ct=str(ny_window["start"]),
            end_ct=str(ny_window["end"]),
            session_tz=session_timezone,
            source_clock_model=source_clock_model,
        )
        features = pd.concat([features, yesterday, last_week, previous_ny], axis=1)

        for range_name in list(session_config.get("quadrant_ranges", ["yesterday", "lastweek"])):
            features = pd.concat(
                [
                    features,
                    range_quadrants(
                        features[f"{range_name}_high"],
                        features[f"{range_name}_low"],
                        prefix=str(range_name),
                    ),
                ],
                axis=1,
            )

        if (
            bool(getattr(feature_config, "vwap_session", False))
            and activity_series(primary) is not None
            and "session_id" in primary.columns
        ):
            features["vwap"] = vwap_level(primary)

    if bool(getattr(feature_config, "include_previous_session_pd", False)):
        session_config = feature_config.sessions
        session_timezone = str(session_config.get("tz", "America/Chicago"))
        windows = {
            name: {
                "start": str(session_config[name]["start"]),
                "end": str(session_config[name]["end"]),
            }
            for name in ("asian", "london", "ny")
        }
        features = pd.concat(
            [
                features,
                previous_labeled_session_ohlc(
                    primary,
                    windows,
                    session_tz=session_timezone,
                    source_clock_model=source_clock_model,
                ),
            ],
            axis=1,
        )
    return features


__all__ = ["append_session_features"]
