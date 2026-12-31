"""Fit-scope aware feature construction for date-split research runners."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import cast

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from features import build_features, feature_cache_path
from features.contracts import FeatureAssetClass
from features.input_view import FuturesFeatureIdentity
from market_data.splits.definitions import make_train_mask


def build_split_scoped_features(
    primary: pd.DataFrame,
    *,
    cfg: DictConfig | None,
    train_end: str,
    train_start: str | None = None,
    secondary: pd.DataFrame | None = None,
    timeframe_bars: dict[str, pd.DataFrame] | None = None,
    secondary_timeframe_bars: dict[str, pd.DataFrame] | None = None,
    cache_dir: Path | str | None = None,
    symbol: str | None = None,
    force: bool = False,
    futures_identity: FuturesFeatureIdentity | None = None,
    asset_class: FeatureAssetClass | None = None,
    timeframe_available_at: dict[str, pd.Series] | None = None,
    timeframe_source_complete: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Build features whose normalization is fitted only on development rows.

    Args:
        primary: Primary market bars in chronological order.
        cfg: Resolved feature configuration.
        train_end: Inclusive last training date.
        train_start: Inclusive first training date, or ``None`` for the start of ``primary``.
        secondary: Secondary-symbol bars, or ``None``.
        timeframe_bars: Native primary bars for causal higher-timeframe features.
        secondary_timeframe_bars: Native secondary bars for cross-symbol features.
        cache_dir: Content-addressed feature-cache directory, or ``None`` to skip the cache.
        symbol: Primary symbol; required when ``cache_dir`` is provided.
        force: Rebuild the cache even when a matching entry exists.
        futures_identity: Verified futures mapping, calendar, roll rule and ledger identity.
        asset_class: Source asset class; when omitted, it is inferred from ``cfg``.
        timeframe_available_at: Per-timeframe source availability used for futures HTF alignment.
        timeframe_source_complete: Per-timeframe source completeness used for futures HTF alignment.

    Returns:
        Feature rows aligned to ``primary``.

    Raises:
        TypeError: When ``primary`` does not have a ``DatetimeIndex``.
        ValueError: When ``cache_dir`` is given without ``symbol``.
    """
    if not isinstance(primary.index, pd.DatetimeIndex):
        raise TypeError("split-scoped feature construction requires a DatetimeIndex")

    train_mask = make_train_mask(primary.index, train_end, train_start)
    resolved_asset_class = asset_class
    if resolved_asset_class is None:
        configured_asset_class = (
            OmegaConf.select(cfg, "data.asset_class", default=None) if cfg is not None else None
        )
        resolved_asset_class = cast(
            FeatureAssetClass,
            configured_asset_class if configured_asset_class is not None else "non_futures",
        )
    cache_path = None
    if cache_dir is not None:
        if not symbol:
            raise ValueError("symbol is required when feature caching is enabled")
        cache_path = feature_cache_path(
            cache_dir,
            symbol,
            cfg,
            primary,
            train_mask=train_mask,
            secondary=secondary,
            timeframe_bars=timeframe_bars,
            secondary_timeframe_bars=secondary_timeframe_bars,
            futures_identity=futures_identity,
            asset_class=resolved_asset_class,
            timeframe_available_at=timeframe_available_at,
            timeframe_source_complete=timeframe_source_complete,
        )

    if cfg is not None and cfg.get("features", {}).get("expressions"):
        from configuration.paths import repository_root
        from evaluation.promoted_feature_admission import verify_promoted_fit

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fit.json"
            result = build_features(
                primary,
                fit_state_path=path,
                secondary=secondary,
                timeframe_bars=timeframe_bars,
                secondary_timeframe_bars=secondary_timeframe_bars,
                cfg=cfg,
                train_mask=train_mask,
                cache_path=cache_path,
                force=force,
                futures_identity=futures_identity,
                asset_class=resolved_asset_class,
                timeframe_available_at=timeframe_available_at,
                timeframe_source_complete=timeframe_source_complete,
            )
            verify_promoted_fit(repository_root(__file__), cfg, json.loads(path.read_text()))
            return result
    return build_features(
        primary,
        secondary=secondary,
        timeframe_bars=timeframe_bars,
        secondary_timeframe_bars=secondary_timeframe_bars,
        cfg=cfg,
        train_mask=train_mask,
        cache_path=cache_path,
        force=force,
        futures_identity=futures_identity,
        asset_class=resolved_asset_class,
        timeframe_available_at=timeframe_available_at,
        timeframe_source_complete=timeframe_source_complete,
    )
