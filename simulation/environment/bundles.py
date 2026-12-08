"""Convert training frames into the arrays stored in a shared env bundle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from features import (
    attach_reachable_r,
    select_legacy_obs_columns,
    select_obs_columns,
)
from features.context.trade_setup_candidates import trade_setup_candidate_feature_columns
from market_data.loading.ticks import TickBook
from market_data.transforms.sessions import session_reference_index

from .shared_bundle import build_bundle, load_bundle


def observation_features(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    raw_columns: list[str] | tuple[str, ...],
    *,
    legacy_sequence_columns: bool = False,
    reachable_r_validity_mask: bool = False,
    exclude_trade_setup_candidates: bool = False,
    observation_feature_allowlist: Sequence[str] | None = None,
    session_timezone: str | None = None,
    source_clock_model: str = "native",
) -> tuple[NDArray[np.float32], list[str]]:
    """Build the same contiguous float32 observation matrix used by training.

    Args:
        bars: Market bars to process.
        features: Feature values supplied to the operation.
        raw_columns: Items supplied for the raw columns, in input order.
        legacy_sequence_columns: Whether to enable or require the legacy sequence columns.
        reachable_r_validity_mask: Whether to append the reachability-validity sequence feature.
        exclude_trade_setup_candidates: Whether candidate features are kept out of model history.
        observation_feature_allowlist: Exact ordered sequence feature subset; when set, derived
            reachability also uses only this selected feature view and the supplied bars.
        session_timezone: IANA timezone used for NY-session reachability.
        source_clock_model: Interpretation of raw chart-index wall labels.

    Returns:
        Array returned by ``observation_features``.
    """
    if observation_feature_allowlist is not None and legacy_sequence_columns:
        raise ValueError(
            "observation_feature_allowlist cannot be combined with legacy sequence columns"
        )
    if observation_feature_allowlist is not None and exclude_trade_setup_candidates:
        candidate_columns = {name for _, name in trade_setup_candidate_feature_columns()}
        if candidate_columns.intersection(observation_feature_allowlist):
            raise ValueError(
                "observation feature allowlist conflicts with trade setup candidate exclusion"
            )
    selector = select_legacy_obs_columns if legacy_sequence_columns else select_obs_columns
    selected_features = (
        selector(features, raw_columns)
        if observation_feature_allowlist is None
        else select_obs_columns(features, raw_columns, observation_feature_allowlist)
    )
    reachability_features = features if observation_feature_allowlist is None else selected_features
    frame = attach_reachable_r(
        selected_features,
        bars,
        reachability_features,
        include_validity_mask=reachable_r_validity_mask,
        session_tz=session_timezone,
        source_clock_model=source_clock_model,
    )
    if exclude_trade_setup_candidates:
        candidate_columns = {name for _, name in trade_setup_candidate_feature_columns()}
        frame = frame.drop(columns=[name for name in frame.columns if name in candidate_columns])
    array = np.ascontiguousarray(frame.to_numpy(dtype=np.float32))
    return array, [str(column) for column in frame.columns]


def _numeric_feature_array(features: pd.DataFrame) -> tuple[NDArray[Any], list[str]]:
    """Return numeric feature values in the same column order as TradingEnv.

    Args:
        features: Feature values supplied to the operation.

    Returns:
        Array returned by ``_numeric_feature_array``.
    """
    numeric = features.select_dtypes(include="number")
    array = numeric.to_numpy(copy=True)
    if array.dtype != np.dtype(np.float64):
        array = array.astype(np.float64, copy=False)
    return array, [str(column) for column in numeric.columns]


def _numeric_column(features: pd.DataFrame, name: str) -> NDArray[np.float64]:
    """Match pandas ``to_numeric(errors='coerce')`` semantics for one column.

    Args:
        features: Feature values supplied to the operation.
        name: Name used to identify the requested file, artifact, or item.

    Returns:
        Array returned by ``_numeric_column``.
    """
    if name not in features:
        return np.full(len(features), np.nan, dtype=np.float64)
    values = pd.to_numeric(features[name], errors="coerce")
    return values.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)


def _session_codes(bars: pd.DataFrame) -> tuple[NDArray[np.int32], list[str]]:
    """Encode session labels as int32 codes and return their manifest labels.

    Args:
        bars: Market bars to process.

    Returns:
        Array returned by ``_session_codes``.
    """
    if "session" not in bars:
        return np.zeros(len(bars), dtype=np.int32), [""]
    codes, labels = pd.factorize(bars["session"], sort=True)
    return codes.astype(np.int32, copy=False), [str(label) for label in labels]


def _pre_ny_arrays(
    pre_ny_by_date: Mapping[Any, NDArray[Any]] | None,
) -> tuple[NDArray[np.float32], dict[str, int]]:
    """Stack day-keyed VAE inputs in a stable order and return their row map.

    Args:
        pre_ny_by_date: Key-value data used for the pre ny by date.

    Returns:
        Mapping from ``str`` keys to ``int]`` values.
    """
    if not pre_ny_by_date:
        return np.empty((0, 0, 0), dtype=np.float32), {}
    entries = sorted(
        (
            (pd.Timestamp(day).date().isoformat(), np.asarray(values))
            for day, values in pre_ny_by_date.items()
        ),
        key=lambda item: item[0],
    )
    shapes = {values.shape for _, values in entries}
    if len(shapes) != 1:
        raise ValueError("pre-NY sequences must have one shared shape")
    mapping = {day: row for row, (day, _) in enumerate(entries)}
    return np.stack([values for _, values in entries]).astype(np.float32, copy=False), mapping


def _tick_arrays(tickbook: TickBook | None) -> dict[str, NDArray[Any]]:
    """Expose the source tick arrays, or correctly typed empty arrays.

    Args:
        tickbook: Tickbook used by the operation described above.

    Returns:
        Mapping from ``str`` keys to ``NDArray[Any]`` values.
    """
    if tickbook is None:
        return {
            "tick_ts": np.empty(0, dtype=np.int64),
            "tick_bid": np.empty(0, dtype=np.float32),
            "tick_ask": np.empty(0, dtype=np.float32),
        }
    return {
        "tick_ts": tickbook._ts,
        "tick_bid": tickbook._bid,
        "tick_ask": tickbook._ask,
    }


def _bundle_source_fingerprints(cfg: DictConfig) -> dict[str, dict[str, Any]]:
    """Content-hash every configured split bar and tick source.

    Args:
        cfg: Run configuration used by this operation.

    Returns:
        Mapping from ``str`` keys to ``dict[str, Any]`` values.
    """
    import hashlib

    fingerprints: dict[str, dict[str, Any]] = {}

    def record(field: str, symbol: str, filename: Any, raw_dir: Path) -> None:
        """Record a source file's identity or its missing-file state.

        Args:
            field: Text or path value identifying the field.
            symbol: Text or path value identifying the symbol.
            filename: Filename used by the operation described above.
            raw_dir: Text or path value identifying the raw dir.
        """
        relative = str(filename)
        path = raw_dir / relative
        key = f"{field}/{symbol}"
        try:
            stat = path.stat()
        except FileNotFoundError:
            fingerprints[key] = {"file": relative, "missing": True}
        else:
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            fingerprints[key] = {
                "file": relative,
                "size": stat.st_size,
                "sha256": digest.hexdigest(),
            }

    datasets = cfg.data.get("datasets")
    if datasets:
        for dataset_name, dataset in datasets.items():
            raw_dir = Path(str(dataset.raw_dir)).expanduser()
            for field in ("m1_files", "tick_files"):
                for symbol, filename in dataset.get(field, {}).items():
                    record(f"{dataset_name}/{field}", str(symbol), filename, raw_dir)
            for timeframe, files in dataset.get("timeframe_files", {}).items():
                for symbol, filename in files.items():
                    record(
                        f"{dataset_name}/timeframe_files/{timeframe}",
                        str(symbol),
                        filename,
                        raw_dir,
                    )
    else:
        raw_dir = Path(str(cfg.data.raw_dir)).expanduser()
        for field in ("m1_files", "tick_files"):
            for symbol, filename in cfg.data.get(field, {}).items():
                record(field, str(symbol), filename, raw_dir)
        for timeframe, files in cfg.data.get("timeframe_files", {}).items():
            for symbol, filename in files.items():
                record(f"timeframe_files/{timeframe}", str(symbol), filename, raw_dir)
    return fingerprints


def _bars_digest(bars: pd.DataFrame) -> str:
    """SHA-256 over every stored price/volume value of the train bars.

    Args:
        bars: Market bars to process.

    Returns:
        Text returned by ``_bars_digest``.
    """
    import hashlib

    digest = hashlib.sha256()
    for column in ("open", "high", "low", "close", "volume", "tickvol", "spread"):
        if column in bars:
            values = bars[column].to_numpy(dtype=np.float64, copy=False)
            digest.update(column.encode())
            digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def build_env_bundle(
    cache_dir: Path | str,
    bars: pd.DataFrame,
    features: pd.DataFrame,
    cfg: DictConfig,
    *,
    raw_columns: list[str] | tuple[str, ...],
    feature_config_hash: str,
    tickbook: TickBook | None,
    pre_ny_by_date: Mapping[Any, NDArray[Any]] | None,
    reuse_only: bool = False,
    legacy_sequence_columns: bool = False,
) -> Path:
    """Build the complete read-only data bundle for one train split.

    Args:
        cache_dir: Directory used to store or read cached data.
        bars: Market bars to process.
        features: Feature values supplied to the operation.
        cfg: Run configuration used by this operation.
        raw_columns: Items supplied for the raw columns, in input order.
        feature_config_hash: Text or path value identifying the feature config hash.
        tickbook: Tickbook used by the operation described above.
        pre_ny_by_date: Key-value data used for the pre ny by date.
        reuse_only: Whether to enable or require the reuse only.
        legacy_sequence_columns: Whether to enable or require the legacy sequence columns.

    Returns:
        Path returned by ``build_env_bundle``.
    """
    obs_features, obs_columns = observation_features(
        bars,
        features,
        raw_columns,
        legacy_sequence_columns=legacy_sequence_columns,
        reachable_r_validity_mask=bool(cfg.env.get("reachable_r_validity_mask", False)),
        exclude_trade_setup_candidates=bool(cfg.env.get("trade_setup_actions", False)),
        observation_feature_allowlist=cfg.env.get("observation_feature_allowlist"),
        session_timezone=str(cfg.get("session", {}).get("tz", "Etc/GMT-3")),
        source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
    )
    feature_values, feature_columns = _numeric_feature_array(features)
    session_codes, session_labels = _session_codes(bars)
    pre_ny_sequences, pre_ny_rows = _pre_ny_arrays(pre_ny_by_date)
    session_ids = (
        bars["session_id"].to_numpy(dtype=np.int64, copy=True)
        if "session_id" in bars
        else np.zeros(len(bars), dtype=np.int64)
    )
    index = pd.DatetimeIndex(bars.index)
    source_clock_model = str(cfg.data.get("timestamp_clock", "native"))
    bar_instant_index = session_reference_index(index, source_clock_model)
    bar_time_ns = (
        bar_instant_index.tz_convert("UTC")
        .tz_localize(None)
        .to_numpy(dtype="datetime64[ns]")
        .view(np.int64)
        .copy()
        if bar_instant_index.tz is not None
        else bar_instant_index.to_numpy(dtype="datetime64[ns]").view(np.int64).copy()
    )
    arrays: dict[str, NDArray[Any]] = {
        "obs_features": obs_features,
        "features_num": feature_values,
        "bar_ohlc": bars[["open", "high", "low", "close"]].to_numpy(dtype=np.float64, copy=True),
        "bar_spread": (
            bars["spread"].to_numpy(dtype=np.float64, copy=True)
            if "spread" in bars
            else np.full(len(bars), np.nan, dtype=np.float64)
        ),
        "bar_volume": (
            bars["volume"].to_numpy(dtype=np.float64, copy=True)
            if "volume" in bars
            else np.full(len(bars), np.nan, dtype=np.float64)
        ),
        "bar_tickvol": (
            bars["tickvol"].to_numpy(dtype=np.float64, copy=True)
            if "tickvol" in bars
            else np.full(len(bars), np.nan, dtype=np.float64)
        ),
        "bar_time_ns": bar_time_ns,
        "bar_session": session_codes,
        "bar_session_id": session_ids,
        "bar_day_ord": np.asarray(
            [day.toordinal() for day in bar_instant_index.date], dtype=np.int32
        ),
        "atr_5": _numeric_column(features, "atr_5"),
        "ema_21": _numeric_column(features, "ema_21"),
        "pre_ny_seq": pre_ny_sequences,
    }
    arrays.update(_tick_arrays(tickbook))
    if bool(cfg.env.get("strategy_actions", False)) and "atr_5" in features:
        from features.context.reachability import max_tp_distance

        max_tp = max_tp_distance(
            bars,
            features["atr_5"],
            session_tz=str(cfg.get("session", {}).get("tz", "Etc/GMT-3")),
            source_clock_model=str(cfg.data.get("timestamp_clock", "native")),
        ).reindex(bars.index)
        arrays["max_tp_dist"] = max_tp.to_numpy(dtype=np.float64, copy=True)
    else:
        arrays["max_tp_dist"] = np.empty(0, dtype=np.float64)

    raw_config = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(raw_config, dict):
        raise TypeError("resolved training config must be a mapping")
    config = cast(dict[str, Any], raw_config)
    strategy_config = dict(config.get("strategy", {}) or {})
    strategy_config["raw_columns"] = list(raw_columns)
    config["strategy"] = strategy_config
    if legacy_sequence_columns:
        # Keep an explicit cache-key discriminator for opt-in historical replay.
        config["legacy_sequence_columns"] = True
    config["feature_config_hash"] = feature_config_hash
    input_signature = {
        "rows": len(bars),
        "first_bar_ns": int(bar_time_ns[0]) if len(bar_time_ns) else None,
        "last_bar_ns": int(bar_time_ns[-1]) if len(bar_time_ns) else None,
        # Content digest: endpoints alone miss corrected bars in the middle (plan E3).
        "bars_sha256": _bars_digest(bars),
    }
    fingerprints = _bundle_source_fingerprints(cfg)
    fingerprints["bundle_input"] = input_signature
    return build_bundle(
        cache_dir,
        arrays=arrays,
        config=config,
        source_fingerprints=fingerprints,
        column_names={"features_num": feature_columns, "obs_features": obs_columns},
        labels={
            "session": session_labels,
            "has_session": "session" in bars,
            "has_session_id": "session_id" in bars,
            "bar_timezone": str(bar_instant_index.tz) if bar_instant_index.tz is not None else None,
            "pre_ny_day_to_row": pre_ny_rows,
        },
        reuse_only=reuse_only,
    )


def bars_for_export(bundle_path: Path | str) -> pd.DataFrame:
    """Materialize the small OHLC view used by end-of-run chart exporters.

    Args:
        bundle_path: Path or filename identifying the bundle.

    Returns:
        DataFrame returned by ``bars_for_export``.
    """
    bundle = load_bundle(bundle_path)
    arrays = bundle.arrays
    labels = bundle.manifest.get("labels", {})
    index = pd.to_datetime(arrays["bar_time_ns"], utc=True)
    timezone = labels.get("bar_timezone")
    if timezone:
        index = index.tz_convert(str(timezone))
    ohlc = arrays["bar_ohlc"]
    values: dict[str, Any] = {
        "open": ohlc[:, 0],
        "high": ohlc[:, 1],
        "low": ohlc[:, 2],
        "close": ohlc[:, 3],
        "spread": arrays["bar_spread"],
    }
    # Guard for bundles built before volume/tickvol were stored (see
    # BUNDLE_VERSION): older caches lack these arrays and must still export.
    if "bar_volume" in arrays:
        values["volume"] = arrays["bar_volume"]
    if "bar_tickvol" in arrays:
        values["tickvol"] = arrays["bar_tickvol"]
    if labels.get("has_session_id", False):
        values["session_id"] = arrays["bar_session_id"]
    return pd.DataFrame(values, index=index, copy=False)
