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
    """Build the contiguous float32 observation matrix that training feeds the encoder.

    Args:
        bars: Market bars aligned to ``features``.
        features: Feature frame.
        raw_columns: Raw price-level columns excluded from the observation.
        legacy_sequence_columns: Select columns with the historical selector.
        reachable_r_validity_mask: Append the reachability-validity sequence feature.
        exclude_trade_setup_candidates: Keep candidate features out of model history.
        observation_feature_allowlist: Exact ordered sequence feature subset; when set, derived
            reachability also uses only this selected feature view and the supplied bars.
        session_timezone: IANA timezone used for NY-session reachability.
        source_clock_model: Interpretation of raw chart-index wall labels.

    Returns:
        ``(array, column_names)`` with the float32 matrix and its column names in order.

    Raises:
        ValueError: If ``observation_feature_allowlist`` is combined with legacy sequence
            columns, or intersects the candidate columns while candidates are excluded.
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
    """Return numeric feature values, as float64, in the column order TradingEnv uses.

    Args:
        features: Feature frame; non-numeric columns are dropped.

    Returns:
        ``(array, column_names)`` for the numeric columns.
    """
    numeric = features.select_dtypes(include="number")
    array = numeric.to_numpy(copy=True)
    if array.dtype != np.dtype(np.float64):
        array = array.astype(np.float64, copy=False)
    return array, [str(column) for column in numeric.columns]


def _numeric_column(features: pd.DataFrame, name: str) -> NDArray[np.float64]:
    """Return one column as float64 with ``pd.to_numeric(errors="coerce")`` semantics.

    Args:
        features: Feature frame.
        name: Column name.

    Returns:
        Copy of the column as float64 with unparseable values as NaN; all NaN when the column
        is absent.
    """
    if name not in features:
        return np.full(len(features), np.nan, dtype=np.float64)
    values = pd.to_numeric(features[name], errors="coerce")
    return values.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)


def _session_codes(bars: pd.DataFrame) -> tuple[NDArray[np.int32], list[str]]:
    """Encode session labels as int32 codes and return their manifest labels.

    Args:
        bars: Bars, optionally with a ``session`` column.

    Returns:
        ``(codes, labels)`` where codes index the sorted unique labels; all zeros and the single
        label ``""`` when there is no ``session`` column.
    """
    if "session" not in bars:
        return np.zeros(len(bars), dtype=np.int32), [""]
    codes, labels = pd.factorize(bars["session"], sort=True)
    return codes.astype(np.int32, copy=False), [str(label) for label in labels]


def _pre_ny_arrays(
    pre_ny_by_date: Mapping[Any, NDArray[Any]] | None,
) -> tuple[NDArray[np.float32], dict[str, int]]:
    """Stack day-keyed VAE inputs in date order and return their row map.

    Args:
        pre_ny_by_date: Mapping from market date to one input sequence; ``None`` or empty
            yields an empty array.

    Returns:
        ``(stacked float32 array, {iso_date: row})``.

    Raises:
        ValueError: If the sequences do not all share one shape.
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
        tickbook: Tick history, or ``None``.

    Returns:
        Dict with ``tick_ts`` (int64 nanoseconds), ``tick_bid`` and ``tick_ask`` (float32).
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


def _bar_tick_arrays(bars: pd.DataFrame) -> dict[str, NDArray[Any]]:
    """Return exact OHLC tick columns when the source frame provides the complete set.

    Args:
        bars: Frame to inspect for the four source tick columns.

    Returns:
        Mapping containing the int64 OHLC tick array, or an empty mapping when absent.

    Raises:
        ValueError: If tick columns are incomplete, non-integer, or outside int64 range.
    """
    names = ("open_ticks", "high_ticks", "low_ticks", "close_ticks")
    present = [name in bars.columns for name in names]
    if any(present) and not all(present):
        raise ValueError("bar OHLC tick metadata must provide all four tick columns")
    if not any(present):
        return {}
    values = bars.loc[:, list(names)].to_numpy(copy=True)
    if values.dtype.kind not in "iu" or values.dtype.kind == "b":
        raise ValueError("bar OHLC tick columns must contain exact integers")
    if values.dtype.kind == "u" and values.size and int(values.max()) > np.iinfo(np.int64).max:
        raise ValueError("bar OHLC tick values must fit in int64")
    return {"bar_ohlc_ticks": values.astype(np.int64, copy=False)}


def _bundle_source_fingerprints(cfg: DictConfig) -> dict[str, dict[str, Any]]:
    """Content-hash every configured split bar and tick source file.

    Args:
        cfg: Run configuration naming the raw data directory and files.

    Returns:
        Dict keyed by ``<field>/<symbol>`` with the file name, size and SHA-256, or a
        ``missing`` flag when the file does not exist.
    """
    import hashlib

    fingerprints: dict[str, dict[str, Any]] = {}

    def record(field: str, symbol: str, filename: Any, raw_dir: Path) -> None:
        """Store a source file's size and SHA-256, or a ``missing`` marker, in ``fingerprints``.

        Args:
            field: Config field the file belongs to.
            symbol: Instrument symbol the file belongs to.
            filename: File name relative to ``raw_dir``.
            raw_dir: Directory holding the raw files.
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
    """Hash every stored price and volume column of the bars with SHA-256.

    Covers open, high, low, close, volume, tickvol and spread when present, so a corrected bar
    anywhere in the range changes the digest.

    Args:
        bars: Market bars.

    Returns:
        Hex digest string.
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
    """Build or reuse the read-only data bundle for one train split.

    Assembles observation and numeric feature arrays, bar OHLC and times (converted to UTC
    nanoseconds when the index is timezone-aware), session codes, pre-NY inputs and tick
    arrays, fingerprints the configured source files and the bars, and delegates to
    :func:`simulation.environment.shared_bundle.build_bundle`.

    Args:
        cache_dir: Cache directory that holds the ``shared_env`` bundle store.
        bars: Market bars for the split.
        features: Feature frame aligned to ``bars``.
        cfg: Run configuration.
        raw_columns: Raw price-level columns excluded from the observation.
        feature_config_hash: Content hash of the feature configuration, part of the bundle key.
        tickbook: Tick history, or ``None``.
        pre_ny_by_date: Per-date VAE input sequences, or ``None``.
        reuse_only: Require an existing bundle and verify it without writing.
        legacy_sequence_columns: Use the historical observation column selector.

    Returns:
        Path of the bundle directory.

    Raises:
        TypeError: If the resolved configuration is not a mapping.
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
    arrays.update(_bar_tick_arrays(bars))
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
        # Content digest: endpoints alone miss corrected bars in the middle.
        "bars_sha256": _bars_digest(bars),
        # Source-file hashes miss quotes changed after loading, such as a scaled spread.
        "ticks_sha256": None if tickbook is None else tickbook.content_sha256(),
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
    """Materialize the OHLC view used by end-of-run chart exporters.

    Volume and tick-volume columns are included only when the bundle stored them, so older
    bundles still export.

    Args:
        bundle_path: Bundle directory.

    Returns:
        Frame indexed by bar time (in the bundle's recorded timezone when present) with
        ``open``, ``high``, ``low``, ``close`` and ``spread``, plus ``volume``, ``tickvol`` and
        ``session_id`` when stored.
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
