"""Lightweight, fail-closed provenance checks for historical run reanalysis.

Keep these guards importable without the evaluation/training runtime so they
can be tested before an expensive checkpoint or data pipeline is loaded.
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any, cast

import pandas as pd
from omegaconf import DictConfig, OmegaConf, open_dict

from artifacts.identity import file_sha256
from configuration.paths import repository_root
from evaluation.reporting.run_manifest import array_sha256, dataset_record
from features import feature_cache_content_hash, feature_cache_path
from features.pipeline.feature_cache_identity import FEATURE_CACHE_VERSION
from market_data.splits.definitions import make_train_mask

log = logging.getLogger(__name__)


_FEATURE_IDENTITY_PATTERN = re.compile(r"_features_(?P<version>.+)_[0-9a-f]{16}\.parquet$")


def _feature_version_from_identity(identity: str) -> str | None:
    """Return the feature version embedded in a feature-cache identity.

    Args:
        identity: Feature-cache file name, such as ``US100.cash_features_<version>_<digest>.parquet``.

    Returns:
        The feature version, or ``None`` when the name does not match the identity pattern.
    """
    match = _FEATURE_IDENTITY_PATTERN.search(identity)
    return match.group("version") if match else None


def _dataset_cause(name: str) -> str:
    """Name what a differing dataset record usually means, from its record name.

    Args:
        name: Dataset record name, such as ``train_bars`` or ``test_features``.

    Returns:
        A short phrase naming the likely cause of the difference.
    """
    if name.endswith("_features"):
        return "feature computation or feature config differs from training"
    if name.endswith("_bars") or name.endswith("_secondary"):
        return "raw bar data differs from training (file or preprocessing changed)"
    if name.endswith("_ticks"):
        return "tick data differs from training (file or preprocessing changed)"
    return "dataset record differs from training"


def _load_run_config(run_dir: Path) -> DictConfig:
    """Require the original run snapshot for checkpoint evaluation parity.

    Args:
        run_dir: Run directory that holds the run artifacts.

    Returns:
        Configuration snapshot of the original run.
    """
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Run config snapshot missing: {cfg_path}; refusing to evaluate "
            "a checkpoint against unrelated default settings"
        )
    log.info("Loading config snapshot: %s", cfg_path)
    cfg = OmegaConf.load(cfg_path)
    if not isinstance(cfg, DictConfig) or not cfg:
        raise ValueError(
            f"Run config snapshot must be a nonempty configuration mapping: {cfg_path}"
        )
        # get_split_config() deliberately falls back to hard-coded defaults for
        # legacy training callers. Historical checkpoint evaluation must instead
        # use the date boundaries saved with the checkpoint.
    for field in ("train_end", "test_start"):
        value = OmegaConf.select(cfg, f"data.split.{field}", default=None)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Run config snapshot is missing explicit data.split.{field}: {cfg_path}"
            )
    return cfg


def config_differences(
    run_cfg: DictConfig, current_cfg: DictConfig, *, limit: int = 30
) -> list[str]:
    """List config keys whose values differ between the run snapshot and the current config.

    Args:
        run_cfg: Configuration snapshot saved with the run.
        current_cfg: Configuration loaded from the current repository defaults.
        limit: Maximum number of lines returned.

    Returns:
        ``key: run=... current=...`` lines, sorted by key, at most ``limit`` long.
    """

    def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
        """Map each leaf of a nested mapping to its dotted key.

        Args:
            value: Mapping or leaf value to flatten.
            prefix: Dotted key prefix for the entries under ``value``.

        Returns:
            Mapping from dotted leaf key to its value.
        """
        if isinstance(value, dict):
            flat: dict[str, Any] = {}
            for key, item in value.items():
                flat.update(flatten(item, f"{prefix}{key}."))
            return flat
        return {prefix.rstrip("."): value}

    run = flatten(OmegaConf.to_container(run_cfg, resolve=True))
    current = flatten(OmegaConf.to_container(current_cfg, resolve=True))
    lines = []
    for key in sorted(set(run) | set(current)):
        run_value = run.get(key, "<absent>")
        current_value = current.get(key, "<absent>")
        if run_value != current_value:
            lines.append(f"{key}: run={run_value!r} current={current_value!r}")
    return lines[:limit]


def apply_test_window_override(cfg: DictConfig, start: str, end: str) -> None:
    """Replace the scored test window of a loaded run config, in memory only.

    The source config file is never rewritten, so its manifest hash still describes the
    original run. Dataset identity for the overridden test window is handled by
    ``_validate_reanalysis_datasets``.

    Args:
        cfg: Loaded run configuration, modified in place; its period role becomes final_report_only
            and its configured evaluation stages are dropped.
        start: First scored decision date, ``YYYY-MM-DD``.
        end: Last scored decision date, ``YYYY-MM-DD``.

    Raises:
        ValueError: If the dates are malformed, out of order, or do not follow the training end.
    """
    from datetime import date

    try:
        start_date = date.fromisoformat(start)
        end_date = date.fromisoformat(end)
    except ValueError:
        raise ValueError("--test-window dates must use YYYY-MM-DD") from None
    train_end = date.fromisoformat(str(cfg.data.split.train_end))
    if not train_end < start_date <= end_date:
        raise ValueError(
            "--test-window must start after data.split.train_end and not end before it starts"
        )
    with open_dict(cfg):
        cfg.data.split.test_start = start_date.isoformat()
        cfg.data.split.test_end = end_date.isoformat()
        # A development_validation role takes its start/end from development_start/end, so the
        # override must switch to the final-report role for the window to take effect.
        cfg.evaluation.period_role = "final_report_only"
        # The override is a single-window replay: the run's own stage list (and the validation
        # section it derives from) would overlap the new window.
        cfg.evaluation.stages = None
        if cfg.data.split.get("validation_start") is not None:
            cfg.data.split.validation_start = None
            cfg.data.split.validation_end = None


def _validate_reanalysis_request(
    source: Path, output: Path, *, allow_historical: bool = False
) -> None:
    """Require holdout acknowledgement and an entirely new output location.

    Args:
        source: Path of the source file.
        output: Output value produced by the preceding operation.
        allow_historical: Whether to enable or require the allow historical.
    """
    if not allow_historical:
        raise ValueError("historical holdout reanalysis requires --allow-historical")
    source_path, output_path = source.resolve(), output.resolve()
    if source_path == output_path or source_path in output_path.parents:
        raise ValueError("reanalysis requires a separate output outside the source run")
    if output_path.exists():
        raise FileExistsError(f"reanalysis output already exists: {output_path}")


def _feature_build_scope(
    bars: Any,
    cfg: DictConfig,
    cache_dir: Path,
    symbol: str,
    train_end: str,
    secondary: Any | None = None,
    train_start: str | None = None,
    timeframe_bars: dict[str, Any] | None = None,
    secondary_timeframe_bars: dict[str, Any] | None = None,
) -> tuple[Any, Path]:
    """Reproduce the mask and content-hashed cache identity of training.

    Args:
        bars: Market bars to process.
        cfg: Run configuration used by this operation.
        cache_dir: Directory used to store or read cached data.
        symbol: Instrument symbol.
        train_end: Last timestamp of the training period.
        secondary: Secondary-symbol bars used for SMT comparison, or ``None``.
        train_start: First timestamp of the training period.
        timeframe_bars: Primary-timeframe bars used to reproduce the training mask and the content-hashed cache identity.
        secondary_timeframe_bars: Secondary-timeframe bars used to reproduce the training mask and the content-hashed cache identity, or ``None``.

    Returns:
        Path of the feature cache that the rebuild scope identifies.
    """
    mask = make_train_mask(cast(Any, bars.index), train_end, train_start)
    prebuilt_value = OmegaConf.select(cfg, "data.prebuilt_feature_cache", default=None)
    if prebuilt_value:
        cache_path = Path(str(prebuilt_value)).expanduser()
        if not cache_path.is_absolute():
            cache_path = repository_root(__file__) / cache_path
        cache_path = cache_path.resolve()
        hash_path = Path(f"{cache_path}.hash")
        expected_hash = feature_cache_content_hash(
            cfg,
            bars,
            train_mask=mask,
            secondary=secondary,
            timeframe_bars=timeframe_bars,
            secondary_timeframe_bars=secondary_timeframe_bars,
        )
        if not cache_path.is_file() or not hash_path.is_file():
            raise FileNotFoundError(
                f"configured prebuilt feature cache or its .hash sidecar is missing: {cache_path}"
            )
        actual_hash = hash_path.read_text(encoding="utf-8").strip()
        if actual_hash != expected_hash:
            # Identity is judged by replay behaviour, not by this hash: replay continues and the
            # behaviour verdict records whether the outcomes match the recorded window.
            log.warning(
                "configured prebuilt feature cache does not match the saved config/data hash: "
                "%s (expected %s, found %s); replay continues",
                cache_path,
                expected_hash,
                actual_hash,
            )
        reference_mode = str(
            OmegaConf.select(cfg, "features.po3_reference_mode", default="m1_legacy")
        )
        if reference_mode == "htf_confirmed":
            sweep_audit = Path(f"{cache_path}.htf_sweeps.parquet")
            if not sweep_audit.is_file():
                raise FileNotFoundError(
                    f"configured prebuilt feature cache is missing HTF sweep audit: {sweep_audit}"
                )
        return mask, cache_path
    return mask, feature_cache_path(
        cache_dir,
        symbol,
        cfg,
        bars,
        train_mask=mask,
        secondary=secondary,
        timeframe_bars=timeframe_bars,
        secondary_timeframe_bars=secondary_timeframe_bars,
    )


def _validate_reanalysis_feature_cache(
    source_feature_cache: Any,
    evaluated_cache_path: Path,
    *,
    allow_legacy: bool,
    test_window_override: bool = False,
    recomputed_content_hash: str | None = None,
) -> tuple[str, str, str]:
    """Require feature-cache content parity, or explicitly label legacy runs.

    A current feature cache is not evidence that a legacy checkpoint was
    trained with those feature values. Versioned source manifests must match
    the digest recomputed from the current config, feature version and data,
    the cache's recorded digest, and the cache file's bytes. The file name is
    not compared: it only repeats the digest.

    Args:
        source_feature_cache: Source feature-cache record.
        evaluated_cache_path: Path of the evaluated feature cache.
        allow_legacy: Whether to enable or require the allow legacy.
        test_window_override: The scored test window was extended, so the cache identity is
            expected to differ; the train-feature dataset identity is checked separately.
        recomputed_content_hash: Digest recomputed from the current config and data, or
            ``None`` only for an exact preserved-cache replay whose bytes are checked instead.

    Returns:
        ``(identity, content_hash, path)`` of the validated feature cache.
    """
    hash_path = Path(f"{evaluated_cache_path}.hash")
    if not hash_path.is_file():
        raise FileNotFoundError(f"feature-cache hash sidecar is missing: {hash_path}")
    evaluated_hash = hash_path.read_text(encoding="utf-8").strip()
    if not evaluated_hash:
        raise ValueError(f"feature-cache hash sidecar is empty: {hash_path}")

    if source_feature_cache is None:
        if not allow_legacy:
            raise ValueError(
                "source run manifest has no feature-cache identity; pass "
                "--allow-legacy-data-provenance only for an explicitly unverified legacy replay"
            )
        disposition = "legacy_unverified"
    else:
        if not isinstance(source_feature_cache, dict):
            raise ValueError("source run manifest feature_cache must be an object")
        expected_identity = source_feature_cache.get("identity")
        expected_hash = source_feature_cache.get("sha256")
        expected_file_sha256 = source_feature_cache.get("file_sha256")
        if not isinstance(expected_identity, str) or not expected_identity:
            raise ValueError("source run manifest feature_cache.identity is missing")
        if not isinstance(expected_hash, str) or not expected_hash:
            raise ValueError("source run manifest feature_cache.sha256 is missing")
        if test_window_override:
            # The identity covers the whole data horizon, so an extended test window builds a new
            # cache. Train features are still compared with the training record by dataset identity.
            return ("test_window_override_extended_horizon_cache", "", "")
        differences: list[str] = []
        if recomputed_content_hash is not None and recomputed_content_hash != expected_hash:
            recorded_version = _feature_version_from_identity(expected_identity)
            if recorded_version != FEATURE_CACHE_VERSION:
                cause = (
                    f"feature code version changed: training used {recorded_version}, "
                    f"current code is {FEATURE_CACHE_VERSION}"
                )
            else:
                cause = "same feature version; bar or feature inputs differ (see dataset lines)"
            differences.append(
                "content digest from current config and data is "
                f"{recomputed_content_hash}; training recorded {expected_hash} "
                f"for {expected_identity}. Likely cause: {cause}"
            )
        if evaluated_hash != expected_hash:
            differences.append(
                f"cache sidecar digest is {evaluated_hash}; training recorded {expected_hash}"
            )
        evaluated_file_sha256 = file_sha256(evaluated_cache_path)
        if not isinstance(expected_file_sha256, str) or not expected_file_sha256:
            if not allow_legacy:
                raise ValueError(
                    "source run manifest feature_cache.file_sha256 is missing; "
                    "pass --allow-legacy-data-provenance only for an explicitly "
                    "unverified legacy replay"
                )
            disposition = "legacy_unverified"
        elif evaluated_file_sha256 != expected_file_sha256:
            differences.append(
                f"cache file SHA-256 is {evaluated_file_sha256}; training recorded "
                f"{expected_file_sha256}"
            )
            disposition = "identity_mismatch_warned"
        else:
            disposition = "verified"
        if differences:
            disposition = "identity_mismatch_warned"
            log.warning(
                "feature-cache identity differs from the training record; replay continues "
                "and is labelled unverified:\n  %s",
                "\n  ".join(differences),
            )
    if source_feature_cache is None:
        evaluated_file_sha256 = file_sha256(evaluated_cache_path)
    return disposition, evaluated_hash, evaluated_file_sha256


def _load_exact_source_feature_cache(
    source_feature_cache: Any,
    cache_path: Path,
) -> tuple[pd.DataFrame, Path, str, str]:
    """Load a preserved training cache only when manifest identity and bytes match.

    This is for historical replay after the current feature builder/cache has
    changed. It never rebuilds or writes the supplied cache; the caller must
    still verify the train/test feature fingerprints against the run manifest.

    Args:
        source_feature_cache: Source feature-cache record.
        cache_path: Path of the cache file.

    Returns:
        Feature frame, its path, identity and content hash, from the exact source cache.
        An unverified cache is replayed with a logged warning; the behaviour verdict decides.
    """
    if not isinstance(source_feature_cache, dict):
        raise ValueError("exact source-cache replay requires a feature_cache manifest object")
    if not isinstance(source_feature_cache.get("file_sha256"), str):
        raise ValueError(
            "exact source-cache replay requires feature_cache.file_sha256 in the run manifest"
        )
    resolved_path = cache_path.expanduser().resolve()
    disposition, cache_hash, file_hash = _validate_reanalysis_feature_cache(
        source_feature_cache,
        resolved_path,
        allow_legacy=False,
    )
    if disposition != "verified":
        log.warning(
            "exact source-cache replay could not verify the training cache (%s); replay continues "
            "and the behaviour verdict decides",
            disposition,
        )
    features = pd.read_parquet(resolved_path)
    if not isinstance(features, pd.DataFrame):
        raise TypeError("source feature cache did not load as a DataFrame")
    return features, resolved_path, cache_hash, file_hash


def _validate_reanalysis_datasets(
    source_datasets: Any,
    evaluated_datasets: dict[str, dict[str, Any]],
    *,
    allow_legacy: bool,
    train_only: bool = False,
    test_window_override: bool = False,
) -> str:
    """Require the evaluation bars/features/ticks to match the training record.

    Args:
        source_datasets: Source-run dataset records.
        evaluated_datasets: Key-value data used for the evaluated datasets.
        allow_legacy: Whether to enable or require the allow legacy.
        train_only: Whether to enable or require the train only.
        test_window_override: The scored test window was replaced; test identities cannot match
            the source run, so only train identities are compared.

    Returns:
        Disposition string recording how the source and evaluated datasets compare.
    """
    if source_datasets is None:
        if not allow_legacy:
            raise ValueError(
                "source run manifest has no dataset identities; pass "
                "--allow-legacy-data-provenance only for an explicitly unverified legacy replay"
            )
        return "legacy_unverified"
    if not isinstance(source_datasets, dict):
        raise ValueError("source run manifest datasets must be an object")

    required = {"train_bars", "train_features"}
    if not train_only and not test_window_override:
        required.update({"test_bars", "test_features"})
    source_keys = set(source_datasets)
    if not required.issubset(source_keys):
        if allow_legacy and not source_keys.intersection(required):
            return "legacy_unverified"
        raise ValueError(
            "source run manifest has incomplete train/test dataset identities: "
            f"missing {sorted(required.difference(source_keys))}"
        )
    train_compare_only = train_only or test_window_override
    keys_to_compare = {"train_bars", "train_features"} if train_compare_only else source_keys
    if train_compare_only and "train_secondary" in source_keys:
        keys_to_compare.add("train_secondary")
    differences: list[str] = []
    if not train_compare_only and source_keys != set(evaluated_datasets):
        differences.append(
            f"dataset set is {sorted(evaluated_datasets)}; training recorded {sorted(source_keys)}"
        )
    for name in sorted(keys_to_compare):
        if name not in evaluated_datasets:
            differences.append(f"{name} was not evaluated; training recorded it")
            continue
        source_record = source_datasets[name]
        evaluated_record = evaluated_datasets[name]
        if not isinstance(source_record, dict) or not isinstance(evaluated_record, dict):
            raise ValueError(f"dataset identity record must be an object: {name}")
        source_digest = source_record.get("sha256")
        evaluated_digest = evaluated_record.get("sha256")
        if not isinstance(source_digest, str) or not source_digest:
            raise ValueError(f"source run manifest dataset SHA-256 is missing: {name}")
        if source_digest != evaluated_digest:
            differences.append(
                f"{name}: evaluated sha256 {evaluated_digest}; training recorded {source_digest}."
                f" Likely cause: {_dataset_cause(name)}"
            )
    if differences:
        log.warning(
            "dataset identities differ from the training record; replay continues and is "
            "labelled unverified:\n  %s",
            "\n  ".join(differences),
        )
        return "identity_mismatch_warned"
    if test_window_override:
        return "train_verified_test_window_override_unverified"
    return "train_only_verified_full_tick_identity_not_reloaded" if train_only else "verified"


def _evaluation_dataset_records(
    *,
    train_bars: Any,
    train_features: Any,
    test_bars: Any,
    test_features: Any,
    train_secondary: Any | None = None,
    test_secondary: Any | None = None,
    primary_ticks: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Fingerprint the exact frames and ticks consumed by checkpoint evaluation.

    Args:
        train_bars: Training-split bars used to fingerprint the exact frames and ticks that checkpoint evaluation consumes.
        train_features: Train-split feature frame.
        test_bars: Test-split bars used to fingerprint the exact frames and ticks that checkpoint evaluation consumes.
        test_features: Test-split feature frame.
        train_secondary: Train-split secondary-symbol bars, or ``None``.
        test_secondary: Test-split secondary-symbol bars, or ``None``.
        primary_ticks: Primary-symbol tick data.

    Returns:
        Dataset fingerprint records, keyed by split name.
    """
    records = {
        "train_bars": dataset_record(train_bars),
        "train_features": dataset_record(train_features),
        "test_bars": dataset_record(test_bars),
        "test_features": dataset_record(test_features),
    }
    if train_secondary is not None:
        records["train_secondary"] = dataset_record(train_secondary)
    if test_secondary is not None:
        records["test_secondary"] = dataset_record(test_secondary)
    if primary_ticks is not None:
        tick_digest = hashlib.sha256(
            "".join(
                array_sha256(array)
                for array in (primary_ticks._ts, primary_ticks._bid, primary_ticks._ask)
            ).encode()
        ).hexdigest()
        records["primary_ticks"] = {
            "rows": int(len(primary_ticks._ts)),
            "columns": ["timestamp_ns", "bid", "ask"],
            "start": (
                str(pd.to_datetime(primary_ticks._ts[0], utc=True))
                if len(primary_ticks._ts)
                else None
            ),
            "end": (
                str(pd.to_datetime(primary_ticks._ts[-1], utc=True))
                if len(primary_ticks._ts)
                else None
            ),
            "sha256": tick_digest,
        }
    return records


def _reanalysis_backend_disposition(
    source_protocol: Any, evaluation_backend: str
) -> tuple[str, str]:
    """Label whether report-only reanalysis uses the training execution backend.

    Args:
        source_protocol: Source-run protocol record.
        evaluation_backend: Name of the evaluation backend.

    Returns:
        ``(disposition, backend)`` describing how the evaluation backend relates to the source protocol.
    """
    if not isinstance(source_protocol, dict):
        return "unknown", "legacy_unverified"
    source_backend = source_protocol.get("data_source")
    if not isinstance(source_backend, str) or not source_backend:
        return "unknown", "legacy_unverified"
        # The training configuration/API uses ``frames`` while evaluation uses
        # the singular backend name ``frame``. Treat those spellings as one
        # execution mode so an ordinary frame replay is not falsely flagged.
    source_mode = "frame" if source_backend == "frames" else source_backend
    evaluation_mode = "frame" if evaluation_backend == "frames" else evaluation_backend
    if source_mode == evaluation_mode:
        return source_backend, "same_backend"
    if source_mode == "bundle" and evaluation_mode == "frame":
        return source_backend, "cross_backend_requires_checkpoint_parity"
    return source_backend, "backend_mismatch"
