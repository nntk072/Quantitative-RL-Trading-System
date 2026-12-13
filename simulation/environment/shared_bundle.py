"""Atomic, read-only numpy bundles shared by training environment workers."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

BUNDLE_VERSION = 8
_ARRAY_NAME = re.compile(r"^[A-Za-z0-9_]+$")
_RELEVANT_CONFIG_PATHS = (
    "env.obs_window",
    "env.strategy_actions",
    "env.trade_setup_actions",
    "env.trade_setup_candidate_timeframes",
    "env.completed_htf_history_enabled",
    "env.observation_feature_allowlist",
    "env.reachable_r_validity_mask",
    "legacy_sequence_columns",
    "strategy.raw_columns",
    "features",
    "feature_config_hash",
    "data.tz",
    "data.timestamp_clock",
    "data.primary",
    "data.secondary",
    "data.symbols",
    "data.m1_files",
    "data.tick_files",
    "data.split.train_end",
    "data.split.test_start",
)


@dataclass(frozen=True)
class BundleArrays:
    """Read-only memory maps and their JSON manifest."""

    path: Path
    arrays: Mapping[str, NDArray[Any]]
    manifest: Mapping[str, Any]

    def __getitem__(self, name: str) -> NDArray[Any]:
        """Return the read-only array stored under ``name``.

        Args:
            name: Array name.

        Returns:
            The memory-mapped array.

        Raises:
            KeyError: If no array has that name.
        """
        return self.arrays[name]


_VERIFIED_BUNDLE_CACHE_LIMIT = 2
_VERIFIED_BUNDLE_CACHE: OrderedDict[tuple[Any, ...], BundleArrays] = OrderedDict()
_VERIFIED_BUNDLE_CACHE_LOCK = RLock()


def _bundle_file_identity(path: Path) -> tuple[int, int, int, int, int]:
    """Identify a file version without relying on access time.

    Args:
        path: Bundle file whose device, inode, size, and change times are inspected.

    Returns:
        A tuple of device, inode, size, modification-time, and change-time values.
    """
    status = path.stat()
    return (
        int(status.st_dev),
        int(status.st_ino),
        int(status.st_size),
        int(status.st_mtime_ns),
        int(status.st_ctime_ns),
    )


def _lookup_path(config: Mapping[str, Any], dotted_path: str) -> tuple[bool, Any]:
    """Read a nested mapping value by dotted path, including DictConfig values.

    Args:
        config: Mapping or mapping-like config.
        dotted_path: Keys joined by ``.``.

    Returns:
        ``(found, value)``; ``(False, None)`` when any key is missing or a level is not mapping-like.
    """
    current: Any = config
    for part in dotted_path.split("."):
        if not hasattr(current, "get"):
            return False, None
        sentinel = object()
        current = current.get(part, sentinel)
        if current is sentinel:
            return False, None
    return True, current


def _relevant_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only the settings that affect the bundled environment data.

    Args:
        config: Full run configuration.

    Returns:
        Nested dict holding the paths listed in ``_RELEVANT_CONFIG_PATHS`` that exist in ``config``.
    """
    relevant: dict[str, Any] = {}
    for dotted_path in _RELEVANT_CONFIG_PATHS:
        exists, value = _lookup_path(config, dotted_path)
        if exists:
            target = relevant
            parts = dotted_path.split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
    return relevant


def _json_compatible(value: Any) -> Any:
    """Convert config containers into stable JSON primitives.

    Args:
        value: Mapping, sequence, path or scalar.

    Returns:
        Dicts with string keys, lists, and paths as strings; other values unchanged.
    """
    if hasattr(value, "items"):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def bundle_key(
    config: Mapping[str, Any],
    source_fingerprints: Mapping[str, Any],
    bundle_version: int = BUNDLE_VERSION,
    *,
    column_names: Mapping[str, Any] | None = None,
    labels: Mapping[str, Any] | None = None,
) -> str:
    """Hash config, sources, interpretation metadata and bundle format version into a key.

    Args:
        config: Run configuration; only the relevant settings are hashed.
        source_fingerprints: Content fingerprints of the source files and bars.
        bundle_version: Bundle format version.
        column_names: Ordered names that define the meaning of feature arrays.
        labels: Labels used to interpret encoded bundle values.

    Returns:
        SHA-256 hex digest of the canonical JSON payload.
    """
    payload = {
        "bundle_version": bundle_version,
        "config": _relevant_config(config),
        "sources": source_fingerprints,
        "column_names": dict(column_names or {}),
        "labels": dict(labels or {}),
    }
    canonical = json.dumps(
        _json_compatible(payload), sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_array(path: Path, array: NDArray[Any]) -> None:
    """Write one array to ``path`` as ``.npy`` without pickle support, then fsync it.

    Args:
        path: Destination file.
        array: Array to store.
    """
    with path.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Write the manifest as sorted, indented JSON and fsync it.

    Args:
        path: Destination file.
        manifest: JSON-serializable manifest; unknown types are written as strings.
    """
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, sort_keys=True, indent=2, default=str)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    """Flush directory entries to disk so a rename is durable.

    Args:
        path: Directory to fsync.
    """
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file's contents.

    Args:
        path: File whose contents to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_arrays(arrays: Mapping[str, NDArray[Any]]) -> None:
    """Reject empty bundles, unsafe array names and object-dtype arrays before creating files.

    Args:
        arrays: Arrays keyed by name.

    Raises:
        ValueError: If there are no arrays or a name is not a valid array name.
        TypeError: If a value is not a numpy array or has object dtype.
    """
    if not arrays:
        raise ValueError("a bundle must contain at least one array")
    for name, array in arrays.items():
        if not _ARRAY_NAME.fullmatch(name):
            raise ValueError(f"invalid bundle array name: {name!r}")
        if not isinstance(array, np.ndarray):
            raise TypeError(f"bundle value {name!r} must be a numpy array")
        if array.dtype.hasobject:
            raise TypeError(f"bundle array {name!r} cannot use object dtype")


def _write_bundle_directory(
    temp_path: Path,
    arrays: Mapping[str, NDArray[Any]],
    *,
    key: str,
    config: Mapping[str, Any],
    source_fingerprints: Mapping[str, Any],
    column_names: Mapping[str, Any] | None,
    labels: Mapping[str, Any] | None,
    bundle_version: int,
) -> None:
    """Write each array file and then the manifest into a temporary directory.

    The manifest is written last, after every array has been fsynced and hashed.

    Args:
        temp_path: Existing temporary directory.
        arrays: Arrays keyed by name; saved as ``<name>.npy``.
        key: Bundle key stored in the manifest.
        config: Run configuration; only the relevant settings are stored.
        source_fingerprints: Source file fingerprints.
        column_names: Ordered column names for the feature arrays.
        labels: Labels for interpreting encoded values.
        bundle_version: Bundle format version.
    """
    array_manifest: dict[str, dict[str, Any]] = {}
    for name in sorted(arrays):
        array = arrays[name]
        filename = f"{name}.npy"
        _write_array(temp_path / filename, array)
        array_manifest[name] = {
            "file": filename,
            "shape": list(array.shape),
            "dtype": array.dtype.str,
            "sha256": _sha256_file(temp_path / filename),
        }
    manifest = {
        "bundle_version": bundle_version,
        "key": key,
        "config": _json_compatible(_relevant_config(config)),
        "source_fingerprints": _json_compatible(source_fingerprints),
        "arrays": array_manifest,
        "column_names": _json_compatible(dict(column_names or {})),
        "labels": _json_compatible(dict(labels or {})),
    }
    _write_manifest(temp_path / "manifest.json", manifest)
    _fsync_directory(temp_path)


def build_bundle(
    cache_dir: Path | str,
    *,
    arrays: Mapping[str, NDArray[Any]],
    config: Mapping[str, Any],
    source_fingerprints: Mapping[str, Any],
    column_names: Mapping[str, Any] | None = None,
    labels: Mapping[str, Any] | None = None,
    bundle_version: int = BUNDLE_VERSION,
    reuse_only: bool = False,
) -> Path:
    """Build or reuse a content-keyed bundle under ``cache_dir/shared_env``.

    Builders for the same key serialize with ``flock``. The manifest is the final file written
    in a private temporary directory, which is renamed into place atomically only after every
    file has reached disk. An existing bundle is verified against the key, metadata and the
    supplied arrays; ``reuse_only`` requires an existing bundle and never writes or repairs it.

    Args:
        cache_dir: Cache directory.
        arrays: Arrays keyed by name.
        config: Run configuration; only the relevant settings enter the key.
        source_fingerprints: Source file fingerprints.
        column_names: Ordered column names for the feature arrays.
        labels: Labels for interpreting encoded values.
        bundle_version: Bundle format version.
        reuse_only: Require an existing, valid bundle.

    Returns:
        Path of the bundle directory, named by its key.

    Raises:
        FileNotFoundError: If ``reuse_only`` is set and the bundle does not exist.
        ValueError: If an existing bundle's key, metadata or array content disagrees with the
            inputs, or the arrays are invalid.
        TypeError: If an array is not a numpy array or has object dtype.
    """
    _validate_arrays(arrays)
    key = bundle_key(
        config,
        source_fingerprints,
        bundle_version,
        column_names=column_names,
        labels=labels,
    )
    root = Path(cache_dir) / "shared_env"
    root.mkdir(parents=True, exist_ok=True)
    bundle_path = root / key
    if reuse_only and not bundle_path.is_dir():
        raise FileNotFoundError(f"required reusable bundle does not exist: {bundle_path}")
    lock_path = root / f"{key}.lock"
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if bundle_path.exists():
            loaded = load_bundle(bundle_path)
            if reuse_only:
                if (
                    loaded.manifest.get("key") != key
                    or loaded.manifest.get("bundle_version") != bundle_version
                ):
                    raise ValueError(f"cached bundle key does not match its path: {bundle_path}")
                expected_config = _json_compatible(_relevant_config(config))
                expected_sources = _json_compatible(source_fingerprints)
                expected_columns = _json_compatible(dict(column_names or {}))
                expected_labels = _json_compatible(dict(labels or {}))
                if loaded.manifest.get("config") != expected_config:
                    raise ValueError(
                        f"cached bundle config differs from current inputs: {bundle_path}"
                    )
                if loaded.manifest.get("source_fingerprints") != expected_sources:
                    raise ValueError(
                        f"cached bundle source identity differs from current inputs: {bundle_path}"
                    )
                if loaded.manifest.get("column_names") != expected_columns:
                    raise ValueError(
                        f"cached bundle column names differ from current inputs: {bundle_path}"
                    )
                if loaded.manifest.get("labels") != expected_labels:
                    raise ValueError(
                        f"cached bundle labels differ from current inputs: {bundle_path}"
                    )
                if set(loaded.arrays) != set(arrays):
                    raise ValueError(
                        f"cached bundle array names differ from current inputs: {bundle_path}"
                    )
                for name, expected in arrays.items():
                    actual = loaded.arrays[name]
                    if actual.shape != expected.shape or actual.dtype != expected.dtype:
                        raise ValueError(
                            f"cached bundle array metadata differs for {name}: {bundle_path}"
                        )
                    equal = (
                        np.array_equal(actual, expected, equal_nan=True)
                        if actual.dtype.kind in "fc"
                        else np.array_equal(actual, expected)
                    )
                    if not equal:
                        raise ValueError(f"cached bundle array differs for {name}: {bundle_path}")
            return bundle_path
        if reuse_only:
            raise FileNotFoundError(f"required reusable bundle does not exist: {bundle_path}")
        temp_path = Path(tempfile.mkdtemp(prefix=f"{key}.tmp-", dir=root))
        try:
            _write_bundle_directory(
                temp_path,
                arrays,
                key=key,
                config=config,
                source_fingerprints=source_fingerprints,
                column_names=column_names,
                labels=labels,
                bundle_version=bundle_version,
            )
            os.replace(temp_path, bundle_path)
            _fsync_directory(root)
        finally:
            if temp_path.exists():
                shutil.rmtree(temp_path)
    return bundle_path


def load_bundle(path: Path | str) -> BundleArrays:
    """Load each bundle array as a read-only memory map and validate its identity.

    Args:
        path: Bundle directory containing ``manifest.json``.

    Returns:
        Bundle arrays and manifest.

    Raises:
        ValueError: If the manifest key does not match the recomputed key or directory name,
            the manifest has no arrays, a file name is invalid, a content digest, shape or dtype
            disagrees with the manifest, an array is writable, or the bundle changes while loading.
    """
    bundle_path = Path(path)
    manifest_path = bundle_path / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_key = manifest.get("key")
    bundle_version = manifest.get("bundle_version")
    expected_key = bundle_key(
        manifest.get("config", {}),
        manifest.get("source_fingerprints", {}),
        bundle_version,
        column_names=manifest.get("column_names", {}),
        labels=manifest.get("labels", {}),
    )
    if manifest_key != expected_key or bundle_path.name != manifest_key:
        raise ValueError(f"bundle identity digest mismatch: {bundle_path}")
    arrays: dict[str, NDArray[Any]] = {}
    entries = manifest.get("arrays")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"bundle has no array entries: {bundle_path}")
    array_paths: dict[str, tuple[str, Path, tuple[int, int, int, int, int]]] = {}
    for name, metadata in entries.items():
        filename = metadata.get("file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"invalid array filename for {name!r}")
        array_path = bundle_path / filename
        array_paths[name] = (filename, array_path, _bundle_file_identity(array_path))
    resolved_path = bundle_path.resolve()
    manifest_identity = hashlib.sha256(manifest_bytes).hexdigest()
    file_identity = tuple(
        (
            name,
            filename,
            *status,
        )
        for name, (filename, _array_path, status) in array_paths.items()
    )
    cache_key = (resolved_path, manifest_identity, file_identity)
    with _VERIFIED_BUNDLE_CACHE_LOCK:
        cached = _VERIFIED_BUNDLE_CACHE.get(cache_key)
        if cached is not None:
            if manifest_path.read_bytes() != manifest_bytes or any(
                _bundle_file_identity(array_path) != status
                for _name, (_filename, array_path, status) in array_paths.items()
            ):
                raise ValueError(f"bundle changed while loading: {bundle_path}")
            _VERIFIED_BUNDLE_CACHE.move_to_end(cache_key)
            return cached

    for name, metadata in entries.items():
        _filename, array_path, _status = array_paths[name]
        expected_sha256 = metadata.get("sha256")
        if not isinstance(expected_sha256, str) or _sha256_file(array_path) != expected_sha256:
            raise ValueError(f"bundle array content digest mismatch for {name!r}")
        array = np.load(array_path, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != metadata.get("shape") or array.dtype.str != metadata.get("dtype"):
            raise ValueError(f"array metadata mismatch for {name!r}")
        if array.flags.writeable:
            raise ValueError(f"bundle array {name!r} is not read-only")
        arrays[name] = array
    if manifest_path.read_bytes() != manifest_bytes or any(
        _bundle_file_identity(array_path) != status
        for _name, (_filename, array_path, status) in array_paths.items()
    ):
        raise ValueError(f"bundle changed while loading: {bundle_path}")
    loaded = BundleArrays(
        path=bundle_path,
        arrays=MappingProxyType(arrays),
        manifest=MappingProxyType(manifest),
    )
    with _VERIFIED_BUNDLE_CACHE_LOCK:
        for existing_key in tuple(_VERIFIED_BUNDLE_CACHE):
            if existing_key[0] == resolved_path and existing_key != cache_key:
                del _VERIFIED_BUNDLE_CACHE[existing_key]
        _VERIFIED_BUNDLE_CACHE[cache_key] = loaded
        while len(_VERIFIED_BUNDLE_CACHE) > _VERIFIED_BUNDLE_CACHE_LIMIT:
            _VERIFIED_BUNDLE_CACHE.popitem(last=False)
    return loaded
