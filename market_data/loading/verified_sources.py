"""Verify the complete configured non-futures input set before loading market data."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from artifacts.identity import file_sha256


def configured_source_paths(cfg: Any, root: Path) -> set[Path]:
    """Return every bar and enabled tick source the configured pipeline may read.

    Args:
        cfg: Resolved configuration used by the caller.
        root: Repository root containing the registered artifacts.

    Returns:
        Set of configured bar and enabled tick paths.
    """
    root = root.resolve()
    if str(cfg.data.get("asset_class", "non_futures")) != "non_futures":
        raise ValueError("verified source manifests currently require non-futures data")
    sets = cfg.data.get("datasets")
    specs = list(sets.values()) if sets else [cfg.data]
    paths: set[Path] = set()
    for spec in specs:
        directory = Path(str(spec.raw_dir))
        native = spec.get("timeframe_files", {})
        for symbol in cfg.data.symbols:
            m1 = native.get("M1", {}).get(symbol) or spec.m1_files[symbol]
            paths.add((root / directory / str(m1)).resolve())
            for timeframe in cfg.data.timeframes:
                filename = native.get(str(timeframe), {}).get(symbol)
                if filename:
                    paths.add((root / directory / str(filename)).resolve())
            if bool(cfg.costs.get("use_tick_execution", True)):
                filename = spec.get("tick_files", {}).get(symbol)
                if filename:
                    paths.add((root / directory / str(filename)).resolve())
    schedule = cfg.data.get("session_schedule_file")
    if not schedule:
        raise ValueError("verified inputs require a session schedule")
    paths.add((root / str(schedule)).resolve())
    if not paths or any(not path.is_relative_to(root) for path in paths):
        raise ValueError("configured input sources must be inside the repository")
    return paths


def verify_configured_sources(
    cfg: Any, root: Path, manifest_path: Path, expected_sha256: str
) -> None:
    """Check the pinned manifest and exact source bytes before cache or data access.

    Args:
        cfg: Resolved configuration used by the caller.
        root: Repository root containing the registered artifacts.
        manifest_path: Path to the pinned source manifest.
        expected_sha256: Expected SHA-256 digest of the input artifact.
    """
    root = root.resolve()
    path = (root / manifest_path).resolve(strict=True)
    if not path.is_relative_to(root) or file_sha256(path) != expected_sha256:
        raise ValueError("input manifest identity differs")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != "market-inputs-v1":
        raise ValueError("unsupported market input manifest")
    files = document.get("files")
    if not isinstance(files, dict):
        raise ValueError("market input manifest lacks files")
    sources = configured_source_paths(cfg, root)
    expected = {source.relative_to(root).as_posix() for source in sources}
    if set(files) != expected:
        raise ValueError("market input manifest does not match configured sources")
    for source in sorted(sources):
        name = source.relative_to(root).as_posix()
        if not source.is_file() or file_sha256(source) != files[name]:
            raise ValueError(f"market input source differs: {name}")
    if file_sha256(path) != expected_sha256:
        raise ValueError("input manifest changed during verification")


@contextmanager
def verified_sources(
    cfg: Any, root: Path, manifest_path: str | None, expected_sha256: str | None
) -> Iterator[None]:
    """Verify inputs on both sides of loading when a pinned manifest is requested.

    Args:
        cfg: Resolved configuration used by the caller.
        root: Repository root containing the registered artifacts.
        manifest_path: Optional path to the pinned source manifest.
        expected_sha256: Expected manifest digest when verification is requested.

    Yields:
        Control to the caller after initial source verification.
    """
    if bool(manifest_path) != bool(expected_sha256):
        raise ValueError("input manifest path and SHA-256 must be supplied together")
    if manifest_path is None or expected_sha256 is None:
        yield
        return
    verify_configured_sources(cfg, root, Path(manifest_path), expected_sha256)
    yield
    verify_configured_sources(cfg, root, Path(manifest_path), expected_sha256)
