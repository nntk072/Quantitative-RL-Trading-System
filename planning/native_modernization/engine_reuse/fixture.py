"""Deterministic bar fixture for the engine-reuse trial.

The fixture is a small CSV of M1 bars in UTC. :func:`load_bar_tape` validates
it before any engine sees it: strictly increasing UTC timestamps, finite prices,
positive prices, and OHLC bounds. The optional sha256 check fails closed when the
file differs from the digest recorded in the manifest.
"""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

NS_PER_MINUTE = 60_000_000_000
NS_PER_DAY = 86_400_000_000_000
CSV_HEADER = ("timestamp_utc", "open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class BarTape:
    """Validated bar arrays, one entry per bar.

    Attributes:
        ts_ns: Bar open timestamps in UTC nanoseconds, strictly increasing.
        open: Open prices.
        high: High prices.
        low: Low prices.
        close: Close prices. Used as the bid price in the quote convention.
        day: UTC calendar day index (``ts_ns // NS_PER_DAY``) for the session rule.
        sha256: Digest of the source file bytes.
    """

    ts_ns: np.ndarray[Any, Any]
    open: np.ndarray[Any, Any]
    high: np.ndarray[Any, Any]
    low: np.ndarray[Any, Any]
    close: np.ndarray[Any, Any]
    day: np.ndarray[Any, Any]
    sha256: str

    def __len__(self) -> int:
        """Return the number of bars."""
        return int(self.ts_ns.shape[0])


def _parse_utc(text: str) -> int:
    """Parse an ISO-8601 UTC timestamp ending in ``Z`` to nanoseconds.

    Args:
        text: Timestamp string such as ``2025-01-06T13:30:00Z``.

    Returns:
        Nanoseconds since the Unix epoch.

    Raises:
        ValueError: If the string is not a UTC timestamp.
    """
    if not text.endswith("Z"):
        raise ValueError(f"timestamp must be UTC with a trailing Z: {text!r}")
    parsed = datetime.fromisoformat(text[:-1]).replace(tzinfo=UTC)
    return int(parsed.timestamp()) * 1_000_000_000


def _format_utc(ts_ns: int) -> str:
    """Format nanoseconds since the epoch as a UTC ISO-8601 string.

    Args:
        ts_ns: Nanoseconds since the Unix epoch, on a whole-second grid.

    Returns:
        Timestamp ending in ``Z``.
    """
    return datetime.fromtimestamp(ts_ns // 1_000_000_000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_bar_tape(path: Path, expected_sha256: str | None = None) -> BarTape:
    """Read and validate a bar CSV.

    Args:
        path: CSV file with the header in :data:`CSV_HEADER`.
        expected_sha256: Optional digest the file must match.

    Returns:
        Validated tape.

    Raises:
        ValueError: On a digest mismatch, bad header, non-UTC timestamp, unordered
            or duplicate timestamps, non-finite or non-positive prices, or OHLC
            bounds violated.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"fixture digest mismatch: expected {expected_sha256}, got {digest}")
    rows = list(csv.reader(raw.decode("utf-8").splitlines()))
    if not rows or tuple(rows[0]) != CSV_HEADER:
        raise ValueError(f"unexpected CSV header in {path}")
    body = rows[1:]
    if not body:
        raise ValueError("fixture has no bars")
    ts: list[int] = []
    cols: dict[str, list[float]] = {k: [] for k in ("open", "high", "low", "close")}
    for line_no, row in enumerate(body, start=2):
        if len(row) != len(CSV_HEADER):
            raise ValueError(f"line {line_no}: expected {len(CSV_HEADER)} fields")
        ts.append(_parse_utc(row[0]))
        values = {name: float(row[i]) for i, name in enumerate(CSV_HEADER) if name in cols}
        for name, value in values.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"line {line_no}: {name} must be finite and positive")
            cols[name].append(value)
        o, h, lo, c = values["open"], values["high"], values["low"], values["close"]
        if not (lo <= min(o, c) and h >= max(o, c) and lo <= h):
            raise ValueError(f"line {line_no}: OHLC bounds violated")
    ts_arr = np.asarray(ts, dtype=np.int64)
    if np.any(np.diff(ts_arr) <= 0):
        raise ValueError("timestamps must be strictly increasing and unique")
    return BarTape(
        ts_ns=ts_arr,
        open=np.asarray(cols["open"], dtype=np.float64),
        high=np.asarray(cols["high"], dtype=np.float64),
        low=np.asarray(cols["low"], dtype=np.float64),
        close=np.asarray(cols["close"], dtype=np.float64),
        day=ts_arr // NS_PER_DAY,
        sha256=digest,
    )


def generate_bar_csv(path: Path, n_bars: int, seed: int) -> str:
    """Write a deterministic M1 random-walk fixture and return its digest.

    OHLC is constructed so the bounds hold by design. Prices sit on a 0.01 grid.

    Args:
        path: Destination CSV.
        n_bars: Number of one-minute bars.
        seed: NumPy PCG64 seed.

    Returns:
        sha256 of the written file.
    """
    rng = np.random.default_rng(seed)
    start_ns = _parse_utc("2025-01-06T13:30:00Z")
    close_prev = 20000.0
    lines = [",".join(CSV_HEADER)]
    for i in range(n_bars):
        open_ = close_prev
        close = round(open_ + float(rng.normal(0.0, 3.0)), 2)
        high = round(max(open_, close) + float(rng.uniform(0.1, 1.5)), 2)
        low = round(min(open_, close) - float(rng.uniform(0.1, 1.5)), 2)
        volume = int(rng.integers(10, 100))
        ts = start_ns + i * NS_PER_MINUTE
        lines.append(f"{_format_utc(ts)},{open_:.2f},{high:.2f},{low:.2f},{close:.2f},{volume}")
        close_prev = close
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "CSV_HEADER",
    "NS_PER_DAY",
    "NS_PER_MINUTE",
    "BarTape",
    "generate_bar_csv",
    "load_bar_tape",
]
