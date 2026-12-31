"""Free market data feed (local MT5 CSV, yfinance, or deterministic demo) with causal overlays."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any, cast

import numpy as np
import pandas as pd
import yaml

from artifacts.invariants import InvariantViolationError, require, require_present
from market_data.catalog import scan_data_catalog
from market_data.loading.bars import load_bars

from .instruments import paper_instrument_terms, supports_paper_instrument

# yfinance keeps shared download state across calls, including concurrent HTTP requests.
_YAHOO_DOWNLOAD_LOCK = RLock()


def _download_yahoo(tickers: str | list[str], **options: Any) -> pd.DataFrame | None:
    """Serialize Yahoo downloads across chart and watchlist requests.

    Args:
        tickers: Yahoo symbol or symbols to request.
        **options: Provider download options.

    Returns:
        The provider frame, or None when no frame was returned.
    """
    import yfinance as yf

    with _YAHOO_DOWNLOAD_LOCK:
        return cast(pd.DataFrame | None, yf.download(tickers, **options))


_YF_INTERVAL_MAP = {
    "M1": ("1m", "5d"),
    "M5": ("5m", "30d"),
    "M15": ("15m", "60d"),
    "M30": ("30m", "60d"),
    "H1": ("1h", "90d"),
    "D1": ("1d", "2y"),
    "W1": ("1wk", "5y"),
    "MN1": ("1mo", "10y"),
}
_BINANCE_INTERVAL_MAP = {
    "S1": "1s",
    "M1": "1m",
    "M3": "3m",
    "M5": "5m",
    "M15": "15m",
    "M30": "30m",
    "H1": "1h",
    "H2": "2h",
    "H4": "4h",
    "D1": "1d",
    "W1": "1w",
    "MN1": "1M",
}
_TIMEFRAME_SECONDS: dict[str, int] = {
    "S1": 1,
    "S5": 5,
    "S15": 15,
    "S30": 30,
    "M1": 60,
    "M3": 180,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H2": 7200,
    "H4": 14400,
    "D1": 86400,
    "W1": 604800,
    "MN1": 2592000,
    "Y1": 31536000,
}
_CURATED_SYMBOLS: tuple[dict[str, Any], ...] = (
    {
        "ticker": "US100.cash",
        "name": "Nasdaq 100 (Demo / Offline)",
        "exchange": "QRL",
        "market": "index",
        "source": "demo",
        "price_precision": 2,
    },
    {
        "ticker": "^NDX",
        "name": "Nasdaq-100 index · US100 reference (Yahoo)",
        "exchange": "NASDAQ",
        "market": "index",
        "source": "yfinance",
        "price_precision": 2,
    },
    {
        "ticker": "NQ=F",
        "name": "E-mini Nasdaq-100 Futures (Yahoo)",
        "exchange": "CME",
        "market": "futures",
        "source": "yfinance",
        "price_precision": 2,
    },
    {
        "ticker": "ES=F",
        "name": "E-mini S&P 500 Futures (Yahoo)",
        "exchange": "CME",
        "market": "futures",
        "source": "yfinance",
        "price_precision": 2,
    },
    {
        "ticker": "^GSPC",
        "name": "S&P 500 index · US500 reference (Yahoo)",
        "exchange": "SP",
        "market": "index",
        "source": "yfinance",
        "price_precision": 2,
    },
    {
        "ticker": "BTCUSDT",
        "name": "Bitcoin / USDT (Binance 24/7 Live)",
        "exchange": "BINANCE",
        "market": "crypto",
        "source": "binance",
        "price_precision": 2,
    },
    {
        "ticker": "ETHUSDT",
        "name": "Ethereum / USDT (Binance 24/7 Live)",
        "exchange": "BINANCE",
        "market": "crypto",
        "source": "binance",
        "price_precision": 2,
    },
    {
        "ticker": "SOLUSDT",
        "name": "Solana / USDT (Binance 24/7 Live)",
        "exchange": "BINANCE",
        "market": "crypto",
        "source": "binance",
        "price_precision": 2,
    },
    {
        "ticker": "GC=F",
        "name": "Gold Futures (Yahoo Free)",
        "exchange": "COMEX",
        "market": "futures",
        "source": "yfinance",
        "price_precision": 2,
    },
    {
        "ticker": "EURUSD=X",
        "name": "EUR / USD FX (Yahoo Free)",
        "exchange": "FX",
        "market": "forex",
        "source": "yfinance",
        "price_precision": 5,
    },
    {
        "ticker": "NVDA",
        "name": "NVIDIA Corp (Yahoo Free)",
        "exchange": "NASDAQ",
        "market": "stocks",
        "source": "yfinance",
        "price_precision": 2,
    },
    {
        "ticker": "AAPL",
        "name": "Apple Inc (Yahoo Free)",
        "exchange": "NASDAQ",
        "market": "stocks",
        "source": "yfinance",
        "price_precision": 2,
    },
)

_PRICE_UNITS = {
    ("demo", "US100.cash"): "index points",
    ("yfinance", "^NDX"): "index points",
    ("yfinance", "^GSPC"): "index points",
    ("yfinance", "NQ=F"): "index points",
    ("yfinance", "ES=F"): "index points",
    ("yfinance", "GC=F"): "USD per troy ounce",
    ("yfinance", "EURUSD=X"): "USD per EUR",
    ("yfinance", "NVDA"): "USD per share",
    ("yfinance", "AAPL"): "USD per share",
    ("binance", "BTCUSDT"): "USDT per BTC",
    ("binance", "ETHUSDT"): "USDT per ETH",
    ("binance", "SOLUSDT"): "USDT per SOL",
}


def yahoo_symbol_candidate(symbol: str) -> dict[str, Any] | None:
    """Describe a syntactically valid Yahoo ticker for a provider lookup.

    Args:
        symbol: Instrument identifier in the source provider.

    Returns:
        Whether the symbol is a valid Yahoo query candidate.
    """
    ticker = symbol.strip().upper()
    if not re.fullmatch(r"\^?[A-Z][A-Z0-9.\-]{0,11}(?:=[FX])?", ticker):
        return None
    return {
        "ticker": ticker,
        "name": ticker,
        "exchange": "Yahoo",
        "market": "stocks",
        "source": "yfinance",
        "price_precision": 2,
    }


def search_studio_symbols(repo_root: Path, query: str = "") -> list[dict[str, Any]]:
    """Search curated free market symbols and local datasets under ``data/``.

    Args:
        repo_root: Resolved repository root directory.
        query: Optional case-insensitive substring filter.

    Returns:
        Matching symbol descriptor dictionaries suitable for chart symbol search.
    """
    q = query.strip().lower()
    aliases = {
        "us100": "^ndx",
        "us100.cash": "^ndx",
        "nasdaq": "^ndx",
        "us500": "^gspc",
        "us500.cash": "^gspc",
        "nq": "nq=f",
        "es": "es=f",
        "gc": "gc=f",
        "btc": "btcusdt",
        "bitcoin": "btcusdt",
        "euro": "eurusd=x",
        "eurusd": "eurusd=x",
        "nvidia": "nvda",
        "apple": "aapl",
    }
    if q in aliases:
        target = aliases[q]
        return [dict(s) for s in _CURATED_SYMBOLS if str(s["ticker"]).lower() == target]
    items: list[dict[str, Any]] = [dict(s) for s in _CURATED_SYMBOLS]
    try:
        for entry in scan_data_catalog(repo_root, data_dir="data"):
            if entry.kind != "bars" or "news" in entry.path.lower():
                continue
            items.append(
                {
                    "ticker": entry.symbol,
                    "name": f"Local File: {entry.path}",
                    "exchange": "LOCAL",
                    "market": "local",
                    "source": "local_csv",
                    "file_path": entry.path,
                    "price_precision": 2,
                }
            )
    except Exception:
        pass
    if not q:
        return items
    matches = [
        item
        for item in items
        if q in str(item["ticker"]).lower()
        or q in str(item["name"]).lower()
        or q in str(item["exchange"]).lower()
    ]
    candidate = yahoo_symbol_candidate(query) if not matches else None
    return matches or ([candidate] if candidate else [])


def _resample_candles(
    candles: list[dict[str, Any]], bucket_sec: int, *, complete_seconds_only: bool = False
) -> list[dict[str, Any]]:
    """Aggregate lower-timeframe candles into strictly causal ``bucket_sec`` bars.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        bucket_sec: Target bucket width in positive seconds.
        complete_seconds_only: Require every constituent one-second bar in a bucket.

    Returns:
        Resampled candle dictionaries ordered chronologically.
    """
    require(bucket_sec >= 1, "bucket_sec must be >= 1")
    if not candles:
        return []
    buckets: dict[int, dict[str, Any]] = {}
    seconds: dict[int, list[int]] = {}
    for bar in candles:
        ts = int(bar["time"])
        b_start = (ts // bucket_sec) * bucket_sec
        if complete_seconds_only:
            seconds.setdefault(b_start, []).append(ts)
        existing = buckets.get(b_start)
        if existing is None:
            dt = datetime.fromtimestamp(b_start, tz=UTC)
            fmt = "%Y-%m-%d %H:%M:%S" if bucket_sec < 60 else "%Y-%m-%d %H:%M"
            buckets[b_start] = {
                "time": b_start,
                "label": dt.strftime(fmt),
                "open": float(bar["open"]),
                "high": float(bar["high"]),
                "low": float(bar["low"]),
                "close": float(bar["close"]),
                "volume": float(bar.get("volume", 0.0)),
            }
        else:
            existing["high"] = max(existing["high"], float(bar["high"]))
            existing["low"] = min(existing["low"], float(bar["low"]))
            existing["close"] = float(bar["close"])
            existing["volume"] += float(bar.get("volume", 0.0))
    out: list[dict[str, Any]] = []
    for key in sorted(buckets):
        if complete_seconds_only and seconds[key] != list(range(key, key + bucket_sec)):
            continue
        item = buckets[key]
        out.append(
            {
                "time": item["time"],
                "label": item["label"],
                "open": item["open"],
                "high": item["high"],
                "low": item["low"],
                "close": item["close"],
                "volume": item["volume"],
                **({"close_time": key + bucket_sec} if complete_seconds_only else {}),
            }
        )
    return out


@lru_cache(maxsize=32)
def _binance_tick_size(symbol: str, _minute: int) -> float | None:
    """Read the public spot price filter, caching failures for one minute.

    Args:
        symbol: Instrument identifier in the source provider.
        _minute: Minute bucket used to refresh the cached provider response.

    Returns:
        Published price increment, or None when unavailable.
    """
    query = urllib.parse.urlencode({"symbol": symbol})
    try:
        with urllib.request.urlopen(
            f"https://api.binance.com/api/v3/exchangeInfo?{query}", timeout=3
        ) as response:
            data = json.loads(response.read().decode("utf-8"))
        for item in data.get("symbols", []):
            if item.get("symbol") != symbol:
                continue
            for rule in item.get("filters", []):
                if rule.get("filterType") == "PRICE_FILTER":
                    tick = float(rule["tickSize"])
                    return tick if math.isfinite(tick) and tick > 0 else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return None


def get_binance_tick_size(symbol: str) -> float | None:
    """Return the spot tick size when Binance supplies a matching price filter.

    Args:
        symbol: Binance spot pair identifier.

    Returns:
        Price increment, or None when metadata is unavailable.
    """
    clean = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{2,24}", clean):
        return None
    return _binance_tick_size(clean, int(time.time() // 60))


def _load_binance_klines(
    symbol: str, timeframe: str, limit: int, end_ms: int | None = None
) -> list[dict[str, Any]]:
    """Fetch public OHLCV klines from Binance REST API (no API key required).

    Supports sub-minute timeframes: ``S1`` fetches native ``1s`` bars while
    ``S5``, ``S15``, and ``S30`` resample ``1s`` klines causally.

    Args:
        symbol: Binance spot pair (for example ``BTCUSDT``).
        timeframe: Studio timeframe key (for example ``S1``, ``S5``, ``M15``, or ``H1``).
        limit: Number of candles requested (clamped to ``[20, 1000]``).
        end_ms: Optional exclusive UTC end timestamp in milliseconds.

    Returns:
        Chronologically ordered candle dictionaries.

    Raises:
        InvariantViolationError: If the response is empty or cannot be parsed.
    """
    tf = timeframe.upper()
    resample_sec = _TIMEFRAME_SECONDS.get(tf) if tf in {"S5", "S15", "S30"} else None
    interval = "1s" if resample_sec is not None else _BINANCE_INTERVAL_MAP.get(tf, "15m")
    raw_count = int(limit) * resample_sec if resample_sec is not None else int(limit)
    clean_sym = symbol.strip().upper().replace("/", "").replace("-", "")
    remaining = max(20, min(raw_count, 8000))
    cursor = end_ms
    raw: list[Any] = []
    while remaining > 0:
        count = min(remaining, 1000)
        query: dict[str, str | int] = {"symbol": clean_sym, "interval": interval, "limit": count}
        if cursor is not None:
            query["endTime"] = cursor - 1
        url = f"https://api.binance.com/api/v3/klines?{urllib.parse.urlencode(query)}"
        try:
            with urllib.request.urlopen(url, timeout=6) as resp:
                page = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise InvariantViolationError(f"binance fetch failed for {clean_sym}: {exc}") from exc
        require(isinstance(page, list), "binance returned invalid klines")
        if not page:
            break
        oldest = int(page[0][0])
        require(cursor is None or oldest < cursor, "binance history cursor did not advance")
        raw = page + raw
        remaining -= len(page)
        cursor = oldest
        if len(page) < count:
            break
    require(bool(raw), "binance returned no klines")
    fmt = "%Y-%m-%d %H:%M:%S" if interval == "1s" else "%Y-%m-%d %H:%M"
    candles: list[dict[str, Any]] = []
    for row in raw:
        ts_sec = int(row[0]) // 1000
        dt = datetime.fromtimestamp(ts_sec, tz=UTC)
        candles.append(
            {
                "time": ts_sec,
                "close_time": (int(row[6]) + 1) // 1000,
                "label": dt.strftime(fmt),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
            }
        )
    if resample_sec is not None:
        candles = _resample_candles(candles, resample_sec, complete_seconds_only=True)[
            -max(20, min(int(limit), 1000)) :
        ]
        require(bool(candles), "binance returned no complete candles")
    return candles


@lru_cache(maxsize=64)
def _binance_depth_snapshot(symbol: str, bucket: int) -> dict[str, Any]:
    """Fetch a bounded public spot order book once per short cache window.

    Args:
        symbol: Instrument identifier in the source provider.
        bucket: Time bucket used to refresh the cached provider response.

    Returns:
        Order book levels and source metadata for the time bucket.
    """
    del bucket
    require(supports_paper_instrument("binance", symbol), "unsupported Binance depth symbol")
    query = urllib.parse.urlencode({"symbol": symbol, "limit": 20})
    try:
        with urllib.request.urlopen(
            f"https://api.binance.com/api/v3/depth?{query}", timeout=6
        ) as response:
            data = json.loads(response.read(65536))
    except Exception as exc:
        raise InvariantViolationError("Binance depth is unavailable") from exc
    require(isinstance(data, dict), "Binance depth is unavailable")
    result: dict[str, Any] = {"source": "binance", "symbol": symbol, "as_of": int(time.time())}
    for side in ("asks", "bids"):
        levels = []
        for row in data.get(side, [])[:20]:
            try:
                price, size = float(row[0]), float(row[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(price) and math.isfinite(size) and price > 0 and size > 0:
                levels.append({"price": price, "size": size})
        require(bool(levels), "Binance depth is unavailable")
        result[side] = sorted(levels, key=lambda level: level["price"], reverse=True)
    result["mid_price"] = (result["asks"][-1]["price"] + result["bids"][0]["price"]) / 2
    return result


def binance_depth_snapshot(symbol: str) -> dict[str, Any]:
    """Return public spot depth for an explicitly supported Binance pair.

    Args:
        symbol: Instrument identifier in the source provider.

    Returns:
        Current Binance order book levels and source metadata.
    """
    return _binance_depth_snapshot(symbol.strip().upper(), int(time.time() // 5))


def _compute_ema(closes: list[float], period: int) -> list[float | None]:
    """Compute a strictly causal exponential moving average over closing prices.

    Args:
        closes: Chronologically ordered closing prices.
        period: Positive smoothing window length.

    Returns:
        List matching ``closes`` length (``None`` during initial seed bar).
    """
    if not closes:
        return []
    alpha = 2.0 / (period + 1.0)
    out: list[float | None] = []
    ema = closes[0]
    for idx, price in enumerate(closes):
        ema = price if idx == 0 else alpha * price + (1.0 - alpha) * ema
        out.append(ema)
    return out


def _compute_atr(candles: list[dict[str, Any]], period: int = 14) -> list[float | None]:
    """Compute a strictly causal Average True Range series.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        period: Positive Wilder smoothing period.

    Returns:
        ATR values aligned with ``candles``.
    """
    if not candles:
        return []
    out: list[float | None] = []
    prev_close = float(candles[0]["close"])
    atr = 0.0
    for idx, bar in enumerate(candles):
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        atr = tr if idx == 0 else (atr * (period - 1) + tr) / period
        prev_close = close
        out.append(atr)
    return out


def _compute_bollinger(
    closes: list[float], period: int = 20, num_std: float = 2.0
) -> tuple[list[float | None], list[float | None]]:
    """Compute strictly causal Bollinger upper and lower bands.

    Args:
        closes: Chronologically ordered closing prices.
        period: Rolling window length.
        num_std: Standard deviation multiplier.

    Returns:
        Tuple of ``(upper_band, lower_band)`` lists aligned with ``closes``.
    """
    upper: list[float | None] = []
    lower: list[float | None] = []
    for idx in range(len(closes)):
        start = max(0, idx - period + 1)
        window = closes[start : idx + 1]
        mean = sum(window) / len(window)
        if len(window) < 2:
            upper.append(mean)
            lower.append(mean)
            continue
        var = sum((x - mean) ** 2 for x in window) / len(window)
        std = math.sqrt(var)
        upper.append(mean + num_std * std)
        lower.append(mean - num_std * std)
    return upper, lower


def _detect_causal_swings(candles: list[dict[str, Any]], lookback: int = 2) -> list[dict[str, Any]]:
    """Detect confirmed swing-high and swing-low pivots strictly causally.

    A pivot at index ``p = i - lookback`` is emitted only once bar ``i`` has closed,
    matching zero-lookahead structure detection.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        lookback: Bars required on each side to confirm a pivot.

    Returns:
        List of pivot dicts with ``idx``, ``confirmed_idx``, ``price``, and ``kind``.
    """
    pivots: list[dict[str, Any]] = []
    for i in range(lookback * 2, len(candles)):
        p = i - lookback
        center_high = float(candles[p]["high"])
        center_low = float(candles[p]["low"])
        neighbors = candles[p - lookback : i + 1]
        if all(center_high >= float(b["high"]) for b in neighbors):
            pivots.append(
                {
                    "idx": p,
                    "confirmed_idx": i,
                    "price": center_high,
                    "kind": "high",
                }
            )
        if all(center_low <= float(b["low"]) for b in neighbors):
            pivots.append(
                {
                    "idx": p,
                    "confirmed_idx": i,
                    "price": center_low,
                    "kind": "low",
                }
            )
    return pivots[-80:]


def _detect_causal_fvgs(candles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect three-candle Fair Value Gaps (FVGs) using only completed bars ``<= i``.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.

    Returns:
        List of FVG zone dicts with ``start_idx``, ``end_idx``, ``low``, ``high``, and ``kind``.
    """
    zones: list[dict[str, Any]] = []
    for idx in range(2, len(candles)):
        first = candles[idx - 2]
        third = candles[idx]
        first_high = float(first["high"])
        first_low = float(first["low"])
        third_high = float(third["high"])
        third_low = float(third["low"])
        if third_low > first_high:
            zones.append(
                {
                    "start_idx": idx - 2,
                    "end_idx": min(idx + 12, len(candles) - 1),
                    "low": first_high,
                    "high": third_low,
                    "kind": "bullish",
                }
            )
        elif third_high < first_low:
            zones.append(
                {
                    "start_idx": idx - 2,
                    "end_idx": min(idx + 12, len(candles) - 1),
                    "low": third_high,
                    "high": first_low,
                    "kind": "bearish",
                }
            )
    return zones[-40:]


def _next_demo_bar_open(opened: datetime, timeframe: str) -> datetime:
    """Return the next UTC boundary on the continuous demo calendar.

    Args:
        opened: UTC opening time of a demo candle.
        timeframe: Supported Studio timeframe.

    Returns:
        Opening time of the next candle.
    """
    if timeframe == "MN1":
        year, month = divmod(opened.year * 12 + opened.month, 12)
        return opened.replace(year=year, month=month + 1)
    if timeframe == "Y1":
        return opened.replace(year=opened.year + 1)
    return opened + timedelta(seconds=_TIMEFRAME_SECONDS[timeframe])


def _build_demo_candles(symbol: str, timeframe: str, limit: int) -> list[dict[str, Any]]:
    """Generate deterministic synthetic OHLCV candles for offline UI/replay preview.

    Args:
        symbol: Display symbol label (used to seed the deterministic stream).
        timeframe: Timeframe code controlling bar spacing.
        limit: Number of candles to generate.

    Returns:
        Chronologically ordered list of OHLCV dicts labeled with UTC epoch seconds.
    """
    step_sec = _TIMEFRAME_SECONDS.get(timeframe.upper(), 900)
    seed = int(hashlib.sha256(f"{symbol}:{timeframe}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 2, 14, 30, tzinfo=UTC)
    if timeframe in {"D1", "W1", "MN1", "Y1"}:
        start = start.replace(hour=0, minute=0)
    if timeframe == "W1":
        start -= timedelta(days=start.weekday())
    elif timeframe == "MN1":
        start = start.replace(day=1)
    elif timeframe == "Y1":
        start = start.replace(month=1, day=1)
    label_fmt = "%Y-%m-%d %H:%M:%S" if step_sec < 60 else "%Y-%m-%d %H:%M"
    price = 21000.0 if "100" in symbol or "NQ" in symbol.upper() else 6000.0
    candles: list[dict[str, Any]] = []
    for idx in range(limit):
        ts = start
        drift = 0.25 * math.sin(idx / 12.0)
        delta = float(rng.normal(drift, price * 0.0012))
        open_p = price
        close_p = max(1.0, open_p + delta)
        wick_up = abs(float(rng.normal(0.0, price * 0.0006)))
        wick_dn = abs(float(rng.normal(0.0, price * 0.0006)))
        high_p = max(open_p, close_p) + wick_up
        low_p = max(0.5, min(open_p, close_p) - wick_dn)
        vol = int(max(10.0, float(rng.normal(500.0, 180.0))))
        candles.append(
            {
                "time": int(ts.timestamp()),
                "label": ts.strftime(label_fmt),
                "open": round(open_p, 4),
                "high": round(high_p, 4),
                "low": round(low_p, 4),
                "close": round(close_p, 4),
                "volume": vol,
            }
        )
        price = close_p
        start = _next_demo_bar_open(start, timeframe)
    return candles


def _source_timezone(root: Path) -> str:
    """Read the broker wall clock for naive MT5 timestamps.

    Args:
        root: Workspace containing the data configuration.

    Returns:
        Configured timezone or UTC for standalone CSV fixtures.
    """
    path = root / "config/base/default.yaml"
    if not path.is_file():
        return "UTC"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(cfg["data"]["tz"])


def _normalize_yahoo_futures_ticks(candles: list[dict[str, Any]], symbol: str) -> None:
    """Remove float32 representation noise near known futures ticks.

    Yahoo can return float32 prices. Only values within half a float32 ULP
    of a published tick are normalized. Genuine off-tick values stay intact.

    Args:
        candles: Source candles to normalize to the instrument price increment.
        symbol: Instrument identifier in the source provider.
    """
    tick = paper_instrument_terms("yfinance", symbol, 0.01).tick_size
    if tick is None:
        return
    for candle in candles:
        for key in ("open", "high", "low", "close"):
            price = float(candle[key])
            if not math.isfinite(price) or not 0 < price <= float(np.finfo(np.float32).max):
                continue
            nearest = round(round(price / tick) * tick, 10)
            tolerance = min(tick / 4, abs(float(np.spacing(np.float32(price)))) / 2 + 1e-8)
            if abs(price - nearest) <= tolerance:
                candle[key] = nearest


def _frame_to_candles(
    frame: pd.DataFrame, limit: int, *, timezone: str = "UTC", price_decimals: int = 4
) -> list[dict[str, Any]]:
    """Normalize a pandas OHLCV DataFrame into Studio candle dictionaries.

    Args:
        frame: DataFrame indexed by datetime containing OHLC (and optional volume) columns.
        limit: Maximum number of trailing bars to keep.
        timezone: Source wall clock used for naive timestamps.
        price_decimals: Decimal places retained for source prices.

    Returns:
        Chronologically ordered candle dicts.
    """
    trimmed = frame.tail(limit)
    vol_col = (
        "tickvol"
        if "tickvol" in trimmed.columns
        else (
            "volume"
            if "volume" in trimmed.columns
            else ("Volume" if "Volume" in trimmed.columns else None)
        )
    )
    candles: list[dict[str, Any]] = []
    for ts, row in trimmed.iterrows():
        stamp = pd.Timestamp(str(ts))
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
        stamp = stamp.tz_convert("UTC")
        open_v = float(row["open"] if "open" in trimmed.columns else row["Open"])
        high_v = float(row["high"] if "high" in trimmed.columns else row["High"])
        low_v = float(row["low"] if "low" in trimmed.columns else row["Low"])
        close_v = float(row["close"] if "close" in trimmed.columns else row["Close"])
        if not all(math.isfinite(v) and v > 0 for v in (open_v, high_v, low_v, close_v)):
            continue
        vol_v = float(row[vol_col]) if vol_col is not None and pd.notna(row[vol_col]) else 0.0
        candles.append(
            {
                "time": int(stamp.timestamp()),
                "label": stamp.strftime("%Y-%m-%d %H:%M"),
                "open": round(open_v, price_decimals),
                "high": round(high_v, price_decimals),
                "low": round(low_v, price_decimals),
                "close": round(close_v, price_decimals),
                "volume": round(vol_v, 2),
            }
        )
    return candles


def load_news_calendar(repo_root: Path, *, limit: int = 100) -> list[dict[str, Any]]:
    """Read high-impact USD economic calendar events from ``data/news/usd_high_impact_calendar.csv``.

    Args:
        repo_root: Resolved repository root directory.
        limit: Maximum number of event rows returned.

    Returns:
        List of economic event dictionaries (empty when file is absent).
    """
    root = repo_root.resolve()
    csv_path = (root / "data" / "news" / "usd_high_impact_calendar.csv").resolve()
    if not csv_path.is_relative_to(root) or not csv_path.is_file():
        return []
    df = pd.read_csv(csv_path)
    safe_limit = max(1, min(500, int(limit)))
    rows: list[dict[str, Any]] = []
    for _, row in df.tail(safe_limit).iterrows():
        rows.append({str(k): ("" if pd.isna(v) else str(v)) for k, v in row.items()})
    return rows


def save_candles_to_local_archive(
    repo_root: Path,
    *,
    source: str,
    symbol: str,
    timeframe: str,
    limit: int = 500,
) -> dict[str, Any]:
    """Download candles from a configured source and archive them locally with SHA-256 manifest.

    Args:
        repo_root: Resolved repository root directory.
        source: Feed source (``demo``, ``binance``, or ``yfinance``).
        symbol: Instrument ticker symbol.
        timeframe: Bar timeframe key.
        limit: Number of candles requested.

    Returns:
        Dictionary describing the archived CSV path, manifest path, row count, and SHA-256.
    """
    feed = load_studio_candles(
        repo_root, source=source, symbol=symbol, timeframe=timeframe, limit=limit
    )
    safe_sym = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in symbol.strip())
    root = repo_root.resolve()
    out_dir = (root / "data" / "studio_archive").resolve()
    require(out_dir.is_relative_to(root), "archive dir escapes repo root")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = (out_dir / f"{safe_sym}_{timeframe.strip().upper()}.csv").resolve()
    require(csv_path.is_relative_to(out_dir), "archive path escapes archive dir")
    df = pd.DataFrame(feed["candles"])
    csv_text = df.to_csv(index=False)
    csv_path.write_text(csv_text, encoding="utf-8")
    sha = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    manifest_path = csv_path.with_name(f"{csv_path.name}.manifest.json")
    manifest = {
        "source": source,
        "symbol": symbol,
        "timeframe": timeframe.upper(),
        "bar_count": len(feed["candles"]),
        "sha256": sha,
        "saved_at_utc": datetime.now(UTC).isoformat(),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "path": csv_path.relative_to(root).as_posix(),
        "manifest_path": manifest_path.relative_to(root).as_posix(),
        "bar_count": len(feed["candles"]),
        "sha256": sha,
    }


def load_studio_candles(
    repo_root: Path,
    *,
    source: str = "demo",
    symbol: str = "US100.cash",
    timeframe: str = "M15",
    limit: int = 240,
    file_path: str | None = None,
    end_date: str | None = None,
    closed_only: bool = False,
) -> dict[str, Any]:
    """Load candles and causal overlays from a free local, yfinance, or demo source.

    Args:
        repo_root: Resolved repository root constraining ``local_csv`` reads.
        source: One of ``demo``, ``local_csv``, or ``yfinance``.
        symbol: Ticker or instrument symbol (e.g. ``^NDX``, ``NQ=F``, ``US100.cash``).
        timeframe: Timeframe code (``M1``, ``M5``, ``M15``, ``M30``, ``H1``, ``H4``, ``D1``).
        limit: Maximum number of candles returned (clamped to ``[20, 2000]``).
        file_path: Relative CSV path inside ``repo_root`` when ``source == "local_csv"``.
        end_date: Optional inclusive UTC date in ISO format for historical navigation.
        closed_only: Exclude the last provider bar until a following bar confirms closure.

    Returns:
        Dictionary containing ``candles``, ``overlays`` (EMA20/EMA50/ATR14/FVG),
        metadata, and a deterministic SHA-256 digest.

    Raises:
        InvariantViolationError: If ``source`` is unsupported or ``file_path`` escapes root.
    """
    src = source.strip().lower()
    tf = timeframe.strip().upper()
    require(tf in _TIMEFRAME_SECONDS, "unsupported chart timeframe")
    bounded_limit = max(20, min(int(limit), 2000))
    require(
        src in {"demo", "local_csv", "yfinance", "binance"},
        "unsupported chart source",
        context={"source": src},
    )
    require(bool(symbol.strip()), "symbol must be non-empty")
    end = None
    if end_date:
        require(len(end_date) == 10, "invalid chart end date")
        try:
            end = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=UTC) + timedelta(days=1)
        except ValueError as exc:
            raise InvariantViolationError("invalid chart end date") from exc
    if src == "yfinance":
        require(tf in _YF_INTERVAL_MAP, "timeframe is not supported by the yfinance source")
    if src == "binance":
        require(
            tf in _BINANCE_INTERVAL_MAP or tf in {"S5", "S15", "S30"},
            "timeframe is not supported by the binance source",
        )

    if src == "demo":
        candles = _build_demo_candles(symbol.strip(), tf, bounded_limit)
    elif src == "binance":
        candles = _load_binance_klines(
            symbol.strip(), tf, bounded_limit, int(end.timestamp() * 1000) if end else None
        )
    elif src == "local_csv":
        if not file_path or not file_path.strip():
            raise InvariantViolationError("file_path is required for local_csv source")
        root = repo_root.resolve()
        resolved = (root / file_path.strip()).resolve()
        require(
            resolved.is_relative_to(root),
            "chart file_path escapes repository root",
            context={"file_path": file_path},
        )
        require(resolved.is_file(), "chart file does not exist", context={"file_path": file_path})
        timezone = _source_timezone(root)
        local_end = (
            pd.Timestamp(end).tz_convert(timezone).tz_localize(None) if end is not None else None
        )
        candles = _frame_to_candles(
            load_bars(resolved, end_exclusive=local_end), bounded_limit, timezone=timezone
        )
    else:
        interval, period = _YF_INTERVAL_MAP[tf]
        window: dict[str, Any] = {"period": period}
        if end is not None:
            days = {"M1": 5, "M5": 30, "M15": 60, "M30": 60, "H1": 90}.get(tf)
            start = end - timedelta(days=days) if days else datetime(1900, 1, 1, tzinfo=UTC)
            window = {"start": start.date().isoformat(), "end": end.date().isoformat()}
        elif tf in {"D1", "W1", "MN1"}:
            window = {"period": "max"}
        options = dict(
            **window, interval=interval, progress=False, auto_adjust=False, timeout=8, threads=False
        )
        df = _download_yahoo(symbol.strip(), **options)
        if df is None or df.empty:
            df = _download_yahoo(symbol.strip(), **options)
        require(
            df is not None and not df.empty,
            "yfinance returned no candles",
            context={"symbol": symbol},
        )
        df = require_present(df, "yfinance returned no candles")
        if isinstance(df.columns, pd.MultiIndex):
            df = df.droplevel(1, axis=1)
        candles = _frame_to_candles(df, bounded_limit, price_decimals=8)
        _normalize_yahoo_futures_ticks(candles, symbol)
        require(bool(candles), "yfinance returned no candles", context={"symbol": symbol})

    if end is not None:
        candles = [c for c in candles if int(c["time"]) < int(end.timestamp())]
    if closed_only and src in {"yfinance", "binance"}:
        if src == "binance":
            now = int(datetime.now(UTC).timestamp())
            candles = [
                c
                for c in candles
                if c.get("close_time") is not None and int(c["close_time"]) <= now
            ]
        else:
            candles = candles[:-1]
        require(bool(candles), f"{src} returned no complete candles")
    for candle in candles:
        opened = int(candle["time"])
        candle["candle_id"] = f"{src}:{symbol.strip()}:{tf}:{opened}"
        if src == "demo":
            candle["close_time"] = int(
                _next_demo_bar_open(datetime.fromtimestamp(opened, tz=UTC), tf).timestamp()
            )
        elif src == "binance" and tf in {"S5", "S15", "S30"}:
            candle["close_time"] = opened + _TIMEFRAME_SECONDS[tf]
        else:
            candle.setdefault("close_time", None)
    closes = [float(c["close"]) for c in candles]
    bb_upper, bb_lower = _compute_bollinger(closes, 20, 2.0)
    fvgs = _detect_causal_fvgs(candles)
    swings = _detect_causal_swings(candles, 2)
    overlays = {
        "ema20": _compute_ema(closes, 20),
        "ema50": _compute_ema(closes, 50),
        "atr14": _compute_atr(candles, 14),
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "fvg_zones": fvgs,
        "swings": swings,
    }
    first_close = float(candles[0]["close"]) if candles else 0.0
    last_close = float(candles[-1]["close"]) if candles else 0.0
    min_price = min((float(c["low"]) for c in candles), default=0.0)
    max_price = max((float(c["high"]) for c in candles), default=0.0)
    avg_range_pct = (
        sum(
            (float(c["high"]) - float(c["low"])) / max(float(c["close"]), 1e-9) * 100.0
            for c in candles
        )
        / len(candles)
        if candles
        else 0.0
    )
    summary = {
        "first_label": candles[0]["label"] if candles else "-",
        "last_label": candles[-1]["label"] if candles else "-",
        "min_price": min_price,
        "max_price": max_price,
        "total_return_pct": round(
            ((last_close - first_close) / first_close * 100.0) if first_close > 0.0 else 0.0, 2
        ),
        "avg_bar_range_pct": round(avg_range_pct, 4),
        "fvg_count": len(fvgs),
        "swing_count": len(swings),
    }
    digest = hashlib.sha256(
        json.dumps(candles, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "source": src,
        "requested_source": src,
        "actual_source": src,
        "clock": "simulated" if src == "demo" else "market" if src == "binance" else "historical",
        "timestamp_unit": "epoch_seconds_utc",
        "price_unit": _PRICE_UNITS.get((src, symbol.strip())),
        "symbol": symbol.strip(),
        "timeframe": tf,
        "bar_count": len(candles),
        "candles": candles,
        "overlays": overlays,
        "summary": summary,
        "sha256": digest,
        "is_synthetic_demo": src == "demo",
    }


@lru_cache(maxsize=32)
def _yahoo_watchlist_bars(
    tickers: tuple[str, ...], _bucket: int
) -> dict[str, list[dict[str, Any]]]:
    """Fetch one bounded daily snapshot for the requested Yahoo symbols.

    Args:
        tickers: Requested Yahoo instrument identifiers.
        _bucket: Time bucket used to refresh the cached provider response.

    Returns:
        Recent Yahoo candles keyed by ticker.
    """
    if not tickers:
        return {}
    try:
        frame = _download_yahoo(
            list(tickers),
            period="1mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            timeout=8,
            threads=True,
        )
        if frame is None or frame.empty:
            return {}
        result: dict[str, list[dict[str, Any]]] = {}
        for ticker in tickers:
            try:
                part = frame[ticker] if isinstance(frame.columns, pd.MultiIndex) else frame
                if not isinstance(part, pd.DataFrame):
                    continue
                part = part.dropna(subset=["Open", "High", "Low", "Close"])
                if not part.empty:
                    result[ticker] = _frame_to_candles(part, 21, price_decimals=8)
            except (KeyError, ValueError, TypeError):
                continue
        return result
    except Exception:
        return {}


@lru_cache(maxsize=64)
def _binance_watchlist_bars(ticker: str, _bucket: int) -> list[dict[str, Any]]:
    """Fetch public daily klines for a Binance watchlist symbol.

    Args:
        ticker: Requested Binance instrument identifier.
        _bucket: Time bucket used to refresh the cached provider response.

    Returns:
        Recent Binance candles for the requested ticker.
    """
    try:
        return _load_binance_klines(ticker, "D1", 21)
    except (InvariantViolationError, ValueError, OSError):
        return []


def _watchlist_group_for_market(market: str) -> str:
    """Map a symbol market tag to its TradingView-style watchlist section name.

    Args:
        market: Raw market label from curated symbol metadata.

    Returns:
        Section heading string for watchlist grouping.
    """
    m = market.strip().lower()
    if m in {"index", "futures"}:
        return "INDICES & FUTURES"
    if m == "crypto":
        return "CRYPTO 24/7"
    return "STOCKS & FX"


def get_watchlist_quotes(
    repo_root: Path,
    symbols: list[dict[str, Any]] | None = None,
    *,
    refresh_remote: bool = False,
) -> list[dict[str, Any]]:
    """Build fast watchlist quote snapshots with 20-bar sparklines for all symbols.

    Only explicit demo entries use synthetic candles. Missing or remote quotes
    remain unavailable until a source supplies a price.

    Args:
        repo_root: Resolved repository root directory.
        symbols: Optional list of symbol descriptors (defaults to curated symbols).
        refresh_remote: Fetch bounded public provider snapshots when enabled.

    Returns:
        List of quote snapshot dictionaries containing price, change, range,
        volume, group, and 20-point close sparkline.
    """
    targets: list[dict[str, Any]] = (
        list(symbols)
        if symbols is not None
        else [dict(s) for s in _CURATED_SYMBOLS if s["source"] != "demo"]
    )
    remote: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if refresh_remote:
        bucket = int(time.time() // 60)
        yahoo = tuple(sorted({str(s["ticker"]) for s in targets if s.get("source") == "yfinance"}))
        crypto = sorted({str(s["ticker"]) for s in targets if s.get("source") == "binance"})
        with ThreadPoolExecutor(max_workers=4) as pool:
            yahoo_future = pool.submit(_yahoo_watchlist_bars, yahoo, bucket)
            crypto_futures = {
                ticker: pool.submit(_binance_watchlist_bars, ticker, bucket) for ticker in crypto
            }
            remote.update(
                {("yfinance", ticker): bars for ticker, bars in yahoo_future.result().items()}
            )
            remote.update(
                {("binance", ticker): future.result() for ticker, future in crypto_futures.items()}
            )
    quotes: list[dict[str, Any]] = []
    for item in targets:
        ticker = str(item.get("ticker", "")).strip()
        if not ticker:
            continue
        source = str(item.get("source", "demo")).strip().lower()
        name = str(item.get("name", ticker))
        exchange = str(item.get("exchange", "QRL"))
        market = str(item.get("market", "index"))
        precision = int(item.get("price_precision", 2))
        file_path = item.get("file_path")

        bars = remote.get((source, ticker), [])
        is_demo = source == "demo"
        if source == "local_csv" and isinstance(file_path, str) and file_path.strip():
            try:
                root = repo_root.resolve()
                resolved = (root / file_path.strip()).resolve()
                if resolved.is_relative_to(root) and resolved.is_file():
                    bars = _frame_to_candles(
                        load_bars(resolved), 32, timezone=_source_timezone(root)
                    )
                    is_demo = False
            except Exception:
                bars = []
        if is_demo:
            bars = _build_demo_candles(ticker, "M15", 32)

        tail = bars[-20:]
        closes = [round(float(b["close"]), precision) for b in tail]
        last_close = closes[-1] if closes else 0.0
        prev_close = closes[-2] if len(closes) >= 2 else last_close
        change = round(last_close - prev_close, precision)
        change_pct = (
            round(((last_close - prev_close) / prev_close * 100.0), 2) if prev_close else 0.0
        )
        day_high = round(float(tail[-1]["high"]), precision) if tail else last_close
        day_low = round(float(tail[-1]["low"]), precision) if tail else last_close
        volume = round(float(tail[-1].get("volume", 0.0)), 2) if tail else 0.0

        quotes.append(
            {
                "ticker": ticker,
                "name": name,
                "exchange": exchange,
                "market": market,
                "source": source,
                "requested_source": source,
                "paper_supported": supports_paper_instrument(source, ticker),
                "actual_source": source if bars else None,
                "status": "demo" if is_demo else "historical" if bars else "unavailable",
                "as_of": bars[-1]["time"] if bars else None,
                "group": _watchlist_group_for_market(market),
                "price_precision": precision,
                "price_unit": _PRICE_UNITS.get((source, ticker)),
                "last": last_close if bars else None,
                "prev_close": prev_close if bars else None,
                "change": change if bars else None,
                "change_pct": change_pct if bars else None,
                "day_high": day_high if bars else None,
                "day_low": day_low if bars else None,
                "volume": volume if bars else None,
                "sparkline": closes,
                "is_synthetic_demo": is_demo,
            }
        )
    return quotes
