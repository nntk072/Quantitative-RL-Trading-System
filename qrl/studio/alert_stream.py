"""Resolve alert observations from the server-owned chart cursor."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from artifacts.invariants import require, require_present
from qrl.studio.market_feed import (
    _TIMEFRAME_SECONDS,
    _next_demo_bar_open,
    load_studio_candles,
    yahoo_symbol_candidate,
)

_SECONDS = {
    "S1": 1,
    "S5": 5,
    "S15": 15,
    "S30": 30,
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}


@lru_cache(maxsize=64)
def _market_alert_bars(
    root: Path, source: str, symbol: str, timeframe: str, _minute: int
) -> list[dict[str, Any]]:
    """Read cached provider candles for an alert stream.

    Args:
        root: Repository root containing the registered artifacts.
        source: Market data provider or source instrument identifier.
        symbol: Instrument identifier in the source provider.
        timeframe: Chart interval identifying the requested source candles.
        _minute: Minute bucket used to refresh the cached provider response.

    Returns:
        Provider candles, or an empty list when the provider is unavailable.
    """
    try:
        candles = load_studio_candles(
            root, source=source, symbol=symbol, timeframe=timeframe, limit=20
        )["candles"]
        return cast(list[dict[str, Any]], candles)
    except Exception:
        return []


def poll_market_alerts(state: Any) -> dict[str, Any]:
    """Evaluate live rules against provider-owned, confirmed consecutive bars.

    Args:
        state: Studio state providing the active feed and alert engine.

    Returns:
        Triggered notifications and unavailable provider streams.
    """
    rules = state.alert_engine.list_rules()
    streams = list(
        dict.fromkeys(
            (r["source"], r["symbol"], r["timeframe"])
            for r in rules
            if r["active"]
            and r["scope"] == "live"
            and r["observation"] == "close"
            and not r.get("stream_id")
            and r["source"] in {"yfinance", "binance"}
            and r["timeframe"] in {"M1", "M5", "M15", "M30", "H1"}
            and (
                yahoo_symbol_candidate(r["symbol"])
                if r["source"] == "yfinance"
                else re.fullmatch(r"[A-Z0-9]{4,20}", r["symbol"])
            )
        )
    )
    require(len(streams) <= 12, "too many market alert streams")
    now = datetime.now(UTC)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(
                _market_alert_bars, state.repo_root, source, symbol, tf, int(now.timestamp() // 60)
            )
            for source, symbol, tf in streams
        ]
        triggered: list[dict[str, Any]] = []
        unavailable: list[str] = []
        for (source, symbol, tf), future in zip(streams, futures, strict=True):
            bars = future.result()
            if not bars:
                unavailable.append(f"{source}:{symbol}:{tf}")
            duration = _SECONDS[tf]
            for i in range(len(bars) - 2, 0, -1):
                bar, following = bars[i], bars[i + 1]
                close_time = int(bar.get("close_time") or (int(bar["time"]) + duration))
                if close_time > int(now.timestamp()) or int(following["time"]) < close_time:
                    continue
                stamp = datetime.fromtimestamp(close_time, UTC).isoformat()
                triggered.extend(
                    state.alert_engine.evaluate_price(
                        symbol=symbol,
                        source=source,
                        scope="live",
                        observation="close",
                        timeframe=tf,
                        event_id=f"{source}:{symbol}:{tf}:{bar['time']}",
                        event_time=stamp,
                        prev_price=float(bars[i - 1]["close"]),
                        current_price=float(bar["close"]),
                    )
                )
                break
    return {"triggered": triggered, "unavailable": unavailable}


def snapshot_digest(bars: list[dict[str, Any]]) -> str:
    """Hash the server-recorded simulation snapshot.

    Args:
        bars: Ordered server-owned bar records in the snapshot.

    Returns:
        SHA-256 of the canonical JSON encoding of the bars.
    """
    return hashlib.sha256(
        json.dumps(bars, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class DemoAlertStream:
    """Generate bounded server-owned demo ticks and record their chart evidence."""

    def __init__(self) -> None:
        """Start with no active feed or simulated bars until the first step."""
        self.lock = threading.RLock()
        self.identity: dict[str, str] | None = None
        self.bars: list[dict[str, Any]] = []
        self.sequence = 0
        self.elapsed_ms = 0
        self.previous_mono: float | None = None
        self.session_id = ""

    def reset(self) -> None:
        """Discard the current simulation when the chart source changes."""
        with self.lock:
            self.identity = None
            self.bars = []
            self.sequence = self.elapsed_ms = 0
            self.previous_mono = None
            self.session_id = uuid.uuid4().hex

    def step(self, state: Any) -> dict[str, Any]:
        """Advance the demo clock using server elapsed time and deterministic prices.

        Args:
            state: Studio state holding the active feed, candles and alert engine.

        Returns:
            Current bar, optional closed bar, observation time, sequence and triggers.
        """
        with self.lock:
            identity = state.active_feed_identity
            require(
                identity is not None and identity["actual_source"] == "demo",
                "a server demo feed is required",
            )
            timeframe = identity["timeframe"]
            require(
                timeframe in _TIMEFRAME_SECONDS and len(state.active_candles) >= 2,
                "demo clock unavailable",
            )
            if self.identity != identity:
                self.reset()
                self.identity = dict(identity)
                self.bars = [dict(b) for b in state.active_candles[-100:]]
            now = time.monotonic()
            delta = (
                1
                if self.previous_mono is None
                else max(1, min(5000, int((now - self.previous_mono) * 1000)))
            )
            self.previous_mono = now
            self.sequence += 1
            self.elapsed_ms += delta
            closed = None
            events = []
            opened = int(self.bars[-1]["time"])
            close_time = int(
                _next_demo_bar_open(datetime.fromtimestamp(opened, UTC), timeframe).timestamp()
            )
            if self.elapsed_ms >= (close_time - opened) * 1000:
                closed = dict(self.bars[-1])
                previous = self.bars[-2]
                stamp = datetime.fromtimestamp(close_time, UTC).isoformat()
                events.append(
                    (
                        "close",
                        f"bar:{closed['time']}",
                        stamp,
                        float(previous["close"]),
                        float(closed["close"]),
                    )
                )
                self.elapsed_ms = 0
                price = float(closed["close"])
                next_close = int(
                    _next_demo_bar_open(
                        datetime.fromtimestamp(close_time, UTC), timeframe
                    ).timestamp()
                )
                self.bars.append(
                    {
                        "time": close_time,
                        "close_time": next_close,
                        "open": price,
                        "high": price,
                        "low": price,
                        "close": price,
                        "volume": 0.0,
                    }
                )
                self.bars = self.bars[-100:]
            bar = self.bars[-1]
            old = float(bar["close"])
            seed = hashlib.sha256(f"{identity['sha256']}:{self.sequence}".encode()).digest()
            movement = (int.from_bytes(seed[:4], "big") / 2**32 - 0.495) * old * 0.00045
            price = max(0.01, round(old + movement, 4))
            bar.update(
                close=price,
                high=max(float(bar["high"]), price),
                low=min(float(bar["low"]), price),
                volume=float(bar.get("volume", 0)) + 0.01,
            )
            stamp = datetime.fromtimestamp(
                int(bar["time"]) + self.elapsed_ms / 1000, UTC
            ).isoformat()
            events.append(("tick", f"sim:{self.session_id}:{self.sequence}", stamp, old, price))
            snapshot = [dict(b) for b in self.bars]
            feed = {
                **identity,
                "bar_count": len(state.active_candles),
                "simulation": snapshot,
                "simulation_sha256": snapshot_digest(snapshot),
            }
            triggered = []
            for kind, event_id, observed, previous_price, current in events:
                triggered.extend(
                    state.alert_engine.evaluate_price(
                        symbol=identity["symbol"],
                        source="demo",
                        scope="demo",
                        timeframe=identity["timeframe"],
                        stream_id=identity.get("location", ""),
                        observation=kind,
                        event_id=event_id,
                        event_time=observed,
                        as_of=observed,
                        prev_price=previous_price,
                        current_price=current,
                        feed_identity=feed,
                    )
                )
            return {
                "bar": dict(bar),
                "closed_bar": closed,
                "as_of": stamp,
                "sequence": self.sequence,
                "triggered": triggered,
            }

    def news_observation(self, state: Any, event_id: str) -> dict[str, Any]:
        """Resolve a news check against the current simulated clock and snapshot.

        Args:
            state: Studio state containing the active demo feed.
            event_id: Bar identifier expected at the current server cursor.

        Returns:
            News observation context with the server time and snapshot identity.
        """
        with self.lock:
            identity = state.active_feed_identity
            require(
                identity is not None
                and identity["actual_source"] == "demo"
                and bool(state.active_candles)
                and self.identity in (None, identity),
                "no active demo observation",
            )
            bars = self.bars if self.identity is not None else state.active_candles[-100:]
            bar = bars[-1]
            require(event_id == f"bar:{bar['time']}", "news event differs from the demo clock")
            as_of = datetime.fromtimestamp(
                int(bar["time"]) + self.elapsed_ms / 1000, UTC
            ).isoformat()
            snapshot = [dict(b) for b in bars]
            return {
                "symbol": identity["symbol"],
                "source": "demo",
                "scope": "demo",
                "timeframe": identity["timeframe"],
                "stream_id": identity.get("location", ""),
                "as_of": as_of,
                "feed_identity": {
                    **identity,
                    "bar_count": len(state.active_candles),
                    "simulation": snapshot,
                    "simulation_sha256": snapshot_digest(snapshot),
                },
            }


def _binance_trades(symbol: str, next_id: int | None) -> list[dict[str, Any]]:
    """Read public aggregate trades from the fixed Binance market-data endpoint.

    Args:
        symbol: Binance market symbol to request.
        next_id: First aggregate trade ID to request, or ``None`` for the latest pair.

    Returns:
        Up to 1,000 aggregate trade records from the endpoint.
    """
    symbol = symbol.upper()
    require(bool(re.fullmatch(r"[A-Z0-9]{2,24}", symbol)), "invalid market symbol")
    params: dict[str, Any] = {"symbol": symbol, "limit": 2 if next_id is None else 1000}
    if next_id is not None:
        params["fromId"] = next_id
    url = "https://api.binance.com/api/v3/aggTrades?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=6) as response:
        raw = json.loads(response.read(2 * 1024 * 1024))
    require(isinstance(raw, list) and len(raw) <= 1000, "invalid market trade response")
    return cast(list[dict[str, Any]], raw)


class BinanceAlertStream:
    """Observe public trades independently of the browser and deduplicate by trade ID."""

    def __init__(self) -> None:
        """Initialize an empty trade cursor for the active market feed."""
        self.lock = threading.RLock()
        self.identity: dict[str, str] | None = None
        self.last_id: int | None = None
        self.last_price: float | None = None
        self.bars: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Forget the cursor when the active feed changes."""
        with self.lock:
            self.identity = None
            self.last_id = None
            self.last_price = None
            self.bars = []

    def poll(self, state: Any) -> dict[str, Any]:
        """Evaluate only server-fetched trades for the active market feed.

        Args:
            state: Studio state with the active feed and alert engine.

        Returns:
            Triggered alerts and the last accepted aggregate trade ID.
        """
        import math

        with self.lock:
            identity = state.active_feed_identity
            require(
                identity is not None and identity["actual_source"] == "binance",
                "a market feed is required",
            )
            duration = require_present(
                _SECONDS.get(identity["timeframe"]), "market clock unavailable"
            )
            if self.identity != identity:
                self.reset()
                self.identity = dict(identity)
                self.bars = [dict(b) for b in state.active_candles[-100:]]
            rows = _binance_trades(
                identity["symbol"], None if self.last_id is None else self.last_id + 1
            )
            triggered = []
            for row in rows:
                trade_id, stamp, price, qty = (
                    int(row["a"]),
                    int(row["T"]),
                    float(row["p"]),
                    float(row["q"]),
                )
                require(
                    math.isfinite(price) and price > 0 and math.isfinite(qty) and qty >= 0,
                    "invalid market trade",
                )
                if self.last_id is not None:
                    if trade_id <= self.last_id:
                        continue
                    require(trade_id == self.last_id + 1, "market trade history has a gap")
                opened = (stamp // (duration * 1000)) * duration
                previous = self.last_price
                if not self.bars or opened > int(self.bars[-1]["time"]):
                    if (
                        self.bars
                        and opened == int(self.bars[-1]["time"]) + duration
                        and self.last_id is not None
                    ):
                        closed = self.bars[-1]
                        if len(self.bars) >= 2:
                            observed = datetime.fromtimestamp(opened, UTC).isoformat()
                            snapshot = [dict(b) for b in self.bars]
                            feed = {
                                **identity,
                                "bar_count": len(state.active_candles),
                                "simulation": snapshot,
                                "simulation_sha256": snapshot_digest(snapshot),
                            }
                            triggered.extend(
                                state.alert_engine.evaluate_price(
                                    symbol=identity["symbol"],
                                    source="binance",
                                    scope="live",
                                    timeframe=identity["timeframe"],
                                    observation="close",
                                    event_id=f"bar:{closed['time']}",
                                    event_time=observed,
                                    as_of=observed,
                                    prev_price=float(self.bars[-2]["close"]),
                                    current_price=float(closed["close"]),
                                    stream_id=identity.get("location", ""),
                                    feed_identity=feed,
                                )
                            )
                    self.bars.append(
                        {
                            "time": opened,
                            "close_time": opened + duration,
                            "open": price,
                            "high": price,
                            "low": price,
                            "close": price,
                            "volume": qty,
                        }
                    )
                    self.bars = self.bars[-100:]
                elif opened == int(self.bars[-1]["time"]):
                    bar = self.bars[-1]
                    bar.update(
                        high=max(float(bar["high"]), price),
                        low=min(float(bar["low"]), price),
                        close=price,
                        volume=float(bar.get("volume", 0)) + qty,
                    )
                else:
                    # The initial chart may be ahead of the fetched trade.
                    continue
                observed = datetime.fromtimestamp(stamp / 1000, UTC).isoformat()
                snapshot = [dict(b) for b in self.bars]
                feed = {
                    **identity,
                    "bar_count": len(state.active_candles),
                    "simulation": snapshot,
                    "simulation_sha256": snapshot_digest(snapshot),
                }
                if previous is not None:
                    triggered.extend(
                        state.alert_engine.evaluate_price(
                            symbol=identity["symbol"],
                            source="binance",
                            scope="live",
                            timeframe=identity["timeframe"],
                            observation="tick",
                            event_id=f"trade:{trade_id}",
                            event_time=observed,
                            as_of=observed,
                            prev_price=previous,
                            current_price=price,
                            stream_id=identity.get("location", ""),
                            feed_identity=feed,
                        )
                    )
                self.last_id, self.last_price = trade_id, price
            return {"triggered": triggered, "last_trade_id": self.last_id}


def closed_observation(state: Any, event_id: str) -> dict[str, Any]:
    """Resolve a closed bar at the current cursor without accepting client prices or times.

    Args:
        state: Studio state holding the feed and paper replay cursor.
        event_id: Bar identifier that must match the server cursor.

    Returns:
        Price observation with the confirmed close time and feed identity.
    """
    identity = state.active_feed_identity
    require(identity is not None, "no verified chart feed is active")
    source = identity["actual_source"]
    require(source in {"demo", "local_csv"}, "no trusted alert stream is available for this source")
    bars = state.active_candles
    idx = state.paper_session.cursor_idx
    require(0 < idx < len(bars), "closed alert bar is unavailable")
    bar, previous = bars[idx], bars[idx - 1]
    require(event_id == f"bar:{bar['time']}", "alert event differs from the server cursor")
    duration = require_present(_SECONDS.get(identity["timeframe"]), "alert bar duration is unknown")
    close_time = bar.get("close_time")
    if close_time is None:
        require(
            idx + 1 < len(bars) and int(bars[idx + 1]["time"]) >= int(bar["time"]) + duration,
            "alert bar closure is unconfirmed",
        )
        close_time = int(bar["time"]) + duration
    stamp = datetime.fromtimestamp(int(close_time), UTC).isoformat()
    return {
        "symbol": identity["symbol"],
        "source": source,
        "scope": "demo" if source == "demo" else "replay",
        "timeframe": identity["timeframe"],
        "stream_id": identity.get("location", ""),
        "event_id": event_id,
        "event_time": stamp,
        "as_of": stamp,
        "prev_price": float(previous["close"]),
        "current_price": float(bar["close"]),
        "feed_identity": {**identity, "bar_count": len(bars)},
    }
