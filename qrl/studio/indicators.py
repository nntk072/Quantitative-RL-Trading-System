"""Causal technical indicator library for QRL Studio charting and no-code strategy rules."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def ema_series(closes: Sequence[float], period: int) -> list[float]:
    """Compute a strictly causal exponential moving average.

    Args:
        closes: Chronologically ordered closing prices.
        period: Positive smoothing window length.

    Returns:
        EMA values aligned 1:1 with ``closes``.
    """
    if not closes:
        return []
    alpha = 2.0 / (max(1, period) + 1.0)
    out: list[float] = []
    ema = float(closes[0])
    for idx, raw in enumerate(closes):
        price = float(raw)
        ema = price if idx == 0 else alpha * price + (1.0 - alpha) * ema
        out.append(round(ema, 6))
    return out


def sma_series(closes: Sequence[float], period: int) -> list[float]:
    """Compute a strictly causal simple moving average.

    Args:
        closes: Chronologically ordered closing prices.
        period: Positive rolling window length.

    Returns:
        SMA values aligned 1:1 with ``closes``.
    """
    win = max(1, period)
    out: list[float] = []
    running = 0.0
    for idx, raw in enumerate(closes):
        price = float(raw)
        running += price
        if idx >= win:
            running -= float(closes[idx - win])
            denom = float(win)
        else:
            denom = float(idx + 1)
        out.append(round(running / denom, 6))
    return out


def rsi_series(closes: Sequence[float], period: int = 14) -> list[float]:
    """Compute a strictly causal Wilder Relative Strength Index (0 to 100).

    Args:
        closes: Chronologically ordered closing prices.
        period: Positive Wilder smoothing length.

    Returns:
        RSI values aligned 1:1 with ``closes`` (defaults to ``50.0`` at bar 0).
    """
    if not closes:
        return []
    n = max(1, period)
    out: list[float] = [50.0]
    avg_gain = 0.0
    avg_loss = 0.0
    for idx in range(1, len(closes)):
        change = float(closes[idx]) - float(closes[idx - 1])
        gain = max(0.0, change)
        loss = max(0.0, -change)
        if idx == 1:
            avg_gain = gain
            avg_loss = loss
        else:
            avg_gain = (avg_gain * (n - 1) + gain) / n
            avg_loss = (avg_loss * (n - 1) + loss) / n
        if avg_loss <= 1e-12:
            rsi = 100.0 if avg_gain > 0.0 else 50.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))
        out.append(round(rsi, 4))
    return out


def macd_series(
    closes: Sequence[float],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[list[float], list[float], list[float]]:
    """Compute causal MACD line, signal line, and histogram.

    Args:
        closes: Chronologically ordered closing prices.
        fast: Fast EMA length.
        slow: Slow EMA length.
        signal: Signal EMA length applied to the MACD line.

    Returns:
        Tuple of ``(macd, macd_signal, macd_hist)`` lists aligned with ``closes``.
    """
    ema_f = ema_series(closes, fast)
    ema_s = ema_series(closes, slow)
    macd = [round(f - s, 6) for f, s in zip(ema_f, ema_s, strict=True)]
    sig = ema_series(macd, signal)
    hist = [round(m - g, 6) for m, g in zip(macd, sig, strict=True)]
    return macd, sig, hist


def bollinger_series(
    closes: Sequence[float],
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[list[float], list[float]]:
    """Compute strictly causal Bollinger upper and lower bands.

    Args:
        closes: Chronologically ordered closing prices.
        period: Rolling window length.
        num_std: Standard deviation multiplier.

    Returns:
        Tuple of ``(upper_band, lower_band)`` lists aligned with ``closes``.
    """
    win = max(1, period)
    upper: list[float] = []
    lower: list[float] = []
    for idx in range(len(closes)):
        start = max(0, idx - win + 1)
        slice_vals = [float(x) for x in closes[start : idx + 1]]
        mean = sum(slice_vals) / len(slice_vals)
        if len(slice_vals) < 2:
            upper.append(round(mean, 6))
            lower.append(round(mean, 6))
            continue
        var = sum((x - mean) ** 2 for x in slice_vals) / len(slice_vals)
        std = math.sqrt(var)
        upper.append(round(mean + num_std * std, 6))
        lower.append(round(mean - num_std * std, 6))
    return upper, lower


def vwap_series(candles: Sequence[Mapping[str, Any]]) -> list[float]:
    """Compute cumulative causal Volume Weighted Average Price over ``candles``.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.

    Returns:
        VWAP values aligned 1:1 with ``candles``.
    """
    cum_pv = 0.0
    cum_vol = 0.0
    out: list[float] = []
    for bar in candles:
        typical = (float(bar["high"]) + float(bar["low"]) + float(bar["close"])) / 3.0
        vol = max(0.0, float(bar.get("volume", 1.0)))
        weight = vol if vol > 0.0 else 1.0
        cum_pv += typical * weight
        cum_vol += weight
        out.append(round(cum_pv / cum_vol, 6))
    return out


def atr_series(candles: Sequence[Mapping[str, Any]], period: int = 14) -> list[float]:
    """Compute strictly causal Wilder Average True Range.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        period: Positive Wilder smoothing period.

    Returns:
        ATR values aligned 1:1 with ``candles``.
    """
    if not candles:
        return []
    n = max(1, period)
    prev_close = float(candles[0]["close"])
    atr = 0.0
    out: list[float] = []
    for idx, bar in enumerate(candles):
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        atr = tr if idx == 0 else (atr * (n - 1) + tr) / n
        prev_close = close
        out.append(round(atr, 6))
    return out


def compute_indicator_bundle(
    candles: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, list[float]]:
    """Compute all Studio causal indicators aligned 1:1 with ``candles``.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        config: Optional indicator period overrides (``ema_fast``, ``ema_slow``,
            ``sma``, ``rsi``, ``bb_period``, ``bb_std``, ``atr``).

    Returns:
        Dictionary mapping indicator names to aligned float lists.
    """
    cfg = config or {}
    closes = [float(bar["close"]) for bar in candles]
    ema_fast_p = int(cfg.get("ema_fast", 20))
    ema_slow_p = int(cfg.get("ema_slow", 50))
    sma_p = int(cfg.get("sma", 20))
    rsi_p = int(cfg.get("rsi", 14))
    bb_p = int(cfg.get("bb_period", 20))
    bb_std = float(cfg.get("bb_std", 2.0))
    atr_p = int(cfg.get("atr", 14))

    macd, macd_sig, macd_hist = macd_series(closes, 12, 26, 9)
    bb_upper, bb_lower = bollinger_series(closes, bb_p, bb_std)
    return {
        "close": closes,
        "ema_fast": ema_series(closes, ema_fast_p),
        "ema_slow": ema_series(closes, ema_slow_p),
        "sma20": sma_series(closes, sma_p),
        "rsi14": rsi_series(closes, rsi_p),
        "macd": macd,
        "macd_signal": macd_sig,
        "macd_hist": macd_hist,
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "vwap": vwap_series(candles),
        "atr14": atr_series(candles, atr_p),
    }
