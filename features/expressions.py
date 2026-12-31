"""Causal, bounded expression evaluation for feature research and model inputs."""

from __future__ import annotations

import ast
import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from artifacts.invariants import InvariantViolationError, require

FloatArray = NDArray[np.float64]


def expression_warmup(expression: str) -> int:
    """Return a conservative source-bar warmup for a validated expression.

    Args:
        expression: Validated feature expression to evaluate.

    Returns:
        Conservative warmup length in source bars.
    """
    require(0 < len(expression.strip()) <= 512, "expression must be nonempty and bounded")
    tree = ast.parse(expression.strip(), mode="eval")
    require(sum(1 for _ in ast.walk(tree)) <= 64, "expression exceeds complexity limit")

    def lookback(node: ast.AST) -> int:
        """Accumulate past bars through nested expressions without reading future values.

        Args:
            node: Expression subtree whose maximum historical dependency is needed.

        Returns:
            Number of preceding source bars required by the subtree.
        """
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name, args = node.func.id, node.args
            child = max((lookback(arg) for arg in args), default=0)
            if name in {
                "ema",
                "sma",
                "rsi",
                "zscore",
                "roc",
                "rolling_std",
                "rolling_min",
                "rolling_max",
                "lag",
                "diff",
            }:
                require(
                    len(args) == 2 and isinstance(args[1], ast.Constant),
                    "registered feature requires literal windows",
                )
                period = _to_scalar_int(cast(ast.Constant, args[1]).value, "window")
                return child + (
                    period if name in {"rsi", "roc", "lag", "diff"} else max(0, period - 1)
                )
            if name in {"atr", "supertrend"}:
                require(
                    bool(args) and isinstance(args[0], ast.Constant),
                    "registered feature requires literal windows",
                )
                return max(0, _to_scalar_int(cast(ast.Constant, args[0]).value, "window") - 1)
            return child + ({"macd": 25, "causal_fvg": 2}.get(name, 0))
        return max((lookback(child) for child in ast.iter_child_nodes(node)), default=0)

    return lookback(tree)


def _expression_sha256(expression: str) -> str:
    """Compute a deterministic SHA-256 identity digest for a feature expression.

    Args:
        expression: Normalized formula string.

    Returns:
        Hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(expression.strip().encode("utf-8")).hexdigest()


def _ema_arr(values: FloatArray, period: int) -> FloatArray:
    """Compute a strictly causal exponential moving average array.

    Args:
        values: Input 1-D float array.
        period: Positive smoothing window.

    Returns:
        Causal EMA array aligned with ``values``.
    """
    require(period >= 1, "ema period must be >= 1")
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if values.size == 0:
        return out
    alpha = 2.0 / (period + 1.0)
    cur = np.nan
    for idx, val in enumerate(values):
        if not np.isfinite(val):
            out[idx] = cur
            continue
        cur = float(val) if not np.isfinite(cur) else alpha * float(val) + (1.0 - alpha) * cur
        out[idx] = cur
    return out


def _sma_arr(values: FloatArray, period: int) -> FloatArray:
    """Compute a strictly causal rolling simple moving average.

    Args:
        values: Input 1-D float array.
        period: Positive rolling window length.

    Returns:
        Causal SMA array aligned with ``values``.
    """
    require(period >= 1, "sma period must be >= 1")
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for idx in range(values.size):
        start = max(0, idx - period + 1)
        win = values[start : idx + 1]
        finite = win[np.isfinite(win)]
        if finite.size > 0:
            out[idx] = float(np.mean(finite))
    return out


def _rolling_std_arr(values: FloatArray, period: int) -> FloatArray:
    """Compute a strictly causal rolling standard deviation.

    Args:
        values: Input 1-D float array.
        period: Rolling window length (minimum 2).

    Returns:
        Causal rolling std array aligned with ``values``.
    """
    require(period >= 2, "rolling_std period must be >= 2")
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for idx in range(values.size):
        start = max(0, idx - period + 1)
        win = values[start : idx + 1]
        finite = win[np.isfinite(win)]
        if finite.size >= 2:
            out[idx] = float(np.std(finite))
    return out


def _rolling_min_arr(values: FloatArray, period: int) -> FloatArray:
    """Compute a strictly causal rolling minimum.

    Args:
        values: Input 1-D float array.
        period: Positive rolling window length.

    Returns:
        Causal rolling minimum array aligned with ``values``.
    """
    require(period >= 1, "rolling_min period must be >= 1")
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for idx in range(values.size):
        win = values[max(0, idx - period + 1) : idx + 1]
        finite = win[np.isfinite(win)]
        if finite.size > 0:
            out[idx] = float(np.min(finite))
    return out


def _rolling_max_arr(values: FloatArray, period: int) -> FloatArray:
    """Compute a strictly causal rolling maximum.

    Args:
        values: Input 1-D float array.
        period: Positive rolling window length.

    Returns:
        Causal rolling maximum array aligned with ``values``.
    """
    require(period >= 1, "rolling_max period must be >= 1")
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for idx in range(values.size):
        win = values[max(0, idx - period + 1) : idx + 1]
        finite = win[np.isfinite(win)]
        if finite.size > 0:
            out[idx] = float(np.max(finite))
    return out


def _zscore_arr(values: FloatArray, period: int) -> FloatArray:
    """Compute a strictly causal rolling z-score.

    Args:
        values: Input 1-D float array.
        period: Rolling window length (minimum 2).

    Returns:
        Causal z-score array aligned with ``values``.
    """
    require(period >= 2, "zscore period must be >= 2")
    mean = _sma_arr(values, period)
    std = _rolling_std_arr(values, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((std > 1e-12) & np.isfinite(values), (values - mean) / std, 0.0)
    out[:1] = 0.0
    return out


def _lag_arr(values: FloatArray, steps: int) -> FloatArray:
    """Shift a series strictly backward in time (rejecting future lookahead).

    Args:
        values: Input 1-D float array.
        steps: Non-negative lag count.

    Returns:
        Lagged array aligned with ``values``.
    """
    require(steps >= 0, "negative lag is forbidden (future leakage)", context={"steps": steps})
    if steps == 0:
        return values.copy()
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if steps < values.size:
        out[steps:] = values[:-steps]
    return out


def _roc_arr(values: FloatArray, steps: int) -> FloatArray:
    """Compute a strictly causal rate-of-change series.

    Args:
        values: Input 1-D float array.
        steps: Positive lookback steps.

    Returns:
        Causal percentage return array aligned with ``values``.
    """
    require(steps >= 1, "roc steps must be >= 1")
    prev = _lag_arr(values, steps)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((np.abs(prev) > 1e-12) & np.isfinite(values), (values - prev) / prev, 0.0)


def _rsi_arr(values: FloatArray, period: int) -> FloatArray:
    """Compute Wilder's strictly causal RSI series.

    Args:
        values: Input 1-D float array.
        period: Positive Wilder smoothing window.

    Returns:
        RSI values in ``[0, 100]``.
    """
    require(period >= 2, "rsi period must be >= 2")
    out = np.full(values.shape, 50.0, dtype=np.float64)
    avg_gain = 0.0
    avg_loss = 0.0
    for idx in range(1, values.size):
        delta = float(values[idx] - values[idx - 1])
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss <= 1e-12:
            out[idx] = 100.0 if avg_gain > 0.0 else 50.0
        else:
            rs = avg_gain / avg_loss
            out[idx] = 100.0 - (100.0 / (1.0 + rs))
    return out


def _atr_arr(high: FloatArray, low: FloatArray, close: FloatArray, period: int) -> FloatArray:
    """Compute Wilder's strictly causal ATR series.

    Args:
        high: Bar highs.
        low: Bar lows.
        close: Bar closes.
        period: Positive smoothing window.

    Returns:
        ATR array aligned with ``close``.
    """
    require(period >= 1, "atr period must be >= 1")
    out = np.zeros(close.shape, dtype=np.float64)
    if close.size == 0:
        return out
    prev_close = float(close[0])
    atr = 0.0
    for idx in range(close.size):
        tr = max(
            float(high[idx] - low[idx]),
            abs(float(high[idx]) - prev_close),
            abs(float(low[idx]) - prev_close),
        )
        atr = tr if idx == 0 else (atr * (period - 1) + tr) / period
        out[idx] = atr
        prev_close = float(close[idx])
    return out


def _vwap_arr(high: FloatArray, low: FloatArray, close: FloatArray, vol: FloatArray) -> FloatArray:
    """Compute a cumulative strictly causal VWAP series.

    Args:
        high: Bar highs.
        low: Bar lows.
        close: Bar closes.
        vol: Bar volumes.

    Returns:
        VWAP array aligned with ``close``.
    """
    typical = (high + low + close) / 3.0
    safe_vol = np.where(np.isfinite(vol) & (vol > 0.0), vol, 1.0)
    cum_pv = np.cumsum(typical * safe_vol)
    cum_v = np.cumsum(safe_vol)
    return np.asarray(cum_pv / np.where(cum_v > 0.0, cum_v, 1.0), dtype=np.float64)


def _supertrend_arr(
    high: FloatArray,
    low: FloatArray,
    close: FloatArray,
    period: int,
    mult: float,
) -> FloatArray:
    """Compute a strictly causal SuperTrend line.

    Args:
        high: Bar highs.
        low: Bar lows.
        close: Bar closes.
        period: ATR smoothing period.
        mult: ATR band multiplier.

    Returns:
        SuperTrend line array aligned with ``close``.
    """
    atr = _atr_arr(high, low, close, period)
    hl2 = (high + low) * 0.5
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    out = close.copy()
    bull = True
    for idx in range(1, close.size):
        if close[idx] > upper[idx - 1]:
            bull = True
        elif close[idx] < lower[idx - 1]:
            bull = False
        out[idx] = lower[idx] if bull else upper[idx]
    return out


def _causal_fvg_arr(high: FloatArray, low: FloatArray) -> FloatArray:
    """Emit a causal 3-bar Fair Value Gap signal at confirmation bar ``i``.

    Args:
        high: Bar highs.
        low: Bar lows.

    Returns:
        Array with ``+1.0`` (bullish FVG), ``-1.0`` (bearish FVG), or ``0.0``.
    """
    out = np.zeros(high.shape, dtype=np.float64)
    for idx in range(2, high.size):
        if low[idx] > high[idx - 2]:
            out[idx] = 1.0
        elif high[idx] < low[idx - 2]:
            out[idx] = -1.0
    return out


def _to_scalar_int(val: Any, label: str) -> int:
    """Validate that an AST argument is a scalar integer.

    Args:
        val: Evaluated AST argument value.
        label: Parameter name for error reporting.

    Returns:
        Integer scalar value.
    """
    require(type(val) in (int, float), f"{label} must be int")
    require(
        math.isfinite(float(val)) and float(val).is_integer() and 0 <= val <= 2048,
        f"{label} must be a bounded integer",
    )
    return int(val)


def _to_scalar_float(val: Any, label: str) -> float:
    """Validate that an AST argument is a scalar float.

    Args:
        val: Evaluated AST argument value.
        label: Parameter name for error reporting.

    Returns:
        Float scalar value.
    """
    require(
        type(val) in (int, float),
        f"{label} must be numeric",
    )
    require(
        math.isfinite(float(val)) and abs(float(val)) <= 1e6, f"{label} must be finite and bounded"
    )
    return float(val)


def _as_series(val: Any, length: int) -> FloatArray:
    """Broadcast a scalar or array AST result to a 1-D float array.

    Args:
        val: Numeric scalar or 1-D numpy array.
        length: Expected candle count.

    Returns:
        1-D float64 array of shape ``(length,)``.
    """
    if isinstance(val, np.ndarray):
        return val.astype(np.float64, copy=False)
    return np.full((length,), float(val), dtype=np.float64)


def compute_expression_series(
    candles: Sequence[Mapping[str, Any]],
    expression: str,
) -> list[float]:
    """Safely evaluate a whitelisted causal indicator formula over OHLCV candles.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        expression: Whitelisted arithmetic/indicator expression (for example ``zscore(close, 20)``).

    Returns:
        Aligned list of floats (``nan`` permitted for initial warmup bars).

    Raises:
        InvariantViolationError: If the expression uses forbidden syntax, names, or negative lag.
    """
    require(bool(candles), "candles must be non-empty")
    clean_expr = expression.strip()
    require(bool(clean_expr) and len(clean_expr) <= 512, "expression must be nonempty and bounded")
    try:
        tree = ast.parse(clean_expr, mode="eval")
    except SyntaxError as exc:
        raise InvariantViolationError(f"invalid indicator expression: {exc}") from exc

    stack: list[tuple[ast.AST, int]] = [(tree, 0)]
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        require(count <= 64 and depth <= 12, "expression exceeds complexity limit")
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    n = len(candles)
    opn = np.asarray([float(c["open"]) for c in candles], dtype=np.float64)
    high = np.asarray([float(c["high"]) for c in candles], dtype=np.float64)
    low = np.asarray([float(c["low"]) for c in candles], dtype=np.float64)
    close = np.asarray([float(c["close"]) for c in candles], dtype=np.float64)
    vol = np.asarray([float(c.get("volume", 0.0)) for c in candles], dtype=np.float64)
    env: dict[str, FloatArray] = {
        "open": opn,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
    }

    def _eval_node(node: ast.AST) -> Any:
        """Recursively evaluate one whitelisted AST node.

        Args:
            node: Parsed Python AST node.

        Returns:
            Evaluated float scalar or 1-D numpy float array.
        """
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = cast(int | float, node.value)
            require(
                math.isfinite(float(value)) and abs(float(value)) <= 1e6,
                "invalid numeric literal",
            )
            return float(value)
        if isinstance(node, ast.Name):
            require(node.id in env, "unknown identifier in expression", context={"name": node.id})
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            operand = _eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise InvariantViolationError("unsupported unary operator")
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                with np.errstate(divide="ignore", invalid="ignore"):
                    if isinstance(right, np.ndarray) or isinstance(left, np.ndarray):
                        r_arr = _as_series(right, n)
                        l_arr = _as_series(left, n)
                        return np.where(np.abs(r_arr) > 1e-12, l_arr / r_arr, np.nan)
                    return float(left) / float(right) if abs(float(right)) > 1e-12 else math.nan
            raise InvariantViolationError("unsupported binary operator")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [_eval_node(arg) for arg in node.args]
            require(not node.keywords, "keyword arguments are not allowed in expressions")
            if fn == "ema" and len(args) == 2:
                return _ema_arr(_as_series(args[0], n), _to_scalar_int(args[1], "period"))
            if fn == "sma" and len(args) == 2:
                return _sma_arr(_as_series(args[0], n), _to_scalar_int(args[1], "period"))
            if fn == "rsi" and len(args) == 2:
                return _rsi_arr(_as_series(args[0], n), _to_scalar_int(args[1], "period"))
            if fn == "atr" and len(args) == 1:
                return _atr_arr(high, low, close, _to_scalar_int(args[0], "period"))
            if fn == "vwap" and len(args) == 0:
                return _vwap_arr(high, low, close, vol)
            if fn == "zscore" and len(args) == 2:
                return _zscore_arr(_as_series(args[0], n), _to_scalar_int(args[1], "period"))
            if fn == "roc" and len(args) == 2:
                return _roc_arr(_as_series(args[0], n), _to_scalar_int(args[1], "steps"))
            if fn == "rolling_std" and len(args) == 2:
                return _rolling_std_arr(_as_series(args[0], n), _to_scalar_int(args[1], "period"))
            if fn == "rolling_min" and len(args) == 2:
                return _rolling_min_arr(_as_series(args[0], n), _to_scalar_int(args[1], "period"))
            if fn == "rolling_max" and len(args) == 2:
                return _rolling_max_arr(_as_series(args[0], n), _to_scalar_int(args[1], "period"))
            if fn == "lag" and len(args) == 2:
                return _lag_arr(_as_series(args[0], n), _to_scalar_int(args[1], "steps"))
            if fn == "diff" and len(args) == 2:
                s_arr = _as_series(args[0], n)
                steps = _to_scalar_int(args[1], "steps")
                require(steps >= 1, "diff steps must be >= 1")
                return s_arr - _lag_arr(s_arr, steps)
            if fn == "clip" and len(args) == 3:
                return np.clip(
                    _as_series(args[0], n),
                    _to_scalar_float(args[1], "lo"),
                    _to_scalar_float(args[2], "hi"),
                )
            if fn == "abs" and len(args) == 1:
                return np.abs(_as_series(args[0], n))
            if fn == "macd" and len(args) == 1:
                s_arr = _as_series(args[0], n)
                return _ema_arr(s_arr, 12) - _ema_arr(s_arr, 26)
            if fn == "supertrend" and len(args) == 2:
                return _supertrend_arr(
                    high,
                    low,
                    close,
                    _to_scalar_int(args[0], "period"),
                    _to_scalar_float(args[1], "mult"),
                )
            if fn == "wick_ratio" and len(args) == 0:
                span = high - low
                body = np.abs(close - opn)
                with np.errstate(divide="ignore", invalid="ignore"):
                    return np.where(span > 1e-12, (span - body) / span, 0.0)
            if fn == "causal_fvg" and len(args) == 0:
                return _causal_fvg_arr(high, low)
            raise InvariantViolationError(f"unsupported function in expression: {fn}")
        raise InvariantViolationError(f"disallowed AST node: {type(node).__name__}")

    result = _as_series(_eval_node(tree), n)
    return [float(x) for x in result]
