"""Safe causal QRL Script Engine supporting plain-English and Pythonic strategy rules."""

from __future__ import annotations

import ast
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from artifacts.invariants import InvariantViolationError, require, require_positive
from features.expressions import (
    _atr_arr,
    _causal_fvg_arr,
    _ema_arr,
    _lag_arr,
    _roc_arr,
    _rolling_max_arr,
    _rolling_min_arr,
    _rolling_std_arr,
    _rsi_arr,
    _sma_arr,
    _supertrend_arr,
    _vwap_arr,
    _zscore_arr,
)

from .tearsheet import build_backtest_tearsheet

FloatArray = NDArray[np.float64]

SCRIPT_TEMPLATES: tuple[dict[str, str], ...] = (
    {
        "id": "ema_rsi_cross",
        "name": "EMA Crossover + RSI",
        "code": (
            "# Plot causal EMAs and trade crossovers with RSI filter\n"
            "fast = ema(close, 9)\n"
            "slow = ema(close, 21)\n"
            "r = rsi(close, 14)\n"
            "plot('EMA 9', fast, pane='main', color='#f59e0b')\n"
            "plot('EMA 21', slow, pane='main', color='#2962ff')\n"
            "risk(pct=1.0, stop_atr=1.5, rr=2.0)\n"
            "buy_when = cross_above(fast, slow) and (r < 70)\n"
            "sell_when = cross_below(fast, slow) and (r > 30)\n"
        ),
    },
    {
        "id": "plain_english_quick",
        "name": "Plain-English Quick Rule",
        "code": (
            "# Write readable rules without Pine Script syntax\n"
            "fast = ema(close, 8)\n"
            "slow = ema(close, 20)\n"
            "plot('Fast EMA', fast, pane='main', color='#26a69a')\n"
            "plot('Slow EMA', slow, pane='main', color='#ef5350')\n"
            "risk(pct=1.0, stop_atr=1.5, rr=2.0)\n"
            "buy when fast crosses above slow\n"
            "sell when fast crosses below slow\n"
        ),
    },
    {
        "id": "vwap_fvg_pullback",
        "name": "VWAP + FVG Pullback",
        "code": (
            "# Trade causal 3-bar Fair Value Gaps aligned with VWAP\n"
            "v = vwap()\n"
            "fvg = causal_fvg()\n"
            "plot('VWAP', v, pane='main', color='#a855f7')\n"
            "risk(pct=1.0, stop_atr=1.6, rr=2.2)\n"
            "buy_when = (close > v) and (fvg > 0)\n"
            "sell_when = (close < v) and (fvg < 0)\n"
        ),
    },
    {
        "id": "bollinger_mr",
        "name": "Bollinger Mean Reversion",
        "code": (
            "# Fade 2-sigma extremes back toward the causal 20-bar mean\n"
            "mid = sma(close, 20)\n"
            "sd = rolling_std(close, 20)\n"
            "upper = mid + 2.0 * sd\n"
            "lower = mid - 2.0 * sd\n"
            "plot('BB Mid', mid, pane='main', color='#38bdf8')\n"
            "risk(pct=0.8, stop_atr=1.4, rr=1.8)\n"
            "buy when close crosses below lower\n"
            "sell when close crosses above upper\n"
        ),
    },
)

_CROSS_ABOVE_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s+crosses\s+above\s+([A-Za-z0-9_\.]+)",
    re.IGNORECASE,
)
_CROSS_BELOW_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s+crosses\s+below\s+([A-Za-z0-9_\.]+)",
    re.IGNORECASE,
)
_BUY_WHEN_RE = re.compile(r"^(\s*)buy\s+when\s+(.+)$", re.IGNORECASE)
_SELL_WHEN_RE = re.compile(r"^(\s*)sell\s+when\s+(.+)$", re.IGNORECASE)


def _split_code_and_comment(line: str) -> tuple[str, str]:
    """Split a source line into active code and trailing ``#`` comment outside quotes.

    Args:
        line: Single source line.

    Returns:
        Tuple of ``(code_part, comment_part)``.
    """
    quote: str | None = None
    for idx, ch in enumerate(line):
        if quote is not None:
            if ch == quote and (idx == 0 or line[idx - 1] != "\\"):
                quote = None
            continue
        if ch in {"'", '"'}:
            quote = ch
        elif ch == "#":
            return line[:idx], line[idx:]
    return line, ""


def _replace_outside_quotes(text: str, pattern: re.Pattern[str], repl: str) -> str:
    """Apply a regex replacement only to segments outside single/double quotes.

    Args:
        text: Code segment without comments.
        pattern: Compiled regex pattern.
        repl: Replacement template string.

    Returns:
        Transformed code segment.
    """
    parts = re.split(r"('(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\")", text)
    for idx in range(0, len(parts), 2):
        parts[idx] = pattern.sub(repl, parts[idx])
    return "".join(parts)


def _normalize_plain_english(code: str) -> str:
    """Normalize readable plain-English rule lines into valid Python assignment syntax.

    Args:
        code: Raw user script text.

    Returns:
        Normalized Pythonic DSL text ready for restricted AST parsing.
    """
    out_lines: list[str] = []
    for raw_line in code.splitlines():
        code_part, comment_part = _split_code_and_comment(raw_line)
        if not code_part.strip():
            out_lines.append(raw_line)
            continue
        code_part = _BUY_WHEN_RE.sub(r"\1buy_when = \2", code_part)
        code_part = _SELL_WHEN_RE.sub(r"\1sell_when = \2", code_part)
        code_part = _replace_outside_quotes(code_part, _CROSS_ABOVE_RE, r"cross_above(\1, \2)")
        code_part = _replace_outside_quotes(code_part, _CROSS_BELOW_RE, r"cross_below(\1, \2)")
        out_lines.append(f"{code_part}{comment_part}")
    return "\n".join(out_lines)


def _cross_above_arr(a: FloatArray, b: FloatArray) -> FloatArray:
    """Compute a strictly causal crossover series (``1.0`` when ``a`` crosses above ``b``).

    Args:
        a: Primary series array.
        b: Reference series array.

    Returns:
        Float array containing ``1.0`` on crossover bars and ``0.0`` otherwise.
    """
    out = np.zeros(a.shape, dtype=np.float64)
    if a.size < 2:
        return out
    prev_ok = np.isfinite(a[:-1]) & np.isfinite(b[:-1])
    curr_ok = np.isfinite(a[1:]) & np.isfinite(b[1:])
    crossed = prev_ok & curr_ok & (a[:-1] <= b[:-1]) & (a[1:] > b[1:])
    out[1:] = np.where(crossed, 1.0, 0.0)
    return out


def _cross_below_arr(a: FloatArray, b: FloatArray) -> FloatArray:
    """Compute a strictly causal crossunder series (``1.0`` when ``a`` crosses below ``b``).

    Args:
        a: Primary series array.
        b: Reference series array.

    Returns:
        Float array containing ``1.0`` on crossunder bars and ``0.0`` otherwise.
    """
    out = np.zeros(a.shape, dtype=np.float64)
    if a.size < 2:
        return out
    prev_ok = np.isfinite(a[:-1]) & np.isfinite(b[:-1])
    curr_ok = np.isfinite(a[1:]) & np.isfinite(b[1:])
    crossed = prev_ok & curr_ok & (a[:-1] >= b[:-1]) & (a[1:] < b[1:])
    out[1:] = np.where(crossed, 1.0, 0.0)
    return out


def _to_array(val: Any, length: int) -> FloatArray:
    """Convert a scalar, bool, or ndarray value to a 1-D float64 array.

    Args:
        val: Numeric, boolean, or numpy array value.
        length: Expected candle count.

    Returns:
        1-D float64 array of shape ``(length,)``.
    """
    if isinstance(val, np.ndarray):
        return np.asarray(val, dtype=np.float64)
    if isinstance(val, bool):
        return np.full((length,), 1.0 if val else 0.0, dtype=np.float64)
    return np.full((length,), float(val), dtype=np.float64)


def _to_scalar_int(val: Any, label: str) -> int:
    """Validate that an AST argument is a scalar integer.

    Args:
        val: Evaluated AST argument.
        label: Parameter name for error context.

    Returns:
        Integer value.
    """
    require(
        isinstance(val, int | float) and not isinstance(val, np.ndarray | bool),
        f"{label} must be an integer scalar",
    )
    return int(val)


def _to_scalar_float(val: Any, label: str) -> float:
    """Validate that an AST argument is a scalar float.

    Args:
        val: Evaluated AST argument.
        label: Parameter name for error context.

    Returns:
        Float value.
    """
    require(
        isinstance(val, int | float) and not isinstance(val, np.ndarray | bool),
        f"{label} must be a numeric scalar",
    )
    return float(val)


def _execute_ast(
    candles: Sequence[Mapping[str, Any]],
    tree: ast.Module,
) -> tuple[list[dict[str, Any]], FloatArray, FloatArray, dict[str, float]]:
    """Execute a validated AST module against OHLCV candles without lookahead.

    Args:
        candles: Chronologically ordered OHLCV bar dictionaries.
        tree: Parsed Python ``ast.Module`` from normalized script code.

    Returns:
        Tuple of ``(plots, buy_flags, sell_flags, risk_config)``.
    """
    n = len(candles)
    timestamps = [int(c["time"]) for c in candles]
    opn = np.asarray([float(c["open"]) for c in candles], dtype=np.float64)
    high = np.asarray([float(c["high"]) for c in candles], dtype=np.float64)
    low = np.asarray([float(c["low"]) for c in candles], dtype=np.float64)
    close = np.asarray([float(c["close"]) for c in candles], dtype=np.float64)
    vol = np.asarray([float(c.get("volume", 0.0)) for c in candles], dtype=np.float64)

    env: dict[str, Any] = {
        "open": opn,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
        "true": True,
        "false": False,
    }
    plots: list[dict[str, Any]] = []
    risk_cfg: dict[str, float] = {"pct": 1.0, "stop_atr": 1.5, "rr": 2.0}

    def _eval(node: ast.AST) -> Any:
        """Evaluate one whitelisted AST expression node.

        Args:
            node: Python AST expression node.

        Returns:
            Scalar literal or 1-D numpy float array.
        """
        if isinstance(node, ast.Constant):
            require(
                isinstance(node.value, int | float | bool | str),
                "unsupported constant type in script",
            )
            return node.value
        if isinstance(node, ast.Name):
            require(not node.id.startswith("__"), "dunder names are forbidden")
            if node.id not in env:
                raise InvariantViolationError(f"unknown script variable: {node.id}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.Not):
                arr = _to_array(operand, n)
                return np.where(np.isfinite(arr) & (arr == 0.0), 1.0, 0.0)
            raise InvariantViolationError("unsupported unary operator in script")
        if isinstance(node, ast.BinOp):
            left = _to_array(_eval(node.left), n)
            right = _to_array(_eval(node.right), n)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                with np.errstate(divide="ignore", invalid="ignore"):
                    return np.where(np.abs(right) > 1e-12, left / right, np.nan)
            raise InvariantViolationError("unsupported binary operator in script")
        if isinstance(node, ast.BoolOp):
            vals = [_to_array(_eval(v), n) > 0.0 for v in node.values]
            acc = vals[0]
            for nxt in vals[1:]:
                if isinstance(node.op, ast.And):
                    acc = acc & nxt
                elif isinstance(node.op, ast.Or):
                    acc = acc | nxt
                else:
                    raise InvariantViolationError("unsupported boolean operator in script")
            return np.where(acc, 1.0, 0.0)
        if isinstance(node, ast.Compare):
            left = _to_array(_eval(node.left), n)
            mask = np.ones((n,), dtype=bool)
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                right = _to_array(_eval(comparator), n)
                if isinstance(op, ast.Gt):
                    step = left > right
                elif isinstance(op, ast.GtE):
                    step = left >= right
                elif isinstance(op, ast.Lt):
                    step = left < right
                elif isinstance(op, ast.LtE):
                    step = left <= right
                elif isinstance(op, ast.Eq):
                    step = np.isclose(left, right, equal_nan=False)
                elif isinstance(op, ast.NotEq):
                    step = ~np.isclose(left, right, equal_nan=False)
                else:
                    raise InvariantViolationError("unsupported comparison operator in script")
                mask = mask & np.isfinite(left) & np.isfinite(right) & step
                left = right
            return np.where(mask, 1.0, 0.0)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise InvariantViolationError("only direct function calls are allowed")
            fn_name = node.func.id
            args = [_eval(a) for a in node.args]
            kwargs = {str(kw.arg): _eval(kw.value) for kw in node.keywords if kw.arg is not None}
            return _dispatch_call(fn_name, args, kwargs)
        raise InvariantViolationError(f"forbidden expression syntax: {type(node).__name__}")

    def _dispatch_call(name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        """Dispatch a whitelisted causal indicator or script directive call.

        Args:
            name: Function identifier.
            args: Evaluated positional arguments.
            kwargs: Evaluated keyword arguments.

        Returns:
            Series array or ``None`` for side-effect directives (``plot``, ``risk``).
        """
        fn = name.lower()
        if fn == "ema":
            require(len(args) == 2, "ema(series, period) requires 2 arguments")
            return _ema_arr(_to_array(args[0], n), _to_scalar_int(args[1], "period"))
        if fn == "sma":
            require(len(args) == 2, "sma(series, period) requires 2 arguments")
            return _sma_arr(_to_array(args[0], n), _to_scalar_int(args[1], "period"))
        if fn == "rsi":
            require(len(args) == 2, "rsi(series, period) requires 2 arguments")
            return _rsi_arr(_to_array(args[0], n), _to_scalar_int(args[1], "period"))
        if fn == "atr":
            period = _to_scalar_int(args[0], "period") if args else 14
            return _atr_arr(high, low, close, period)
        if fn == "vwap":
            return _vwap_arr(high, low, close, vol)
        if fn == "supertrend":
            period = _to_scalar_int(args[0], "period") if len(args) >= 1 else 10
            mult = _to_scalar_float(args[1], "mult") if len(args) >= 2 else 3.0
            return _supertrend_arr(high, low, close, period, mult)
        if fn == "zscore":
            require(len(args) == 2, "zscore(series, period) requires 2 arguments")
            return _zscore_arr(_to_array(args[0], n), _to_scalar_int(args[1], "period"))
        if fn == "roc":
            require(len(args) == 2, "roc(series, steps) requires 2 arguments")
            return _roc_arr(_to_array(args[0], n), _to_scalar_int(args[1], "steps"))
        if fn == "lag":
            require(len(args) == 2, "lag(series, steps) requires 2 arguments")
            return _lag_arr(_to_array(args[0], n), _to_scalar_int(args[1], "steps"))
        if fn == "rolling_min":
            require(len(args) == 2, "rolling_min(series, period) requires 2 arguments")
            return _rolling_min_arr(_to_array(args[0], n), _to_scalar_int(args[1], "period"))
        if fn == "rolling_max":
            require(len(args) == 2, "rolling_max(series, period) requires 2 arguments")
            return _rolling_max_arr(_to_array(args[0], n), _to_scalar_int(args[1], "period"))
        if fn == "rolling_std":
            require(len(args) == 2, "rolling_std(series, period) requires 2 arguments")
            return _rolling_std_arr(_to_array(args[0], n), _to_scalar_int(args[1], "period"))
        if fn == "causal_fvg":
            return _causal_fvg_arr(high, low)
        if fn == "cross_above":
            require(len(args) == 2, "cross_above(a, b) requires 2 arguments")
            return _cross_above_arr(_to_array(args[0], n), _to_array(args[1], n))
        if fn == "cross_below":
            require(len(args) == 2, "cross_below(a, b) requires 2 arguments")
            return _cross_below_arr(_to_array(args[0], n), _to_array(args[1], n))
        if fn == "abs":
            require(len(args) == 1, "abs(x) requires 1 argument")
            return np.abs(_to_array(args[0], n))
        if fn == "min":
            require(len(args) == 2, "min(a, b) requires 2 arguments")
            return np.minimum(_to_array(args[0], n), _to_array(args[1], n))
        if fn == "max":
            require(len(args) == 2, "max(a, b) requires 2 arguments")
            return np.maximum(_to_array(args[0], n), _to_array(args[1], n))
        if fn == "clip":
            require(len(args) == 3, "clip(x, lo, hi) requires 3 arguments")
            return np.clip(
                _to_array(args[0], n),
                _to_scalar_float(args[1], "lo"),
                _to_scalar_float(args[2], "hi"),
            )
        if fn == "plot":
            require(len(args) >= 2, "plot(title, series, ...) requires title and series")
            title = str(args[0]).strip() or f"Plot {len(plots) + 1}"
            series = _to_array(args[1], n)
            pane = "main" if str(kwargs.get("pane", "main")).lower() == "main" else "sub"
            color = str(kwargs.get("color", "#2962ff"))
            values = [
                round(float(v), 6) if math.isfinite(float(v)) else None for v in series.tolist()
            ]
            plots.append(
                {
                    "name": title,
                    "pane": pane,
                    "color": color,
                    "timestamps": timestamps,
                    "values": values,
                }
            )
            return None
        if fn == "risk":
            if "pct" in kwargs:
                risk_cfg["pct"] = max(0.05, min(20.0, _to_scalar_float(kwargs["pct"], "pct")))
            if "stop_atr" in kwargs:
                risk_cfg["stop_atr"] = max(
                    0.2, min(10.0, _to_scalar_float(kwargs["stop_atr"], "stop_atr"))
                )
            if "rr" in kwargs:
                risk_cfg["rr"] = max(0.2, min(15.0, _to_scalar_float(kwargs["rr"], "rr")))
            return None
        raise InvariantViolationError(f"unsupported function in script: {name}")

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            require(len(stmt.targets) == 1, "only single-target assignment is allowed")
            target = stmt.targets[0]
            if not isinstance(target, ast.Name):
                raise InvariantViolationError("assignment target must be a variable name")
            require(not target.id.startswith("__"), "dunder names are forbidden")
            env[target.id] = _eval(stmt.value)
        elif isinstance(stmt, ast.Expr):
            _eval(stmt.value)
        else:
            raise InvariantViolationError(f"forbidden statement syntax: {type(stmt).__name__}")

    buy_flags = (
        _to_array(env["buy_when"], n) if "buy_when" in env else np.zeros((n,), dtype=np.float64)
    )
    sell_flags = (
        _to_array(env["sell_when"], n) if "sell_when" in env else np.zeros((n,), dtype=np.float64)
    )
    return plots, buy_flags, sell_flags, risk_cfg


def run_qrl_script(
    candles: Sequence[Mapping[str, Any]],
    code: str,
    *,
    initial_equity: float = 100_000.0,
) -> dict[str, Any]:
    """Validate, causally audit, plot, and backtest a plain-English/Pythonic QRL script.

    Args:
        candles: Chronologically ordered OHLCV candle dicts (minimum 10 bars).
        code: Raw script text (supports ``buy when ...`` and ``crosses above/below`` syntax).
        initial_equity: Positive starting account equity in USD.

    Returns:
        Dictionary containing ``plots``, ``signals``, ``trades``, ``equity_curve``,
        ``valuation``, ``tearsheet``, ``causal_passed``, ``risk_config``, and ``sha256``.

    Raises:
        InvariantViolationError: If syntax is forbidden, empty, or candles are insufficient.
    """
    require(len(candles) >= 10, "at least 10 candles are required to run a script")
    init_eq = require_positive(initial_equity, "initial_equity")
    raw_code = code.strip()
    require(bool(raw_code), "script code must be non-empty")

    normalized = _normalize_plain_english(raw_code)
    try:
        tree = ast.parse(normalized, mode="exec")
    except SyntaxError as exc:
        raise InvariantViolationError(f"script syntax error: {exc}") from exc

    plots, buy_flags, sell_flags, risk_cfg = _execute_ast(candles, tree)

    # Causal Leakage Proof: re-evaluate on truncated prefix candles[:mid]
    mid = max(10, min(len(candles) - 1, len(candles) // 2))
    causal_passed = True
    try:
        p_plots, p_buy, p_sell, _ = _execute_ast(candles[:mid], tree)
        if abs(float(p_buy[mid - 1]) - float(buy_flags[mid - 1])) > 1e-9:
            causal_passed = False
        if abs(float(p_sell[mid - 1]) - float(sell_flags[mid - 1])) > 1e-9:
            causal_passed = False
        for full_p, pref_p in zip(plots, p_plots, strict=True):
            fv = full_p["values"][mid - 1]
            pv = pref_p["values"][mid - 1]
            if (fv is None) != (pv is None):
                causal_passed = False
                break
            if fv is not None and pv is not None and abs(float(fv) - float(pv)) > 1e-9:
                causal_passed = False
                break
    except Exception:
        causal_passed = False

    from .strategy_builder import NoCodeStrategySpec, RuleCondition, evaluate_custom_strategy

    spec = NoCodeStrategySpec(
        name="script",
        long_rules=(RuleCondition("buy_signal", ">", 0.0),),
        short_rules=(RuleCondition("sell_signal", ">", 0.0),),
        initial_equity=init_eq,
        risk_per_trade_pct=risk_cfg["pct"] / 100.0,
        stop_atr_mult=risk_cfg["stop_atr"],
        rr_ratio=risk_cfg["rr"],
    )
    result = evaluate_custom_strategy(
        candles,
        spec,
        extra_indicators={
            "buy_signal": buy_flags.tolist(),
            "sell_signal": sell_flags.tolist(),
        },
    )
    signals = [
        {
            "bar_idx": idx,
            "time": int(bar["time"]),
            "price": float(bar["close"]),
            "side": "buy" if buy_flags[idx] > 0 else "sell",
        }
        for idx, bar in enumerate(candles)
        if buy_flags[idx] > 0 or sell_flags[idx] > 0
    ]
    tearsheet = build_backtest_tearsheet(init_eq, result["equity_curve"], result["trades"])
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return {
        "plots": plots,
        "signals": signals,
        "trades": result["trades"],
        "equity_curve": result["equity_curve"],
        "valuation": result["valuation"],
        "events": result["events"],
        "strategy_sha256": result["strategy_sha256"],
        "execution_model": result["execution_model"],
        "tearsheet": tearsheet,
        "causal_passed": causal_passed,
        "risk_config": risk_cfg,
        "normalized_code": normalized,
        "sha256": digest,
    }
