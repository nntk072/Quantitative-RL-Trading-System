"""Order geometry, structural references, and action-selection contracts."""

from .entries import (
    OrderGeometry,
    TargetReference,
    dynamic_tp,
    place_strategy_order,
    resolve_strategy_entry,
)
from .entry_execution import limit_order_expiry, limit_price_from_atr_offset
from .levels import DEVIATION_KS, deviation_levels, level_near_candles
from .patterns import (
    PATTERN_KEYS,
    pattern_allowed,
    pattern_context,
    pattern_possible_before_stop,
    pattern_stop_bands,
    session_of,
    validate_trade_patterns,
)
from .selection import decode_tp_fractions, decode_tp_mode, decode_tp_selections, validate_tp_levels
from .stops import filter_sl_candidates, manipulation_state, stop_buffer, stop_menu
from .targets import collapse_levels, deviation_candidates, target_menu
from .timeframes import (
    TIMEFRAME_ORDER,
    normalize_timeframe,
    reference_timeframe,
    reference_timeframe_index,
    source_timeframe,
    timeframe_index,
)

__all__ = [
    "OrderGeometry",
    "PATTERN_KEYS",
    "pattern_allowed",
    "pattern_context",
    "pattern_possible_before_stop",
    "pattern_stop_bands",
    "session_of",
    "validate_trade_patterns",
    "DEVIATION_KS",
    "TIMEFRAME_ORDER",
    "TargetReference",
    "collapse_levels",
    "decode_tp_fractions",
    "decode_tp_mode",
    "decode_tp_selections",
    "deviation_candidates",
    "deviation_levels",
    "dynamic_tp",
    "filter_sl_candidates",
    "manipulation_state",
    "normalize_timeframe",
    "level_near_candles",
    "limit_order_expiry",
    "limit_price_from_atr_offset",
    "place_strategy_order",
    "reference_timeframe",
    "reference_timeframe_index",
    "resolve_strategy_entry",
    "stop_buffer",
    "stop_menu",
    "source_timeframe",
    "target_menu",
    "timeframe_index",
    "validate_tp_levels",
]
