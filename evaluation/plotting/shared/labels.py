"""Readable names for identifiers that appear on figures.

A figure is read by people, so no raw identifier such as ``price_only_m1``,
``ladder_a4a_entry_fsm_hidden__seed42``, ``M5_ifvg_bull_low`` or ``swing_high_1``
is drawn as text. Plotting code passes each identifier through :func:`display_label`,
which uses an explicit catalogue for runs, variants, setups, rewards, baselines and
gate statuses, and a small grammar for feature names. Text that is already readable
comes back unchanged, so applying the function twice gives the same result.
"""

from __future__ import annotations

import re
from collections.abc import Callable

RUN_LABELS: dict[str, str] = {
    # Four-arm study (v103): the arm key -> what the agent is given and how it acts.
    "price_only_m1": "Price-only, M1 bars (control)",
    "setup_m1": "Setup actions, M1 bars",
    "setup_mtf_masked_history": "Setup actions, multi-timeframe, HTF history masked",
    "setup_mtf_completed_history": "Setup actions, multi-timeframe, completed HTF history",
    # v102 pilot variants (docs/reference/model_variants.md, the "Changes" column).
    "ladder_a0_flat": "Reference policy, no learned stops",
    "ladder_a1_sl": "Learned stop-loss",
    "ladder_a2_tp": "Learned take-profit",
    "ladder_a3_multi_tp": "Learned multiple take-profits",
    "ladder_a4b_entry_fsm": "Entry state machine, visible state",
    "ladder_a4a_entry_fsm_hidden": "Entry state machine, hidden state",
    # Supervised meta-labelling controls: feature set (B = M1 only, C = all timeframes) and model.
    "b_logistic": "Logistic regression, M1 features",
    "b_gbdt": "Gradient boosting, M1 features",
    "c_logistic": "Logistic regression, all timeframes",
    "c_gbdt": "Gradient boosting, all timeframes",
    # Non-learning baselines.
    "always_no_trade": "Always no trade",
    "buy_and_hold": "Buy and hold",
    "ema_macd_rsi": "EMA, MACD and RSI rules",
    "random_eligible_setup": "Random eligible setup",
    "session_momentum": "Session momentum",
    # Trade-idea setup families (the entry ideas the replay names).
    "po3": "PO3",
    "order_block": "Order block",
    "standard_deviation": "Swing retracement",
    "fvg_retest": "FVG retest",
    "ifvg_retest": "IFVG retest",
    "ifvg_unretested": "IFVG, unretested",
    # Reward components, reported per 1,000 training steps.
    "pnl_per_1k": "PnL per 1,000 steps",
    "equity_growth_per_1k": "Equity growth per 1,000 steps",
    "survival_per_1k": "Survival reward per 1,000 steps",
    "breach_per_1k": "Breaches per 1,000 steps",
    # Survival campaigns.
    "canonical": "Canonical campaign",
    "control": "Control campaign",
    # Gate statuses shown in tables and legends.
    "PASS_ACTIVE": "passes gate, active",
    "FAIL_SURVIVAL": "fails survival gate",
    "not_run": "not run",
    # Trade direction and the feature family with no timeframe prefix.
    "entry_long": "Long entry",
    "entry_short": "Short entry",
    "none": "No timeframe prefix",
    # Architecture diagram packages.
    "market_data": "Market data",
    "integrations / mt5": "Integrations (MT5)",
}

# Words used when a feature name is built from tokens.
TERMS: dict[str, str] = {
    "fvg": "FVG",
    "ifvg": "IFVG",
    "po3": "PO3",
    "bull": "bullish",
    "bear": "bearish",
    "dist": "distance",
    "distance": "distance",
    "ret": "return",
    "ema": "EMA",
    "atr": "ATR",
    "macd": "MACD",
    "rsi": "RSI",
    "di": "DI",
    "vwap": "VWAP",
    "bb": "Bollinger band",
    "stoch": "stochastic",
    "asian": "Asia",
    "london": "London",
    "lon": "London",
    "ny": "New York",
    "prev": "previous",
    "lastweek": "last week",
    "yesterday": "yesterday",
    "ct": "Chicago time",
    "q": "quarter",
    "swing": "swing",
    "sweep": "sweep",
    "swept": "swept",
    "high": "high",
    "low": "low",
    "open": "open",
    "close": "close",
    "mid": "mid",
    "range": "range",
    "retest": "retest",
    "unretested": "unretested",
    "confirmed": "confirmed",
    "manipulation": "manipulation",
    "active": "active",
    "price": "price",
    "entry": "entry",
    "idea": "idea",
    "level": "level",
    "velocity": "velocity",
    "wick": "wick",
    "candidate": "candidate",
    "pivot": "pivot",
    "age": "age",
    "bars": "bars",
    "reachable": "reachable",
    "minus": "minus",
    "plus": "plus",
    "in": "inside",
    "at": "at",
    "upper": "upper",
    "lower": "lower",
    "inner": "inner",
    "outer": "outer",
    "unswept": "unswept",
    "session": "session",
}

_TIMEFRAME = re.compile(r"^(?P<tf>M1|M3|M5|M10|M15|M30|H1|H4|D1|W1)_(?P<rest>.+)$")
_SESSION = {"asian": "Asia", "london": "London", "ny": "New York"}
_SEED = re.compile(r"^(?P<head>.+?)(?:__|_|\s)?seed ?(?P<seed>\d+)$")
_NUMBERED = re.compile(r"^(?P<head>.+?) (?P<seed>\d{1,3})$")
_SEED_ONLY = re.compile(r"^seed ?(?P<seed>\d+)$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+$")

# Feature names with a fixed reading. The legacy ``swing_{high,low}_{1,2,3}`` columns are the
# v102 cache's price levels; slot 1 is read as the newest, as in the current candidate slots.
_EXACT_FEATURES: dict[str, str] = {
    "dist_to_swing_high_atr": "distance to swing high (ATR)",
    "dist_to_swing_low_atr": "distance to swing low (ATR)",
    "vwap_dist": "distance to VWAP",
    "reachable_r": "reachable reward (take-profit ÷ stop)",
    "stoch_d": "stochastic %D",
    "stoch_k": "stochastic %K",
    "bb_mid": "Bollinger middle band",
    "asian_range": "Asia session range",
    "sweep_velocity_bullish": "bullish sweep velocity",
    "sweep_velocity_bearish": "bearish sweep velocity",
    "last_swing_high": "last swing high",
    "last_swing_low": "last swing low",
    "swing_high_1": "newest swing high (price)",
    "swing_high_2": "second newest swing high (price)",
    "swing_high_3": "third newest swing high (price)",
    "swing_low_1": "newest swing low (price)",
    "swing_low_2": "second newest swing low (price)",
    "swing_low_3": "third newest swing low (price)",
}


def _side(word: str) -> str:
    """Return the adjective for a side word: ``bull`` -> ``bullish``, ``bear`` -> ``bearish``.

    Args:
        word: Side token, ``bull`` or ``bear``.

    Returns:
        Adjective for the side word.
    """
    return TERMS[word]


def _fvg(word: str) -> str:
    """Return the gap name for ``fvg`` or ``ifvg``.

    Args:
        word: Gap token, ``fvg`` or ``ifvg``.

    Returns:
        Gap name for the word.
    """
    return TERMS[word]


def _session_level(match: re.Match[str]) -> str:
    """Read ``asian_ct_close`` as an Asia session close in Chicago time.

    Args:
        match: Regex match from the feature pattern.

    Returns:
        Readable name for the session level.
    """
    return f"{_SESSION[match.group(1)]} session {match.group(2)} (Chicago time)"


def _previous_level(match: re.Match[str]) -> str:
    """Read ``yesterday_high`` or ``lastweek_low`` as a previous day or week level.

    Args:
        match: Regex match from the feature pattern.

    Returns:
        Readable name for the previous day or week level.
    """
    when = "yesterday's" if match.group(1) == "yesterday" else "last week's"
    return f"{when} {match.group(2)}"


def _quarter_level(match: re.Match[str]) -> str:
    """Read ``yesterday_q_upper_inner`` as a previous-day quarter level.

    Args:
        match: Regex match from the feature pattern.

    Returns:
        Readable name for the quarter level.
    """
    when = "yesterday" if match.group(1) == "yesterday" else "last week"
    return f"{when} quarter {match.group(2)} {match.group(3)} level"


def _gap_in(match: re.Match[str]) -> str:
    """Read ``fvg_in_bear`` as price being inside a bearish gap.

    Args:
        match: Regex match from the feature pattern.

    Returns:
        Readable name for price inside the gap.
    """
    return f"inside {_side(match.group(2))} {_fvg(match.group(1))}"


def _price_in(match: re.Match[str]) -> str:
    """Read ``price_in_ifvg_bull`` as price being inside a bullish inverted gap.

    Args:
        match: Regex match from the feature pattern.

    Returns:
        Readable name for price inside the inverted gap.
    """
    return f"price inside {_side(match.group(2))} {_fvg(match.group(1))}"


_FEATURE_READERS: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], str]], ...] = (
    (re.compile(r"^ret_(\d+)$"), lambda m: f"return over {m.group(1)} bars"),
    (re.compile(r"^ema_(\d+)_dist$"), lambda m: f"EMA-{m.group(1)} distance"),
    (re.compile(r"^ema_(\d+)$"), lambda m: f"EMA-{m.group(1)}"),
    (re.compile(r"^atr_(\d+)$"), lambda m: f"ATR ({m.group(1)}-bar)"),
    (re.compile(r"^(asian|london|ny)_ct_(open|high|low|close)$"), _session_level),
    (re.compile(r"^(yesterday|lastweek)_(high|low)$"), _previous_level),
    (re.compile(r"^prev_ny_(high|low)$"), lambda m: f"previous New York session {m.group(1)}"),
    (re.compile(r"^(yesterday|lastweek)_q_(upper|lower)_(inner|outer)$"), _quarter_level),
    (
        re.compile(r"^price_to_(asian|london|ny)_(high|low)_atr$"),
        lambda m: f"price to {_SESSION[m.group(1)]} {m.group(2)} distance (ATR)",
    ),
    (re.compile(r"^price_in_(fvg|ifvg)_(bull|bear)$"), _price_in),
    (re.compile(r"^(fvg|ifvg)_in_(bull|bear)$"), _gap_in),
    (
        re.compile(r"^(fvg|ifvg)_(bull|bear)_distance_atr$"),
        lambda m: f"{_side(m.group(2))} {_fvg(m.group(1))} distance (ATR)",
    ),
    (
        re.compile(r"^(fvg|ifvg)_(bull|bear)_dist$"),
        lambda m: f"distance to {_side(m.group(2))} {_fvg(m.group(1))}",
    ),
    (
        re.compile(r"^(fvg|ifvg)_(bull|bear)_(low|high)$"),
        lambda m: f"{_side(m.group(2))} {_fvg(m.group(1))} {m.group(3)}",
    ),
    (
        re.compile(r"^(fvg|ifvg)_(bull|bear)_retest_confirmed_at_t$"),
        lambda m: f"{_side(m.group(2))} {_fvg(m.group(1))} retest confirmed at bar t",
    ),
    (
        re.compile(r"^(fvg|ifvg)_retest_(bull|bear)$"),
        lambda m: f"{_side(m.group(2))} {_fvg(m.group(1))} retest",
    ),
    (
        re.compile(r"^po3_manipulation_(active|high|low)$"),
        lambda m: f"PO3 manipulation {m.group(1)}",
    ),
    (re.compile(r"^sweep_(high|low)$"), lambda m: f"swept {m.group(1)} level"),
    (re.compile(r"^(minus|plus)_di$"), lambda m: f"{m.group(1)} DI"),
    (
        re.compile(r"^entry_idea_(\w+?)_(long|short)$"),
        lambda m: f"entry idea: {_words(m.group(1))}, {m.group(2)}",
    ),
)


def _capitalise(text: str) -> str:
    """Upper-case the first letter, leaving the rest of the text unchanged.

    Args:
        text: Text to capitalise.

    Returns:
        Text with its first letter capitalised.
    """
    return text[:1].upper() + text[1:]


def _words(rest: str) -> str:
    """Join the known words of an underscore name, keeping unknown tokens as they are.

    Args:
        rest: Feature name without its timeframe prefix.

    Returns:
        Readable words for the name.
    """
    return " ".join(TERMS.get(token, token) for token in rest.split("_") if token)


def _read_feature(rest: str) -> str:
    """Return the reader's name for a feature without its timeframe prefix.

    Args:
        rest: Feature name without its timeframe prefix.

    Returns:
        Readable name for the feature.
    """
    if rest in _EXACT_FEATURES:
        return _EXACT_FEATURES[rest]
    for pattern, reader in _FEATURE_READERS:
        match = pattern.fullmatch(rest)
        if match is not None:
            return reader(match)
    return _words(rest)


def feature_label(name: str) -> str:
    """Return the reader's name for a feature column, such as ``M5_ifvg_bull_low``.

    A timeframe prefix stays in front, so ``M5_ifvg_bull_low`` reads "M5 bullish IFVG low".
    Names the grammar does not know are read word by word.

    Args:
        name: Feature column name, with an optional timeframe prefix.

    Returns:
        The readable name.
    """
    match = _TIMEFRAME.fullmatch(name)
    if match is None:
        return _capitalise(_read_feature(name))
    return _capitalise(f"{match.group('tf')} {_read_feature(match.group('rest'))}")


def display_label(identifier: str) -> str:
    """Return the readable form of an identifier, or the text itself when it is already readable.

    Args:
        identifier: A run key, variant, setup, reward, baseline, status, feature column, or text.

    Returns:
        The label to draw on a figure.
    """
    text = identifier.strip()
    if text in RUN_LABELS:
        return RUN_LABELS[text]
    seed = _SEED.fullmatch(text) or _NUMBERED.fullmatch(text)
    if seed is not None and seed.group("head") in RUN_LABELS:
        return f"{RUN_LABELS[seed.group('head')]}, seed {seed.group('seed')}"
    only_seed = _SEED_ONLY.fullmatch(text)
    if only_seed is not None:
        return f"Seed {only_seed.group('seed')}"
    if text in TERMS:
        return _capitalise(TERMS[text])
    if _IDENTIFIER.fullmatch(text):
        return feature_label(text)
    return text


def header_label(identifier: str) -> str:
    """Return :func:`display_label` with its first letter capitalised, for table headers and row names.

    Args:
        identifier: Column or row name to show.

    Returns:
        The label in sentence case; acronyms such as PnL keep their capitals.
    """
    text = display_label(identifier)
    return text[:1].upper() + text[1:]
