"""Fixed-seed environment tapes for the native environment differential (NATIVE-ENVIRONMENT).

Each case carries bars, feature rows, optional session identifiers, a spec and an action tape of
explicit intents. ``build_document`` runs the Python reference on every case and stores the expected
records and ledger next to the inputs. The Rust test replays the same inputs and must match.
"""

from __future__ import annotations

import json
import random
from typing import Any

from tests.unit.native_environment.reference_env_oracle import run_reference

SCHEMA_VERSION = "native_environment_differential.v1"
SEMANTICS_VERSION = "native-environment.v1"
BASE_TIME_NS = 1_736_000_000_000_000_000
MINUTE_NS = 60_000_000_000
TICK_SIZE_PRICE = 0.25
GENERATOR = "tests/unit/native_environment/reference_env_oracle.py"


def _execution(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "mode": "bar_reference",
        "cents_per_tick_per_lot": 2_500,
        "commission_cents_per_lot": 35_000,
        "lot_rule": {"min_lots": 1, "max_lots": 10, "step_lots": 1},
        "default_spread_ticks": 2,
        "protective_slippage_ticks": 1,
        "market_slippage_ticks": 1,
        "liquidity_cap_lots": None,
        "terminal": "liquidate",
        "starting_cash_cents": 1_000_000_000,
    }
    config.update(overrides)
    return config


def _spec(
    *,
    window: int = 4,
    width: int = 2,
    reward: dict[str, Any] | None = None,
    **execution: Any,
) -> dict[str, Any]:
    return {
        "execution": _execution(**execution),
        "obs_window": window,
        "feature_width": width,
        "tick_size_price": TICK_SIZE_PRICE,
        "reward": reward or {"kind": "equity_log_growth", "scale": 100.0},
    }


def _bars(seed: int, count: int, start_ticks: int = 80_000) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    price = start_ticks
    bars: list[dict[str, Any]] = []
    for index in range(count):
        open_ = price
        close = max(4, open_ + rng.randint(-12, 12))
        high = max(open_, close) + rng.randint(0, 6)
        low = max(1, min(open_, close) - rng.randint(0, 6))
        time_ns = BASE_TIME_NS + index * MINUTE_NS
        bars.append(
            {
                "time_ns": time_ns,
                "seq": 0,
                "close_time_ns": time_ns + MINUTE_NS,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "spread_ticks": 2,
            }
        )
        price = close
    return bars


def _features(seed: int, count: int, width: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[round(rng.uniform(-2.0, 2.0), 6) for _ in range(width)] for _ in range(count)]


def _hold(count: int) -> list[dict[str, Any]]:
    return [{"kind": "hold"} for _ in range(count)]


def _enter(side: str, lots: int, stop: int, target: int) -> dict[str, Any]:
    return {"kind": "enter", "side": side, "lots": lots, "stop_ticks": stop, "target_ticks": target}


def _case(
    name: str,
    spec: dict[str, Any],
    bars: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    seed: int,
    sessions: list[int] | None = None,
    days: list[int] | None = None,
) -> dict[str, Any]:
    case: dict[str, Any] = {
        "name": name,
        "seed": seed,
        "spec": spec,
        "bars": bars,
        "features": _features(seed + 1000, len(bars), spec["feature_width"]),
        "session_ids": sessions,
        "actions": actions,
    }
    if days is not None:
        # Day identifiers are added only where a case uses them, so earlier cases keep their inputs.
        case["day_ids"] = days
    return case


def _day_of(count: int, bars_per_day: int) -> list[int]:
    return [index // bars_per_day for index in range(count)]


def _walk_case(
    name: str,
    spec: dict[str, Any],
    seed: int,
    count: int,
    bars_per_day: int | None,
    lots: int,
) -> dict[str, Any]:
    """A long entry at the first bar with no protective hit, then holds over a seeded walk."""
    bars = _bars(seed, count)
    close0 = bars[0]["close"]
    days = None if bars_per_day is None else _day_of(count, bars_per_day)
    return _case(
        name,
        spec,
        bars,
        [_enter("buy", lots, close0 - 400, close0 + 400)] + _hold(count - 2),
        seed,
        days=days,
    )


def build_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    bars12 = _bars(11, 12)
    close0 = bars12[0]["close"]
    cases.append(_case("hold_only", _spec(), bars12, _hold(12), 11))
    cases.append(
        _case(
            "long_round_trip_wide_target",
            _spec(),
            bars12,
            [_enter("buy", 2, close0 - 60, close0 + 12)] + _hold(10),
            12,
        )
    )
    cases.append(
        _case(
            "short_stop_then_long_reentry",
            _spec(),
            _bars(13, 16),
            [_enter("sell", 1, _bars(13, 16)[0]["close"] + 30, _bars(13, 16)[0]["close"] - 80)]
            + _hold(3)
            + [_enter("buy", 3, _bars(13, 16)[4]["close"] - 50, _bars(13, 16)[4]["close"] + 50)]
            + _hold(10),
            13,
        )
    )
    bars20 = _bars(14, 20)
    actions20: list[dict[str, Any]] = []
    for index in range(19):
        if index % 4 == 0:
            side = "buy" if (index // 4) % 2 == 0 else "sell"
            level = bars20[index]["close"]
            actions20.append(
                _enter(side, 1 + index % 3, level - 40, level + 30)
                if side == "buy"
                else _enter(side, 1 + index % 3, level + 40, level - 30)
            )
        else:
            actions20.append({"kind": "hold"})
    cases.append(_case("alternating_round_trips", _spec(), bars20, actions20, 14))
    cases.append(
        _case(
            "lot_constraint_rejected",
            _spec(),
            bars12,
            [_enter("buy", 50, close0 - 60, close0 + 60)] + _hold(10),
            15,
        )
    )
    cases.append(
        _case(
            "protection_side_cancel",
            _spec(),
            bars12,
            [_enter("buy", 1, close0 + 100, close0 + 200)] + _hold(10),
            16,
        )
    )
    cases.append(
        _case(
            "refused_entry_while_open",
            _spec(),
            bars12,
            [
                _enter("buy", 1, close0 - 80, close0 + 80),
                _enter("sell", 1, close0 + 80, close0 - 80),
            ]
            + _hold(9),
            17,
        )
    )
    sessions16 = [0] * 5 + [1] * 6 + [2] * 5
    bars16 = _bars(18, 16)
    c16 = bars16[7]["close"]
    cases.append(
        _case(
            "session_clipped_window",
            _spec(window=8),
            bars16,
            _hold(7) + [_enter("buy", 1, c16 - 60, c16 + 60)] + _hold(7),
            18,
            sessions16,
        )
    )
    cases.append(
        _case(
            "equity_delta_r_reward",
            _spec(reward={"kind": "equity_delta_r", "fixed_risk_usd": 250.0}),
            bars20,
            [_enter("buy", 2, bars20[0]["close"] - 50, bars20[0]["close"] + 40)] + _hold(18),
            19,
        )
    )
    cases.append(
        _case(
            "leave_open_terminal",
            _spec(terminal="leave_open"),
            bars12,
            _hold(3)
            + [_enter("buy", 1, bars12[3]["close"] - 400, bars12[3]["close"] + 400)]
            + _hold(7),
            20,
        )
    )
    # Bars 0 and 1 are flat so the entry fills at a known ask; bar 2 touches the stop and the target.
    ambiguous = [dict(bar) for bar in _bars(21, 6, start_ticks=80_000)]
    for index in (0, 1):
        ambiguous[index].update(open=80_000, high=80_000, low=80_000, close=80_000)
    ambiguous[2].update(open=80_000, close=80_000, high=80_030, low=79_970)
    cases.append(
        _case(
            "conservative_interval_ambiguous",
            _spec(mode="conservative_interval"),
            ambiguous,
            [_enter("buy", 1, 79_980, 80_020)] + _hold(4),
            21,
        )
    )
    cases.append(_case("refused_after_truncation", _spec(), _bars(22, 6), _hold(7), 22))

    # DSR reward on a 1000-unit account so the soft year and trailing bands are reached.
    dsr_reward = {
        "kind": "dsr",
        "eta": 0.2,
        "soft_max_loss_usd": 5.0,
        "max_loss_usd": 10.0,
        "soft_trailing_dd": 0.004,
        "trailing_dd_limit": 0.01,
    }
    dsr_spec = _spec(reward=dsr_reward, starting_cash_cents=10_000_000)
    cases.append(
        _case(
            "dsr_reward_soft_bands",
            dsr_spec,
            bars20,
            [_enter("buy", 2, bars20[0]["close"] - 50, bars20[0]["close"] + 40)] + _hold(18),
            23,
        )
    )

    # Validity channels with missing feature values (JSON null), sanitised and flagged.
    validity_spec = _spec()
    validity_spec["feature_validity_channels"] = True
    validity_case = _case(
        "validity_channels_missing_values",
        validity_spec,
        bars12,
        [_enter("buy", 1, close0 - 60, close0 + 60)] + _hold(10),
        24,
    )
    validity_case["features"][1][0] = None
    validity_case["features"][3][1] = None
    cases.append(validity_case)

    # Breach latch: a 10-lot long loses 100 ticks (2_500_000 money units) against a 10_000_000 money unit account, a
    # drawdown of 25 per cent of the peak, beyond the 20 per cent trailing floor. The episode then
    # terminates and refuses the remaining actions.
    breach_bars = []
    for index in range(8):
        price = 80_000 if index < 2 else 79_900
        bar = _bars(25, 8)[index]
        bar.update(open=price, high=price, low=price, close=price)
        breach_bars.append(bar)
    breach_spec = _spec(starting_cash_cents=10_000_000)
    breach_spec["breach"] = {
        "trailing_dd_fraction": 0.2,
        "max_loss_floor_cents": None,
        "breach_penalty": -10.0,
    }
    cases.append(
        _case(
            "breach_trailing_dd_terminates",
            breach_spec,
            breach_bars,
            [_enter("buy", 10, 1_000, 90_000)] + _hold(6),
            25,
        )
    )

    # Day accounting (NATIVE-ENVIRONMENT items 2 and 3). Four days of ten bars each. The daily-loss
    # guardrail and the DSR daily soft band read the anchors of each day; the cases use a seeded
    # walk so that the band and the breach are reached in some cases and not others.
    dsr_daily = {
        "kind": "dsr",
        "eta": 0.2,
        "soft_max_loss_usd": None,
        "max_loss_usd": 10_000.0,
        "soft_trailing_dd": None,
        "trailing_dd_limit": 0.0,
    }
    day_spec = _spec(reward=dsr_daily, starting_cash_cents=100_000_000)
    day_spec["breach"] = {
        "trailing_dd_fraction": 0.0,
        "max_loss_floor_cents": None,
        "breach_penalty": -10.0,
    }
    day_spec["day_accounting"] = {
        "basis": "session_equity",
        "daily_loss_limit_cents": 600_000,
        "soft_daily_loss_limit_cents": 200_000,
    }
    cases.append(_walk_case("dsr_daily_band_session_equity", day_spec, 41, 40, 10, lots=10))
    midnight_spec = json.loads(json.dumps(day_spec))
    midnight_spec["day_accounting"]["basis"] = "midnight_balance"
    cases.append(
        _walk_case("daily_loss_midnight_balance_basis", midnight_spec, 42, 40, 10, lots=10)
    )
    unset_soft = json.loads(json.dumps(day_spec))
    unset_soft["day_accounting"]["soft_daily_loss_limit_cents"] = None
    unset_soft["day_accounting"]["daily_loss_limit_cents"] = 450_000
    cases.append(
        _walk_case("daily_loss_soft_defaults_to_80_percent", unset_soft, 43, 40, 10, lots=10)
    )
    # No hard daily limit: the daily band is inert and its part is absent, as in Python with a zero
    # daily loss.
    no_limit = json.loads(json.dumps(day_spec))
    no_limit["day_accounting"]["daily_loss_limit_cents"] = None
    cases.append(_walk_case("day_accounting_without_daily_limit", no_limit, 44, 40, 10, lots=10))

    # End-of-day ratchet: the floor follows the highest equity at completed days, with a 6_000 cent
    # allowance on a 10_000 dollar account.
    eod_spec = _spec(reward=dsr_daily, starting_cash_cents=100_000_000)
    eod_spec["breach"] = {
        "trailing_dd_fraction": 0.0,
        "max_loss_floor_cents": None,
        "drawdown_anchor": "end_of_day",
        "max_loss_allowance_cents": 600_000,
        "breach_penalty": -10.0,
    }
    # Seed 112: the completed-day high reaches 1_008_000, so the ratcheted floor 1_002_000 binds
    # where the static floor 994_000 would not.
    cases.append(_walk_case("eod_ratchet_floor", eod_spec, 112, 40, 10, lots=10))

    # Intraday trailing ratchet: the floor follows the running equity high, no day identifiers.
    intra_spec = json.loads(json.dumps(eod_spec))
    intra_spec["breach"]["drawdown_anchor"] = "intraday_trailing"
    intra_spec["breach"]["max_loss_allowance_cents"] = 400_000
    # Seed 138: the running high reaches 1_005_750, so the ratcheted floor 1_001_750 binds.
    cases.append(_walk_case("intraday_ratchet_floor", intra_spec, 138, 40, None, lots=10))

    # Daily-loss breach ends the episode and refuses later actions, with the penalty as reward.
    breach_day = json.loads(json.dumps(day_spec))
    breach_day["day_accounting"]["daily_loss_limit_cents"] = 250_000
    breach_day["day_accounting"]["soft_daily_loss_limit_cents"] = 100_000
    cases.append(_walk_case("daily_loss_breach_terminates", breach_day, 47, 40, 10, lots=10))

    # Realized-PnL reward (`reward_mode = "pnl"`): a close pays its net P&L over the initial balance.
    pnl_reward = {
        "kind": "pnl",
        "soft_loss_frac": 0.01,
        "soft_band_weight": 0.05,
        "soft_max_loss_usd": 5.0,
        "max_loss_usd": 10.0,
        "soft_trailing_dd": 0.004,
        "trailing_dd_limit": 0.01,
    }
    pnl_spec = _spec(reward=pnl_reward, starting_cash_cents=10_000_000)
    cases.append(
        _case(
            "pnl_reward_long_round_trip",
            pnl_spec,
            bars20,
            [_enter("buy", 2, bars20[0]["close"] - 50, bars20[0]["close"] + 40)] + _hold(18),
            61,
        )
    )
    cases.append(
        _case(
            "pnl_reward_short_round_trip",
            pnl_spec,
            bars20,
            [_enter("sell", 2, bars20[0]["close"] + 50, bars20[0]["close"] - 40)] + _hold(18),
            62,
        )
    )
    return cases


def build_document() -> dict[str, Any]:
    """The fixture: inputs plus the Python reference records and ledger for each case."""
    cases = []
    for case in build_cases():
        cases.append({**case, "expected": run_reference(case)})
    return {
        "schema_version": SCHEMA_VERSION,
        "semantics_version": SEMANTICS_VERSION,
        "generator": GENERATOR,
        "tick_size_price": TICK_SIZE_PRICE,
        "cases": cases,
    }
