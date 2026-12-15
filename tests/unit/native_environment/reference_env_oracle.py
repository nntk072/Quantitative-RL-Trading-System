"""Python reference for the native environment kernel (NATIVE-ENVIRONMENT, offline part).

The execution layer (fills, protective levels, forced exits, marks and the ledger) comes from
``tests/unit/native_execution/reference_oracle.py``. The environment layer uses the real Python
functions, not re-derived formulas:

- ``simulation.environment.observations.prepare_observation_feature_channels`` for the non-finite
  sanitisation and the validity channels;
- ``decisioning.observations.pad_observation_window`` for the sequence window and mask;
- ``decisioning.observations.normalized_account_vector`` for account-state-v1;
- ``simulation.environment.rewards.EquityLogGrowthReward``, ``EquityDeltaReward`` and ``DSRReward``
  for the rewards, with their ``last_parts`` as the reward components.

Window bounds follow ``TradingEnv._session_seq_start`` and ``_get_observation``: rows strictly
before the current bar, clipped to the current session when sessions are supplied. Balance follows
the domain identity ``equity = balance + unrealized`` with balance = initial + gross realized - fees.

Breach latch (opt-in, ``spec["breach"]``): the hard floors of ``TradingGuardrails.breach_reason`` in
the order trailing drawdown, static equity floor, non-positive equity. A breach force-closes the
position through the execution oracle's terminal path and pays ``breach_penalty``. Every reward uses
that penalty; the log-growth class has no breach flag, so the Python env's own breach convention for
that reward is not compared here.

Day accounting (opt-in, ``spec["day_accounting"]`` with the case's ``day_ids``): the anchors of
``AccountState.reset_daily`` taken before a new day's first fill and mark, the end-of-day peak of
``record_eod_equity`` taken after the breach check of the day's last bar, the ratcheting maximum-loss
floors of ``FTMOGuardrails.max_loss_floor_for`` and the daily-loss breach ``daily_pnl < -limit``. The
DSR daily soft band receives the canonical daily loss. Python's ``DSRReward`` is the reference for
the band and the parts.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from decisioning.observations import normalized_account_vector, pad_observation_window
from simulation.environment.observations import prepare_observation_feature_channels
from simulation.environment.rewards import (
    DSRReward,
    EquityDeltaReward,
    EquityLogGrowthReward,
    PnLReward,
)
from tests.unit.native_execution.reference_oracle import (
    TICK_PRICE,
    ReferenceExecution,
    _exit_side_for,
    _side_name,
)

# Money fields are money units (1/100 cent); 10_000 units per dollar (native/domain/src/units.rs).
MONEY_UNITS_PER_USD = 10_000.0
STARTING_CASH_CENTS_KEY = "starting_cash_cents"
DSR_PART_NAMES = ("dsr", "soft_year", "soft_trailing")
DSR_PART_NAMES_WITH_DAILY = ("dsr", "soft_daily", "soft_year", "soft_trailing")
PNL_PART_NAMES = ("pnl", "soft_daily", "soft_year", "soft_trailing")
# Exit reasons whose fills close lots; the entry fill is the most recent ``entry_fill`` before them.
EXIT_REASONS = frozenset({"stop_loss", "take_profit", "forced_exit", "terminal_close"})


def realized_close_cents(ledger: list[dict[str, Any]], start: int) -> int | None:
    """Net realized P&L of the closes in ``ledger[start:]``, in cents, or None when none closed.

    Each exit books its gross realized change less its own fee and the entry fee of the lots it
    closes, pro rata (the native ``realized_close_cents`` and Python ``_stamp_exit``).
    """
    total: int | None = None
    for index in range(start, len(ledger)):
        exit_fill = ledger[index]
        if exit_fill["kind"] != "fill" or exit_fill["reason"] not in EXIT_REASONS:
            continue
        previous = ledger[index - 1]["realized_gross_cents"] if index > 0 else 0
        gross = exit_fill["realized_gross_cents"] - previous
        entry = next(
            e
            for e in reversed(ledger[:index])
            if e["kind"] == "fill" and e["reason"] == "entry_fill"
        )
        closed = abs(exit_fill["lots"])
        entry_fee = entry["fee_cents"] * closed // max(abs(entry["lots"]), 1)
        total = (0 if total is None else total) + gross - exit_fill["fee_cents"] - entry_fee
    return total


class Refused(Exception):
    """An action the environment refuses without changing state."""


class BreachNotModelled(Exception):
    """Equity at or below zero without the breach latch; the native kernel refuses this path."""


def reference_window_start(current: int, window: int, sessions: list[int] | None) -> int:
    """First row of the sequence window of ``current`` (TradingEnv._session_seq_start)."""
    floor = max(0, current - window)
    if sessions is None:
        return floor
    session = sessions[current]
    index = current
    while index > floor and sessions[index - 1] == session:
        index -= 1
    return index


def _rows(features: list[list[float | None]]) -> list[list[float]]:
    """Feature rows with missing values (JSON null) as NaN."""
    return [[math.nan if value is None else float(value) for value in row] for row in features]


def reference_sequence_window(
    features: list[list[float | None]],
    sessions: list[int] | None,
    current: int,
    window: int,
    width: int,
    *,
    validity: bool = False,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Sequence window and mask of the decision at ``current``, via the real Python helpers."""
    start = reference_window_start(current, window, sessions)
    raw = np.asarray(_rows(features)[start:current], dtype=np.float64).reshape(
        current - start, width
    )
    rows = prepare_observation_feature_channels(raw, include_validity=validity)
    observed = width * (2 if validity else 1)
    seq, mask = pad_observation_window(
        np.asarray(rows, dtype=np.float64).reshape(-1, observed), window
    )
    return np.asarray(seq, dtype=np.float64), np.asarray(mask, dtype=np.float64)


class _Reward:
    """One reward formula with its components, as the native transition reports them."""

    def __init__(self, spec: dict[str, Any], breach_penalty: float | None) -> None:
        self.kind = spec["kind"]
        self.breach_penalty = breach_penalty
        if self.kind == "equity_log_growth":
            self.log_growth = EquityLogGrowthReward(scale=float(spec["scale"]))
        elif self.kind == "equity_delta_r":
            self.delta = EquityDeltaReward(fixed_risk_usd=float(spec["fixed_risk_usd"]))
        elif self.kind == "dsr":
            self.dsr = DSRReward(eta=float(spec["eta"]))
            self.dsr_spec = spec
        elif self.kind == "pnl":
            self.pnl = PnLReward(
                soft_loss_frac=float(spec["soft_loss_frac"]),
                dsr_weight=0.0,
                breach_penalty=-1.0 if breach_penalty is None else float(breach_penalty),
                soft_band_weight=float(spec["soft_band_weight"]),
            )
            self.pnl_spec = spec
        else:
            raise ValueError(f"unknown reward {self.kind!r}")

    def reset(self) -> None:
        if self.kind == "dsr":
            self.dsr.reset()
        if self.kind == "pnl":
            self.pnl.reset()

    def __call__(
        self,
        before_cents: int,
        after_cents: int,
        *,
        breach: bool,
        initial_cents: int,
        loss_from_initial: float,
        trailing_dd: float,
        daily_loss: float = 0.0,
        day: dict[str, Any] | None = None,
        realized_cents: int | None = None,
    ) -> tuple[float, list[list[Any]]]:
        self.day = day
        if breach:
            penalty = float(self.breach_penalty)  # type: ignore[arg-type]
            return penalty, [["breach", penalty]]
        if self.kind == "equity_log_growth":
            value = float(
                self.log_growth(
                    0.0,
                    previous_equity=before_cents / MONEY_UNITS_PER_USD,
                    equity=after_cents / MONEY_UNITS_PER_USD,
                )
            )
            return value, [["equity_growth", value]]
        if self.kind == "equity_delta_r":
            value = float(self.delta((after_cents - before_cents) / MONEY_UNITS_PER_USD))
            return value, [["pnl", value]]
        if self.kind == "pnl":
            spec = self.pnl_spec
            day = self.day
            hard_daily = None if day is None else day.get("daily_loss_limit_cents")
            soft_daily = None if day is None else day.get("soft_daily_loss_limit_cents")
            value = float(
                self.pnl(
                    0.0,
                    realized_close_pnl=None
                    if realized_cents is None
                    else realized_cents / MONEY_UNITS_PER_USD,
                    equity=after_cents / MONEY_UNITS_PER_USD,
                    # Without a hard limit the band is inert: zero loss against a zero hard limit.
                    daily_loss=daily_loss,
                    daily_loss_limit=0.0
                    if hard_daily is None
                    else hard_daily / MONEY_UNITS_PER_USD,
                    soft_daily_loss_limit=None
                    if soft_daily is None
                    else soft_daily / MONEY_UNITS_PER_USD,
                    loss_from_initial=loss_from_initial,
                    soft_max_loss_limit=spec.get("soft_max_loss_usd"),
                    max_loss_limit=float(spec["max_loss_usd"]),
                    trailing_dd=trailing_dd,
                    soft_trailing_dd_limit=spec.get("soft_trailing_dd"),
                    trailing_dd_limit=float(spec["trailing_dd_limit"]),
                    initial_balance=initial_cents / MONEY_UNITS_PER_USD,
                )
            )
            parts = self.pnl.last_parts
            return value, [[name, float(parts[name])] for name in PNL_PART_NAMES]
        spec = self.dsr_spec
        day = self.day
        hard_daily = None if day is None else day.get("daily_loss_limit_cents")
        soft_daily = None if day is None else day.get("soft_daily_loss_limit_cents")
        value = float(
            self.dsr(
                (after_cents - before_cents) / MONEY_UNITS_PER_USD,
                # Without a hard limit the band is inert: zero loss against a zero hard limit.
                daily_loss=daily_loss,
                daily_loss_limit=0.0 if hard_daily is None else hard_daily / MONEY_UNITS_PER_USD,
                soft_daily_loss_limit=None
                if soft_daily is None
                else soft_daily / MONEY_UNITS_PER_USD,
                loss_from_initial=loss_from_initial,
                soft_max_loss_limit=spec.get("soft_max_loss_usd"),
                max_loss_limit=float(spec["max_loss_usd"]),
                trailing_dd=trailing_dd,
                soft_trailing_dd_limit=spec.get("soft_trailing_dd"),
                trailing_dd_limit=float(spec["trailing_dd_limit"]),
                initial_balance=initial_cents / MONEY_UNITS_PER_USD,
            )
        )
        parts = self.dsr.last_parts
        names = DSR_PART_NAMES if hard_daily is None else DSR_PART_NAMES_WITH_DAILY
        return value, [[name, float(parts[name])] for name in names]


def _trailing_drawdown(peak: float, equity: float) -> float:
    """TradingEnv account trailing drawdown: (peak - equity) / peak, floored at zero."""
    if peak <= 0:
        return 0.0
    return max(0.0, (peak - equity) / peak)


class ReferenceEnvironment:
    """Oracle episode: one ``reset`` then ``step`` calls, each returning the transition record."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.case = case
        self.spec = case["spec"]
        self.execution = self.spec["execution"]
        self.bars: list[dict[str, Any]] = case["bars"]
        self.features: list[list[float | None]] = case["features"]
        self.sessions: list[int] | None = case.get("session_ids")
        self.width = int(self.spec["feature_width"])
        self.window = int(self.spec["obs_window"])
        self.validity = bool(self.spec.get("feature_validity_channels", False))
        self.initial_cents = int(self.execution[STARTING_CASH_CENTS_KEY])
        self.breach_spec: dict[str, Any] | None = self.spec.get("breach")
        self.day: dict[str, Any] | None = self.spec.get("day_accounting")
        self.day_ids: list[int] | None = case.get("day_ids")
        penalty = None if self.breach_spec is None else float(self.breach_spec["breach_penalty"])
        self.reward = _Reward(self.spec["reward"], penalty)
        self.reset()

    def reset(self) -> dict[str, Any]:
        self.oracle = ReferenceExecution(self.execution)
        self.current = 0
        self.finished = False
        self.terminated = False
        self.peak = self.initial_cents
        self.peak_eod = self.initial_cents
        self.session_equity = self.initial_cents
        self.session_balance = self.initial_cents
        self.equity = self.initial_cents
        self.fees = 0
        self.ledger_seen = 0
        self.pending_stop: int | None = None
        self.stop: int | None = None
        self.reward.reset()
        return self.observation()

    def balance_cents(self) -> int:
        return self.initial_cents + self.oracle.realized - self.fees

    def _absorb(self) -> None:
        for entry in self.oracle.ledger[self.ledger_seen :]:
            self.fees += int(entry["fee_cents"])
            if entry["kind"] == "mark":
                self.equity = int(entry["equity_cents"])
                self.peak = max(self.peak, self.equity)
        self.ledger_seen = len(self.oracle.ledger)

    def starts_day(self, index: int) -> bool:
        return (
            self.day_ids is not None
            and index > 0
            and self.day_ids[index] != self.day_ids[index - 1]
        )

    def ends_day(self, index: int) -> bool:
        if self.day_ids is None:
            return False
        return index + 1 == len(self.day_ids) or self.day_ids[index + 1] != self.day_ids[index]

    def max_loss_floor(self) -> int | None:
        """FTMOGuardrails.max_loss_floor_for in cents, for the configured anchor."""
        assert self.breach_spec is not None
        mode = self.breach_spec.get("drawdown_anchor", "static")
        if mode == "static":
            floor = self.breach_spec.get("max_loss_floor_cents")
            return None if floor is None else int(floor)
        allowance = int(self.breach_spec["max_loss_allowance_cents"])
        anchor = self.peak_eod if mode == "end_of_day" else self.peak
        floor = max(self.initial_cents - allowance, anchor - allowance)
        return min(self.initial_cents, floor)

    def daily_anchor(self) -> int:
        assert self.day is not None
        if self.day["basis"] == "midnight_balance":
            return self.session_balance
        return self.session_equity

    def _breach_reason(self, equity: int | None = None, peak: int | None = None) -> str | None:
        """The first breach of the account at ``equity`` (default: the absorbed equity) with ``peak``."""
        if self.breach_spec is None:
            return None
        equity = self.equity if equity is None else equity
        peak_val = self.peak if peak is None else peak
        trailing = float(self.breach_spec["trailing_dd_fraction"])
        if trailing > 0.0 and (peak_val - equity) >= trailing * self.initial_cents:
            return "trailing_dd"
        mode = self.breach_spec.get("drawdown_anchor", "static")
        if mode == "static":
            floor_raw = self.breach_spec.get("max_loss_floor_cents")
            floor = None if floor_raw is None else int(floor_raw)
        else:
            allowance = int(self.breach_spec["max_loss_allowance_cents"])
            anchor = self.peak_eod if mode == "end_of_day" else peak_val
            floor = min(self.initial_cents, max(self.initial_cents - allowance, anchor - allowance))
        if floor is not None and equity < floor:
            return "max_drawdown"
        if self.day is not None and self.day.get("daily_loss_limit_cents") is not None:
            # DayAccounting.daily_loss_limit_cents: check_daily, daily_pnl < -limit, strict.
            daily_pnl = equity - self.daily_anchor()
            if daily_pnl < -int(self.day["daily_loss_limit_cents"]):
                return "daily_loss"
        if equity <= 0:
            return "equity_non_positive"
        return None

    def _pre_fill_breach(self, current: int) -> str | None:
        """The breach judged on the decision bar's mark before the decision and the guard exits fill (D-111).

        The open position is marked at the decision bar's close and the peak takes that mark. Breach
        evaluation also inspects the bar's favorable/adverse OHLC extremes (matching TradingEnv's
        risk_account) without mutating the persistent peak.
        """
        if self.breach_spec is None:
            return None
        oracle = self.oracle
        bar = self.bars[current]
        quote = oracle._close_quote({"kind": "bar", **bar})
        mark = oracle._equity(quote)
        if oracle.lots != 0:
            self.peak = max(self.peak, mark)
            bar_event = {"kind": "bar", **bar}
            bar_spread = oracle._spread_price(bar_event)
            fav_price, adv_price = (
                (int(bar["high"]) * TICK_PRICE, int(bar["low"]) * TICK_PRICE)
                if oracle.lots > 0
                else (int(bar["low"]) * TICK_PRICE, int(bar["high"]) * TICK_PRICE)
            )
            fav_eq = oracle._equity(oracle.cost.bar_quote(fav_price, bar_spread=bar_spread))
            adv_eq = oracle._equity(oracle.cost.bar_quote(adv_price, bar_spread=bar_spread))
            risk_peak = max(self.peak, fav_eq, adv_eq)
            reason = self._breach_reason(adv_eq, risk_peak)
        else:
            reason = self._breach_reason(mark)
        if reason is None:
            return None
        assert oracle.last_key is not None, "the decision bar is admitted"
        key = (oracle.last_key[0], oracle.last_key[1] + 1)
        if oracle.lots != 0:
            oracle._admit(key)
            exit_side = _exit_side_for(oracle.lots)
            next_bar = {"kind": "bar", **self.bars[current + 1]}
            open_quote = oracle._open_quote(next_bar)
            price = oracle._market_exit_price(exit_side, open_quote)
            oracle._close(key, exit_side, abs(oracle.lots), price, "forced_exit", False, None)
            oracle._after_flat(key)
            # The close is marked at its own quote, as the kernel's close at the next open is.
            oracle._record(key, "mark", "none", equity_cents=oracle._equity(open_quote))
        pending = oracle.pending
        if pending is not None:
            cancel_key = (key[0], key[1] + 1)
            oracle._admit(cancel_key)
            oracle._record(
                cancel_key,
                "cancelled",
                "session_blocked_before_fill",
                order_id=pending["id"],
                side=_side_name(pending["side"]),
                lots=pending["remaining"],
            )
            oracle.pending = None
        return reason

    def account(self, current: int) -> list[float]:
        lots = self.oracle.lots
        flat = lots == 0
        open_pnl_cents = 0 if flat else self.equity - self.balance_cents()
        distance = 0.0
        entry_ticks = self.oracle.entry_ticks
        if not flat and self.stop is not None and entry_ticks is not None:
            entry_price = entry_ticks * TICK_PRICE
            stop_price = self.stop * TICK_PRICE
            distance = entry_price - stop_price if lots > 0 else stop_price - entry_price
        values = normalized_account_vector(
            equity=self.equity / MONEY_UNITS_PER_USD,
            initial_balance=self.initial_cents / MONEY_UNITS_PER_USD,
            pos_dir=0.0 if flat else (1.0 if lots > 0 else -1.0),
            open_pnl=0.0 if flat else open_pnl_cents / MONEY_UNITS_PER_USD,
            dist_to_sl=distance,
            trailing_dd=_trailing_drawdown(
                self.peak / MONEY_UNITS_PER_USD, self.equity / MONEY_UNITS_PER_USD
            ),
            close=float(self.bars[current]["close"]) * TICK_PRICE,
        )
        return [float(value) for value in values]

    def observation(self) -> dict[str, Any]:
        seq, mask = reference_sequence_window(
            self.features,
            self.sessions,
            self.current,
            self.window,
            self.width,
            validity=self.validity,
        )
        return {
            "decision_index": self.current,
            "seq": seq.reshape(-1).tolist(),
            "seq_mask": mask.reshape(-1).tolist(),
            "account": self.account(self.current),
        }

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        if self.finished:
            raise Refused("episode truncated at the last bar; reset first")
        if self.terminated:
            raise Refused("episode terminated by a breach; reset first")
        current = self.current
        nxt = current + 1
        # The step's start is read before the decision bar's protection, as the kernel does.
        before = self.equity
        ledger_start = len(self.oracle.ledger)
        if self.day is not None and self.starts_day(current):
            self.session_equity = before
            self.session_balance = self.balance_cents()
        if self.oracle.lots != 0:
            self.oracle.protect_at({"kind": "bar", **self.bars[current]})
        pre_breached = self._pre_fill_breach(current)
        if pre_breached is not None:
            action = {"kind": "hold"}
        # An entry decided while a position is open is held (production submits and cancels it, with no fill).
        if action["kind"] == "enter" and self.oracle.lots != 0:
            action = {"kind": "hold"}
        if action["kind"] == "enter":
            decision_bar = self.bars[current]
            self.oracle.submit(
                {
                    "time_ns": decision_bar["time_ns"],
                    "seq": decision_bar["seq"] + 1,
                    "side": action["side"],
                    "lots": action["lots"],
                    "expires_at_ns": None,
                    "protection": {
                        "stop_ticks": action["stop_ticks"],
                        "targets": [{"ticks": action["target_ticks"], "lots": action["lots"]}],
                        "forced_exit_at_ns": None,
                    },
                }
            )
            self.pending_stop = action["stop_ticks"]
        # Python marks the decision bar's close before the next bar's fills; an entry fill marks at its quote.
        self.oracle.decision_quote = self.oracle._close_quote({"kind": "bar", **self.bars[current]})
        self.oracle.process({"kind": "bar", **self.bars[nxt]}, protected=False)
        last = nxt + 1 == len(self.bars)
        if last:
            self.oracle.finish()
        self._absorb()
        if self.breach_spec is None and self.equity <= 0:
            raise BreachNotModelled("equity at or below zero")
        breached = pre_breached
        if breached is not None:
            self.oracle.finish()
            self._absorb()
        if self.ends_day(current):
            self.peak_eod = max(self.peak_eod, self.equity)
        stop = self.pending_stop
        self.pending_stop = None
        self.stop = None if self.oracle.lots == 0 else (stop if stop is not None else self.stop)
        self.current = nxt
        self.finished = last
        self.terminated = breached is not None
        loss = max(0.0, (self.initial_cents - self.equity) / MONEY_UNITS_PER_USD)
        trailing = _trailing_drawdown(
            self.peak / MONEY_UNITS_PER_USD, self.equity / MONEY_UNITS_PER_USD
        )
        daily_loss = 0.0
        if self.day is not None:
            daily_loss = max(0.0, (self.daily_anchor() - self.equity) / MONEY_UNITS_PER_USD)
        reward, parts = self.reward(
            before,
            self.equity,
            breach=breached is not None,
            initial_cents=self.initial_cents,
            loss_from_initial=loss,
            trailing_dd=trailing,
            daily_loss=daily_loss,
            day=self.day,
            realized_cents=realized_close_cents(self.oracle.ledger, ledger_start),
        )
        return {
            "decision_index": nxt,
            "reward": reward,
            "reward_parts": parts,
            "terminated": self.terminated,
            "truncated": last,
            "breach": breached,
            "equity_cents": self.equity,
            "observation": self.observation(),
        }


def run_reference(case: dict[str, Any]) -> dict[str, Any]:
    """Replays a case. Each action yields a record: ``ok`` with the transition, or ``refused``."""
    env = ReferenceEnvironment(case)
    reset_observation = env.observation()
    records: list[dict[str, Any]] = []
    for index, action in enumerate(case["actions"]):
        try:
            records.append({"action_index": index, "status": "ok", **env.step(action)})
        except Refused as refusal:
            records.append({"action_index": index, "status": "refused", "reason": str(refusal)})
    return {
        "reset_observation": reset_observation,
        "records": records,
        "expected_ledger": env.oracle.ledger,
        "final_decision_index": env.current,
        "final_equity_cents": env.equity,
    }
