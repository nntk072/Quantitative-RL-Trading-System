"""Python reference ledger for the native execution core (NATIVE-EXECUTION).

The oracle replays a tape with the same event order, order lifecycle and ledger layout as
``native/execution/src/engine.rs``. Its price conventions come from the Python execution
primitives, not from re-derived formulas:

- ``CostModel.bar_quote`` (bar open or close to bid/ask) and ``CostModel.fill_price`` (the
  executable side of a market order);
- ``exit_side_bar_range`` (exit-side range of bid-based MT5 OHLC);
- ``bar_stop_trigger_price`` and ``protective_level_fill_quote`` (stop trigger and protective fill);
- ``adverse_tick_fill_quote`` (market-exit slippage on the transacted side).

Bookkeeping is independent of ``trading.execution.Broker``, which mutates a float account state:
the oracle keeps integer ticks and integer cents. Each price returned by a primitive is converted
back to ticks with an exactness check, so an off-grid price raises instead of being rounded.

Scope: one entry fill per entry (no liquidity cap), no pyramiding and no reversal through zero.
"""

from __future__ import annotations

from typing import Any

from trading.execution import (
    CostModel,
    adverse_tick_fill_quote,
    bar_stop_trigger_price,
    exit_side_bar_range,
    protective_level_fill_quote,
)

TICK_PRICE = 0.25
CENTS_PER_PRICE_UNIT = (
    100 * 100
)  # money units (1/100 cent) per price unit; name kept, see MONEY_UNITS_PER_CENT
BUY = 1
SELL = -1
MODES = frozenset({"bar_reference", "quote_replay", "conservative_interval"})


def _ticks(price: float) -> int:
    """Convert a price to ticks, refusing any value that is not on the tick grid."""
    scaled = price / TICK_PRICE
    ticks = round(scaled)
    if abs(scaled - ticks) > 1e-9:
        raise ValueError(f"price {price!r} is not on the {TICK_PRICE} tick grid")
    return int(ticks)


def _exit_side_for(position_sign: int) -> int:
    return SELL if position_sign > 0 else BUY


def _side_name(side: int) -> str:
    return "buy" if side == BUY else "sell"


class ReferenceExecution:
    """Replays one tape case and returns the ledger in the native layout."""

    def __init__(self, config: dict[str, Any]) -> None:
        if config["mode"] not in MODES:
            raise ValueError(f"unknown mode {config['mode']!r}")
        if config["cents_per_tick_per_lot"] != round(TICK_PRICE * CENTS_PER_PRICE_UNIT):
            raise ValueError(
                "the oracle prices one tick at 0.25 price units, i.e. 2500 money units per lot"
            )
        if config["liquidity_cap_lots"] is not None:
            raise ValueError("the oracle does not model a liquidity cap")
        self.config = config
        self.mode = config["mode"]
        self.tv = int(config["cents_per_tick_per_lot"])
        self.commission = int(config["commission_cents_per_lot"])
        self.lot_min = int(config["lot_rule"]["min_lots"])
        self.lot_max = int(config["lot_rule"]["max_lots"])
        self.lot_step = int(config["lot_rule"]["step_lots"])
        self.market_slip = int(config["market_slippage_ticks"])
        self.protective_slip = int(config["protective_slippage_ticks"])
        self.cost = CostModel(
            spread_points=int(config["default_spread_ticks"]) * TICK_PRICE,
            slippage_points=self.protective_slip * TICK_PRICE,
            commission_per_lot=self.commission / 10_000.0,
            point_value=1.0,
            point_size=TICK_PRICE,
        )
        self.cash = int(config["starting_cash_cents"])
        self.realized = 0
        self.lots = 0
        self.entry_ticks: int | None = None
        self.next_id = 1
        self.pending: dict[str, Any] | None = None
        self.active: dict[str, Any] | None = None
        self.ledger: list[dict[str, Any]] = []
        self.last_key: tuple[int, int] | None = None
        self.last_event: dict[str, Any] | None = None
        # The mark quote overrides: the decision bar's close (set by the environment oracle) and the quote of an
        # entry filled since the last mark. The mark takes both (engine `mark`).
        self.decision_quote: tuple[float, float] | None = None
        self.entry_fill_quote: tuple[float, float] | None = None
        self.finished = False

    # Quotes -----------------------------------------------------------------

    def _spread_price(self, bar: dict[str, Any]) -> float | None:
        spread = bar.get("spread_ticks")
        return None if spread is None else spread * TICK_PRICE

    def _open_quote(self, event: dict[str, Any]) -> tuple[float, float]:
        if event["kind"] == "bar":
            return self.cost.bar_quote(
                event["open"] * TICK_PRICE, bar_spread=self._spread_price(event)
            )
        return (event["bid"] * TICK_PRICE, event["ask"] * TICK_PRICE)

    def _close_quote(self, event: dict[str, Any]) -> tuple[float, float]:
        if event["kind"] == "bar":
            return self.cost.bar_quote(
                event["close"] * TICK_PRICE, bar_spread=self._spread_price(event)
            )
        return (event["bid"] * TICK_PRICE, event["ask"] * TICK_PRICE)

    def _exit_range(self, event: dict[str, Any], exit_side: int) -> tuple[float, float]:
        if event["kind"] == "bar":
            position_sign = 1 if exit_side == SELL else -1
            return exit_side_bar_range(
                position_sign,
                event["low"] * TICK_PRICE,
                event["high"] * TICK_PRICE,
                self._spread_price(event),
                self.cost,
            )
        bid, ask = self._open_quote(event)
        price = bid if exit_side == SELL else ask
        return (price, price)

    def _executable(self, side: int, quote: tuple[float, float]) -> int:
        """Ticks of the executable side of a market order on ``side``."""
        return _ticks(self.cost.fill_price(quote[0], quote[1], side))

    def _protective_fill(self, position_sign: int, level_price: float) -> int:
        bid, ask = protective_level_fill_quote(position_sign, level_price, self.cost)
        return _ticks(self.cost.fill_price(bid, ask, -position_sign))

    def _market_exit_price(self, exit_side: int, quote: tuple[float, float]) -> int:
        position_sign = 1 if exit_side == SELL else -1
        adjusted = adverse_tick_fill_quote(
            quote, position_sign, self.market_slip * TICK_PRICE, opening=False
        )
        return _ticks(self.cost.fill_price(adjusted[0], adjusted[1], exit_side))

    # Ledger -----------------------------------------------------------------

    def _record(self, key: tuple[int, int], kind: str, reason: str, **fields: Any) -> None:
        entry: dict[str, Any] = {
            "time_ns": key[0],
            "seq": key[1],
            "kind": kind,
            "reason": reason,
            "order_id": None,
            "side": None,
            "price_ticks": None,
            "lots": 0,
            "fee_cents": 0,
            "cash_cents": self.cash,
            "realized_gross_cents": self.realized,
            "position_lots": self.lots,
            "equity_cents": None,
            "ambiguous": False,
            "alt_realized_delta_cents": None,
        }
        entry.update(fields)
        self.ledger.append(entry)

    def _take_id(self) -> int:
        order_id = self.next_id
        self.next_id += 1
        return order_id

    # Accounting -------------------------------------------------------------

    def _entry(self) -> int:
        if self.entry_ticks is None:
            raise ValueError("no entry price while a position is open")
        return self.entry_ticks

    def _realized_for(self, lots: int, price_ticks: int, position_sign: int) -> int:
        return (price_ticks - self._entry()) * position_sign * lots * self.tv

    def _apply_fill(self, side: int, price_ticks: int, lots: int, fee: int) -> None:
        """Book a fill: cash moves by notional and fee; a reduction realizes against the entry."""
        notional = price_ticks * lots * self.tv
        self.cash += -notional if side == BUY else notional
        self.cash -= fee
        signed = lots if side == BUY else -lots
        if self.lots == 0:
            self.entry_ticks = price_ticks
            self.lots = signed
            return
        position_sign = 1 if self.lots > 0 else -1
        if position_sign == (1 if signed > 0 else -1):
            raise NotImplementedError("the oracle does not model adding to an open position")
        if lots > abs(self.lots):
            raise NotImplementedError("the oracle does not model reversal through zero")
        self.realized += self._realized_for(lots, price_ticks, position_sign)
        self.lots += signed
        if self.lots == 0:
            self.entry_ticks = None

    def _equity(self, quote: tuple[float, float]) -> int:
        mark = _ticks(quote[1]) if self.lots < 0 else _ticks(quote[0])
        return self.cash + self.lots * mark * self.tv

    # Event processing -------------------------------------------------------

    def _admit(self, key: tuple[int, int]) -> None:
        if self.last_key is not None and key <= self.last_key:
            raise ValueError(f"key {key} is not after {self.last_key}")
        self.last_key = key

    def protect_at(self, event: dict[str, Any]) -> None:
        """The bar-path protection of the last admitted event (the decision bar), without processing it."""
        if self.last_key != (event["time_ns"], event["seq"]):
            raise ValueError("protection needs the last admitted event")
        self._protect(event, self.last_key)

    def process(self, event: dict[str, Any], protected: bool = True) -> None:
        if self.finished:
            raise ValueError("oracle has finished")
        if event["kind"] == "bar" and self.mode == "quote_replay":
            raise ValueError("quote replay received a bar")
        if event["kind"] == "quote" and self.mode != "quote_replay":
            raise ValueError("bar mode received a quote")
        key = (event["time_ns"], event["seq"])
        self._admit(key)
        self.last_event = event
        self._expire(event, key)
        self._fill_pending(event, key)
        if protected:
            self._protect(event, key)
        self._forced(event, key)
        quote = self.entry_fill_quote or self.decision_quote or self._close_quote(event)
        self.entry_fill_quote = None
        self.decision_quote = None
        self._record(key, "mark", "none", equity_cents=self._equity(quote))

    def _expire(self, event: dict[str, Any], key: tuple[int, int]) -> None:
        pending = self.pending
        if pending is None or pending["expires_at_ns"] is None:
            return
        if event["time_ns"] > pending["expires_at_ns"]:
            self._record(
                key,
                "expired",
                "expired",
                order_id=pending["id"],
                side=_side_name(pending["side"]),
                lots=pending["remaining"],
            )
            self.pending = None

    @staticmethod
    def _violated(
        side: int, price: int, quote: tuple[float, float], protection: dict[str, Any]
    ) -> bool:
        # The stop is already reached by the entry quote (production ``sl_already_hit``): a long at or below
        # its stop on the bid, a short at or above it on the ask.
        stop = protection["stop_ticks"]
        bid, ask = _ticks(quote[0]), _ticks(quote[1])
        if stop is not None and ((stop >= bid) if side == BUY else (stop <= ask)):
            return True
        return any(
            ((target["ticks"] <= price) if side == BUY else (target["ticks"] >= price))
            for target in protection["targets"]
        )

    def _fill_pending(self, event: dict[str, Any], key: tuple[int, int]) -> None:
        pending = self.pending
        if pending is None:
            return
        side = pending["side"]
        price = self._executable(side, self._open_quote(event))
        was_flat = self.lots == 0
        if was_flat and self._violated(side, price, self._open_quote(event), pending["protection"]):
            self._record(
                key,
                "cancelled",
                "protection_side",
                order_id=pending["id"],
                side=_side_name(side),
                lots=pending["remaining"],
            )
            self.pending = None
            return
        lots = pending["remaining"]
        fee = lots * self.commission
        self._apply_fill(side, price, lots, fee)
        self._record(
            key,
            "fill",
            "entry_fill",
            order_id=pending["id"],
            side=_side_name(side),
            price_ticks=price,
            lots=lots,
            fee_cents=fee,
        )
        self.entry_fill_quote = self._open_quote(event)
        if was_flat:
            self.active = {
                "stop_ticks": pending["protection"]["stop_ticks"],
                "targets": [dict(target) for target in pending["protection"]["targets"]],
                "forced_exit_at_ns": pending["protection"]["forced_exit_at_ns"],
            }
        self.pending = None

    def _protect(self, event: dict[str, Any], key: tuple[int, int]) -> None:
        protection = self.active
        if protection is None:
            return
        if self.lots == 0:
            self.active = None
            return
        exit_side = _exit_side_for(self.lots)
        low, high = self._exit_range(event, exit_side)
        stop = protection["stop_ticks"]
        if stop is not None:
            stop_level = stop * TICK_PRICE
            stop_touched = low <= stop_level if exit_side == SELL else high >= stop_level
        else:
            stop_touched = False
        touched = []
        for index, target in enumerate(protection["targets"]):
            if target["lots"] <= 0:
                continue
            level = target["ticks"] * TICK_PRICE
            if (high >= level) if exit_side == SELL else (low <= level):
                touched.append(index)
        if stop_touched:
            self._stop_exit(event, key, protection, exit_side, touched)
            self._after_flat(key)
            return
        for index in touched:
            if self.lots == 0:
                break
            target = protection["targets"][index]
            close = min(target["lots"], abs(self.lots))
            price = self._protective_fill(
                1 if exit_side == SELL else -1, target["ticks"] * TICK_PRICE
            )
            self._close(key, exit_side, close, price, "take_profit", False, None)
            target["lots"] -= close
        if self.lots != 0:
            self.active = protection
        self._after_flat(key)

    def _stop_exit(
        self,
        event: dict[str, Any],
        key: tuple[int, int],
        protection: dict[str, Any],
        exit_side: int,
        touched: list[int],
    ) -> None:
        position_sign = 1 if self.lots > 0 else -1
        open_bid, open_ask = self._open_quote(event)
        trigger = bar_stop_trigger_price(
            position_sign,
            protection["stop_ticks"] * TICK_PRICE,
            open_bid,
            open_ask - open_bid,
        )
        stop_price = self._protective_fill(position_sign, trigger)
        lots = abs(self.lots)
        conservative = self.mode == "conservative_interval"
        ambiguous = bool(touched) and conservative
        alt = None
        if ambiguous:
            alt = self._target_first_delta(position_sign, lots, stop_price, protection, touched[0])
        self._close(key, exit_side, lots, stop_price, "stop_loss", ambiguous, alt)

    def _target_first_delta(
        self,
        position_sign: int,
        lots: int,
        stop_price: int,
        protection: dict[str, Any],
        first: int,
    ) -> int:
        """Target-first minus stop-first realized gross PnL, on the same entry basis."""
        entry = self._entry()
        target = protection["targets"][first]
        close = min(int(target["lots"]), lots)
        target_price = self._protective_fill(position_sign, int(target["ticks"]) * TICK_PRICE)
        stop_first = (stop_price - entry) * position_sign * lots * self.tv
        target_first = (target_price - entry) * position_sign * close * self.tv + (
            (stop_price - entry) * position_sign * (lots - close) * self.tv
        )
        return int(target_first - stop_first)

    def _close(
        self,
        key: tuple[int, int],
        exit_side: int,
        lots: int,
        price: int,
        reason: str,
        ambiguous: bool,
        alt: int | None,
    ) -> None:
        order_id = self._take_id()
        fee = lots * self.commission
        self._apply_fill(exit_side, price, lots, fee)
        self._record(
            key,
            "fill",
            reason,
            order_id=order_id,
            side=_side_name(exit_side),
            price_ticks=price,
            lots=lots,
            fee_cents=fee,
            ambiguous=ambiguous,
            alt_realized_delta_cents=alt,
        )

    def _after_flat(self, key: tuple[int, int]) -> None:
        if self.lots != 0:
            return
        self.active = None
        pending = self.pending
        if pending is not None:
            self._record(
                key,
                "cancelled",
                "position_closed",
                order_id=pending["id"],
                side=_side_name(pending["side"]),
                lots=pending["remaining"],
            )
            self.pending = None

    def _forced(self, event: dict[str, Any], key: tuple[int, int]) -> None:
        protection = self.active
        if protection is None or self.lots == 0:
            return
        at = protection["forced_exit_at_ns"]
        if at is None or event["time_ns"] < at:
            return
        exit_side = _exit_side_for(self.lots)
        price = self._market_exit_price(exit_side, self._open_quote(event))
        self._close(key, exit_side, abs(self.lots), price, "forced_exit", False, None)
        self._after_flat(key)

    # Submission and termination ---------------------------------------------

    def submit(self, request: dict[str, Any]) -> None:
        if self.finished:
            raise ValueError("oracle has finished")
        if self.pending is not None or self.active is not None or self.lots != 0:
            raise ValueError("an entry is already pending or a position is open")
        key = (request["time_ns"], request["seq"])
        self._admit(key)
        order_id = self._take_id()
        side = BUY if request["side"] == "buy" else SELL
        lots = int(request["lots"])
        if not (self.lot_min <= lots <= self.lot_max and lots % self.lot_step == 0):
            self._record(
                key,
                "rejected",
                "lot_constraint",
                order_id=order_id,
                side=_side_name(side),
                lots=lots,
            )
            return
        self._record(key, "accepted", "none", order_id=order_id, side=_side_name(side), lots=lots)
        protection = request["protection"]
        self.pending = {
            "id": order_id,
            "side": side,
            "remaining": lots,
            "expires_at_ns": request["expires_at_ns"],
            "protection": {
                "stop_ticks": protection["stop_ticks"],
                "targets": [dict(target) for target in protection["targets"]],
                "forced_exit_at_ns": protection["forced_exit_at_ns"],
            },
        }

    def finish(self) -> None:
        if self.finished:
            return
        pending = self.pending
        if pending is not None:
            assert self.last_key is not None, "a pending entry implies an admitted key"
            self._record(
                self.last_key,
                "cancelled",
                "terminal_no_fill",
                order_id=pending["id"],
                side=_side_name(pending["side"]),
                lots=pending["remaining"],
            )
            self.pending = None
        last = self.last_event
        if self.lots != 0 and self.config["terminal"] == "liquidate":
            if last is None:
                raise ValueError("an open position has no market data")
            exit_side = _exit_side_for(self.lots)
            price = self._market_exit_price(exit_side, self._close_quote(last))
            last_key = (last["time_ns"], last["seq"])
            self._close(last_key, exit_side, abs(self.lots), price, "terminal_close", False, None)
            self.active = None
            self._record(
                last_key, "mark", "none", equity_cents=self._equity(self._close_quote(last))
            )
        self.finished = True


def run_reference(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Replay one tape case through the oracle and return its ledger."""
    oracle = ReferenceExecution(case["config"])
    for step in case["steps"]:
        if step["kind"] in {"bar", "quote"}:
            oracle.process(step)
        elif step["kind"] == "submit":
            oracle.submit(step)
        else:
            raise ValueError(f"unknown step kind {step['kind']!r}")
    oracle.finish()
    return oracle.ledger
