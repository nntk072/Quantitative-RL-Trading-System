# mypy: disable-error-code="import-not-found,misc"
# NautilusTrader is installed only in the isolated trial venv, so the main venv
# type check cannot resolve its stubs. The module is type-checked where it runs.
"""NautilusTrader contender (contender 3), driven step by step.

This module imports NautilusTrader at load time, so it runs only in an
interpreter that has ``nautilus_trader`` installed. The trial uses
``nautilus_trader==2.0.0rc6`` in a separate venv outside the repository, and
the main ``.venv-x86`` is unchanged. Tests skip when the import fails.

Adapter responsibilities. Each one is a deviation from a native Nautilus
default, recorded in ``engine_selection.md``:

* Quotes. Bars become quote ticks with ``bid = price`` and
  ``ask = bid + spread``. Stop and limit matching in a quote engine needs a
  spread and a quote path.
* Clock. A market order submitted between two quotes fills on the next quote.
  The adapter feeds the open quote once for the gap check and again, one
  nanosecond later, as the execution quote for the validated action.
* Intrabar path. Stops and targets trigger on the quote path. For an intrabar
  hit the adapter inserts a quote at exactly the level, so the fill price equals
  the level. Ambiguous bars feed the stop level first.
* Protective orders. They are submitted after the bar's close quote and are
  live from the next bar. A fill of one cancels every other open order on the
  instrument.
* Breach. Liquidation at the close uses a duplicate close quote after the
  market close is submitted.
* Risk and reward. Floors, capacity, observation and reward come from
  :mod:`.rules`, computed from Nautilus balance and unrealised P&L.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig, LogLevel
from nautilus_trader.config import StrategyConfig
from nautilus_trader.execution import FixedFeeModel
from nautilus_trader.model import (
    AccountType,
    AssetClass,
    BookType,
    Cfd,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    OrderSide,
    Price,
    Quantity,
    QuoteTick,
    StrategyId,
    Symbol,
    TraderId,
    Venue,
)
from nautilus_trader.trading import Strategy

from . import rules
from .contract import (
    ACTION_FLATTEN,
    ACTION_HOLD,
    ACTION_LONG,
    RANK_ACTION,
    RANK_GAP,
    RANK_INTRABAR,
    RANK_VALUATION,
    SYSTEM_ACTION,
    EventKey,
    FillReason,
    FillRecord,
    RiskOutcome,
    RiskRecord,
    SpikeConfig,
    StepRecord,
    validate_action,
)
from .fixture import BarTape
from .phase_scheduler import run_lanes

ENGINE_NAME = "nautilus_trader_2.0.0rc6"
USD = Currency.from_str("USD")
INSTRUMENT_ID = InstrumentId.from_str("US100.SIM")
VENUE = Venue("SIM")
NS = 1_000_000_000
_ENGINE_COUNTER = itertools.count()
CLOSE_OFFSET_NS = 59 * NS


class _Driver(Strategy):
    """Records fills and cancels the other open orders after a fill."""

    def __new__(cls, *args: Any, **kwargs: Any) -> _Driver:
        # nautilus_trader 2.0.0rc6 rejects the subclass arguments in Strategy.__new__; they are consumed by __init__.
        driver: _Driver = super().__new__(cls)
        return driver

    def __init__(self, index: int, instrument_id: InstrumentId = INSTRUMENT_ID) -> None:
        # Nautilus keeps a process-global component registry, so each engine in a
        # process needs its own strategy id, or the engines collide.
        super().__init__(StrategyConfig(strategy_id=StrategyId(f"DRV-{index:04d}")))
        self.instrument = instrument_id
        self.tags: dict[str, FillReason] = {}
        self.fills: list[tuple[FillReason, float, float]] = []
        self.denials: list[str] = []

    def on_start(self) -> None:
        self.subscribe_quotes(self.instrument)

    def on_order_filled(self, event: Any) -> None:
        cid = str(event.client_order_id)
        reason = self.tags.get(cid, "flatten")
        qty = float(event.last_qty)
        signed = qty if event.order_side == OrderSide.BUY else -qty
        self.fills.append((reason, float(event.last_px), signed))
        if reason != "entry":
            # Protective orders submitted on the previous bar can still be INITIALIZED
            # or ACCEPTED here, so cancel every order that is not closed, not only the open ones.
            for order in self.cache.orders():
                if (
                    order.instrument_id == self.instrument
                    and str(order.client_order_id) != cid
                    and not order.is_closed
                ):
                    self.cancel_order(order.client_order_id)

    def on_order_denied(self, event: Any) -> None:
        self.denials.append(str(event.reason))

    def on_order_rejected(self, event: Any) -> None:
        self.denials.append(str(event.reason))


@dataclass
class _AdapterState:
    """Adapter-side account bookkeeping that mirrors the shared rules."""

    bar: int
    session_day: int
    session_start_equity: float
    equity: float
    prev_equity: float
    latched: str | None = None
    entry_bar: int = -1
    entry_px: float = float("nan")
    stop: float = float("nan")
    target: float = float("nan")
    refusal: RiskOutcome | None = None
    mask: tuple[bool, bool, bool, bool] = (True, False, False, False)
    key_counter: dict[int, int] = field(default_factory=dict)


class NautilusTraderEngine:
    """Step-wise NautilusTrader backend implementing the shared contract."""

    name = ENGINE_NAME

    def __init__(
        self,
        tape: BarTape,
        config: SpikeConfig | None = None,
        *,
        lane: int | None = None,
        shared_engine: BacktestEngine | None = None,
    ) -> None:
        """Bind a validated tape and the shared configuration.

        Args:
            tape: Validated bar arrays.
            config: Shared parameters. Defaults to :class:`SpikeConfig`.
            lane: Lane index inside a shared engine. ``None`` for a stand-alone engine, which keeps
                the instrument ``US100.SIM`` and venue ``SIM``.
            shared_engine: The one BacktestEngine that several lanes share (ENGINE-REUSE item 4).
                Its components are added by :class:`NautilusMultiLaneEngine`, not by this lane.
        """
        self.tape = tape
        self.cfg = config or SpikeConfig()
        self.lane = lane
        if lane is None:
            self._instrument: InstrumentId = INSTRUMENT_ID
            self._venue: Venue = VENUE
        else:
            self._instrument = InstrumentId.from_str(f"US100.L{lane:02d}")
            self._venue = Venue(f"L{lane:02d}")
        self._shared = shared_engine is not None
        self._eng: BacktestEngine | None = shared_engine
        self._drv: _Driver | None = None
        self._s: _AdapterState | None = None

    # ----- lifecycle ---------------------------------------------------

    def _engine_config(self) -> BacktestEngineConfig:
        index = next(_ENGINE_COUNTER)
        return BacktestEngineConfig(
            trader_id=TraderId(f"ENGINE-{index:04d}"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
            run_analysis=False,
        )

    def _add_components(self, eng: BacktestEngine, index: int) -> None:
        """Add this lane's venue, instrument and driver to ``eng``."""
        eng.add_venue(
            venue=self._venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(self.cfg.initial_balance, USD)],
            base_currency=USD,
            default_leverage=Decimal(round(1.0 / self.cfg.margin_pct)),
            book_type=BookType.L1_MBP,
            fee_model=FixedFeeModel(Money(0, USD)),
            reject_stop_orders=False,
        )
        eng.add_instrument(
            Cfd(
                self._instrument,
                Symbol("US100"),
                AssetClass.INDEX,
                USD,
                2,
                2,
                Price.from_str("0.01"),
                Quantity.from_str("0.01"),
                0,
                0,
            )
        )
        driver = _Driver(index, self._instrument)
        eng.add_strategy(driver)
        self._drv = driver

    def _build(self) -> None:
        self.dispose()
        index = next(_ENGINE_COUNTER)
        eng = BacktestEngine(self._engine_config())
        self._add_components(eng, index)
        self._eng = eng

    def dispose(self) -> None:
        """Release the Nautilus engine if this lane owns it. A shared engine is released by its owner."""
        if self._shared:
            return
        if self._eng is not None:
            self._eng.dispose()
        self._eng = None
        self._drv = None

    def _spread(self) -> float:
        return self.cfg.spread_points

    def _quote(self, ts_ns: int, bid: float) -> None:
        if self._eng is None:
            raise RuntimeError("call reset() before step()")
        quote = QuoteTick(
            self._instrument,
            Price.from_str(f"{bid:.2f}"),
            Price.from_str(f"{bid + self._spread():.2f}"),
            Quantity.from_str("1.00"),
            Quantity.from_str("1.00"),
            ts_ns,
            ts_ns,
        )
        self._eng.add_data([quote])
        self._eng.run(streaming=True)

    def _level_quote(self, ts_ns: int, level: float, closing_direction: int) -> None:
        """Feed a quote whose executed side equals ``level`` (see contract)."""
        bid = level if closing_direction == -1 else level - self._spread()
        self._quote(ts_ns, bid)

    # ----- episode -----------------------------------------------------

    def reset(self) -> StepRecord:
        """Build a fresh engine, feed bar 0 and return the first record.

        Returns:
            The record for the first valuation.
        """
        if not self._shared:
            self._build()
        elif self._drv is None:
            raise RuntimeError("a shared lane needs its components added before reset()")
        self._s = _AdapterState(
            bar=0,
            session_day=int(self.tape.day[0]),
            session_start_equity=self.cfg.initial_balance,
            equity=self.cfg.initial_balance,
            prev_equity=self.cfg.initial_balance,
        )
        ts = int(self.tape.ts_ns[0])
        self._quote(ts, float(self.tape.open[0]))
        self._quote(ts + CLOSE_OFFSET_NS, float(self.tape.close[0]))
        record = StepRecord(valuation_bar=0, action=SYSTEM_ACTION, mask=(True, False, False, False))
        self._valuation(record, 0)
        return record

    def step(self, action: int) -> StepRecord:
        """Apply one action decided at the current close.

        Args:
            action: Action code in 0..3.

        Returns:
            The record for the next valuation bar, or a truncated record.
        """
        code = validate_action(action)
        st = self._state()
        cur = st.bar
        b = cur + 1
        if b >= len(self.tape):
            record = StepRecord(valuation_bar=cur, action=code, mask=st.mask, truncated=True)
            end_key = EventKey(len(self.tape), RANK_ACTION, 0)
            record.risk.append(RiskRecord(end_key, code, "truncated_no_next_bar", 0.0, 0.0))
            record.keys.append(end_key)
            record.balance = self._balance()
            record.equity = st.equity
            record.open_pnl = st.equity - record.balance
            record.session_start_equity = st.session_start_equity
            record.latched = st.latched is not None
            record.observation = self._observation(cur)
            return record
        st.bar = b
        st.key_counter = {}
        ts = int(self.tape.ts_ns[b])
        record = StepRecord(valuation_bar=b, action=code, mask=(True, False, False, False))
        day = int(self.tape.day[b])
        if day != st.session_day:
            st.session_start_equity = st.equity
            st.session_day = day
        # rank 1: gap check on the open quote for protective orders from earlier bars
        self._quote(ts, float(self.tape.open[b]))
        self._collect(record, b, RANK_GAP)
        # rank 2: validated action, executed on a second open quote
        self._execute(record, b, code, ts)
        # rank 3: intrabar path for positions opened on earlier bars
        self._intrabar(record, b, ts)
        # rank 4: close quote, floors, breach liquidation, reward
        self._quote(ts + CLOSE_OFFSET_NS, float(self.tape.close[b]))
        self._valuation(record, b)
        return record

    # ----- rank handlers ----------------------------------------------

    def _next_seq(self, b: int, rank: int) -> int:
        st = self._state()
        seq = st.key_counter.get(rank, 0)
        st.key_counter[rank] = seq + 1
        return seq

    def _collect(self, record: StepRecord, b: int, rank: int) -> None:
        """Move driver fills into the record with keys from this rank's counter."""
        driver = self._driver()
        st = self._state()
        for reason, px, signed in driver.fills:
            key = EventKey(b, rank, self._next_seq(b, rank))
            order_sign = 1 if signed > 0 else -1
            # FillRecord.direction is the position side: an exit order is opposite to it
            position_side = order_sign if reason == "entry" else -order_sign
            if reason == "entry":
                st.entry_bar = b
                st.entry_px = px
            record.fills.append(FillRecord(key, reason, position_side, abs(signed), px, 0.0))
            record.keys.append(key)
        driver.fills.clear()
        for text in driver.denials:
            record.risk.append(
                RiskRecord(
                    EventKey(b, rank, self._next_seq(b, rank)),
                    SYSTEM_ACTION,
                    "rejected_masked",
                    0.0,
                    0.0,
                )
            )
            del text
        driver.denials.clear()

    def _execute(self, record: StepRecord, b: int, code: int, ts: int) -> None:
        st = self._state()
        key = EventKey(b, RANK_ACTION, 0)
        if code == ACTION_HOLD:
            record.risk.append(RiskRecord(key, code, "no_trade", 0.0, 0.0))
            return
        flat = self._is_flat()
        if code == ACTION_FLATTEN:
            if flat:
                record.risk.append(RiskRecord(key, code, "rejected_flat", 0.0, 0.0))
                return
            self._submit_market("flatten", self._close_side(), ts + 1, float(self.tape.open[b]))
            self._collect(record, b, RANK_ACTION)
            record.risk.append(RiskRecord(key, code, "accepted", 0.0, 0.0))
            return
        direction = 1 if code == ACTION_LONG else -1
        requested = rules.requested_risk(self.cfg)
        capacity = rules.remaining_capacity(self.cfg, st.equity, st.session_start_equity)
        if st.refusal is not None:
            record.risk.append(RiskRecord(key, code, st.refusal, requested, capacity))
            return
        if not flat:
            record.risk.append(RiskRecord(key, code, "rejected_masked", requested, capacity))
            return
        side = OrderSide.BUY if direction == 1 else OrderSide.SELL
        self._submit_market("entry", side, ts + 1, float(self.tape.open[b]))
        self._collect(record, b, RANK_ACTION)
        if self._is_flat():
            refusal: RiskOutcome = "rejected_margin"
            record.risk.append(RiskRecord(key, code, refusal, requested, capacity))
            return
        record.risk.append(RiskRecord(key, code, "accepted", requested, capacity))

    def _submit_market(
        self, reason: FillReason, side: OrderSide, exec_ts: int, exec_px: float
    ) -> None:
        """Submit a market order and feed the execution quote that fills it."""
        driver = self._driver()
        order = driver.order_factory.market(
            self._instrument, side, Quantity.from_str(f"{self.cfg.lots:.2f}")
        )
        driver.tags[str(order.client_order_id)] = reason
        driver.submit_order(order)
        self._quote(exec_ts, exec_px)

    def _intrabar(self, record: StepRecord, b: int, ts: int) -> None:
        st = self._state()
        if self._is_flat() or st.entry_bar >= b:
            return
        direction = self._direction()
        sp = self._spread()
        h = float(self.tape.high[b])
        lo = float(self.tape.low[b])
        if direction == 1:
            sl_hit = lo <= st.stop
            tp_hit = h >= st.target
        else:
            sl_hit = h + sp >= st.stop
            tp_hit = lo + sp <= st.target
        if sl_hit and tp_hit:
            record.risk.append(
                RiskRecord(
                    EventKey(b, RANK_INTRABAR, 0), SYSTEM_ACTION, "ambiguous_stop_wins", 0.0, 0.0
                )
            )
            st.key_counter[RANK_INTRABAR] = 1
        if sl_hit:
            self._level_quote(ts + 20 * NS, st.stop, -direction)
        elif tp_hit:
            self._level_quote(ts + 20 * NS, st.target, -direction)
        else:
            self._quote(
                ts + 20 * NS,
                float(self.tape.low[b]) if direction == 1 else float(self.tape.high[b]),
            )
            self._quote(
                ts + 40 * NS,
                float(self.tape.high[b]) if direction == 1 else float(self.tape.low[b]),
            )
        self._collect(record, b, RANK_INTRABAR)
        if sl_hit and tp_hit and not self._is_flat():
            raise RuntimeError("ambiguous bar: the stop level did not close the position")

    def _valuation(self, record: StepRecord, b: int) -> None:
        st = self._state()
        ts = int(self.tape.ts_ns[b])
        breach = None
        if st.latched is None:
            breach = rules.breach_reason(self.cfg, self._equity(), st.session_start_equity)
        record.keys.append(EventKey(b, RANK_VALUATION, 0))
        if breach is not None:
            st.latched = breach
            record.breach = breach
            if not self._is_flat():
                record.risk.append(
                    RiskRecord(
                        EventKey(b, RANK_VALUATION, 1), SYSTEM_ACTION, "breach_liquidated", 0.0, 0.0
                    )
                )
                st.key_counter[RANK_VALUATION] = 1
                self._submit_market(
                    "breach",
                    self._close_side(),
                    ts + CLOSE_OFFSET_NS + 1,
                    float(self.tape.close[b]),
                )
                self._collect(record, b, RANK_VALUATION)
        equity = self._equity()
        reward = rules.step_reward(self.cfg, st.prev_equity, equity, breach is not None)
        st.equity = equity
        st.prev_equity = equity
        record.reward = reward
        record.balance = self._balance()
        record.equity = equity
        record.open_pnl = equity - record.balance
        record.session_start_equity = st.session_start_equity
        record.latched = st.latched is not None
        if not self._is_flat() and st.entry_bar == b:
            self._place_protective(b)
        record.observation = self._observation(b)
        flat = self._is_flat()
        st.refusal = rules.entry_refusal(
            self.cfg,
            flat=flat,
            latched=st.latched is not None,
            equity=equity,
            session_start_equity=st.session_start_equity,
            margin_price=float(self.tape.close[b]),
        )
        entry_ok = st.refusal is None
        st.mask = (True, entry_ok, entry_ok, not flat)
        record.mask = st.mask

    def _place_protective(self, b: int) -> None:
        st = self._state()
        driver = self._driver()
        direction = self._direction()
        st.stop = st.entry_px - direction * self.cfg.stop_distance
        st.target = st.entry_px + direction * self.cfg.target_distance
        side = OrderSide.SELL if direction == 1 else OrderSide.BUY
        qty = Quantity.from_str(f"{self.cfg.lots:.2f}")
        stop = driver.order_factory.stop_market(
            self._instrument, side, qty, Price.from_str(f"{st.stop:.2f}")
        )
        target = driver.order_factory.limit(
            self._instrument, side, qty, Price.from_str(f"{st.target:.2f}")
        )
        driver.tags[str(stop.client_order_id)] = "stop"
        driver.tags[str(target.client_order_id)] = "target"
        driver.submit_order(stop)
        driver.submit_order(target)

    # ----- queries -----------------------------------------------------

    def _net(self) -> float:
        return float(self._driver().portfolio.net_position(self._instrument))

    def _is_flat(self) -> bool:
        return self._net() == 0.0

    def _direction(self) -> int:
        return 1 if self._net() > 0 else -1

    def _close_side(self) -> OrderSide:
        return OrderSide.SELL if self._net() > 0 else OrderSide.BUY

    def _balance(self) -> float:
        account = self._driver().portfolio.account(self._venue)
        assert account is not None
        return float(account.balance_total(USD))

    def _equity(self) -> float:
        unrealized = self._driver().portfolio.unrealized_pnl(self._instrument)
        return self._balance() + (0.0 if unrealized is None else float(unrealized))

    def _observation(self, b: int) -> tuple[float, ...]:
        st = self._state()
        net = self._net()
        capacity = rules.remaining_capacity(self.cfg, st.equity, st.session_start_equity)
        closes = None if b == 0 else (float(self.tape.close[b - 1]), float(self.tape.close[b]))
        return rules.observation_vector(
            self.cfg,
            direction=0 if net == 0 else (1 if net > 0 else -1),
            open_lots=abs(net),
            equity=st.equity,
            open_pnl=st.equity - self._balance(),
            capacity=capacity,
            latched=st.latched is not None,
            closes=closes,
        )

    def _state(self) -> _AdapterState:
        if self._s is None:
            raise RuntimeError("call reset() before step()")
        return self._s

    def _driver(self) -> _Driver:
        if self._drv is None:
            raise RuntimeError("call reset() before step()")
        return self._drv

    # ----- serialisation -----------------------------------------------

    def snapshot(self) -> bytes | None:
        """Return ``None``: the engine cannot serialise mid-episode state here.

        A resume must replay from :meth:`reset`.
        """
        return None

    def restore(self, blob: bytes) -> None:
        """Refuse to restore, because :meth:`snapshot` returns ``None``.

        Args:
            blob: Unused.

        Raises:
            NotImplementedError: Always.
        """
        del blob
        raise NotImplementedError(
            "NautilusTrader BacktestEngine holds Rust kernel state; resume is replay from reset()"
        )


__all__ = ["ENGINE_NAME", "NautilusTraderEngine"]


class NautilusMultiLaneEngine:
    """Several lanes inside one NautilusTrader engine, fed in global time order (ENGINE-REUSE item 4).

    Each lane gets its own venue, instrument and driver, so each lane keeps a separate account. That
    separation is probe P8. The phase scheduler feeds every lane's quotes in one increasing clock,
    which the single engine requires. Stand-alone engines are unchanged.
    """

    def __init__(self, tapes: Sequence[BarTape], config: SpikeConfig | None = None) -> None:
        """Build one shared engine and add the components of every lane.

        Args:
            tapes: One validated bar tape per lane.
            config: Shared parameters. Defaults to :class:`SpikeConfig`.

        Raises:
            ValueError: If no lane is given.
        """
        if not tapes:
            raise ValueError("a multi-lane engine needs at least one lane")
        self.cfg = config or SpikeConfig()
        index = next(_ENGINE_COUNTER)
        self._eng: BacktestEngine | None = BacktestEngine(
            BacktestEngineConfig(
                trader_id=TraderId(f"ENGINE-{index:04d}"),
                logging=LoggerConfig(stdout_level=LogLevel.ERROR),
                run_analysis=False,
            )
        )
        assert self._eng is not None
        self.lanes: list[NautilusTraderEngine] = [
            NautilusTraderEngine(tape, self.cfg, lane=k, shared_engine=self._eng)
            for k, tape in enumerate(tapes)
        ]
        for lane in self.lanes:
            lane._add_components(self._eng, next(_ENGINE_COUNTER))

    def run(self, actions: Sequence[Sequence[int]]) -> list[list[StepRecord]]:
        """Run every lane with its own action tape, in global time order.

        Args:
            actions: Per lane, one action per bar after the first. Each lane uses the first
                ``len(actions[k]) + 1`` bars of its tape.

        Returns:
            Per lane, the records in bar order, the reset record first.
        """
        lane_ts = [
            [int(t) for t in lane.tape.ts_ns[: len(lane_actions) + 1]]
            for lane, lane_actions in zip(self.lanes, actions, strict=True)
        ]
        return run_lanes(self.lanes, lane_ts, actions)

    def dispose(self) -> None:
        """Release the shared engine and detach every lane."""
        if self._eng is not None:
            self._eng.dispose()
        self._eng = None
        for lane in self.lanes:
            lane._eng = None
            lane._drv = None
