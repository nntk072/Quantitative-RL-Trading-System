# mypy: disable-error-code="import-not-found,misc"
# NautilusTrader is installed only in the isolated trial venv; see nautilus_engine.py.
"""Probes of NautilusTrader 2.0.0rc6 behaviour that shaped the adapter.

Run in the isolated trial venv (the main venv does not have nautilus_trader)::

    /scratch/work/nguyenl37/engine_stream_venvs/nautilus/bin/python -m planning.native_modernization.engine_reuse.nautilus_probes

Each probe prints one ``PROBE`` line. The results are the evidence cited in
``engine_selection.md``. The probes build their own engines and do not use the adapter.
"""

from __future__ import annotations

import itertools
import pickle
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

USD = Currency.from_str("USD")
IID = InstrumentId.from_str("US100.SIM")
NS = 1_000_000_000
BASE = 1_700_000_000_000_000_000
_ENGINE_IDS = itertools.count()


class _Probe(Strategy):
    """Records fills. ``cancel_siblings`` turns on the sibling-cancel handler."""

    def __init__(self, sid: str, iid: InstrumentId, cancel_siblings: bool) -> None:
        super().__init__(StrategyConfig(strategy_id=StrategyId(sid)))
        self.iid = iid
        self.cancel_siblings = cancel_siblings
        self.fills: list[tuple[str, float]] = []
        self.rejects: list[str] = []

    def on_start(self) -> None:
        self.subscribe_quotes(self.iid)

    def on_order_filled(self, event: Any) -> None:
        self.fills.append((str(event.order_side), float(event.last_px)))
        if self.cancel_siblings:
            for order in self.cache.orders():
                if str(order.client_order_id) != str(event.client_order_id) and not order.is_closed:
                    self.cancel_order(order.client_order_id)

    def on_order_rejected(self, event: Any) -> None:
        self.rejects.append(str(event.reason))


def _balance_text(eng: BacktestEngine, venue: str) -> str:
    account = eng.portfolio.account(Venue(venue))
    assert account is not None
    return str(account.balance_total(USD))


def _make_strategy(eng: BacktestEngine, sid: str, iid: InstrumentId, cancel: bool) -> _Probe:
    strat = _Probe.__new__(_Probe)  # Strategy.__new__ takes no arguments in this release
    _Probe.__init__(strat, sid, iid, cancel)
    eng.add_strategy(strat)
    return strat


def _engine(reject_stop_orders: bool, venues: int = 1) -> BacktestEngine:
    eng = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId(f"PROBE-{next(_ENGINE_IDS):04d}"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
            run_analysis=False,
        )
    )
    for k in range(venues):
        venue = Venue("SIM" if venues == 1 else f"V{k}")
        eng.add_venue(
            venue=venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100000, USD)],
            base_currency=USD,
            default_leverage=Decimal(50),
            book_type=BookType.L1_MBP,
            fee_model=FixedFeeModel(Money(0, USD)),
            reject_stop_orders=reject_stop_orders,
        )
        iid = InstrumentId.from_str("US100.SIM" if venues == 1 else f"US100.V{k}")
        eng.add_instrument(
            Cfd(
                iid,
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
    return eng


def _quote(iid: InstrumentId, ts: int, bid: float) -> QuoteTick:
    return QuoteTick(
        iid,
        Price.from_str(f"{bid:.2f}"),
        Price.from_str(f"{bid + 0.6:.2f}"),
        Quantity.from_str("1.00"),
        Quantity.from_str("1.00"),
        ts,
        ts,
    )


def _feed(eng: BacktestEngine, iid: InstrumentId, ts: int, bid: float) -> None:
    eng.add_data([_quote(iid, ts, bid)])
    eng.run(streaming=True)


def probe_market_fill_timing() -> None:
    eng = _engine(False)
    strat = _make_strategy(eng, "S-P1", IID, False)
    _feed(eng, IID, BASE, 20000.0)
    strat.submit_order(strat.order_factory.market(IID, OrderSide.BUY, Quantity.from_str("1")))
    _feed(eng, IID, BASE + 1, 20000.0)
    print(
        f"PROBE P1 market order submitted after quote 1 fills on the next quote at ask: {strat.fills}"
    )
    eng.dispose()


def probe_stop_rejection_and_touch() -> None:
    for reject in (True, False):
        eng = _engine(reject)
        strat = _make_strategy(eng, "S-P2", IID, False)
        _feed(eng, IID, BASE, 20000.0)
        strat.submit_order(strat.order_factory.market(IID, OrderSide.BUY, Quantity.from_str("1")))
        _feed(eng, IID, BASE + 1, 20000.0)
        # the stop sits above the market bid, so it is marketable when processed
        strat.submit_order(
            strat.order_factory.stop_market(
                IID, OrderSide.SELL, Quantity.from_str("1"), Price.from_str("19990.00")
            )
        )
        _feed(eng, IID, BASE + 2 * NS, 19989.99)
        print(
            f"PROBE P2 reject_stop_orders={reject}: fills={strat.fills} rejects={[r[:60] for r in strat.rejects]}"
        )
        eng.dispose()
    eng = _engine(False)
    strat = _make_strategy(eng, "S-P3", IID, False)
    _feed(eng, IID, BASE, 20000.0)
    strat.submit_order(strat.order_factory.market(IID, OrderSide.BUY, Quantity.from_str("1")))
    _feed(eng, IID, BASE + 1, 20000.0)
    strat.submit_order(
        strat.order_factory.stop_market(
            IID, OrderSide.SELL, Quantity.from_str("1"), Price.from_str("19990.00")
        )
    )
    _feed(eng, IID, BASE + 2 * NS, 19995.0)
    _feed(eng, IID, BASE + 3 * NS, 19990.00)
    print(f"PROBE P3 stop-market touch at exactly the level fills at: {strat.fills[-1:]}")
    eng.dispose()
    eng = _engine(False)
    strat = _make_strategy(eng, "S-P3B", IID, False)
    _feed(eng, IID, BASE, 20000.0)
    strat.submit_order(strat.order_factory.market(IID, OrderSide.BUY, Quantity.from_str("1")))
    _feed(eng, IID, BASE + 1, 20000.0)
    strat.submit_order(
        strat.order_factory.stop_market(
            IID, OrderSide.SELL, Quantity.from_str("1"), Price.from_str("19990.00")
        )
    )
    _feed(eng, IID, BASE + 2 * NS, 19995.0)
    _feed(eng, IID, BASE + 3 * NS, 19985.00)
    print(
        f"PROBE P3B stop-market through the level on a quote fills at the quote bid: {strat.fills[-1:]}"
    )
    eng.dispose()


def probe_sibling_cancel_required() -> None:
    for cancel in (False, True):
        eng = _engine(False)
        strat = _make_strategy(eng, f"S-P4-{cancel}", IID, cancel)
        _feed(eng, IID, BASE, 20000.0)
        strat.submit_order(strat.order_factory.market(IID, OrderSide.BUY, Quantity.from_str("1")))
        _feed(eng, IID, BASE + 1, 20000.0)
        strat.submit_order(
            strat.order_factory.stop_market(
                IID, OrderSide.SELL, Quantity.from_str("1"), Price.from_str("19990.00")
            )
        )
        strat.submit_order(
            strat.order_factory.limit(
                IID, OrderSide.SELL, Quantity.from_str("1"), Price.from_str("20010.00")
            )
        )
        _feed(eng, IID, BASE + 2 * NS, 19980.00)
        _feed(eng, IID, BASE + 3 * NS, 20020.00)
        positions = [str(p.side) for p in strat.cache.positions()]
        print(
            f"PROBE P4 sibling cancel={cancel}: fills={[f[1] for f in strat.fills]} positions={positions}"
        )
        eng.dispose()


def probe_gap_limit_fill() -> None:
    eng = _engine(False)
    strat = _make_strategy(eng, "S-P5", IID, False)
    _feed(eng, IID, BASE, 20000.0)
    strat.submit_order(strat.order_factory.market(IID, OrderSide.BUY, Quantity.from_str("1")))
    _feed(eng, IID, BASE + 1, 20000.0)
    strat.submit_order(
        strat.order_factory.limit(
            IID, OrderSide.SELL, Quantity.from_str("1"), Price.from_str("20010.00")
        )
    )
    _feed(eng, IID, BASE + 2 * NS, 20015.00)
    print(
        f"PROBE P5 limit sell at 20010.00 gapped through by bid 20015.00 fills at: {strat.fills[-1:]}"
    )
    eng.dispose()


def probe_pickle() -> None:
    eng = _engine(False)
    _make_strategy(eng, "S-P6", IID, False)
    _feed(eng, IID, BASE, 20000.0)
    try:
        pickle.dumps(eng)
        print("PROBE P6 pickle BacktestEngine: ok")
    except Exception as exc:  # noqa: BLE001 - the probe records the exact failure
        print(f"PROBE P6 pickle BacktestEngine: {type(exc).__name__}: {exc}")
    eng.dispose()


def _step_orders(strat: _Probe, i: int) -> None:
    """Buy on the first bar and sell on the fourth, so each lane books orders."""
    if i == 0:
        strat.submit_order(strat.order_factory.market(IID, OrderSide.BUY, Quantity.from_str("1")))
    if i == 3:
        strat.submit_order(strat.order_factory.market(IID, OrderSide.SELL, Quantity.from_str("1")))


def _run_lane(eng: BacktestEngine, strat: _Probe, bids: list[float]) -> list[str]:
    seen: list[str] = []
    for i, bid in enumerate(bids):
        _feed(eng, IID, BASE + i * NS, bid)
        _step_orders(strat, i)
        seen.append(str(strat.fills))
    return seen


def probe_batching() -> None:
    bids = [20000.0, 20001.0, 20002.0, 19990.0, 19985.0, 20005.0]
    ref_eng = _engine(False)
    ref = _run_lane(ref_eng, _make_strategy(ref_eng, "S-P7-REF", IID, False), bids)
    ref_eng.dispose()
    sequential = []
    for k in range(2):
        eng = _engine(False)
        sequential.append(
            _run_lane(eng, _make_strategy(eng, f"S-P7-SEQ{k}", IID, False), bids) == ref
        )
        eng.dispose()
    print(
        f"PROBE P7 sequential engines (orders booked) in one process reproduce the reference: {sequential}"
    )
    engines = [_engine(False) for _ in range(2)]
    strats = [_make_strategy(e, f"S-P7-I{k}", IID, False) for k, e in enumerate(engines)]
    lanes: list[list[str]] = [[] for _ in engines]
    errors = 0
    for i, bid in enumerate(bids):
        for k, e in enumerate(engines):
            try:
                _feed(e, IID, BASE + i * NS, bid)
                _step_orders(strats[k], i)
            except Exception:  # noqa: BLE001 - count failures of interleaved engines
                errors += 1
            lanes[k].append(str(strats[k].fills))
    same = all(lane == ref for lane in lanes)
    print(
        f"PROBE P7 two engines interleaved in one process (orders booked) reproduce the reference: "
        f"{same}; exceptions={errors}; lane0_fills={strats[0].fills} lane1_fills={strats[1].fills}"
    )
    for e in engines:
        e.dispose()


def probe_two_venues() -> None:
    eng = _engine(False, venues=2)
    iid0 = InstrumentId.from_str("US100.V0")
    iid1 = InstrumentId.from_str("US100.V1")
    a = _make_strategy(eng, "S-P8-A", iid0, False)
    b = _make_strategy(eng, "S-P8-B", iid1, False)
    eng.add_data([_quote(iid0, BASE, 20000.0), _quote(iid1, BASE, 30000.0)])
    eng.run(streaming=True)
    a.submit_order(a.order_factory.market(iid0, OrderSide.BUY, Quantity.from_str("1")))
    eng.add_data([_quote(iid0, BASE + 1, 20000.0), _quote(iid1, BASE + 1, 30000.0)])
    eng.run(streaming=True)
    print(
        f"PROBE P8 two venues in one engine: fills A={a.fills} fills B={b.fills} "
        f"balances={[_balance_text(eng, v) for v in ('V0', 'V1')]}"
    )
    eng.dispose()


def main() -> None:
    probe_market_fill_timing()
    probe_stop_rejection_and_touch()
    probe_sibling_cancel_required()
    probe_gap_limit_fill()
    probe_pickle()
    probe_batching()
    probe_two_venues()


if __name__ == "__main__":
    main()
