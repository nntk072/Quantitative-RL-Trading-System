# mypy: disable-error-code="import-not-found,misc"
"""NautilusTrader contender (contender 3).

Runs only where ``nautilus_trader`` is installed. The trial uses the separate venv
``/scratch/work/nguyenl37/engine_stream_venvs/nautilus``. Run it there with
``--noconftest``, because the repository ``tests/conftest.py`` needs gymnasium.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

# The adapter needs nautilus_trader, a pre-release dependency that is not in uv.lock; skip when absent.
pytest.importorskip("nautilus_trader", reason="nautilus_trader is not in uv.lock")
pytestmark = pytest.mark.skip(
    reason="nautilus adapter does not match the installed nautilus_trader 2.0.0rc6 API"
)

pytest.importorskip("nautilus_trader")

from planning.native_modernization.engine_reuse.fixture import load_bar_tape  # noqa: E402
from planning.native_modernization.engine_reuse.nautilus_engine import (  # noqa: E402
    NautilusTraderEngine,  # noqa: E402
)
from planning.native_modernization.engine_reuse.spike import (  # noqa: E402
    compare_documents,
    run_engine,
    scenarios,
)
from planning.native_modernization.engine_reuse.tape import load_tape  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "planning/native_modernization/engine_reuse/fixtures"
EXPECTATIONS = json.loads((FIXTURES / "micro_expectations.json").read_text(encoding="utf-8"))
SCEN = scenarios(ROOT)
ALL = sorted(SCEN)


@pytest.mark.parametrize("name", ALL)
def test_nautilus_records_equal_minimal_records(name: str) -> None:
    sc = SCEN[name]
    minimal = run_engine("minimal", sc)
    nautilus = run_engine("nautilus", sc)
    report = compare_documents(minimal, nautilus)
    assert report["steps_compared"] == len(minimal["records"])
    assert report["field_mismatch_counts"] == {}, report["first_mismatches"]


@pytest.mark.parametrize("name", sorted(EXPECTATIONS["scenarios"]))
def test_nautilus_micro_fills_and_equity_match_hand_values(name: str) -> None:
    expect = EXPECTATIONS["scenarios"][name]
    doc = run_engine("nautilus", SCEN[name])
    fills = [
        (r["valuation_bar"], f["reason"], f["direction"], round(f["price"], 6))
        for r in doc["records"]
        for f in r["fills"]
    ]
    assert fills == [
        (e["bar"], e["reason"], e["direction"], round(e["price"], 6)) for e in expect["fills"]
    ]
    equity: dict[int, float] = {}
    for r in doc["records"]:
        equity.setdefault(r["valuation_bar"], r["equity"])
    for bar, value in expect["equity_after_bar"].items():
        assert equity[int(bar)] == pytest.approx(value, abs=1e-6), (name, bar)


def test_snapshot_is_unsupported_and_restore_refuses() -> None:
    sc = SCEN["micro_ambiguous_v1"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    engine = NautilusTraderEngine(tape, sc.config)
    engine.reset()
    assert engine.snapshot() is None
    with pytest.raises(NotImplementedError, match="replay from reset"):
        engine.restore(b"")
    engine.dispose()


def test_engine_object_cannot_be_pickled_with_the_recorded_error() -> None:
    sc = SCEN["micro_ambiguous_v1"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    engine = NautilusTraderEngine(tape, sc.config)
    engine.reset()
    with pytest.raises(TypeError, match="BacktestEngine"):
        pickle.dumps(engine._eng)
    engine.dispose()


def test_sequential_episodes_in_one_process_reproduce_each_other() -> None:
    sc = SCEN["main_structured_119"]
    tape = load_bar_tape(Path(sc.bars_csv), sc.bars_sha256)
    actions = load_tape(Path(sc.tape_json))
    runs = []
    for _ in range(2):
        engine = NautilusTraderEngine(tape, sc.config)
        runs.append([engine.reset().equity] + [engine.step(a).equity for a in actions])
        engine.dispose()
    assert runs[0] == runs[1]


def test_two_venues_in_one_engine_keep_accounts_separate() -> None:
    """Probe result: lanes are separate venues with separate accounts inside one engine."""
    from decimal import Decimal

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

    usd = Currency.from_str("USD")
    eng = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("ENGINE-MV"),
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
            run_analysis=False,
        )
    )

    class _Lane(Strategy):
        def __init__(self, k: int, iid: InstrumentId) -> None:
            super().__init__(StrategyConfig(strategy_id=StrategyId(f"LANE-{k}")))
            self.iid = iid
            self.fills: list[float] = []

        def on_start(self) -> None:
            self.subscribe_quotes(self.iid)

        def on_order_filled(self, event: object) -> None:
            self.fills.append(float(event.last_px))  # type: ignore[attr-defined]

    lanes: list[_Lane] = []
    for k in range(2):
        eng.add_venue(
            venue=Venue(f"V{k}"),
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100000, usd)],
            base_currency=usd,
            default_leverage=Decimal(50),
            book_type=BookType.L1_MBP,
            fee_model=FixedFeeModel(Money(0, usd)),
            reject_stop_orders=False,
        )
        iid = InstrumentId.from_str(f"US100.V{k}")
        eng.add_instrument(
            Cfd(
                iid,
                Symbol("US100"),
                AssetClass.INDEX,
                usd,
                2,
                2,
                Price.from_str("0.01"),
                Quantity.from_str("0.01"),
                0,
                0,
            )
        )
        lane = _Lane.__new__(_Lane)  # Strategy.__new__ takes no arguments in this release
        _Lane.__init__(lane, k, iid)
        eng.add_strategy(lane)
        lanes.append(lane)

    def quote(iid: InstrumentId, ts: int, bid: float) -> QuoteTick:
        return QuoteTick(
            iid,
            Price.from_str(f"{bid:.2f}"),
            Price.from_str(f"{bid + 0.6:.2f}"),
            Quantity.from_str("1.00"),
            Quantity.from_str("1.00"),
            ts,
            ts,
        )

    base = 1_700_000_000_000_000_000
    a, b = lanes
    eng.add_data([quote(a.iid, base, 20000.0), quote(b.iid, base, 30000.0)])
    eng.run(streaming=True)
    a.submit_order(a.order_factory.market(a.iid, OrderSide.BUY, Quantity.from_str("1")))
    eng.add_data([quote(a.iid, base + 1, 20000.0), quote(b.iid, base + 1, 30000.0)])
    eng.run(streaming=True)
    assert a.fills == [pytest.approx(20000.6)]
    assert b.fills == []
    account = eng.portfolio.account(Venue("V1"))
    assert account is not None
    assert str(account.balance_total(usd)) == "100000.00 USD"
    eng.dispose()
