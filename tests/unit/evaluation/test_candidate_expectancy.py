from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from evaluation.candidate_execution import replay_candidate_proposal
from evaluation.candidate_expectancy import (
    SessionBars,
    aggregate_cells,
    cost_scenarios,
    ema_runner_net_r,
    evaluate_expectancy_gate,
    order_r,
    replay_scenario,
)
from evaluation.candidate_outcomes import CandidateOutcomeHorizonMapping
from evaluation.candidate_proposals import CandidateProposal
from market_data.loading.ticks import TickBook

START = pd.Timestamp("2025-01-02T15:00:00Z")
CLOSE = START + pd.Timedelta(minutes=30)
GROSS, SPREAD, NET, STRESS = cost_scenarios((1.0, 2.0))


def _grid() -> pd.DatetimeIndex:
    return pd.date_range(START - pd.Timedelta(hours=1), CLOSE + pd.Timedelta(hours=1), freq="min")


def _mapping(proposal: CandidateProposal) -> CandidateOutcomeHorizonMapping:
    grid = _grid()
    return CandidateOutcomeHorizonMapping(
        mapping_id="synthetic-test-horizon-v1",
        proposal_id=proposal.proposal_id,
        anchor_at=proposal.eligible_action_fill_time or proposal.valid_from,
        cutoff_at=CLOSE.isoformat(),
        bar_grid_sha256=hashlib.sha256(
            grid.to_numpy(dtype="datetime64[ns]").view("i8").tobytes()
        ).hexdigest(),
    )


def _proposal(direction: int, entry_type: str, entry: float, stop: float, target: float):
    return CandidateProposal(
        candidate_id=3,
        idea_family="ifvg_retest",
        source_timeframe="M5",
        direction=direction,
        source_event_id="event",
        signal_confirmed_at=(START - pd.Timedelta(minutes=1)).isoformat(),
        quote_observed_at=START.isoformat(),
        valid_from=START.isoformat(),
        expires_at=(START + pd.Timedelta(minutes=10)).isoformat(),
        entry_type=entry_type,  # type: ignore[arg-type]
        proposed_entry_price=entry,
        permissible_stop_choices=(("sl", stop),),
        permissible_target_choices=(("tp", target),),
        price_increment=0.01,
        max_wait_seconds=600.0,
        selected_stop_choice=("sl", stop),
        selected_target_choice=("tp", target),
        source_zone_low=entry - 1.0 if entry_type == "limit" else None,
        source_zone_high=entry + 1.0 if entry_type == "limit" else None,
    )


def _book(seconds: list[float], bids: list[float], spread: float = 0.2) -> TickBook:
    ts = np.asarray([START.value + int(s * 1e9) for s in seconds], dtype=np.int64)
    bid = np.asarray(bids, dtype=np.float64)
    return TickBook(ts, bid, bid + spread)


def _replay(proposal, book, scenario, slippage: float = 0.0):
    return replay_scenario(
        proposal,
        book,
        scenario,
        observed_until=CLOSE,
        horizon_mapping=_mapping(proposal),
        bar_grid=_grid(),
        session_close=CLOSE,
        slippage_points=slippage,
        commission_per_lot=0.0,
        contract_size=1.0,
        max_quote_wait_ms=5000,
        execution_seed=7,
    )


def test_cost_scenarios_need_the_one_times_multiplier() -> None:
    assert [s.name for s in cost_scenarios((1.0, 1.5))] == ["gross", "spread", "net_1", "net_1.5"]
    with pytest.raises(ValueError, match="include 1.0"):
        cost_scenarios((1.5,))


def test_pruned_replay_matches_the_full_book_replay() -> None:
    rng = np.random.default_rng(0)
    statuses = set()
    for _ in range(300):
        seconds = np.sort(rng.uniform(0.0, 1800.0, size=400))
        seconds[0] = 0.1
        bids = np.round(100.0 + np.cumsum(rng.normal(0.0, 0.15, size=400)), 2)
        book = _book(list(seconds), list(bids))
        direction = int(rng.choice([-1, 1]))
        entry_type = str(rng.choice(["market", "limit"]))
        entry = round(100.0 - direction * (0.7 if entry_type == "limit" else 0.0), 2)
        proposal = _proposal(
            direction,
            entry_type,
            entry,
            stop=round(entry - direction * float(rng.uniform(0.5, 3.0)), 2),
            target=round(entry + direction * float(rng.uniform(0.5, 4.0)), 2),
        )
        pruned = _replay(proposal, book, NET, slippage=0.05)
        full = replay_candidate_proposal(
            proposal,
            book,
            stop_choice="sl",
            target_choice="tp",
            observed_until=CLOSE,
            horizon_mapping=_mapping(proposal),
            bar_grid=_grid(),
            session_close_time=CLOSE,
            max_quote_wait_ms=5000,
            tick_fill_slippage_points=0.05,
            execution_seed=7,
        )
        assert pruned == full
        statuses.add((full.status, full.exit_reason))
    assert {("filled_resolved", "sl"), ("filled_resolved", "tp")} <= statuses
    assert ("filled_resolved", "session_close") in statuses
    assert ("unfilled_expired", None) in statuses


def test_scenarios_split_gross_spread_and_slippage() -> None:
    proposal = _proposal(1, "market", 100.1, stop=98.1, target=102.0)
    book = _book([0.1, 60.0], [99.9, 102.2])

    gross = _replay(proposal, book, GROSS, slippage=0.5)
    spread = _replay(proposal, book, SPREAD, slippage=0.5)
    net = _replay(proposal, book, NET, slippage=0.5)
    stressed = _replay(proposal, book, STRESS, slippage=0.5)

    assert gross.net_r == pytest.approx((102.3 - 100.0) / 1.9)
    assert spread.net_r == pytest.approx((102.2 - 100.1) / 2.0)
    assert net.net_r == pytest.approx((101.7 - 100.6) / 2.5)
    # Doubled cost widens the spread around the mid and doubles slippage.
    assert stressed.net_r == pytest.approx((101.1 - 101.2) / (101.2 - 98.1))


def test_limit_r_uses_the_risk_set_at_submission() -> None:
    proposal = _proposal(1, "limit", 100.0, stop=99.0, target=103.0)
    # The ask gaps to 0.01 above the stop; the same quote's bid is already through it.
    book = _book([0.1], [98.81])

    outcome = _replay(proposal, book, SPREAD)

    assert outcome.net_r == pytest.approx((98.81 - 99.01) / 0.01)
    assert order_r(proposal, outcome) == pytest.approx((98.81 - 99.01) / 1.0)


def _bars(closes: list[float], emas: list[float], highs: list[float]) -> SessionBars:
    count = len(closes)
    return SessionBars(
        start_ns=np.asarray([START.value + i * 60_000_000_000 for i in range(count)]),
        high=np.asarray(highs),
        low=np.asarray(closes) - 0.5,
        close=np.asarray(closes),
        ema=np.asarray(emas),
    )


def _runner(book: TickBook, bars: SessionBars) -> tuple[float, float]:
    proposal = _proposal(1, "market", 100.2, stop=99.2, target=102.0)
    bracket = _replay(proposal, book, SPREAD)
    assert bracket.net_r is not None
    value = ema_runner_net_r(
        proposal,
        bracket,
        book,
        bars,
        SPREAD,
        runner_fraction=0.25,
        session_close=CLOSE,
        slippage_points=0.0,
        commission_per_lot=0.0,
        contract_size=1.0,
    )
    assert value is not None
    return float(bracket.net_r), value


def test_ema_runner_exits_after_the_first_close_beyond_the_ema() -> None:
    book = _book([0.1, 30.0, 90.0, 120.5, 600.0], [100.0, 102.0, 103.0, 101.0, 105.0])
    bracket, value = _runner(
        book,
        _bars(
            closes=[102.0, 101.5, 104.0], emas=[101.0, 102.0, 102.0], highs=[102.0, 103.0, 104.0]
        ),
    )

    # Close below the EMA on bar 1, so the runner fills at the first quote after it.
    assert value == pytest.approx(0.75 * bracket + 0.25 * (101.0 - 100.2) / 1.0)


def test_ema_runner_keeps_the_original_stop() -> None:
    book = _book([0.1, 30.0, 45.0, 600.0], [100.0, 102.0, 99.0, 105.0])
    bracket, value = _runner(book, _bars(closes=[103.0], emas=[100.0], highs=[103.0]))

    assert value == pytest.approx(0.75 * bracket + 0.25 * (99.0 - 100.2) / 1.0)


def test_ema_runner_follows_the_bracket_when_the_target_never_filled() -> None:
    book = _book([0.1, 30.0], [100.0, 99.0])
    bracket, value = _runner(book, _bars(closes=[99.0], emas=[100.0], highs=[100.0]))

    assert value == bracket


def _orders(net: float, stressed: float, count: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "setup_family": "po3",
            "source_timeframe": "M5",
            "exit_mode": "structural",
            "entry_type": "market",
            "session": [str(i % 4) for i in range(count)],
            "status": "filled_resolved",
            "gross_r": net + 0.3,
            "spread_r": net + 0.2,
            "net_1_r": net,
            "net_1.5_r": stressed,
        }
    )


def test_cells_decompose_net_r_and_count_unfilled_orders() -> None:
    orders = _orders(0.1, 0.05, 8)
    unfilled = orders.head(2).assign(
        status="unfilled_expired",
        gross_r=np.nan,
        spread_r=np.nan,
        net_1_r=np.nan,
        **{"net_1.5_r": np.nan},
    )

    cell = aggregate_cells(pd.concat([orders, unfilled]), (1.0, 1.5)).iloc[0]

    assert (cell["n_orders"], cell["n"], cell["n_unfilled"], cell["n_sessions"]) == (10, 8, 2, 4)
    assert cell["gross_r"] - cell["spread_cost_r"] - cell["slippage_cost_r"] == pytest.approx(
        cell["net_r"]
    )
    assert cell["spread_cost_r"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("net", "stressed", "count", "verdict"),
    [
        (0.1, 0.0, 200, "PASS"),
        (0.0, 0.0, 200, "FAIL"),
        (0.1, -0.01, 200, "FAIL"),
        (0.1, 0.05, 199, "FAIL"),
    ],
)
def test_gate_needs_profit_stress_survival_and_enough_orders(
    net: float, stressed: float, count: int, verdict: str
) -> None:
    cells = aggregate_cells(_orders(net, stressed, count), (1.0, 1.5))

    gate = evaluate_expectancy_gate(cells, min_cell_n=200, stress_multiplier=1.5)

    assert gate["verdict"] == verdict
