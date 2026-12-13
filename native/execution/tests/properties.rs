//! Property tests (NATIVE-EXECUTION) with a fixed seed.
//!
//! Random bar tapes are run through the engine. The test keeps its own shadow account, built only
//! from the fills in the ledger, and requires every ledger snapshot (cash, gross realized PnL,
//! signed position) and every mark equity to agree with it. Equity must satisfy the identity
//! `start - fees + realized + unrealized(mark)`. The mark quote is the bar close with the bar's
//! recorded or default spread: a long values at the bid, a short at the ask.

mod common;

use proptest::collection::vec;
use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestCaseError, TestRng, TestRunner};
use qrl_domain::Side;
use qrl_execution::config::LotRule;
use qrl_execution::engine::Target;
use qrl_execution::market::BarEvent;
use qrl_execution::tape::{drain, replay, TapeItem};
use qrl_execution::SliceSource;
use qrl_execution::{
    EntryKind, EntryRequest, EventKey, ExecError, ExecutionConfig, ExecutionEngine, ExecutionMode,
    LedgerEntry, MarketEvent, Protection, TerminalPolicy,
};
use std::collections::HashMap;

const SEED: [u8; 32] = *b"qrl-execution-prop-seed-00000001";
const CASES: u32 = 128;
const MINUTE: i64 = 60_000_000_000;
const START_CASH: i64 = 100_000_000_000;
const DEFAULT_SPREAD: i64 = 2;
const TICK_VALUE: i64 = 2_500;
const COMMISSION: i64 = 5_000;

fn fixed_runner() -> TestRunner {
    let rng = TestRng::from_seed(RngAlgorithm::ChaCha, &SEED);
    TestRunner::new_with_rng(
        Config {
            cases: CASES,
            failure_persistence: None,
            ..Config::default()
        },
        rng,
    )
}

fn config(mode: ExecutionMode, liquidity_cap: Option<i64>) -> ExecutionConfig {
    ExecutionConfig {
        mode,
        cents_per_tick_per_lot: TICK_VALUE,
        commission_cents_per_lot: COMMISSION,
        lot_rule: LotRule {
            min_lots: 1,
            max_lots: 10,
            step_lots: 1,
        },
        default_spread_ticks: DEFAULT_SPREAD,
        protective_slippage_ticks: 1,
        market_slippage_ticks: 1,
        liquidity_cap_lots: liquidity_cap,
        terminal: TerminalPolicy::Liquidate,
        starting_cash_cents: START_CASH,
    }
}

#[derive(Debug, Clone)]
struct DecisionSpec {
    buy: bool,
    lots: i64,
    stop_offset: i64,
    target_offset: i64,
    second_offset: Option<i64>,
    forced: bool,
    expire: bool,
}

#[derive(Debug, Clone)]
struct StepSpec {
    drift: i64,
    up: i64,
    down: i64,
    spread: Option<i64>,
    decision: Option<DecisionSpec>,
}

fn decision() -> impl Strategy<Value = DecisionSpec> {
    (
        any::<bool>(),
        1i64..=4,
        5i64..150,
        5i64..150,
        prop::option::of(151i64..300),
        any::<bool>(),
        any::<bool>(),
    )
        .prop_map(
            |(buy, lots, stop_offset, target_offset, second_offset, forced, expire)| DecisionSpec {
                buy,
                lots,
                stop_offset,
                target_offset,
                second_offset,
                forced,
                expire,
            },
        )
}

fn step() -> impl Strategy<Value = StepSpec> {
    (
        -40i64..40,
        0i64..30,
        0i64..30,
        prop::option::of(0i64..5),
        prop::option::of(decision()),
    )
        .prop_map(|(drift, up, down, spread, decision)| StepSpec {
            drift,
            up,
            down,
            spread,
            decision,
        })
}

/// Builds the tape and the quote each bar is marked at, keyed by the bar's clock key.
/// Each event's mark quotes: the close quote (its own mark) and the open quote (an entry fill's mark).
type Marks = HashMap<EventKey, ((i64, i64), (i64, i64))>;

fn build_tape(steps: &[StepSpec]) -> (Vec<TapeItem>, Marks) {
    let mut items = Vec::new();
    let mut marks = HashMap::new();
    let mut close = 80_000_i64;
    for (index, spec) in steps.iter().enumerate() {
        let k = index as i64;
        let open = close;
        let new_close = open + spec.drift;
        let high = open.max(new_close) + spec.up;
        let low = open.min(new_close) - spec.down;
        let key = EventKey {
            time_ns: k * MINUTE,
            seq: 10 * index as u64 + 1,
        };
        items.push(TapeItem::Market(MarketEvent::Bar(BarEvent {
            key,
            close_time_ns: (k + 1) * MINUTE,
            open,
            high,
            low,
            close: new_close,
            spread_ticks: spec.spread,
        })));
        let spread = spec.spread.unwrap_or(DEFAULT_SPREAD);
        marks.insert(
            key,
            ((new_close, new_close + spread), (open, open + spread)),
        );
        close = new_close;
        if let Some(d) = &spec.decision {
            let (stop, targets) = if d.buy {
                let mut targets = vec![Target {
                    ticks: close + d.target_offset,
                    lots: 1,
                }];
                if let (Some(second), true) = (d.second_offset, d.lots >= 2) {
                    targets.push(Target {
                        ticks: close + second,
                        lots: 1,
                    });
                }
                (close - d.stop_offset, targets)
            } else {
                let mut targets = vec![Target {
                    ticks: close - d.target_offset,
                    lots: 1,
                }];
                if let (Some(second), true) = (d.second_offset, d.lots >= 2) {
                    targets.push(Target {
                        ticks: close - second,
                        lots: 1,
                    });
                }
                (close + d.stop_offset, targets)
            };
            let protection = Protection {
                stop_ticks: Some(stop),
                targets,
                forced_exit_at_ns: d.forced.then_some((k + 2) * MINUTE),
                rr_target: None,
            };
            items.push(TapeItem::Submit(EntryRequest {
                limit: None,
                key: EventKey {
                    time_ns: (k + 1) * MINUTE,
                    seq: 10 * index as u64 + 2,
                },
                side: if d.buy { Side::Buy } else { Side::Sell },
                lots: d.lots,
                expires_at_ns: d.expire.then_some((k + 1) * MINUTE - 1),
                protection,
            }));
        }
    }
    (items, marks)
}

/// Runs the tape, refusing only the submissions the engine documents as refused while an entry is
/// pending or a position is open. Any other error is a failure.
fn run(cfg: ExecutionConfig, items: &[TapeItem]) -> Result<ExecutionEngine, TestCaseError> {
    let mut engine = ExecutionEngine::new(cfg).map_err(|e| TestCaseError::fail(e.to_string()))?;
    for item in items {
        match item {
            TapeItem::Market(event) => engine
                .process(*event)
                .map_err(|e| TestCaseError::fail(format!("process: {e}")))?,
            TapeItem::Submit(request) => match engine.submit(request.clone()) {
                Ok(_) => {}
                Err(ExecError::InvalidSubmission(_)) => {}
                Err(error) => return Err(TestCaseError::fail(format!("submit: {error}"))),
            },
        }
    }
    engine
        .finish()
        .map_err(|e| TestCaseError::fail(format!("finish: {e}")))?;
    Ok(engine)
}

/// The shadow account: rebuilt only from ledger fills, compared against every ledger snapshot.
fn check_shadow(ledger: &[LedgerEntry], marks: &Marks) -> Result<(), TestCaseError> {
    let mut cash = START_CASH;
    let mut fees = 0_i64;
    let mut realized = 0_i64;
    let mut lots = 0_i64;
    let mut entry_price = 0_i64;
    // An entry filled on an event marks at its open quote (the fill quote), not at the event's close.
    let mut entry_filled_at: Option<EventKey> = None;
    for item in ledger {
        if item.kind == EntryKind::Fill && item.reason == qrl_execution::Reason::EntryFill {
            entry_filled_at = Some(item.key);
        }
        if item.kind == EntryKind::Fill {
            let signed = match item.side {
                Some(Side::Buy) => item.lots,
                Some(Side::Sell) => -item.lots,
                None => return Err(TestCaseError::fail("fill without a side")),
            };
            let price = item
                .price_ticks
                .ok_or_else(|| TestCaseError::fail("fill without price"))?;
            let notional = price * item.lots * TICK_VALUE;
            cash -= signed.signum() * notional;
            cash -= item.fee_cents;
            fees += item.fee_cents;
            if lots == 0 {
                entry_price = price;
                lots = signed;
            } else {
                let direction = lots.signum();
                realized += (price - entry_price) * direction * item.lots * TICK_VALUE;
                lots += signed;
                if lots == 0 {
                    entry_price = 0;
                }
            }
        }
        prop_assert_eq!(item.cash_cents, cash, "cash snapshot at {:?}", item.key);
        prop_assert_eq!(
            item.realized_gross_cents,
            realized,
            "realized snapshot at {:?}",
            item.key
        );
        prop_assert_eq!(
            item.position_lots,
            lots,
            "position snapshot at {:?}",
            item.key
        );
        if item.kind == EntryKind::Mark {
            let (close_quote, open_quote) = marks[&item.key];
            let (bid, ask) = if entry_filled_at == Some(item.key) {
                open_quote
            } else {
                close_quote
            };
            let mark = if lots < 0 { ask } else { bid };
            let unrealized = if lots == 0 {
                0
            } else {
                lots * (mark - entry_price) * TICK_VALUE
            };
            let identity = START_CASH - fees + realized + unrealized;
            let equity = item
                .equity_cents
                .ok_or_else(|| TestCaseError::fail("mark without equity"))?;
            prop_assert_eq!(equity, identity, "equity identity at {:?}", item.key);
            prop_assert_eq!(
                equity,
                cash + lots * mark * TICK_VALUE,
                "equity at {:?}",
                item.key
            );
        }
    }
    Ok(())
}

#[test]
fn ledger_snapshots_and_equity_identity_hold_on_random_bar_tapes() {
    fixed_runner()
        .run(&(vec(step(), 1..30), any::<bool>()), |(steps, interval)| {
            let mode = if interval {
                ExecutionMode::ConservativeInterval
            } else {
                ExecutionMode::BarReference
            };
            let (items, marks) = build_tape(&steps);
            let engine = run(config(mode, None), &items)?;
            prop_assert_eq!(engine.account().position().lots(), 0);
            check_shadow(engine.ledger(), &marks)?;
            Ok(())
        })
        .unwrap();
}

#[test]
fn replay_is_deterministic_and_batch_equals_single_on_random_tapes() {
    fixed_runner()
        .run(&vec(step(), 1..25), |steps| {
            let (items, _) = build_tape(&steps);
            let first = run(config(ExecutionMode::BarReference, None), &items)?;
            let second = run(config(ExecutionMode::BarReference, None), &items)?;
            prop_assert_eq!(first.ledger(), second.ledger());

            // Batch (a pull source) and single (tape replay) agree on an event-only tape.
            let events: Vec<MarketEvent> = items
                .iter()
                .filter_map(|item| match item {
                    TapeItem::Market(event) => Some(*event),
                    TapeItem::Submit(_) => None,
                })
                .collect();
            let tape: Vec<TapeItem> = events.iter().copied().map(TapeItem::Market).collect();
            let mut replayed = ExecutionEngine::new(config(ExecutionMode::BarReference, None))
                .map_err(|e| TestCaseError::fail(e.to_string()))?;
            replay(&mut replayed, &tape).map_err(|e| TestCaseError::fail(e.to_string()))?;
            let mut drained = ExecutionEngine::new(config(ExecutionMode::BarReference, None))
                .map_err(|e| TestCaseError::fail(e.to_string()))?;
            let mut source = SliceSource::new(events);
            drain(&mut drained, &mut source).map_err(|e| TestCaseError::fail(e.to_string()))?;
            prop_assert_eq!(replayed.ledger(), drained.ledger());
            Ok(())
        })
        .unwrap();
}

#[test]
fn liquidity_capped_orders_conserve_lots() {
    fixed_runner()
        .run(&(vec(step(), 1..25), 1i64..3), |(steps, cap)| {
            let (items, _) = build_tape(&steps);
            let engine = run(config(ExecutionMode::BarReference, Some(cap)), &items)?;
            let ledger = engine.ledger();
            // Every accepted entry is accounted for exactly once: its fills plus its cancelled or
            // expired remainder equal the requested lots, and no fill exceeds the cap per event.
            let mut accepted: HashMap<u64, i64> = HashMap::new();
            let mut settled: HashMap<u64, i64> = HashMap::new();
            for entry in ledger {
                let Some(id) = entry.order_id else { continue };
                match entry.kind {
                    EntryKind::Accepted => {
                        accepted.insert(id, entry.lots);
                    }
                    EntryKind::Fill if accepted.contains_key(&id) => {
                        prop_assert!(entry.lots <= cap, "fill {} exceeds cap {cap}", entry.lots);
                        *settled.entry(id).or_insert(0) += entry.lots;
                    }
                    EntryKind::Cancelled | EntryKind::Expired => {
                        *settled.entry(id).or_insert(0) += entry.lots;
                    }
                    _ => {}
                }
            }
            for (id, requested) in &accepted {
                prop_assert_eq!(
                    settled.get(id).copied().unwrap_or(0),
                    *requested,
                    "order {}",
                    id
                );
            }
            Ok(())
        })
        .unwrap();
}
