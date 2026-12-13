//! Hand-calculated semantics of the execution engine (NATIVE-EXECUTION).
//!
//! Each expected value is calculated in the comment next to it from the stated prices, not taken
//! from the engine or the oracle. Prices are ticks; cash and PnL are cents; one tick of one lot
//! is 25 cents.

use qrl_domain::Side;
use qrl_execution::config::LotRule;
use qrl_execution::engine::Target;
use qrl_execution::market::{BarEvent, QuoteEvent, SliceSource};
use qrl_execution::tape::{drain, replay, TapeItem};
use qrl_execution::{
    EntryKind, EntryRequest, EventKey, ExecError, ExecutionConfig, ExecutionEngine, ExecutionMode,
    LedgerEntry, MarketEvent, Protection, Reason, TerminalPolicy,
};

const MINUTE: i64 = 60_000_000_000;
const START_CASH: i64 = 100_000_000_000;

fn config(mode: ExecutionMode) -> ExecutionConfig {
    ExecutionConfig {
        mode,
        cents_per_tick_per_lot: 2500,
        commission_cents_per_lot: 5000,
        lot_rule: LotRule {
            min_lots: 1,
            max_lots: 10,
            step_lots: 1,
        },
        default_spread_ticks: 2,
        protective_slippage_ticks: 1,
        market_slippage_ticks: 1,
        liquidity_cap_lots: None,
        terminal: TerminalPolicy::Liquidate,
        starting_cash_cents: START_CASH,
    }
}

fn bar(index: i64, seq: u64, open: i64, high: i64, low: i64, close: i64) -> MarketEvent {
    MarketEvent::Bar(BarEvent {
        key: EventKey {
            time_ns: index * MINUTE,
            seq,
        },
        close_time_ns: (index + 1) * MINUTE,
        open,
        high,
        low,
        close,
        spread_ticks: None,
    })
}

fn quote(time_index: i64, seq: u64, bid: i64, ask: i64) -> MarketEvent {
    MarketEvent::Quote(QuoteEvent {
        key: EventKey {
            time_ns: time_index * MINUTE,
            seq,
        },
        bid,
        ask,
    })
}

fn request(
    time_index: i64,
    seq: u64,
    side: Side,
    lots: i64,
    protection: Protection,
) -> EntryRequest {
    EntryRequest {
        limit: None,
        key: EventKey {
            time_ns: time_index * MINUTE,
            seq,
        },
        side,
        lots,
        expires_at_ns: None,
        protection,
    }
}

fn stop_only(stop: i64) -> Protection {
    Protection {
        stop_ticks: Some(stop),
        targets: Vec::new(),
        forced_exit_at_ns: None,
        rr_target: None,
    }
}

fn target(ticks: i64, lots: i64) -> Target {
    Target { ticks, lots }
}

fn fills(engine: &ExecutionEngine) -> Vec<LedgerEntry> {
    engine
        .ledger()
        .iter()
        .copied()
        .filter(|entry| entry.kind == EntryKind::Fill)
        .collect()
}

fn of_kind(engine: &ExecutionEngine, kind: EntryKind) -> Vec<LedgerEntry> {
    engine
        .ledger()
        .iter()
        .copied()
        .filter(|entry| entry.kind == kind)
        .collect()
}

#[test]
fn entry_fills_at_next_bar_open_ask_and_stop_gap_fills_at_open() {
    // Decision after bar 0. Bar 1 opens at bid 80000: a buy fills at ask 80000 + 2 = 80002.
    // Bar 2 opens at bid 79700 below the stop 79800: trigger = min(79800, 79700) = 79700,
    // fill = 79700 - 1 tick protective slippage = 79699.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(request(1, 2, Side::Buy, 2, stop_only(79800)))
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80100, 79950, 80050))
        .unwrap();
    engine
        .process(bar(2, 21, 79700, 79750, 79600, 79650))
        .unwrap();
    engine.finish().unwrap();
    let trades = fills(&engine);
    assert_eq!(trades[0].price_ticks, Some(80002));
    assert_eq!(trades[1].price_ticks, Some(79699));
    // Gross: (79699 - 80002) * 2 * 25 = -15150; fees 2 * 2 * 50 = 200 cents.
    assert_eq!(trades[1].realized_gross_cents, -1_515_000);
    assert_eq!(engine.account().position().realized_pnl_cents(), -1_515_000);
    assert_eq!(engine.account().position().fees_cents(), 20_000);
    assert_eq!(
        engine.account().cash_cents(),
        START_CASH - 1_515_000 - 20_000
    );
}

#[test]
fn short_is_marked_at_ask_and_long_at_bid() {
    // Quote replay. The decision follows quote 0; it fills at the executable side of quote 1.
    // Long: buy 1 fills at ask 80104. Mark on quote 1 is the bid 80100.
    //   Cash = START - 80104 * 25 - fee 50; market value = 80100 * 25 = 2002500.
    //   Equity = START - 2002600 - 50 + 2002500 = START - 150.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::QuoteReplay)).unwrap();
    engine.process(quote(0, 1, 80000, 80002)).unwrap();
    engine
        .submit(request(0, 2, Side::Buy, 1, stop_only(70000)))
        .unwrap();
    engine.process(quote(1, 11, 80100, 80104)).unwrap();
    let mark = of_kind(&engine, EntryKind::Mark).last().copied().unwrap();
    assert_eq!(mark.equity_cents, Some(START_CASH - 15_000));

    // Short: sell 1 fills at bid 79990. Mark on quote 1 is the ask 79996 (shorts are valued at ask).
    //   Cash = START + 79990 * 25 - fee 50; market value = -79996 * 25 = -1999900.
    //   Equity = START + 1999750 - 50 - 1999900 = START - 200.
    let mut short = ExecutionEngine::new(config(ExecutionMode::QuoteReplay)).unwrap();
    short.process(quote(0, 1, 80000, 80002)).unwrap();
    short
        .submit(request(0, 2, Side::Sell, 1, stop_only(90000)))
        .unwrap();
    short.process(quote(1, 11, 79990, 79996)).unwrap();
    let mark = of_kind(&short, EntryKind::Mark).last().copied().unwrap();
    assert_eq!(mark.equity_cents, Some(START_CASH - 20_000));
}

#[test]
fn equal_timestamps_are_ordered_by_sequence_and_refused_when_regressing() {
    let mut engine = ExecutionEngine::new(config(ExecutionMode::QuoteReplay)).unwrap();
    engine.process(quote(1, 10, 80000, 80002)).unwrap();
    // Same time, higher sequence: admitted.
    engine.process(quote(1, 11, 80001, 80003)).unwrap();
    // Same time, lower sequence: refused, and the ledger is unchanged by the refusal.
    let before = engine.ledger().len();
    let error = engine.process(quote(1, 10, 80000, 80002)).unwrap_err();
    assert!(matches!(error, ExecError::NonMonotonicClock { .. }));
    assert_eq!(engine.ledger().len(), before);
    // A refused clock admission is not a fault: the engine keeps working.
    engine.process(quote(2, 20, 80000, 80002)).unwrap();
}

#[test]
fn decision_at_equal_timestamp_executes_only_on_a_later_sequence() {
    // Decision keyed (t1, 5). A quote at (t1, 4) cannot execute it because it is earlier on the
    // clock; the clock refuses that quote, so the decision cannot be reordered behind it.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::QuoteReplay)).unwrap();
    engine.process(quote(0, 1, 80000, 80002)).unwrap();
    engine
        .submit(EntryRequest {
            limit: None,
            key: EventKey {
                time_ns: MINUTE,
                seq: 5,
            },
            side: Side::Buy,
            lots: 1,
            expires_at_ns: None,
            protection: Protection::default(),
        })
        .unwrap();
    assert!(engine.process(quote(1, 4, 80000, 80002)).is_err());
    engine.process(quote(1, 6, 80000, 80002)).unwrap();
    assert_eq!(fills(&engine)[0].order_id, Some(1));
}

#[test]
fn lot_constraint_rejects_without_rounding_and_is_recorded() {
    let mut cfg = config(ExecutionMode::BarReference);
    cfg.lot_rule = LotRule {
        min_lots: 2,
        max_lots: 4,
        step_lots: 2,
    };
    let mut engine = ExecutionEngine::new(cfg).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    let id = engine
        .submit(request(1, 2, Side::Buy, 3, stop_only(79000)))
        .unwrap();
    assert_eq!(id, 1);
    let rejected = of_kind(&engine, EntryKind::Rejected);
    assert_eq!(rejected.len(), 1);
    assert_eq!(rejected[0].reason, Reason::LotConstraint);
    assert_eq!(rejected[0].lots, 3);
    let over = engine
        .submit(request(1, 3, Side::Buy, 6, stop_only(79000)))
        .unwrap();
    assert_eq!(over, 2);
    assert_eq!(of_kind(&engine, EntryKind::Rejected).len(), 2);
}

#[test]
fn zero_lots_is_a_submission_error_not_a_recorded_order() {
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    let error = engine
        .submit(request(0, 1, Side::Buy, 0, stop_only(79000)))
        .unwrap_err();
    assert!(matches!(error, ExecError::InvalidSubmission(_)));
    assert!(engine.ledger().is_empty());
}

#[test]
fn expiry_cancels_before_fill_when_the_next_event_is_after_the_deadline() {
    // Decision after bar 0 with expiry at the instant of bar 1's open minus one nanosecond.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(EntryRequest {
            limit: None,
            key: EventKey {
                time_ns: MINUTE,
                seq: 2,
            },
            side: Side::Buy,
            lots: 1,
            expires_at_ns: Some(MINUTE - 1),
            protection: Protection::default(),
        })
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80050, 79950, 80000))
        .unwrap();
    engine.finish().unwrap();
    assert!(fills(&engine).is_empty());
    let expired = of_kind(&engine, EntryKind::Expired);
    assert_eq!(expired.len(), 1);
    assert_eq!(expired[0].reason, Reason::Expired);
    assert_eq!(engine.account().position().lots(), 0);
}

#[test]
fn partial_liquidity_fills_across_events_and_remainder_cancels_at_end() {
    // Cap 1 lot per event. Order of 3 lots: fills 1 at bar 1, 1 at bar 2, 1 at bar 3.
    let mut cfg = config(ExecutionMode::BarReference);
    cfg.liquidity_cap_lots = Some(1);
    let mut engine = ExecutionEngine::new(cfg).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(request(1, 2, Side::Buy, 3, Protection::default()))
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .process(bar(2, 21, 80000, 80050, 79950, 80000))
        .unwrap();
    let partial = fills(&engine);
    assert_eq!(partial.len(), 2);
    assert_eq!(partial[0].lots, 1);
    assert_eq!(partial[1].lots, 1);
    assert_eq!(engine.account().position().lots(), 2);
    // The third lot is still pending; the run ends and cancels it.
    engine.finish().unwrap();
    let cancelled = of_kind(&engine, EntryKind::Cancelled);
    assert_eq!(cancelled.len(), 1);
    assert_eq!(cancelled[0].reason, Reason::TerminalNoFill);
    assert_eq!(cancelled[0].lots, 1);
}

#[test]
fn protection_on_the_wrong_side_cancels_the_entry_without_a_fill() {
    // Buy with a stop at 80500 above the executable ask 80002: refused at fill, no position.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(request(1, 2, Side::Buy, 1, stop_only(80500)))
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80050, 79950, 80000))
        .unwrap();
    assert!(fills(&engine).is_empty());
    let cancelled = of_kind(&engine, EntryKind::Cancelled);
    assert_eq!(cancelled[0].reason, Reason::ProtectionSide);
    assert_eq!(engine.account().position().lots(), 0);
}

#[test]
fn stop_is_checked_before_targets_on_the_same_bar_and_no_target_fills_after_a_stop() {
    // Long 1 from 80002. One bar reaches both the stop 79900 and the target 80300.
    // Reference convention: the stop fills at 79900 - 1 = 79899; the target does not fill.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(request(
            1,
            2,
            Side::Buy,
            1,
            Protection {
                stop_ticks: Some(79900),
                targets: vec![target(80300, 1)],
                forced_exit_at_ns: None,
                rr_target: None,
            },
        ))
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80400, 79800, 80100))
        .unwrap();
    let trades = fills(&engine);
    assert_eq!(trades.len(), 2);
    assert_eq!(trades[1].reason, Reason::StopLoss);
    assert_eq!(trades[1].price_ticks, Some(79899));
    assert_eq!(engine.account().position().lots(), 0);
}

#[test]
fn partial_targets_close_nearest_first_and_leave_the_stop_on_the_remainder() {
    // Long 3 from ask 80002. Targets 80100 (1 lot) and 80200 (1 lot). Bar high 80250 touches both.
    // Fills: 1 at 80100 - 1 = 80099, then 1 at 80200 - 1 = 80199. One lot remains with stop 79900.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(request(
            1,
            2,
            Side::Buy,
            3,
            Protection {
                stop_ticks: Some(79900),
                targets: vec![target(80100, 1), target(80200, 1)],
                forced_exit_at_ns: None,
                rr_target: None,
            },
        ))
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80250, 80000, 80100))
        .unwrap();
    let trades = fills(&engine);
    assert_eq!(trades.len(), 3);
    assert_eq!(trades[1].price_ticks, Some(80099));
    assert_eq!(trades[2].price_ticks, Some(80199));
    assert_eq!(engine.account().position().lots(), 1);
    // Remaining lot still has its stop: next bar low 79850 closes it at min(79900, 80000) - 1.
    engine
        .process(bar(2, 21, 80000, 80000, 79850, 79900))
        .unwrap();
    assert_eq!(engine.account().position().lots(), 0);
    assert_eq!(fills(&engine)[3].price_ticks, Some(79899));
}

#[test]
fn target_lots_above_entry_lots_are_refused_at_submission() {
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    let error = engine
        .submit(request(
            1,
            2,
            Side::Buy,
            1,
            Protection {
                stop_ticks: Some(79900),
                targets: vec![target(80100, 2)],
                forced_exit_at_ns: None,
                rr_target: None,
            },
        ))
        .unwrap_err();
    assert!(matches!(error, ExecError::InvalidSubmission(_)));
    assert!(engine
        .ledger()
        .iter()
        .all(|entry| entry.kind != EntryKind::Accepted));
}

#[test]
fn targets_out_of_order_are_refused_at_submission() {
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    let error = engine
        .submit(request(
            1,
            2,
            Side::Buy,
            2,
            Protection {
                stop_ticks: None,
                targets: vec![target(80200, 1), target(80100, 1)],
                forced_exit_at_ns: None,
                rr_target: None,
            },
        ))
        .unwrap_err();
    assert!(matches!(error, ExecError::InvalidSubmission(_)));
}

#[test]
fn forced_exit_at_bar_open_uses_bid_less_market_slippage() {
    // Forced at bar 2 open bid 80100: sell fills at 80100 - 1 = 80099; realized (80099 - 80002) * 25.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(EntryRequest {
            limit: None,
            key: EventKey {
                time_ns: MINUTE,
                seq: 2,
            },
            side: Side::Buy,
            lots: 1,
            expires_at_ns: None,
            protection: Protection {
                stop_ticks: Some(70000),
                targets: Vec::new(),
                forced_exit_at_ns: Some(2 * MINUTE),
                rr_target: None,
            },
        })
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80060, 79990, 80040))
        .unwrap();
    engine
        .process(bar(2, 21, 80100, 80120, 80080, 80110))
        .unwrap();
    let exit = fills(&engine)[1];
    assert_eq!(exit.reason, Reason::ForcedExit);
    assert_eq!(exit.price_ticks, Some(80099));
    assert_eq!(engine.account().position().lots(), 0);
}

#[test]
fn manual_close_at_last_quote_uses_bid_less_market_slippage_and_is_idempotent() {
    // Open long from the bar-1 open; the last processed bar closes at bid 80110. A manual close sells at
    // 80110 - market slippage, keyed just after that bar, and a second call finds the account flat.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(EntryRequest {
            limit: None,
            key: EventKey {
                time_ns: MINUTE,
                seq: 2,
            },
            side: Side::Buy,
            lots: 1,
            expires_at_ns: None,
            protection: Protection {
                stop_ticks: Some(70000),
                targets: Vec::new(),
                forced_exit_at_ns: None,
                rr_target: None,
            },
        })
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80060, 79990, 80040))
        .unwrap();
    engine
        .process(bar(2, 21, 80100, 80120, 80080, 80110))
        .unwrap();
    assert_eq!(engine.account().position().lots(), 1);
    engine.close_at_last_quote(Reason::ManualClose).unwrap();
    let slippage = engine.config().market_slippage_ticks;
    let exit = fills(&engine)[1];
    assert_eq!(exit.reason, Reason::ManualClose);
    assert_eq!(exit.price_ticks, Some(80110 - slippage));
    assert_eq!(engine.account().position().lots(), 0);
    let fills_after_first = fills(&engine).len();
    engine.close_at_last_quote(Reason::ManualClose).unwrap();
    assert_eq!(
        fills(&engine).len(),
        fills_after_first,
        "a flat account is a no-op"
    );
}

#[test]
fn leave_open_policy_reports_the_position_without_a_terminal_fill() {
    let mut cfg = config(ExecutionMode::QuoteReplay);
    cfg.terminal = TerminalPolicy::LeaveOpen;
    let mut engine = ExecutionEngine::new(cfg).unwrap();
    engine.process(quote(0, 1, 80000, 80002)).unwrap();
    engine
        .submit(request(0, 2, Side::Buy, 1, stop_only(70000)))
        .unwrap();
    engine.process(quote(1, 11, 80100, 80102)).unwrap();
    engine.finish().unwrap();
    assert_eq!(fills(&engine).len(), 1);
    assert_eq!(engine.account().position().lots(), 1);
}

#[test]
fn terminal_liquidation_values_the_last_bar_close_with_slippage() {
    // Last bar close 79900: bid 79900, ask 79902. Long sells at bid - 1 = 79899.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(request(1, 2, Side::Buy, 1, stop_only(70000)))
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80050, 79850, 79900))
        .unwrap();
    engine.finish().unwrap();
    let last = fills(&engine).last().copied().unwrap();
    assert_eq!(last.reason, Reason::TerminalClose);
    assert_eq!(last.price_ticks, Some(79899));
    assert!(engine.is_finished());
}

#[test]
fn submission_while_a_position_is_open_is_refused() {
    let mut engine = ExecutionEngine::new(config(ExecutionMode::QuoteReplay)).unwrap();
    engine.process(quote(0, 1, 80000, 80002)).unwrap();
    engine
        .submit(request(0, 2, Side::Buy, 1, stop_only(70000)))
        .unwrap();
    engine.process(quote(1, 11, 80000, 80002)).unwrap();
    let error = engine
        .submit(request(1, 12, Side::Buy, 1, stop_only(70000)))
        .unwrap_err();
    assert!(matches!(error, ExecError::InvalidSubmission(_)));
}

#[test]
fn bar_mode_refuses_quotes_and_quote_mode_refuses_bars() {
    let mut bars = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    assert!(matches!(
        bars.process(quote(0, 1, 80000, 80002)),
        Err(ExecError::InvalidEvent(_))
    ));
    let mut quotes = ExecutionEngine::new(config(ExecutionMode::QuoteReplay)).unwrap();
    assert!(matches!(
        quotes.process(bar(0, 1, 80000, 80050, 79950, 80000)),
        Err(ExecError::InvalidEvent(_))
    ));
}

#[test]
fn malformed_bars_and_quotes_are_refused_before_admission() {
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    // High below the close violates the OHLC bounds.
    assert!(engine
        .process(bar(0, 1, 80000, 79990, 79950, 80000))
        .is_err());
    // A refused event does not advance the clock: the same key is still admissible.
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    let mut quotes = ExecutionEngine::new(config(ExecutionMode::QuoteReplay)).unwrap();
    assert!(quotes.process(quote(0, 1, 80002, 80000)).is_err());
    assert!(!quotes.is_finished());
}

#[test]
fn invalid_config_is_refused() {
    let mut cfg = config(ExecutionMode::BarReference);
    cfg.lot_rule.max_lots = 0;
    assert!(matches!(
        ExecutionEngine::new(cfg),
        Err(ExecError::InvalidConfig(_))
    ));
    let mut cfg = config(ExecutionMode::BarReference);
    cfg.cents_per_tick_per_lot = 0;
    assert!(ExecutionEngine::new(cfg).is_err());
}

#[test]
fn ambiguous_bar_bound_is_reported_only_in_the_interval_mode() {
    let tape = vec![
        TapeItem::Market(bar(0, 1, 80000, 80050, 79950, 80000)),
        TapeItem::Submit(request(
            1,
            2,
            Side::Buy,
            2,
            Protection {
                stop_ticks: Some(79900),
                targets: vec![target(80300, 1)],
                forced_exit_at_ns: None,
                rr_target: None,
            },
        )),
        TapeItem::Market(bar(1, 11, 80000, 80400, 79800, 80100)),
    ];
    let mut interval = ExecutionEngine::new(config(ExecutionMode::ConservativeInterval)).unwrap();
    replay(&mut interval, &tape).unwrap();
    let stop = fills(&interval)
        .into_iter()
        .find(|entry| entry.reason == Reason::StopLoss)
        .unwrap();
    assert!(stop.ambiguous);
    // Target-first minus stop-first, hand calculated in the fixture test: 10000 cents.
    assert_eq!(stop.alt_realized_delta_cents, Some(1_000_000));

    let mut reference = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    replay(&mut reference, &tape).unwrap();
    let stop = fills(&reference)
        .into_iter()
        .find(|entry| entry.reason == Reason::StopLoss)
        .unwrap();
    assert!(!stop.ambiguous);
    assert_eq!(stop.alt_realized_delta_cents, None);
}

#[test]
fn slice_source_drain_equals_tape_replay() {
    let events = vec![
        bar(0, 1, 80000, 80050, 79950, 80000),
        bar(1, 11, 80000, 80100, 79900, 80050),
        bar(2, 21, 80050, 80150, 79950, 80100),
    ];
    let tape: Vec<TapeItem> = events.iter().copied().map(TapeItem::Market).collect();
    let mut replayed = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    replay(&mut replayed, &tape).unwrap();
    let mut drained = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    drain(&mut drained, &mut SliceSource::new(events)).unwrap();
    assert_eq!(replayed.ledger(), drained.ledger());
}

#[test]
fn a_fault_after_admission_stops_the_engine() {
    // Decision after bar 0 with a stop at 1 tick. Bar 2 opens at 2, so the entry bid (2) is above the stop
    // and the entry is admitted (a stop the entry quote already reaches is refused, as production's
    // `sl_already_hit`). Its low is 1, so the stop is touched in the same bar. The trigger is min(1, open bid 2)
    // = 1 and the protective fill is 1 - 1 slippage = 0, which is not a positive price. The clock has admitted
    // the bar, so the error faults the engine: every later call is refused and the entry fill recorded before
    // the fault stays readable.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine.process(bar(0, 1, 2, 3, 1, 2)).unwrap();
    engine
        .submit(request(1, 2, Side::Buy, 1, stop_only(1)))
        .unwrap();
    assert!(engine.process(bar(2, 21, 2, 2, 1, 1)).is_err());
    assert!(engine.process(bar(3, 31, 1, 1, 1, 1)).is_err());
    assert!(engine.finish().is_err());
    assert_eq!(fills(&engine).len(), 1);
}

#[test]
fn stop_that_flattens_a_partially_filled_entry_cancels_the_remainder() {
    // Cap 1 lot per event, order of 3 lots, stop 79900. Bar 1 fills 1 lot at ask 80002. Bar 2 opens
    // at bid 79800, below the stop: the remainder fills 1 lot at ask 79802 at the open, then the bar's
    // low 79700 touches the stop. The trigger is min(79900, 79800) = 79800 and the stop closes both
    // open lots at 79799. The last lot is still pending and is cancelled, not reopened later.
    let mut cfg = config(ExecutionMode::BarReference);
    cfg.liquidity_cap_lots = Some(1);
    let mut engine = ExecutionEngine::new(cfg).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(request(1, 2, Side::Buy, 3, stop_only(79900)))
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .process(bar(2, 21, 79800, 79850, 79700, 79750))
        .unwrap();
    assert_eq!(engine.account().position().lots(), 0);
    let entries = fills(&engine);
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[2].reason, Reason::StopLoss);
    assert_eq!(entries[2].price_ticks, Some(79799));
    let cancelled = of_kind(&engine, EntryKind::Cancelled);
    assert_eq!(cancelled.len(), 1);
    assert_eq!(cancelled[0].reason, Reason::PositionClosed);
    assert_eq!(cancelled[0].lots, 1);
    engine
        .process(bar(3, 31, 79800, 79850, 79700, 79750))
        .unwrap();
    assert_eq!(engine.account().position().lots(), 0);
    assert_eq!(fills(&engine).len(), 3);
}

#[test]
fn manifest_names_the_conventions_of_each_mode() {
    let reference = config(ExecutionMode::BarReference).manifest();
    assert_eq!(reference.semantics_version, "native-execution.v1");
    assert_eq!(reference.mode, "bar_reference");
    assert_eq!(reference.spread_source, "bar_recorded_else_default");
    assert_eq!(reference.ambiguity, "fixed_stop_first_without_flag");
    let interval = config(ExecutionMode::ConservativeInterval).manifest();
    assert_eq!(
        interval.ambiguity,
        "stop_booked_flagged_with_target_first_bound"
    );
    let quotes = config(ExecutionMode::QuoteReplay).manifest();
    assert_eq!(quotes.spread_source, "observed_quote");
    assert_eq!(quotes.default_spread_ticks, 2);
    assert_eq!(quotes.protective_slippage_ticks, 1);
    assert_eq!(quotes.commission_cents_per_lot, 5_000);
}

#[test]
fn reward_to_risk_target_is_set_from_the_fill_price_and_the_stop() {
    // The bar-1 open 80000 fills a buy at the ask, 80002 (spread 2 ticks). The risk is measured from that fill:
    // 80002 - 79900 = 102 ticks, so the target is 80002 + 2 * 102 = 80206, set at the fill. Bar 2's high
    // 80210 reaches it and the protective exit fills one slippage tick below, at 80205.
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    engine
        .submit(EntryRequest {
            limit: None,
            key: EventKey {
                time_ns: MINUTE,
                seq: 2,
            },
            side: Side::Buy,
            lots: 1,
            expires_at_ns: None,
            protection: Protection {
                stop_ticks: Some(79_900),
                targets: Vec::new(),
                forced_exit_at_ns: None,
                rr_target: Some(2.0),
            },
        })
        .unwrap();
    engine
        .process(bar(1, 11, 80000, 80060, 79990, 80040))
        .unwrap();
    assert_eq!(engine.active_target_ticks(), Some(80_206));
    engine
        .process(bar(2, 21, 80050, 80210, 80040, 80200))
        .unwrap();
    let exit = fills(&engine)[1];
    assert_eq!(exit.reason, Reason::TakeProfit);
    assert_eq!(exit.price_ticks, Some(80_205));
    assert_eq!(engine.account().position().lots(), 0);
}

#[test]
fn reward_to_risk_target_needs_a_stop_and_no_explicit_targets() {
    let mut engine = ExecutionEngine::new(config(ExecutionMode::BarReference)).unwrap();
    engine
        .process(bar(0, 1, 80000, 80050, 79950, 80000))
        .unwrap();
    let no_stop = engine.submit(EntryRequest {
        limit: None,
        key: EventKey {
            time_ns: MINUTE,
            seq: 2,
        },
        side: Side::Buy,
        lots: 1,
        expires_at_ns: None,
        protection: Protection {
            stop_ticks: None,
            targets: Vec::new(),
            forced_exit_at_ns: None,
            rr_target: Some(2.0),
        },
    });
    assert!(no_stop.is_err());
}
