//! Tick-execution exits (NATIVE-ENVIRONMENT, D-28). Hand-calculated: one tick is 25 cents per lot, costs are
//! zero, bars are one minute apart. A long bought at the bar-1 open (80000) with the stop at 79900. Bar 2's
//! low 79850 is below the stop, but the quote ticks decide in tick mode: the first tick that reaches the stop
//! fills at its own bid, so the trade closes at 79850 rather than at the stop price 79900.

use std::sync::Arc;

use qrl_domain::Side;
use qrl_environment::dataset::TickSeries;
use qrl_environment::exits::ExitLayer;
use qrl_environment::{Action, Dataset, EnvError, EnvSpec, RewardSpec, TradingEnvironment};
use qrl_execution::config::LotRule;
use qrl_execution::{
    BarEvent, EntryKind, EventKey, ExecutionConfig, ExecutionMode, Reason, TerminalPolicy,
};

const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;
const SECOND: i64 = 1_000_000_000;
const START: i64 = 1_000_000_000;

fn spec() -> EnvSpec {
    EnvSpec {
        repeated_payout: None,
        account_v2: None,
        margin_cents_per_tick_per_lot: None,
        day_accounting: None,
        execution: ExecutionConfig {
            mode: ExecutionMode::BarReference,
            cents_per_tick_per_lot: 2500,
            commission_cents_per_lot: 0,
            lot_rule: LotRule {
                min_lots: 1,
                max_lots: 10,
                step_lots: 1,
            },
            default_spread_ticks: 0,
            protective_slippage_ticks: 0,
            market_slippage_ticks: 0,
            liquidity_cap_lots: None,
            terminal: TerminalPolicy::Liquidate,
            starting_cash_cents: START,
        },
        obs_window: 2,
        feature_width: 1,
        feature_validity_channels: false,
        breach: None,
        tick_size_price: 0.25,
        reward: RewardSpec::EquityLogGrowth { scale: 100.0 },
    }
}

fn bar(index: usize, open: i64, high: i64, low: i64, close: i64) -> BarEvent {
    let time_ns = BASE_NS + index as i64 * MINUTE;
    BarEvent {
        key: EventKey { time_ns, seq: 0 },
        close_time_ns: time_ns + MINUTE,
        open,
        high,
        low,
        close,
        spread_ticks: Some(0),
    }
}

fn bars() -> Vec<BarEvent> {
    vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_000, 79_850, 79_900),
        bar(3, 79_900, 79_900, 79_900, 79_900),
        bar(4, 79_900, 79_900, 79_900, 79_900),
    ]
}

fn dataset(ticks: Option<TickSeries>) -> Arc<Dataset> {
    let rows = bars().len();
    let features: Vec<f64> = (0..rows).map(|i| (i + 1) as f64).collect();
    let base = Dataset::new(bars(), features, 1, None).expect("valid dataset");
    Arc::new(match ticks {
        Some(series) => base.with_ticks(series).expect("valid ticks"),
        None => base,
    })
}

/// Ticks in bar 2's window: one at 5 seconds at 79950 (no trigger), then 79850 at 20 seconds, which reaches
/// the 79900 stop. Bars 3 and 4 carry a quote at 79950 that never reaches the stop.
fn stop_tape() -> TickSeries {
    let t2 = BASE_NS + 2 * MINUTE;
    let t3 = BASE_NS + 3 * MINUTE;
    let t4 = BASE_NS + 4 * MINUTE;
    // The entry fills at the first tick after the order (bar 1's open), so bar 1 carries a quote at 80000.
    TickSeries {
        ts_ns: vec![
            BASE_NS + MINUTE + 10 * SECOND,
            t2 + 5 * SECOND,
            t2 + 20 * SECOND,
            t3 + SECOND,
            t4 + SECOND,
        ],
        bid: vec![80_000.0, 79_950.0, 79_850.0, 79_950.0, 79_950.0],
        ask: vec![80_000.0, 79_951.0, 79_851.0, 79_951.0, 79_951.0],
    }
}

fn layer(tick_exits: bool) -> ExitLayer {
    ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        max_age_hours: None,
        adverse_cut: None,
        breakeven: None,
        swing: None,
        trailing: None,
        tick_exits,
        session_end: false,
    }
}

fn enter_long(env: &mut TradingEnvironment) {
    env.reset(7).unwrap();
    env.step(Action::Enter {
        side: Side::Buy,
        lots: 1,
        stop_ticks: 79_900,
        target_ticks: 81_000,
    })
    .unwrap();
}

#[test]
fn tick_mode_fills_the_stop_at_the_triggering_tick_not_the_stop_price() {
    // The 79850 bid at 20 seconds reaches the stop, so the trade closes at 79850: (79850 - 80000) * 25 =
    // -3750 cents. The bar path would have closed at the stop price 79900 (-2500 cents).
    let mut env = TradingEnvironment::new(spec(), dataset(Some(stop_tape()))).unwrap();
    env.set_exit_layer(layer(true)).unwrap();
    enter_long(&mut env);
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "the tick closes the trade inside bar 2"
    );
    let stop = env
        .ledger()
        .iter()
        .find(|entry| entry.kind == EntryKind::Fill && entry.reason == Reason::StopLoss)
        .expect("the tick stop fills as a stop loss");
    assert_eq!(stop.price_ticks, Some(79_850));
    assert_eq!(env.equity_cents(), START - 375_000);
}

#[test]
fn bar_path_closes_at_the_stop_price_without_tick_exits() {
    let mut env = TradingEnvironment::new(spec(), dataset(Some(stop_tape()))).unwrap();
    env.set_exit_layer(layer(false)).unwrap();
    enter_long(&mut env);
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 0);
    assert_eq!(env.equity_cents(), START - 250_000);
}

#[test]
fn tick_mode_ignores_the_bar_low_when_no_tick_reaches_the_stop() {
    // The bar's low 79850 is below the stop, but no tick reaches it (every bid is 79950), so tick mode leaves
    // the position open after bar 2.
    let tape = TickSeries {
        ts_ns: vec![
            BASE_NS + MINUTE + 10 * SECOND,
            BASE_NS + 2 * MINUTE + 5 * SECOND,
            BASE_NS + 3 * MINUTE + SECOND,
            BASE_NS + 4 * MINUTE + SECOND,
        ],
        bid: vec![80_000.0, 79_950.0, 79_950.0, 79_950.0],
        ask: vec![80_000.0, 79_951.0, 79_951.0, 79_951.0],
    };
    let mut env = TradingEnvironment::new(spec(), dataset(Some(tape))).unwrap();
    env.set_exit_layer(layer(true)).unwrap();
    enter_long(&mut env);
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 1);
}

#[test]
fn tick_exits_are_refused_without_a_tick_series() {
    let mut env = TradingEnvironment::new(spec(), dataset(None)).unwrap();
    assert!(env.set_exit_layer(layer(true)).is_err());
}

fn session_dataset(ticks: Option<TickSeries>) -> Arc<Dataset> {
    // Bars 0..=2 are session 1 and bars 3..=4 session 2, so bar 2 is the last bar of its session.
    let rows = bars().len();
    let features: Vec<f64> = (0..rows).map(|i| (i + 1) as f64).collect();
    let sessions = vec![1, 1, 1, 2, 2];
    let base = Dataset::new(bars(), features, 1, Some(sessions)).expect("valid dataset");
    Arc::new(match ticks {
        Some(series) => base.with_ticks(series).expect("valid ticks"),
        None => base,
    })
}

fn session_layer() -> ExitLayer {
    ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        session_end: true,
        ..layer(false)
    }
}

#[test]
fn session_end_closes_at_the_first_tick_of_the_boundary_bar_in_tick_mode() {
    // Bar 2 ends session 1 with the position open. The overnight close runs on bar 2 itself, before the protective
    // checks, at bar 2's first tick: 79900 at 20 s, giving (79900 - 80000) * 25 = -2500 cents. Bar 3's tick is not used.
    // (Python: `_progress_market` closes at the tick in [bar_time, bar_time + step], the same bar.)
    let t2 = BASE_NS + 2 * MINUTE;
    let t3 = BASE_NS + 3 * MINUTE;
    let tape = TickSeries {
        ts_ns: vec![
            BASE_NS + MINUTE + 10 * SECOND,
            t2 + 20 * SECOND,
            t3 + 20 * SECOND,
        ],
        bid: vec![80_000.0, 79_900.0, 79_950.0],
        ask: vec![80_000.0, 79_901.0, 79_951.0],
    };
    let mut env = TradingEnvironment::new(spec(), session_dataset(Some(tape))).unwrap();
    env.set_exit_layer(ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        tick_exits: true,
        ..session_layer()
    })
    .unwrap();
    enter_long(&mut env);
    env.step(Action::Hold).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "the overnight block flattens on the boundary bar's first tick"
    );
    let close = env
        .ledger()
        .iter()
        .find(|entry| entry.kind == EntryKind::Fill && entry.reason == Reason::ForcedExit)
        .expect("the boundary close is a forced exit");
    assert_eq!(close.price_ticks, Some(79_900));
    assert_eq!(env.equity_cents(), START - 250_000);
}

#[test]
fn session_end_without_a_tick_in_the_boundary_window_is_refused() {
    // The boundary bar has no tick; the next bar's tick is not the boundary close. Python raises
    // TickExecutionUnavailable here, so the native step refuses rather than closing at the next bar.
    let t3 = BASE_NS + 3 * MINUTE;
    let tape = TickSeries {
        ts_ns: vec![BASE_NS + MINUTE + 10 * SECOND, t3 + 20 * SECOND],
        bid: vec![80_000.0, 79_950.0],
        ask: vec![80_000.0, 79_951.0],
    };
    let mut env = TradingEnvironment::new(spec(), session_dataset(Some(tape))).unwrap();
    env.set_exit_layer(ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        tick_exits: true,
        ..session_layer()
    })
    .unwrap();
    enter_long(&mut env);
    assert!(matches!(
        env.step(Action::Hold),
        Err(EnvError::TickUnavailable(_))
    ));
}

#[test]
fn session_end_without_ticks_closes_at_the_boundary_bar_close_quote() {
    // Without the tick mode the close is at bar 2's close quote 79900: (79900 - 80000) * 25 = -2500 cents.
    let mut env = TradingEnvironment::new(spec(), session_dataset(None)).unwrap();
    env.set_exit_layer(session_layer()).unwrap();
    enter_long(&mut env);
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 0);
    assert_eq!(env.equity_cents(), START - 250_000);
}
