//! A guard exit fills at the next bar's open quote and is booked on the bar that tripped it (D-66), as
//! production does. The numbers are the production adverse-cut probe's: entry 19996.25; bar 17's low 19993.25
//! makes the adverse move 3.0 against a 3.0 limit (`>=`), so the cut trips on bar 17; bar 18 opens at 19993.0.

use qrl_broker_f64::bar_exit::ProtectiveCost;
use qrl_broker_f64::lifecycle::{step_bar, BarInputs, NextBar, TradeConfig, TradeState};
use qrl_broker_f64::position_guards::{GuardConfig, GuardState};
use qrl_broker_f64::sl_mode::SlMode;
use qrl_broker_f64::{Account, Broker, CostModel, Position};

const ENTRY: f64 = 19996.25;

fn config(tick_slippage: f64) -> TradeConfig {
    TradeConfig {
        cost: ProtectiveCost {
            spread_points: 0.0,
            slippage_points: 0.0,
            point_size: 0.25,
        },
        broker: Broker {
            margin_pct: 0.02,
            contract_size: 1.0,
            cost: CostModel {
                commission_per_lot: 0.0,
                point_value: 1.0,
            },
        },
        guard: GuardConfig {
            max_age_hours: 1e9,
            stale_bars: i64::MAX,
            progress_atr: 0.0,
            max_loss_usd: 3.0,
            respect_planned_risk: false,
            planned_risk_multiplier: 1.1,
        },
        point_size: 0.25,
        tick_fill_slippage_points: tick_slippage,
        sl_buffer_points: 0.0,
        tp_alpha: 0.5,
        entry_sl_ref_price: None,
        entry_last_swing_high: None,
        entry_last_swing_low: None,
        entry_ns: None,
        entry_atr: 0.0,
        planned_risk_usd: 0.0,
        sl_initial: 19900.0,
        tp_initial_size: 0.0,
        initial_size: 1.0,
        tp_lot_fractions: Vec::new(),
        ema_runner_fraction: 0.0,
        allow_tp_mode: false,
        tp_mode_trailing: false,
    }
}

fn open_long() -> TradeState {
    TradeState {
        account: Account {
            balance: 100_000.0,
            equity: 100_000.0,
            open_pnl: 0.0,
        },
        position: Position {
            direction: 1,
            size: 1.0,
            entry_price: ENTRY,
            margin_used: 0.0,
            mark_price: ENTRY,
        },
        stop: 19900.0,
        mode: SlMode::Fixed,
        slots: [None; 3],
        hit_mask: 0,
        tp_price: None,
        tp_pull_done: false,
        guard: GuardState {
            mfe: 0.0,
            mae: 0.0,
            best_favorable: 0.0,
            stale_counter: 0,
            last_progress_favorable: 0.0,
        },
        entry_price: ENTRY,
    }
}

fn bar(index: i64, ohlc: [f64; 4], next_bar: Option<NextBar>) -> BarInputs {
    let [open, high, low, close] = ohlc;
    BarInputs {
        time_ns: index * 60_000_000_000,
        open,
        high,
        low,
        close,
        raw_spread: Some(0.0),
        bid: close,
        ask: close,
        swing_high: None,
        swing_low: None,
        session_end: false,
        next_bar,
    }
}

fn bar_17(next_bar: Option<NextBar>) -> BarInputs {
    bar(17, [19995.0, 19996.5, 19993.25, 19994.0], next_bar)
}

fn bar_18_open() -> NextBar {
    NextBar {
        open: 19993.0,
        raw_spread: Some(0.0),
    }
}

#[test]
fn adverse_cut_on_bar_17_is_booked_at_bar_18_open() {
    let cfg = config(0.0);
    let mut state = open_long();
    let outcome = step_bar(&cfg, &mut state, &bar_17(Some(bar_18_open()))).unwrap();
    assert_eq!(outcome.closes.len(), 1);
    let close = &outcome.closes[0];
    assert_eq!(close.kind, "eod_close");
    assert_eq!(close.reason, "eod_max_loss");
    assert_eq!(close.price, 19993.0);
    assert!((close.pnl - (19993.0 - ENTRY)).abs() < 1e-9);
    assert_eq!(state.position.size, 0.0);
    assert!((state.account.balance - (100_000.0 + close.pnl)).abs() < 1e-9);
    assert_eq!(outcome.unpriced_guard, None);
}

#[test]
fn the_next_open_fill_takes_the_tick_slippage() {
    let cfg = config(0.5);
    let mut state = open_long();
    let outcome = step_bar(&cfg, &mut state, &bar_17(Some(bar_18_open()))).unwrap();
    assert_eq!(
        outcome.closes[0].price, 19992.5,
        "a long exit sells one slippage tick below the open bid"
    );
}

#[test]
fn a_guard_trip_on_the_last_bar_stays_open_for_the_terminal_policy() {
    let cfg = config(0.0);
    let mut state = open_long();
    let outcome = step_bar(&cfg, &mut state, &bar_17(None)).unwrap();
    assert!(outcome.closes.is_empty());
    assert_eq!(outcome.unpriced_guard, Some("eod_max_loss"));
    assert_eq!(state.position.size, 1.0);
    assert_eq!(state.account.balance, 100_000.0);
}
