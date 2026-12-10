//! The golden trade under a breached adverse-cut limit (`tests/fixtures/parity/native/broker_f64/trade_lifecycle_guard_v1.json`, generated from
//! the real `TradingEnv`). The guard trips on the trigger row and `step_bar` books the close on that row at the
//! next bar's open quote, as production does (D-66). Every row's equity and balance must match production.

use qrl_broker_f64::bar_exit::ProtectiveCost;
use qrl_broker_f64::lifecycle::{step_bar, BarInputs, NextBar, TradeConfig, TradeState};
use qrl_broker_f64::position_guards::{GuardConfig, GuardState};
use qrl_broker_f64::sl_mode::SlMode;
use qrl_broker_f64::{Account, Broker, CostModel, Position};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/trade_lifecycle_guard_v1.json");

fn f(value: &Value) -> f64 {
    value.as_f64().expect("number")
}

#[test]
fn guard_exit_trade_replays_the_real_trading_env_through_step_bar() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let entry = &document["entry"];
    assert_eq!(
        entry["sl_mode"].as_str(),
        Some("fixed"),
        "the golden trade's stop mode"
    );
    let guard = &entry["guard"];
    let entry_price = f(&entry["entry_price"]);
    let size = f(&entry["size"]);
    let sl = f(&entry["sl"]);
    let tp = f(&entry["tp"]);
    let cost = ProtectiveCost {
        spread_points: f(&entry["cost"]["spread_points"]),
        slippage_points: f(&entry["cost"]["slippage_points"]),
        point_size: f(&entry["cost"]["point_size"]),
    };
    let config = TradeConfig {
        cost,
        broker: Broker {
            margin_pct: 0.02,
            contract_size: f(&entry["contract_size"]),
            cost: CostModel {
                commission_per_lot: f(&entry["commission_per_lot"]),
                point_value: f(&entry["point_value"]),
            },
        },
        guard: GuardConfig {
            max_age_hours: f(&guard["max_age_hours"]),
            stale_bars: guard["stale_bars"].as_i64().expect("stale bars"),
            progress_atr: f(&guard["progress_atr"]),
            max_loss_usd: f(&guard["max_loss_usd"]),
            respect_planned_risk: guard["respect_planned_risk"].as_bool().expect("respect"),
            planned_risk_multiplier: f(&guard["planned_risk_mult"]),
        },
        point_size: f(&entry["cost"]["point_size"]),
        tick_fill_slippage_points: f(&entry["tick_fill_slippage_points"]),
        sl_buffer_points: 0.0,
        tp_alpha: 0.5,
        entry_sl_ref_price: None,
        entry_last_swing_high: None,
        entry_last_swing_low: None,
        entry_ns: entry["entry_ns"].as_i64(),
        entry_atr: f(&entry["entry_atr"]),
        planned_risk_usd: f(&entry["planned_risk_usd"]),
        sl_initial: sl,
        tp_initial_size: size,
        initial_size: size,
        tp_lot_fractions: Vec::new(),
        ema_runner_fraction: 0.0,
        allow_tp_mode: false,
        tp_mode_trailing: false,
    };
    let mut state = TradeState {
        account: Account {
            balance: f(&entry["balance"]),
            equity: f(&entry["balance"]),
            open_pnl: 0.0,
        },
        position: Position {
            direction: 1,
            size,
            entry_price,
            margin_used: 0.0,
            mark_price: entry_price,
        },
        stop: sl,
        mode: SlMode::Fixed,
        slots: [Some(tp), None, None],
        hit_mask: 0,
        tp_price: Some(tp),
        tp_pull_done: false,
        guard: GuardState {
            mfe: f(&entry["mfe"]),
            mae: f(&entry["mae"]),
            best_favorable: f(&entry["best"]),
            stale_counter: entry["stale"].as_i64().expect("stale"),
            last_progress_favorable: f(&entry["last_progress"]),
        },
        entry_price,
    };

    let steps = document["steps"].as_array().expect("steps");
    let mut open_rows = 0usize;
    let mut booked = false;
    for step in steps {
        let idx = step["bar_idx"].as_i64().expect("bar idx");
        let next_bar = step.get("next_bar").map(|next| NextBar {
            open: f(&next["open"]),
            raw_spread: next["raw_spread"].as_f64(),
        });
        // A close row overwrites the bar's `close` with the booked close, so the bar close is not in it.
        let bar = BarInputs {
            time_ns: step["bar_time_ns"].as_i64().expect("bar time"),
            open: f(&step["open"]),
            high: f(&step["high"]),
            low: f(&step["low"]),
            close: step["close"].as_f64().unwrap_or(f64::NAN),
            raw_spread: step["raw_spread"].as_f64(),
            bid: f(&step["bid"]),
            ask: f(&step["ask"]),
            swing_high: None,
            swing_low: None,
            session_end: false,
            next_bar,
        };
        let outcome = step_bar(&config, &mut state, &bar).expect("step");
        if let Some(record) = step["close"].as_object() {
            assert_eq!(outcome.closes.len(), 1, "bar {idx}: one booked close");
            let close = &outcome.closes[0];
            assert_eq!(Some(close.kind), record["type"].as_str(), "bar {idx}: kind");
            assert_eq!(
                Some(close.reason),
                record["reason"].as_str(),
                "bar {idx}: reason"
            );
            assert_eq!(close.price, f(&record["price"]), "bar {idx}: price");
            assert_eq!(close.pnl, f(&record["pnl"]), "bar {idx}: pnl");
            booked = true;
        } else {
            assert!(
                outcome.closes.is_empty(),
                "bar {idx}: no close before the trigger"
            );
            assert!(state.position.size > 0.0, "bar {idx}: open");
            open_rows += 1;
        }
        assert_eq!(
            state.account.equity,
            f(&step["equity_after"]),
            "bar {idx}: equity"
        );
        assert_eq!(
            state.account.balance,
            f(&step["balance_after"]),
            "bar {idx}: balance"
        );
    }
    assert!(booked, "the guard trade books its close on the trigger row");
    assert!(
        open_rows > 0,
        "the replay compares open rows before the trigger"
    );
    assert!(state.position.size <= 1e-9, "flat after the guard exit");
}
