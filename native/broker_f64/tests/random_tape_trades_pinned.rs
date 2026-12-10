//! D-8.2 on non-golden tapes: replays each random-tape trade (`tests/fixtures/parity/native/broker_f64/random_tape_trades_v1.json`)
//! bar by bar in Rust, with the same per-bar rules as the golden lifecycle: the stop and target on the
//! bar path, the close-quote guards, the mark, and the forced session-end close. Compared with the real
//! `TradingEnv` at every step.

use qrl_broker_f64::bar_exit::{bar_stop_fill_quote, protective_level_fill_quote, ProtectiveCost};
use qrl_broker_f64::position_guards::{
    apply_position_guards, GuardBar, GuardConfig, GuardOutcome, GuardState,
};
use qrl_broker_f64::tick_exit::adverse_tick_fill_quote;
use qrl_broker_f64::{Account, Broker, CostModel, Position, Quote};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/random_tape_trades_v1.json");

/// Replays one trade and returns the number of open steps compared.
fn replay(trade: &Value) -> usize {
    let entry = &trade["entry"];
    let seed = entry["seed"].as_i64().expect("seed");
    let f = |v: &Value| v.as_f64().expect("number");
    let broker = Broker {
        margin_pct: 0.02,
        contract_size: 1.0,
        cost: CostModel {
            commission_per_lot: 0.0,
            point_value: 1.0,
        },
    };
    let cost = ProtectiveCost {
        spread_points: f(&entry["cost"]["spread_points"]),
        slippage_points: f(&entry["cost"]["slippage_points"]),
        point_size: f(&entry["cost"]["point_size"]),
    };
    let guard = &entry["guard"];
    let config = GuardConfig {
        max_age_hours: f(&guard["max_age_hours"]),
        stale_bars: guard["stale_bars"].as_i64().expect("stale bars"),
        progress_atr: f(&guard["progress_atr"]),
        max_loss_usd: f(&guard["max_loss_usd"]),
        respect_planned_risk: guard["respect_planned_risk"].as_bool().expect("respect"),
        planned_risk_multiplier: f(&guard["planned_risk_mult"]),
    };
    let entry_price = f(&entry["entry_price"]);
    let sl = f(&entry["sl"]);
    let tp = f(&entry["tp"]);
    let slip = f(&entry["tick_fill_slippage_points"]);
    let mut account = Account {
        balance: f(&entry["balance"]),
        equity: f(&entry["balance"]),
        open_pnl: 0.0,
    };
    let mut position = Position {
        direction: 1,
        size: f(&entry["size"]),
        entry_price,
        margin_used: 0.0,
        mark_price: entry_price,
    };
    let mut state = GuardState {
        mfe: f(&entry["mfe"]),
        mae: f(&entry["mae"]),
        best_favorable: f(&entry["best"]),
        stale_counter: entry["stale"].as_i64().expect("stale"),
        last_progress_favorable: f(&entry["last_progress"]),
    };
    let entry_ns = entry["entry_ns"].as_i64();
    let entry_atr = f(&entry["entry_atr"]);
    let planned_risk = f(&entry["planned_risk_usd"]);
    let mut compared = 0usize;
    let mut closed = false;
    for step in trade["steps"].as_array().expect("steps") {
        let bar_idx = step["bar_idx"].as_i64().expect("bar idx");
        let open = f(&step["open"]);
        let high = f(&step["high"]);
        let low = f(&step["low"]);
        let raw = step["raw_spread"].as_f64();
        let bid = f(&step["bid"]);
        let ask = f(&step["ask"]);
        let protective = if low <= sl {
            Some((
                "stop_close",
                bar_stop_fill_quote(1, sl, open, raw, &cost).expect("stop"),
            ))
        } else if high >= tp {
            Some((
                "tp_close",
                protective_level_fill_quote(1, tp, &cost).expect("target"),
            ))
        } else {
            None
        };
        if let Some((kind, quote)) = protective {
            let (pnl, price) = broker
                .close_position(&mut account, &mut position, quote, None)
                .expect("close");
            let close = &step["closes"][0];
            assert_eq!(
                close["type"].as_str(),
                Some(kind),
                "seed {seed} bar {bar_idx}: protective kind"
            );
            assert_eq!(
                close["price"].as_f64(),
                Some(price),
                "seed {seed} bar {bar_idx}: protective price"
            );
            assert_eq!(
                close["pnl"].as_f64(),
                Some(pnl),
                "seed {seed} bar {bar_idx}: protective pnl"
            );
            closed = true;
            break;
        }
        let outcome = apply_position_guards(
            &broker,
            &mut account,
            &mut position,
            entry_ns,
            entry_atr,
            planned_risk,
            &mut state,
            GuardBar {
                time_ns: step["bar_time_ns"].as_i64().expect("bar time"),
                high,
                low,
                bid,
                ask,
            },
            false,
            slip,
            &config,
        )
        .expect("guards");
        if let GuardOutcome::Closed { reason, price, pnl } = outcome {
            let close = &step["closes"][0];
            assert_eq!(
                close["reason"].as_str(),
                Some(reason),
                "seed {seed} bar {bar_idx}: guard reason"
            );
            assert_eq!(
                close["price"].as_f64(),
                Some(price),
                "seed {seed} bar {bar_idx}: guard price"
            );
            assert_eq!(
                close["pnl"].as_f64(),
                Some(pnl),
                "seed {seed} bar {bar_idx}: guard pnl"
            );
            closed = true;
            break;
        }
        broker
            .mark_to_market(&mut account, &mut position, Quote { bid, ask })
            .expect("mark");
        if step["closes"].as_array().is_some_and(|c| !c.is_empty()) {
            let close = &step["closes"][0];
            assert_eq!(
                close["reason"].as_str(),
                Some("session_end"),
                "seed {seed} bar {bar_idx}: session end"
            );
            let adjusted = adverse_tick_fill_quote(Quote { bid, ask }, 1, slip).expect("slip");
            let (pnl, price) = broker
                .close_position(&mut account, &mut position, adjusted, None)
                .expect("session");
            assert_eq!(
                close["price"].as_f64(),
                Some(price),
                "seed {seed} bar {bar_idx}: session price"
            );
            assert_eq!(
                close["pnl"].as_f64(),
                Some(pnl),
                "seed {seed} bar {bar_idx}: session pnl"
            );
            assert_eq!(
                account.balance,
                f(&step["balance_after"]),
                "seed {seed}: balance after the close"
            );
            closed = true;
            break;
        }
        assert_eq!(
            account.equity,
            f(&step["equity_after"]),
            "seed {seed} bar {bar_idx}: equity"
        );
        assert_eq!(
            account.balance,
            f(&step["balance_after"]),
            "seed {seed} bar {bar_idx}: balance"
        );
        compared += 1;
    }
    assert!(closed, "seed {seed}: the trade closes");
    compared
}

#[test]
fn random_tape_trades_replay_the_real_trading_env_step_by_step() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let trades = document["trades"].as_array().expect("trades");
    assert_eq!(trades.len(), 12);
    let volatile = document["volatile_trades"]
        .as_array()
        .expect("volatile trades");
    assert_eq!(volatile.len(), 8);
    let mut total = 0usize;
    for trade in trades.iter().chain(volatile.iter()) {
        total += replay(trade);
    }
    assert!(
        total > 300,
        "the open steps across the tapes are compared, compared {total}"
    );
}
