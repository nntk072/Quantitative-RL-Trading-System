//! D-8.2 with the take-profit breakeven mode: replays the shaped trade
//! (`tests/fixtures/parity/native/broker_f64/tp_breakeven_trade_v1.json`) bar by bar in Rust. Per bar: the stop on the bar path, the
//! single target through the multi-level path (slot 3, final), the close-quote guards, the
//! take-profit breakeven pull on the first bar, the mark, and the forced session-end close. Compared
//! with the real `TradingEnv` at every step.

use qrl_broker_f64::bar_exit::{bar_stop_fill_quote, protective_level_fill_quote, ProtectiveCost};
use qrl_broker_f64::position_guards::{
    apply_position_guards, GuardBar, GuardConfig, GuardOutcome, GuardState,
};
use qrl_broker_f64::stop_management::tp_breakeven_target;
use qrl_broker_f64::tick_exit::adverse_tick_fill_quote;
use qrl_broker_f64::{Account, Broker, CostModel, Position, Quote};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/tp_breakeven_trade_v1.json");

#[test]
fn tp_breakeven_trade_replays_the_real_trading_env_step_by_step() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let entry = &document["entry"];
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
    let sl_initial = f(&entry["sl_initial"]);
    let alpha = f(&entry["tp_alpha"]);
    let slip = f(&entry["tick_fill_slippage_points"]);
    let mut tp3 = Some(f(&entry["tp3"]));
    let mut tp_breakeven_done = false;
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
    let steps = document["steps"].as_array().expect("steps");
    let mut pulls = 0usize;
    let mut target_closed = false;
    let mut session_end = false;
    for step in steps {
        let bar_idx = step["bar_idx"].as_i64().expect("bar idx");
        let open = f(&step["open"]);
        let high = f(&step["high"]);
        let low = f(&step["low"]);
        let raw = step["raw_spread"].as_f64();
        let bid = f(&step["bid"]);
        let ask = f(&step["ask"]);
        // 1. The stop on the bar path (the stop never moves in this mode).
        if low <= sl {
            let quote = bar_stop_fill_quote(1, sl, open, raw, &cost).expect("stop");
            let (pnl, price) = broker
                .close_position(&mut account, &mut position, quote, None)
                .expect("close");
            let close = &step["close"];
            assert_eq!(
                close["type"].as_str(),
                Some("stop_close"),
                "bar {bar_idx}: stop"
            );
            assert_eq!(
                close["price"].as_f64(),
                Some(price),
                "bar {bar_idx}: stop price"
            );
            assert_eq!(close["pnl"].as_f64(), Some(pnl), "bar {bar_idx}: stop pnl");
            break;
        }
        // 2. The single target through the multi-level path (slot 3, final leg closes the position).
        if let Some(target) = tp3 {
            if high >= target {
                let quote = protective_level_fill_quote(1, target, &cost).expect("target");
                let (pnl, price) = broker
                    .close_position(&mut account, &mut position, quote, None)
                    .expect("close");
                let close = &step["close"];
                assert_eq!(
                    close["type"].as_str(),
                    Some("tp_close"),
                    "bar {bar_idx}: target"
                );
                assert_eq!(
                    close["reason"].as_str(),
                    Some("structure_tp3"),
                    "bar {bar_idx}: target slot"
                );
                assert_eq!(
                    close["price"].as_f64(),
                    Some(price),
                    "bar {bar_idx}: target price"
                );
                assert_eq!(
                    close["pnl"].as_f64(),
                    Some(pnl),
                    "bar {bar_idx}: target pnl"
                );
                target_closed = true;
                break;
            }
        }
        // 3. Close-quote guards.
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
        .expect("guard inputs");
        if let GuardOutcome::Closed { reason, price, pnl } = outcome {
            let close = &step["close"];
            assert_eq!(
                close["reason"].as_str(),
                Some(reason),
                "bar {bar_idx}: guard reason"
            );
            assert_eq!(
                close["price"].as_f64(),
                Some(price),
                "bar {bar_idx}: guard price"
            );
            assert_eq!(close["pnl"].as_f64(), Some(pnl), "bar {bar_idx}: guard pnl");
            break;
        }
        // 4. Take-profit breakeven pull (`_apply_tp_breakeven`): once, on the nearest unhit target.
        let recorded: Vec<f64> = step["tp_updates"]
            .as_array()
            .expect("tp updates")
            .iter()
            .map(|u| f(&u["price"]))
            .collect();
        if !tp_breakeven_done {
            tp_breakeven_done = true;
            // The pulled target must tighten and stay ahead of the bar close (`still_ahead`). The bar
            // close is the row's float close; a closing row carries the close record instead.
            let bar_close = step["close"].as_f64();
            if let (Some(current), Some(candidate)) = (
                tp3,
                tp_breakeven_target(1, entry_price, sl_initial, alpha).expect("tp"),
            ) {
                let tightens = candidate < current;
                let still_ahead = bar_close.is_none_or(|close| candidate > close);
                if tightens && still_ahead {
                    assert_eq!(recorded, vec![candidate], "bar {bar_idx}: the target pull");
                    tp3 = Some(candidate);
                    pulls += 1;
                } else {
                    assert!(recorded.is_empty(), "bar {bar_idx}: no pull expected");
                }
            }
        } else {
            assert!(recorded.is_empty(), "bar {bar_idx}: no further pulls");
        }
        if let Some(after) = step["tp3_after"].as_f64() {
            assert_eq!(tp3, Some(after), "bar {bar_idx}: target after the step");
        }
        // 5. Mark at the bar quote.
        broker
            .mark_to_market(&mut account, &mut position, Quote { bid, ask })
            .expect("mark");
        if step["close"].is_object() {
            let adjusted = adverse_tick_fill_quote(Quote { bid, ask }, 1, slip).expect("slip");
            let (pnl, price) = broker
                .close_position(&mut account, &mut position, adjusted, None)
                .expect("session");
            let close = &step["close"];
            assert_eq!(
                close["reason"].as_str(),
                Some("session_end"),
                "bar {bar_idx}: session end"
            );
            assert_eq!(
                close["price"].as_f64(),
                Some(price),
                "bar {bar_idx}: session price"
            );
            assert_eq!(
                close["pnl"].as_f64(),
                Some(pnl),
                "bar {bar_idx}: session pnl"
            );
            session_end = true;
            break;
        }
        assert_eq!(
            account.equity,
            f(&step["equity_after"]),
            "bar {bar_idx}: equity"
        );
        assert_eq!(
            account.balance,
            f(&step["balance_after"]),
            "bar {bar_idx}: balance"
        );
    }
    assert_eq!(pulls, 1, "the take-profit breakeven pulls the target once");
    assert!(
        target_closed ^ session_end,
        "the trade closes on the target (target {target_closed}, session {session_end})"
    );
}
