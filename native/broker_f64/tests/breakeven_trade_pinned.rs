//! D-8.2 with the breakeven stop mode: replays the shaped trade (`tests/fixtures/parity/native/broker_f64/breakeven_trade_v1.json`)
//! bar by bar in Rust. Per bar: the protective stop or target on the current stop, the close-quote
//! guards, the breakeven stop move on the updated favourable excursion, the mark, and the forced
//! session-end close. Compared with the real `TradingEnv` at every step: the stop after the step,
//! the stop-move record, equity, balance and the close.

use qrl_broker_f64::bar_exit::{bar_stop_fill_quote, protective_level_fill_quote, ProtectiveCost};
use qrl_broker_f64::position_guards::{
    apply_position_guards, GuardBar, GuardConfig, GuardOutcome, GuardState,
};
use qrl_broker_f64::stop_management::breakeven_stop_price;
use qrl_broker_f64::tick_exit::adverse_tick_fill_quote;
use qrl_broker_f64::{Account, Broker, CostModel, Position, Quote};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/breakeven_trade_v1.json");

#[test]
fn breakeven_trade_replays_the_real_trading_env_step_by_step() {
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
    let tp = f(&entry["tp"]);
    let trigger = f(&entry["breakeven_trigger_r"]);
    let buffer = f(&entry["breakeven_buffer_pts"]);
    let slip = f(&entry["tick_fill_slippage_points"]);
    let mut sl = f(&entry["sl"]);
    let sl_initial = f(&entry["sl_initial"]);
    let mut breakeven_done = false;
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
    let mut moves = 0usize;
    let mut stops = 0usize;
    let mut session_end = false;
    for step in steps {
        let bar_idx = step["bar_idx"].as_i64().expect("bar idx");
        let open = f(&step["open"]);
        let high = f(&step["high"]);
        let low = f(&step["low"]);
        let raw = step["raw_spread"].as_f64();
        let bid = f(&step["bid"]);
        let ask = f(&step["ask"]);
        // 1. Protective exit on the bar path against the current stop and the target.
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
            let close = &step["close"];
            assert_eq!(
                close["type"].as_str(),
                Some(kind),
                "bar {bar_idx}: protective kind"
            );
            assert_eq!(
                close["price"].as_f64(),
                Some(price),
                "bar {bar_idx}: protective price"
            );
            assert_eq!(
                close["pnl"].as_f64(),
                Some(pnl),
                "bar {bar_idx}: protective pnl"
            );
            stops += 1;
            break;
        }
        // 2. Close-quote guards.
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
        // 3. Breakeven stop move on the updated favourable excursion (`_apply_breakeven`).
        let moved = if breakeven_done {
            None
        } else {
            breakeven_stop_price(
                1,
                entry_price,
                Some(sl_initial),
                Some(sl),
                state.best_favorable,
                trigger,
                buffer,
            )
            .expect("breakeven inputs")
        };
        let recorded: Vec<f64> = step["sl_updates"]
            .as_array()
            .expect("sl updates")
            .iter()
            .filter(|u| u["reason"].as_str() == Some("breakeven_trigger"))
            .map(|u| f(&u["price"]))
            .collect();
        match moved {
            Some(new_sl) => {
                assert_eq!(recorded, vec![new_sl], "bar {bar_idx}: the breakeven move");
                sl = new_sl;
                breakeven_done = true;
                moves += 1;
            }
            None => assert!(recorded.is_empty(), "bar {bar_idx}: no move expected"),
        }
        assert_eq!(
            sl,
            f(&step["sl_after"]),
            "bar {bar_idx}: stop after the step"
        );
        // 4. Mark at the bar quote.
        broker
            .mark_to_market(&mut account, &mut position, Quote { bid, ask })
            .expect("mark");
        if step["close"].is_object() {
            // The forced session-end close at the bar quote with tick slippage (`_close_at_quote`).
            let adjusted = adverse_tick_fill_quote(Quote { bid, ask }, 1, slip).expect("slip");
            let (pnl, price) = broker
                .close_position(&mut account, &mut position, adjusted, None)
                .expect("session close");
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
    assert_eq!(moves, 1, "the breakeven moves the stop once");
    assert!(
        stops + usize::from(session_end) == 1,
        "the trade closes once (stop {stops}, session {session_end})"
    );
}
