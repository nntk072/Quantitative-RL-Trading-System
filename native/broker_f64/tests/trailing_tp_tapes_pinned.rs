//! D-8.2 with the trailing take-profit on volatile tapes (`tests/fixtures/parity/native/broker_f64/trailing_tp_tapes_v1.json`): replays
//! each trade bar by bar in Rust. Per bar: the mark at the bar quote, the stop on the bar path, the
//! single target (slot 3) closing its whole position, the close-quote guards, the trailing target on
//! the bar's swing high (and the reorder), and the forced session-end close. Compared with the real
//! `TradingEnv` at every step.

use qrl_broker_f64::bar_exit::{bar_stop_fill_quote, protective_level_fill_quote, ProtectiveCost};
use qrl_broker_f64::position_guards::{
    apply_position_guards, GuardBar, GuardConfig, GuardOutcome, GuardState,
};
use qrl_broker_f64::sl_mode::{advance, default_sl_mode_long, SlMode};
use qrl_broker_f64::stop_management::{confirmed_swing_trailing_stop_price, tp_breakeven_target};
use qrl_broker_f64::tick_exit::adverse_tick_fill_quote;
use qrl_broker_f64::tp_trailing::{reorder_remaining_targets, tp_trailing_update};
use qrl_broker_f64::{Account, Broker, CostModel, Position, Quote};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/trailing_tp_tapes_v1.json");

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
    let point_size = f(&entry["point_size"]);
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
    let mut sl = f(&entry["sl"]);
    let slip = f(&entry["tick_fill_slippage_points"]);
    let mut slots: [Option<f64>; 3] = [None, None, Some(f(&entry["tp3"]))];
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
    let sl_initial = f(&entry["sl_initial"]);
    let sl_buffer = f(&entry["sl_buffer_pts"]);
    let entry_ref = entry["entry_sl_ref_price"].as_f64();
    let entry_swing_high = entry["entry_last_swing_high"].as_f64();
    let entry_swing_low = entry["entry_last_swing_low"].as_f64();
    let mut mode = SlMode::Fixed;
    let mut tp_price_cur = Some(f(&entry["tp3"]));
    let alpha = f(&entry["tp_alpha"]);
    let mut tp_pull_done = false;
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
        let recorded = step["closes"].as_array().expect("closes");
        broker
            .mark_to_market(&mut account, &mut position, Quote { bid, ask })
            .expect("mark");
        // Stop on the bar path (fixed stop mode).
        if low <= sl {
            let quote = bar_stop_fill_quote(1, sl, open, raw, &cost).expect("stop");
            let (pnl, price) = broker
                .close_position(&mut account, &mut position, quote, None)
                .expect("close");
            let close = &recorded[0];
            assert_eq!(
                close["type"].as_str(),
                Some("stop_close"),
                "seed {seed} bar {bar_idx}: stop"
            );
            assert_eq!(
                close["price"].as_f64(),
                Some(price),
                "seed {seed} bar {bar_idx}: stop price"
            );
            assert_eq!(
                close["pnl"].as_f64(),
                Some(pnl),
                "seed {seed} bar {bar_idx}: stop pnl"
            );
            closed = true;
            break;
        }
        // The single target (slot 3, final leg closes the whole position).
        if let Some(target) = slots[2] {
            if high >= target {
                let quote = protective_level_fill_quote(1, target, &cost).expect("target");
                let (pnl, price) = broker
                    .close_position(&mut account, &mut position, quote, None)
                    .expect("close");
                let close = &recorded[0];
                assert_eq!(
                    close["type"].as_str(),
                    Some("tp_close"),
                    "seed {seed} bar {bar_idx}: target"
                );
                assert_eq!(
                    close["reason"].as_str(),
                    Some("structure_tp3"),
                    "seed {seed} bar {bar_idx}: slot"
                );
                assert_eq!(
                    close["price"].as_f64(),
                    Some(price),
                    "seed {seed} bar {bar_idx}: target price"
                );
                assert_eq!(
                    close["pnl"].as_f64(),
                    Some(pnl),
                    "seed {seed} bar {bar_idx}: target pnl"
                );
                closed = true;
                break;
            }
        }
        // Close-quote guards.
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
            let close = &recorded[0];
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
        // Default stop-mode state machine, then the confirmed-swing stop trail in the trailing mode.
        let default = default_sl_mode_long(
            entry_price,
            entry_ref,
            state.mae,
            tp_price_cur,
            step["swing_high"].as_f64(),
            entry_swing_high,
            step["swing_low"].as_f64(),
            entry_swing_low,
        );
        mode = advance(mode, default);
        let sl_recorded: Vec<f64> = step["sl_updates"]
            .as_array()
            .expect("sl updates")
            .iter()
            .filter(|u| u["reason"].as_str() == Some("confirmed_swing"))
            .map(|u| f(&u["price"]))
            .collect();
        let trailed = if mode == SlMode::Trailing {
            step["swing_low"]
                .as_f64()
                .map(|swing| {
                    confirmed_swing_trailing_stop_price(1, swing, None, Some(sl), sl_buffer)
                        .expect("trail")
                })
                .unwrap_or(None)
        } else {
            None
        };
        match trailed {
            Some(new_sl) => {
                assert_eq!(
                    sl_recorded,
                    vec![new_sl],
                    "seed {seed} bar {bar_idx}: the stop trail"
                );
                sl = new_sl;
            }
            None => assert!(
                sl_recorded.is_empty(),
                "seed {seed} bar {bar_idx}: no stop trail expected"
            ),
        }
        let mode_name = match mode {
            SlMode::Fixed => "fixed",
            SlMode::Breakeven => "breakeven",
            SlMode::Trailing => "trailing",
        };
        assert_eq!(
            step["sl_mode_after"].as_str().unwrap_or(mode_name),
            mode_name,
            "seed {seed} bar {bar_idx}: mode"
        );
        // Take-profit breakeven pull (`_apply_tp_breakeven`, any non-fixed mode): once, on the nearest
        // unhit target, when the candidate tightens and stays ahead of the bar close.
        let pulled: Vec<(usize, f64)> = step["tp_updates"]
            .as_array()
            .expect("tp updates")
            .iter()
            .filter(|u| u["reason"].as_str() == Some("favorable_excursion_reached_alpha_initial_r"))
            .map(|u| (u["slot"].as_u64().expect("slot") as usize, f(&u["price"])))
            .collect();
        if !tp_pull_done {
            tp_pull_done = true;
            let bar_close = step["close"].as_f64();
            if let Some(candidate) =
                tp_breakeven_target(1, entry_price, sl_initial, alpha).expect("pull")
            {
                if let Some(current) = slots[2] {
                    if candidate < current && bar_close.is_none_or(|c| candidate > c) {
                        assert_eq!(
                            pulled,
                            vec![(3, candidate)],
                            "seed {seed} bar {bar_idx}: the take-profit pull"
                        );
                        slots[2] = Some(candidate);
                    } else {
                        assert!(
                            pulled.is_empty(),
                            "seed {seed} bar {bar_idx}: no pull expected"
                        );
                    }
                }
            }
        } else {
            assert!(
                pulled.is_empty(),
                "seed {seed} bar {bar_idx}: one pull only"
            );
        }
        // Trailing target on the bar's swing high, then the reorder.
        let tp_recorded: Vec<(usize, f64)> = step["tp_updates"]
            .as_array()
            .expect("tp updates")
            .iter()
            .filter(|u| u["reason"].as_str() == Some("new_confirmed_favorable_swing"))
            .map(|u| (u["slot"].as_u64().expect("slot") as usize, f(&u["price"])))
            .collect();
        let moved = step["swing_high"]
            .as_f64()
            .and_then(|swing| tp_trailing_update(&mut slots, 0, swing, point_size));
        reorder_remaining_targets(&mut slots, 0, entry_price, point_size);
        match moved {
            Some((slot, price)) => assert_eq!(
                tp_recorded,
                vec![(slot, price)],
                "seed {seed} bar {bar_idx}: the target trail"
            ),
            None => assert!(
                tp_recorded.is_empty(),
                "seed {seed} bar {bar_idx}: no target trail expected"
            ),
        }
        if let Some(after) = step["tp3_after"].as_f64() {
            assert_eq!(
                slots[2],
                Some(after),
                "seed {seed} bar {bar_idx}: target after the step"
            );
        }
        // The target field follows the first remaining slot (the reorder assignment), and the stop.
        tp_price_cur = slots.iter().flatten().next().copied();
        if let Some(after) = step["tp_price_after"].as_f64() {
            assert_eq!(
                tp_price_cur,
                Some(after),
                "seed {seed} bar {bar_idx}: target field after the step"
            );
        }
        if let Some(after) = step["sl_after"].as_f64() {
            assert_eq!(sl, after, "seed {seed} bar {bar_idx}: stop after the step");
        }
        if !recorded.is_empty() {
            // The forced session-end close at the bar quote with tick slippage.
            let close = &recorded[0];
            let adjusted = adverse_tick_fill_quote(Quote { bid, ask }, 1, slip).expect("slip");
            let (pnl, price) = broker
                .close_position(&mut account, &mut position, adjusted, None)
                .expect("session");
            assert_eq!(
                close["reason"].as_str(),
                Some("session_end"),
                "seed {seed} bar {bar_idx}: session end"
            );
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
fn trailing_target_trades_replay_the_real_trading_env_step_by_step() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let trades = document["trades"].as_array().expect("trades");
    assert_eq!(trades.len(), 8);
    let mut moves = 0usize;
    let mut total = 0usize;
    for trade in trades {
        moves += trade["steps"]
            .as_array()
            .expect("steps")
            .iter()
            .map(|s| s["tp_updates"].as_array().expect("updates").len())
            .sum::<usize>();
        total += replay(trade);
    }
    assert!(
        moves >= 10,
        "the trailing target moves on the tapes, moved {moves}"
    );
    assert!(total > 30, "the open steps are compared, compared {total}");
}
