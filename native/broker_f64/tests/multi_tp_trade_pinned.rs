//! D-8.2 with multi-level targets and the trailing modes: replays the shaped trade
//! (`tests/fixtures/parity/native/broker_f64/multi_tp_trade_v1.json`) bar by bar in Rust, in the environment's order: the stop on the
//! bar path, each target slot in order (partial legs through `target_close_size`), the close-quote
//! guards, the confirmed-swing stop trail, the trailing take-profit and reorder, the mark, and the
//! forced session-end close. Compared with the real `TradingEnv` at every step.

use qrl_broker_f64::bar_exit::{bar_stop_fill_quote, protective_level_fill_quote, ProtectiveCost};
use qrl_broker_f64::position_guards::{
    apply_position_guards, GuardBar, GuardConfig, GuardOutcome, GuardState,
};
use qrl_broker_f64::stop_management::confirmed_swing_trailing_stop_price;
use qrl_broker_f64::target_close::target_close_size;
use qrl_broker_f64::tick_exit::adverse_tick_fill_quote;
use qrl_broker_f64::tp_trailing::{reorder_remaining_targets, tp_trailing_update};
use qrl_broker_f64::{Account, Broker, CostModel, Position, Quote};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/multi_tp_trade_v1.json");

#[test]
fn multi_level_trade_replays_the_real_trading_env_step_by_step() {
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
    let initial_size = f(&entry["initial_size"]);
    let tp_initial = f(&entry["tp_initial_size"]);
    let fractions: Vec<f64> = entry["tp_lot_fractions"]
        .as_array()
        .expect("fractions")
        .iter()
        .map(f)
        .collect();
    let runner = f(&entry["ema_runner_fraction"]);
    let buffer = f(&entry["sl_buffer_pts"]);
    let slip = f(&entry["tick_fill_slippage_points"]);
    let mut sl = f(&entry["sl"]);
    let mut slots: [Option<f64>; 3] = [0, 1, 2].map(|i| entry["tp_slots"][i].as_f64());
    let mut hit_mask: u8 = entry["tp_hit_mask"].as_u64().expect("mask") as u8;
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
    let mut partial_legs = 0usize;
    let mut trail_target_moves = 0usize;
    let mut session_end = false;
    'bars: for step in steps {
        let bar_idx = step["bar_idx"].as_i64().expect("bar idx");
        let open = f(&step["open"]);
        let high = f(&step["high"]);
        let low = f(&step["low"]);
        let raw = step["raw_spread"].as_f64();
        let bid = f(&step["bid"]);
        let ask = f(&step["ask"]);
        let recorded_closes = step["closes"].as_array().expect("closes");
        let mut recorded = recorded_closes.iter();

        // 0. Mark the open position at the bar quote before any exit. A partial leg then marks the
        // remainder at its own quote, inside the close, as the environment does.
        if position.size > 0.0 {
            broker
                .mark_to_market(&mut account, &mut position, Quote { bid, ask })
                .expect("mark");
        }

        // 1. Stop on the bar path, against the current stop: the whole position closes.
        if low <= sl {
            let quote = bar_stop_fill_quote(1, sl, open, raw, &cost).expect("stop");
            let (pnl, price) = broker
                .close_position(&mut account, &mut position, quote, None)
                .expect("close");
            let close = recorded.next().expect("a recorded stop close");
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
            break 'bars;
        }

        // 2. Target slots in order: a leg closes when the bar's high reaches its price.
        for slot in 1..=3usize {
            if position.size <= 0.0 {
                break;
            }
            let bit = 1u8 << (slot - 1);
            let Some(price) = slots[slot - 1] else {
                continue;
            };
            if hit_mask & bit != 0 || high < price {
                continue;
            }
            let is_final = (slot + 1..=3).all(|later| slots[later - 1].is_none());
            let close_size = target_close_size(
                position.size,
                initial_size,
                Some(tp_initial),
                &fractions,
                hit_mask,
                slots,
                runner,
                slot,
                is_final,
            );
            if close_size <= 0.0 {
                hit_mask |= bit;
                slots[slot - 1] = None;
                continue;
            }
            let quote = protective_level_fill_quote(1, price, &cost).expect("target");
            let (pnl, fill) = broker
                .close_position(&mut account, &mut position, quote, Some(close_size))
                .expect("partial close");
            let close = recorded.next().expect("a recorded target close");
            let kind = if position.size <= 0.0 {
                "tp_close"
            } else {
                "tp_partial_close"
            };
            assert_eq!(
                close["type"].as_str(),
                Some(kind),
                "bar {bar_idx}: slot {slot} kind"
            );
            assert_eq!(
                close["reason"].as_str(),
                Some(&format!("structure_tp{slot}") as &str),
                "bar {bar_idx}: slot {slot}"
            );
            assert_eq!(
                close["price"].as_f64(),
                Some(fill),
                "bar {bar_idx}: slot {slot} price"
            );
            assert_eq!(
                close["pnl"].as_f64(),
                Some(pnl),
                "bar {bar_idx}: slot {slot} pnl"
            );
            assert_eq!(
                close["size"].as_f64(),
                Some(close_size),
                "bar {bar_idx}: slot {slot} size"
            );
            partial_legs += 1;
            hit_mask |= bit;
            slots[slot - 1] = None;
        }
        if position.size <= 0.0 {
            break 'bars;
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
        .expect("guards");
        if let GuardOutcome::Closed { reason, price, pnl } = outcome {
            let close = recorded.next().expect("a recorded guard close");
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
            break 'bars;
        }

        // 4. Confirmed-swing stop trail (`_apply_trailing_stop`, long side).
        let sl_recorded: Vec<f64> = step["sl_updates"]
            .as_array()
            .expect("sl updates")
            .iter()
            .filter(|u| u["reason"].as_str() == Some("confirmed_swing"))
            .map(|u| f(&u["price"]))
            .collect();
        let trailed = step["swing_low"]
            .as_f64()
            .map(|swing| {
                confirmed_swing_trailing_stop_price(1, swing, None, Some(sl), buffer)
                    .expect("trail")
            })
            .unwrap_or(None);
        match trailed {
            Some(new_sl) => {
                assert_eq!(sl_recorded, vec![new_sl], "bar {bar_idx}: the stop trail");
                sl = new_sl;
            }
            None => assert!(
                sl_recorded.is_empty(),
                "bar {bar_idx}: no stop trail expected"
            ),
        }

        // 5. Trailing take-profit on the swing high, then the reorder.
        let tp_recorded: Vec<(usize, f64)> = step["tp_updates"]
            .as_array()
            .expect("tp updates")
            .iter()
            .map(|u| (u["slot"].as_u64().expect("slot") as usize, f(&u["price"])))
            .collect();
        let moved = step["swing_high"]
            .as_f64()
            .and_then(|swing| tp_trailing_update(&mut slots, hit_mask, swing, point_size));
        reorder_remaining_targets(&mut slots, hit_mask, entry_price, point_size);
        match moved {
            Some((slot, price)) => {
                assert_eq!(
                    tp_recorded,
                    vec![(slot, price)],
                    "bar {bar_idx}: the target trail"
                );
                trail_target_moves += 1;
            }
            None => assert!(
                tp_recorded.is_empty(),
                "bar {bar_idx}: no target trail expected"
            ),
        }

        // 6. The forced session-end close.
        if let Some(close) = recorded.next() {
            let adjusted = adverse_tick_fill_quote(Quote { bid, ask }, 1, slip).expect("slip");
            let (pnl, price) = broker
                .close_position(&mut account, &mut position, adjusted, None)
                .expect("session");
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
            break 'bars;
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
        assert_eq!(position.size, f(&step["size_after"]), "bar {bar_idx}: size");
        if let Some(after) = step["sl_after"].as_f64() {
            assert_eq!(sl, after, "bar {bar_idx}: stop after the step");
        }
    }
    assert!(
        partial_legs >= 1,
        "a partial leg closes, legs {partial_legs}"
    );
    assert!(
        trail_target_moves >= 2,
        "the trailing target moves, moved {trail_target_moves}"
    );
    assert!(session_end, "the trade closes at the session end");
}
