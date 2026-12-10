//! Runs every recorded whole trade through the one-bar sequencing function (`lifecycle::step_bar`):
//! the eight trailing-target tapes (`trailing_tp_tapes_v1.json`, with the full comparison) and the
//! twenty random and volatile tapes (`random_tape_trades_v1.json`, closes, equity and balance). The
//! per-bar order lives only in `step_bar`; these tests check it against the real `TradingEnv`.

use qrl_broker_f64::bar_exit::ProtectiveCost;
use qrl_broker_f64::lifecycle::{step_bar, BarInputs, TradeConfig, TradeState};
use qrl_broker_f64::position_guards::GuardConfig;
use qrl_broker_f64::position_guards::GuardState as GuardStateAlias;
use qrl_broker_f64::sl_mode::SlMode;
use qrl_broker_f64::{Account, Broker, CostModel};
use serde_json::Value;

const TRAILING: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/trailing_tp_tapes_v1.json");
const RANDOM: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/random_tape_trades_v1.json");

fn num(value: &Value) -> f64 {
    value.as_f64().expect("number")
}

fn opt(value: &Value) -> Option<f64> {
    value.as_f64()
}

fn config_of(
    entry: &Value,
    tp_slots: [Option<f64>; 3],
    allow_tp_mode: bool,
) -> (TradeConfig, TradeState) {
    let f = num;
    let guard = &entry["guard"];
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
    let size = f(&entry["size"]);
    let config = TradeConfig {
        cost,
        broker,
        guard: GuardConfig {
            max_age_hours: f(&guard["max_age_hours"]),
            stale_bars: guard["stale_bars"].as_i64().expect("stale bars"),
            progress_atr: f(&guard["progress_atr"]),
            max_loss_usd: f(&guard["max_loss_usd"]),
            respect_planned_risk: guard["respect_planned_risk"].as_bool().expect("respect"),
            planned_risk_multiplier: f(&guard["planned_risk_mult"]),
        },
        point_size: opt(&entry["point_size"]).unwrap_or(0.01),
        tick_fill_slippage_points: f(&entry["tick_fill_slippage_points"]),
        sl_buffer_points: opt(&entry["sl_buffer_pts"]).unwrap_or(0.0),
        tp_alpha: opt(&entry["tp_alpha"]).unwrap_or(0.5),
        entry_sl_ref_price: opt(&entry["entry_sl_ref_price"]),
        entry_last_swing_high: opt(&entry["entry_last_swing_high"]),
        entry_last_swing_low: opt(&entry["entry_last_swing_low"]),
        entry_ns: entry["entry_ns"].as_i64(),
        entry_atr: f(&entry["entry_atr"]),
        planned_risk_usd: f(&entry["planned_risk_usd"]),
        sl_initial: f(&entry["sl_initial"]),
        tp_initial_size: size,
        initial_size: size,
        tp_lot_fractions: Vec::new(),
        ema_runner_fraction: 0.0,
        allow_tp_mode,
        tp_mode_trailing: allow_tp_mode,
    };
    let entry_price = f(&entry["entry_price"]);
    let state = TradeState {
        account: Account {
            balance: f(&entry["balance"]),
            equity: f(&entry["balance"]),
            open_pnl: 0.0,
        },
        position: qrl_broker_f64::Position {
            direction: 1,
            size,
            entry_price,
            margin_used: 0.0,
            mark_price: entry_price,
        },
        stop: f(&entry["sl"]),
        mode: SlMode::Fixed,
        slots: tp_slots,
        hit_mask: 0,
        tp_price: tp_slots.iter().flatten().next().copied(),
        tp_pull_done: false,
        guard: GuardStateAlias {
            mfe: f(&entry["mfe"]),
            mae: f(&entry["mae"]),
            best_favorable: f(&entry["best"]),
            stale_counter: entry["stale"].as_i64().expect("stale"),
            last_progress_favorable: f(&entry["last_progress"]),
        },
        entry_price,
    };
    (config, state)
}

fn bar_of(row: &Value) -> BarInputs {
    let session_end = row["closes"].as_array().is_some_and(|closes| {
        closes
            .iter()
            .any(|c| c["type"].as_str() == Some("eod_close"))
    });
    BarInputs {
        time_ns: row["bar_time_ns"].as_i64().expect("bar time"),
        open: num(&row["open"]),
        high: num(&row["high"]),
        low: num(&row["low"]),
        close: num(&row["close"]),
        raw_spread: opt(&row["raw_spread"]),
        bid: num(&row["bid"]),
        ask: num(&row["ask"]),
        swing_high: opt(&row["swing_high"]),
        swing_low: opt(&row["swing_low"]),
        session_end,
        next_bar: None,
    }
}

/// Checks the closes of one bar against the recorded closes, in order.
fn assert_closes(seed: i64, bar: i64, got: &[qrl_broker_f64::lifecycle::Close], want: &[Value]) {
    assert_eq!(
        got.len(),
        want.len(),
        "seed {seed} bar {bar}: number of closes"
    );
    for (g, w) in got.iter().zip(want) {
        assert_eq!(
            g.kind,
            w["type"].as_str().expect("type"),
            "seed {seed} bar {bar}: close kind"
        );
        assert_eq!(
            g.reason,
            w["reason"].as_str().expect("reason"),
            "seed {seed} bar {bar}: close reason"
        );
        assert_eq!(
            g.price,
            num(&w["price"]),
            "seed {seed} bar {bar}: close price"
        );
        assert_eq!(g.pnl, num(&w["pnl"]), "seed {seed} bar {bar}: close pnl");
    }
}

#[test]
fn trailing_tapes_match_the_environment_through_the_one_bar_function() {
    let document: Value = serde_json::from_str(TRAILING).expect("fixture");
    let trades = document["trades"].as_array().expect("trades");
    let mut bars = 0usize;
    for trade in trades {
        let entry = &trade["entry"];
        let seed = entry["seed"].as_i64().expect("seed");
        let tp3 = num(&entry["tp3"]);
        let (config, mut state) = config_of(entry, [None, None, Some(tp3)], true);
        for row in trade["steps"].as_array().expect("steps") {
            let bar = bar_of(row);
            let bar_idx = row["bar_idx"].as_i64().expect("bar");
            let outcome = step_bar(&config, &mut state, &bar).expect("step");
            assert_closes(
                seed,
                bar_idx,
                &outcome.closes,
                row["closes"].as_array().expect("closes"),
            );
            let want_stops: Vec<f64> = row["sl_updates"]
                .as_array()
                .expect("sl updates")
                .iter()
                .filter(|u| u["reason"].as_str() == Some("confirmed_swing"))
                .map(|u| num(&u["price"]))
                .collect();
            assert_eq!(
                outcome.stop_moves, want_stops,
                "seed {seed} bar {bar_idx}: stop moves"
            );
            let want_targets: Vec<(usize, f64, &str)> = row["tp_updates"]
                .as_array()
                .expect("tp updates")
                .iter()
                .map(|u| {
                    (
                        u["slot"].as_u64().expect("slot") as usize,
                        num(&u["price"]),
                        u["reason"].as_str().expect("reason"),
                    )
                })
                .collect();
            assert_eq!(
                outcome.target_moves, want_targets,
                "seed {seed} bar {bar_idx}: target moves"
            );
            assert_eq!(
                state.account.equity,
                num(&row["equity_after"]),
                "seed {seed} bar {bar_idx}: equity"
            );
            assert_eq!(
                state.account.balance,
                num(&row["balance_after"]),
                "seed {seed} bar {bar_idx}: balance"
            );
            if let Some(after) = opt(&row["sl_after"]) {
                assert_eq!(state.stop, after, "seed {seed} bar {bar_idx}: stop after");
            }
            assert_eq!(
                row["sl_mode_after"]
                    .as_str()
                    .map(|_| qrl_broker_f64::lifecycle::sl_mode_name(state.mode)),
                row["sl_mode_after"].as_str(),
                "seed {seed} bar {bar_idx}: mode"
            );
            if let Some(after) = opt(&row["tp_price_after"]) {
                assert_eq!(
                    state.tp_price,
                    Some(after),
                    "seed {seed} bar {bar_idx}: target field"
                );
            }
            bars += 1;
            if !outcome.closes.is_empty() {
                break;
            }
        }
    }
    assert!(
        bars > 60,
        "the bars across the trailing tapes are compared, compared {bars}"
    );
}

#[test]
fn random_tapes_match_the_environment_closes_and_equity_through_the_one_bar_function() {
    let document: Value = serde_json::from_str(RANDOM).expect("fixture");
    let mut trades: Vec<&Value> = document["trades"]
        .as_array()
        .expect("trades")
        .iter()
        .collect();
    trades.extend(
        document["volatile_trades"]
            .as_array()
            .expect("volatile")
            .iter(),
    );
    assert_eq!(trades.len(), 20);
    let mut bars = 0usize;
    for trade in trades {
        let entry = &trade["entry"];
        let seed = entry["seed"].as_i64().expect("seed");
        let (config, mut state) = config_of(entry, [None, None, Some(num(&entry["tp"]))], false);
        for row in trade["steps"].as_array().expect("steps") {
            let bar = bar_of(row);
            let bar_idx = row["bar_idx"].as_i64().expect("bar");
            let outcome = step_bar(&config, &mut state, &bar).expect("step");
            assert_closes(
                seed,
                bar_idx,
                &outcome.closes,
                row["closes"].as_array().expect("closes"),
            );
            if outcome.closes.is_empty() {
                assert_eq!(
                    state.account.equity,
                    num(&row["equity_after"]),
                    "seed {seed} bar {bar_idx}: equity"
                );
                assert_eq!(
                    state.account.balance,
                    num(&row["balance_after"]),
                    "seed {seed} bar {bar_idx}: balance"
                );
            }
            bars += 1;
            if !outcome.closes.is_empty() {
                break;
            }
        }
    }
    assert!(
        bars > 300,
        "the bars across the random tapes are compared, compared {bars}"
    );
}

const MULTI: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/multi_tp_trade_v1.json");

#[test]
fn multi_level_trade_matches_the_environment_through_the_one_bar_function() {
    let document: Value = serde_json::from_str(MULTI).expect("fixture");
    let entry = &document["entry"];
    let seed = 0i64;
    let slots: [Option<f64>; 3] = [0, 1, 2].map(|i| entry["tp_slots"][i].as_f64());
    let (mut config, mut state) = config_of(entry, slots, true);
    config.initial_size = num(&entry["initial_size"]);
    config.tp_initial_size = num(&entry["tp_initial_size"]);
    config.tp_lot_fractions = entry["tp_lot_fractions"]
        .as_array()
        .expect("fractions")
        .iter()
        .map(num)
        .collect();
    config.ema_runner_fraction = num(&entry["ema_runner_fraction"]);
    state.mode = SlMode::Trailing;
    state.hit_mask = entry["tp_hit_mask"].as_u64().expect("mask") as u8;
    let mut bars = 0usize;
    for row in document["steps"].as_array().expect("steps") {
        let bar = bar_of(row);
        let bar_idx = row["bar_idx"].as_i64().expect("bar");
        let outcome = step_bar(&config, &mut state, &bar).expect("step");
        assert_closes(
            seed,
            bar_idx,
            &outcome.closes,
            row["closes"].as_array().expect("closes"),
        );
        let want_stops: Vec<f64> = row["sl_updates"]
            .as_array()
            .expect("sl updates")
            .iter()
            .filter(|u| u["reason"].as_str() == Some("confirmed_swing"))
            .map(|u| num(&u["price"]))
            .collect();
        assert_eq!(outcome.stop_moves, want_stops, "bar {bar_idx}: stop moves");
        let want_targets: Vec<(usize, f64, &str)> = row["tp_updates"]
            .as_array()
            .expect("tp updates")
            .iter()
            .map(|u| {
                (
                    u["slot"].as_u64().expect("slot") as usize,
                    num(&u["price"]),
                    u["reason"].as_str().expect("reason"),
                )
            })
            .collect();
        assert_eq!(
            outcome.target_moves, want_targets,
            "bar {bar_idx}: target moves"
        );
        assert_eq!(
            state.account.equity,
            num(&row["equity_after"]),
            "bar {bar_idx}: equity"
        );
        assert_eq!(
            state.account.balance,
            num(&row["balance_after"]),
            "bar {bar_idx}: balance"
        );
        if let Some(after) = opt(&row["sl_after"]) {
            assert_eq!(state.stop, after, "bar {bar_idx}: stop after");
        }
        for (slot, want) in row["slots_after"]
            .as_array()
            .map(|a| a.to_vec())
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            assert_eq!(
                state.slots[slot],
                opt(want),
                "bar {bar_idx}: slot {} after",
                slot + 1
            );
        }
        bars += 1;
        if !outcome.closes.is_empty() && state.position.size <= 0.0 {
            break;
        }
    }
    assert!(
        bars >= 50,
        "the multi-level bars are compared, compared {bars}"
    );
}
