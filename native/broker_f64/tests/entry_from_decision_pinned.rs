//! Wiring: the golden trade built from its decision inputs alone. The entry fills at the ask of the fill
//! bar's open quote, the stop and target come from the decision swing (`sl_tp_long`), the lots from the
//! native sizing with the approved budget. The whole trade then runs through the one-bar function
//! (`step_bar`), and every step must match the real `TradingEnv` (`tests/fixtures/parity/native/broker_f64/entry_from_decision_v1.json`).

use qrl_broker_f64::bar_exit::ProtectiveCost;
use qrl_broker_f64::entry_geometry::sl_tp_long;
use qrl_broker_f64::lifecycle::{step_bar, BarInputs, TradeConfig, TradeState};
use qrl_broker_f64::position_guards::{GuardConfig, GuardState};
use qrl_broker_f64::sl_mode::SlMode;
use qrl_broker_f64::{Account, Broker, CostModel, Position};
use qrl_environment::sizing::{compute_lots_with_execution_reserve, EntrySizing};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/entry_from_decision_v1.json");

fn num(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

#[test]
fn golden_trade_from_its_decision_inputs_matches_the_real_trading_env() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let d = &document["decision"];
    let trade = &document["trade"];
    let entry_fields = &trade["entry"];

    // The fill: the ask of the fill bar's open quote (open plus the raw spread in price units).
    let fill_open = num(&d["fill_bar_open"]);
    let spread_price = num(&d["fill_bar_raw_spread"]) * num(&d["point_size"]);
    let fill = fill_open + spread_price;
    assert_eq!(fill, num(&d["expected_entry_price"]), "the fill price");

    // The structure and the lots from the decision inputs.
    let (sl, tp) = sl_tp_long(
        fill,
        num(&d["decision_swing_low"]),
        num(&d["buffer"]),
        num(&d["rr"]),
    )
    .expect("long structure");
    assert_eq!(sl, num(&d["expected_sl"]), "the stop");
    assert_eq!(tp, num(&d["expected_tp"]), "the target");
    let lots = compute_lots_with_execution_reserve(EntrySizing {
        total_risk_budget_usd: num(&d["approved_risk_usd"]),
        entry_price: fill,
        sl_price: sl,
        contract_size: num(&d["contract_size"]),
        execution_reserve_per_lot: num(&d["execution_reserve_per_lot"]),
        min_lot: num(&d["min_lot"]),
        max_lot: num(&d["max_lot"]),
        point_value: num(&d["point_value"]),
        lot_step: num(&d["lot_step"]),
    })
    .expect("sizing");
    assert_eq!(lots, num(&d["expected_lots"]), "the lots");

    // The trade from the entry state onwards.
    let broker = Broker {
        margin_pct: 0.02,
        contract_size: num(&d["contract_size"]),
        cost: CostModel {
            commission_per_lot: num(&entry_fields["commission_per_lot"]),
            point_value: num(&entry_fields["point_value"]),
        },
    };
    let cost = ProtectiveCost {
        spread_points: num(&entry_fields["cost"]["spread_points"]),
        slippage_points: num(&entry_fields["cost"]["slippage_points"]),
        point_size: num(&entry_fields["cost"]["point_size"]),
    };
    let guard = &entry_fields["guard"];
    let config = TradeConfig {
        cost,
        broker,
        guard: GuardConfig {
            max_age_hours: num(&guard["max_age_hours"]),
            stale_bars: guard["stale_bars"].as_i64().expect("stale bars"),
            progress_atr: num(&guard["progress_atr"]),
            max_loss_usd: num(&guard["max_loss_usd"]),
            respect_planned_risk: guard["respect_planned_risk"].as_bool().expect("respect"),
            planned_risk_multiplier: num(&guard["planned_risk_mult"]),
        },
        point_size: num(&d["point_size"]),
        tick_fill_slippage_points: num(&entry_fields["tick_fill_slippage_points"]),
        sl_buffer_points: 0.0,
        tp_alpha: 0.5,
        entry_sl_ref_price: None,
        entry_last_swing_high: None,
        entry_last_swing_low: None,
        entry_ns: entry_fields["entry_ns"].as_i64(),
        entry_atr: num(&entry_fields["entry_atr"]),
        planned_risk_usd: num(&entry_fields["planned_risk_usd"]),
        sl_initial: sl,
        tp_initial_size: lots,
        initial_size: lots,
        tp_lot_fractions: Vec::new(),
        ema_runner_fraction: 0.0,
        allow_tp_mode: false,
        tp_mode_trailing: false,
    };
    let mut state = TradeState {
        account: Account {
            balance: num(&entry_fields["balance"]),
            equity: num(&entry_fields["balance"]),
            open_pnl: 0.0,
        },
        position: Position {
            direction: 1,
            size: lots,
            entry_price: fill,
            margin_used: 0.0,
            mark_price: fill,
        },
        stop: sl,
        mode: SlMode::Fixed,
        slots: [None, None, Some(tp)],
        hit_mask: 0,
        tp_price: Some(tp),
        tp_pull_done: false,
        guard: GuardState {
            mfe: 0.0,
            mae: 0.0,
            best_favorable: 0.0,
            stale_counter: 0,
            last_progress_favorable: 0.0,
        },
        entry_price: fill,
    };
    let mut steps = 0usize;
    for row in trade["steps"].as_array().expect("steps") {
        let close_field = &row["close"];
        let session_end = close_field.is_object();
        let bar_close = close_field.as_f64().unwrap_or(f64::NAN);
        let bar = BarInputs {
            time_ns: row["bar_time_ns"].as_i64().expect("bar time"),
            open: num(&row["open"]),
            high: num(&row["high"]),
            low: num(&row["low"]),
            close: bar_close,
            raw_spread: row["raw_spread"].as_f64(),
            bid: num(&row["bid"]),
            ask: num(&row["ask"]),
            swing_high: None,
            swing_low: None,
            session_end,
            next_bar: None,
        };
        let outcome = step_bar(&config, &mut state, &bar).expect("step");
        if session_end {
            let close = close_field;
            assert_eq!(outcome.closes.len(), 1, "the session end closes");
            assert_eq!(
                outcome.closes[0].price,
                num(&close["price"]),
                "session end price"
            );
            assert_eq!(outcome.closes[0].pnl, num(&close["pnl"]), "session end pnl");
            break;
        }
        assert!(outcome.closes.is_empty(), "no close before the session end");
        assert_eq!(
            state.account.equity,
            num(&row["equity_after"]),
            "equity at bar {}",
            row["bar_idx"]
        );
        assert_eq!(
            state.account.balance,
            num(&row["balance_after"]),
            "balance at bar {}",
            row["bar_idx"]
        );
        steps += 1;
    }
    assert!(steps > 50, "the open steps are compared, compared {steps}");
}
