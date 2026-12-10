//! D-8.2 in tick mode: replays the tick-book trade (`tests/fixtures/parity/native/broker_f64/tick_trade_v1.json`) bar by bar in Rust.
//! Per bar: the mark at the bar quote, the tick-mode protective exit (`resolve_tick_exit` with the
//! adverse tick quote), otherwise the close-quote guards. Compared with the real `TradingEnv`.

use qrl_broker_f64::position_guards::{
    apply_position_guards, GuardBar, GuardConfig, GuardOutcome, GuardState,
};
use qrl_broker_f64::tick_exit::{close_at_tick_exit, resolve_tick_exit, ExitKind, TickBook};
use qrl_broker_f64::{Account, Broker, CostModel, Position, Quote};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/tick_trade_v1.json");

#[test]
fn tick_mode_trade_replays_the_real_trading_env_step_by_step() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let entry = &document["entry"];
    let f = |v: &Value| v.as_f64().expect("number");
    let ticks = &document["tick_book"];
    let book = TickBook::new(
        ticks["ts_ns"]
            .as_array()
            .expect("ts")
            .iter()
            .map(|v| v.as_i64().expect("ns"))
            .collect(),
        ticks["bid"]
            .as_array()
            .expect("bid")
            .iter()
            .map(f)
            .collect(),
        ticks["ask"]
            .as_array()
            .expect("ask")
            .iter()
            .map(f)
            .collect(),
    )
    .expect("valid tick book");
    let broker = Broker {
        margin_pct: 0.02,
        contract_size: 1.0,
        cost: CostModel {
            commission_per_lot: 0.0,
            point_value: 1.0,
        },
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
    let steps = document["steps"].as_array().expect("steps");
    let mut tick_stops = 0usize;
    let mut compared = 0usize;
    for step in steps {
        let bar_idx = step["bar_idx"].as_i64().expect("bar idx");
        let bar_time = step["bar_time_ns"].as_i64().expect("bar time");
        let high = f(&step["high"]);
        let low = f(&step["low"]);
        let bid = f(&step["bid"]);
        let ask = f(&step["ask"]);
        let recorded = step["closes"].as_array().expect("closes");
        broker
            .mark_to_market(&mut account, &mut position, Quote { bid, ask })
            .expect("mark");
        if let Some(exit) =
            resolve_tick_exit(&book, bar_time, 1, entry_ns, 1, Some(sl), Some(tp)).expect("tick")
        {
            let (pnl, price) =
                close_at_tick_exit(&broker, &mut account, &mut position, &exit, slip)
                    .expect("close");
            let kind = match exit.kind {
                ExitKind::StopLoss => "stop_close",
                ExitKind::TakeProfit => "tp_close",
            };
            let close = recorded.first().expect("a recorded tick close");
            assert_eq!(
                close["type"].as_str(),
                Some(kind),
                "bar {bar_idx}: tick kind"
            );
            assert_eq!(
                close["fill_quote_source"].as_str(),
                Some("tick"),
                "bar {bar_idx}: tick source"
            );
            assert_eq!(
                close["price"].as_f64(),
                Some(price),
                "bar {bar_idx}: tick fill"
            );
            assert_eq!(close["pnl"].as_f64(), Some(pnl), "bar {bar_idx}: tick pnl");
            tick_stops += 1;
            break;
        }
        // No crossing tick in the bar: the close-quote guards.
        let outcome = apply_position_guards(
            &broker,
            &mut account,
            &mut position,
            entry_ns,
            entry_atr,
            planned_risk,
            &mut state,
            GuardBar {
                time_ns: bar_time,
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
        assert!(
            matches!(outcome, GuardOutcome::Open),
            "bar {bar_idx}: no guard close expected"
        );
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
        compared += 1;
    }
    assert_eq!(tick_stops, 1, "the trade is stopped out on a tick");
    assert!(
        compared >= 5,
        "the open steps are compared, compared {compared}"
    );
}
