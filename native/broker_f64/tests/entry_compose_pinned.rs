//! Composed entry against the real `TradingEnv` (`tests/fixtures/parity/native/broker_f64/entry_compose_v1.json`): the structural stop
//! and target (`entry_geometry::sl_tp_long`), the lot size (`qrl_environment::sizing`, the native
//! formula) from the environment's approved risk budget, and the planned risk. Refused entries have no
//! approved budget and size to zero lots.

use qrl_broker_f64::entry_geometry::sl_tp_long;
use qrl_environment::sizing::{
    compute_lots_with_execution_reserve, stop_loss_risk_usd, EntrySizing,
};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/entry_compose_v1.json");

#[test]
fn composed_entry_reproduces_the_real_trading_env_stop_target_and_lots() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let entries = document["entries"].as_array().expect("entries");
    let accepted = entries
        .iter()
        .find(|e| e["refused"] == Value::Bool(false))
        .expect("an accepted entry");
    let contract = accepted["contract_size"].as_f64().expect("contract");
    let reserve = accepted["execution_reserve_per_lot"]
        .as_f64()
        .expect("reserve");
    let min_lot = accepted["min_lot"].as_f64().expect("min");
    let max_lot = accepted["max_lot"].as_f64().expect("max");
    let point = accepted["point_value"].as_f64().expect("point");
    let step = accepted["lot_step"].as_f64().expect("step");
    let mut accepted_count = 0usize;
    let mut refused_count = 0usize;
    for entry in entries {
        let approved = entry["approved_risk_usd"].as_f64().expect("approved");
        if entry["refused"] == Value::Bool(true) {
            let lots = compute_lots_with_execution_reserve(EntrySizing {
                total_risk_budget_usd: approved,
                entry_price: 20001.0,
                sl_price: 19984.0,
                contract_size: contract,
                execution_reserve_per_lot: reserve,
                min_lot,
                max_lot,
                point_value: point,
                lot_step: step,
            })
            .expect("valid sizing");
            assert_eq!(lots, 0.0, "a refused entry sizes to zero lots");
            refused_count += 1;
            continue;
        }
        let entry_price = entry["entry_price"].as_f64().expect("entry");
        let swing = entry["decision_swing_low"].as_f64().expect("swing");
        let buffer = entry["buffer"].as_f64().expect("buffer");
        let rr = entry["rr"].as_f64().expect("rr");
        let (sl, tp) = sl_tp_long(entry_price, swing, buffer, rr).expect("accepted structure");
        assert_eq!(sl, entry["sl"].as_f64().expect("sl"), "stop");
        assert_eq!(tp, entry["tp"].as_f64().expect("tp"), "target");
        let lots = compute_lots_with_execution_reserve(EntrySizing {
            total_risk_budget_usd: approved,
            entry_price,
            sl_price: sl,
            contract_size: contract,
            execution_reserve_per_lot: reserve,
            min_lot,
            max_lot,
            point_value: point,
            lot_step: step,
        })
        .expect("valid sizing");
        assert_eq!(
            lots,
            entry["lots"].as_f64().expect("lots"),
            "lots for equity {}",
            entry["equity"]
        );
        let planned = stop_loss_risk_usd(entry_price - sl, lots, contract, point);
        assert_eq!(
            planned,
            entry["planned_risk_usd"].as_f64().expect("planned"),
            "planned risk"
        );
        accepted_count += 1;
    }
    assert!(
        accepted_count >= 6 && refused_count >= 1,
        "accepted {accepted_count}, refused {refused_count}"
    );
}
