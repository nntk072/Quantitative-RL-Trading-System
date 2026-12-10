//! Replays `tests/fixtures/parity/native/decisioning/protective_menus_v1.json`, generated from
//! `trading.orders.entries.place_strategy_order` by
//! `tests/integration/parity/test_native_protective_menus_fixture.py`.
//!
//! Every case must reproduce the reference's `OrderGeometry` field for field, exactly, or be
//! refused where the reference raised `ValueError`. Cells use the encoding of
//! `event_identity_v1.json`; parameters encode the non-finite floats as `"inf"`, `"-inf"` and `"nan"`.

use qrl_decisioning::event_identity::FeatureCell;
use qrl_decisioning::protective_menus::{
    place_strategy_order, AuditRow, MenuRow, OrderGeometry, OrderParams, SetupRef,
    StrategySnapshot, TargetReference, TpSelection,
};
use serde_json::{json, Value};

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/protective_menus_v1.json");
/// The stop audit of the same cases, by index (`sl_candidate_audit_v1.json`).
const AUDIT: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/sl_candidate_audit_v1.json");

fn document() -> Value {
    serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON")
}

fn float(value: &Value) -> f64 {
    match value {
        Value::Number(number) => number.as_f64().expect("finite number"),
        Value::String(text) => match text.as_str() {
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            "nan" => f64::NAN,
            other => panic!("unexpected float text {other}"),
        },
        other => panic!("unexpected float {other}"),
    }
}

fn optional_float(value: &Value) -> Option<f64> {
    (!value.is_null()).then(|| float(value))
}

fn optional_pair(value: &Value) -> Option<(f64, f64)> {
    value
        .as_array()
        .map(|pair| (float(&pair[0]), float(&pair[1])))
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("array of strings")
        .iter()
        .map(|item| item.as_str().expect("string").to_string())
        .collect()
}

fn cell(value: &Value) -> FeatureCell {
    match value {
        Value::Null => FeatureCell::Missing,
        Value::String(text) => match text.as_str() {
            "invalid" => FeatureCell::Invalid,
            "inf" => FeatureCell::Number(f64::INFINITY),
            "-inf" => FeatureCell::Number(f64::NEG_INFINITY),
            other => panic!("unexpected string cell {other}"),
        },
        Value::Number(number) => FeatureCell::Number(number.as_f64().expect("finite number")),
        other => panic!("unexpected cell {other}"),
    }
}

fn strategy(value: &Value) -> StrategySnapshot {
    let sl_candidates = value["sl_candidates"]
        .as_array()
        .expect("candidates")
        .iter()
        .map(|pair| (pair[0].as_str().expect("name").to_string(), float(&pair[1])))
        .collect();
    let sl_reference = if value["sl_reference_defined"].as_bool() == Some(true) {
        optional_float(&value["sl_reference"])
    } else {
        None
    };
    StrategySnapshot {
        sl_candidates,
        sl_reference,
        entry_reference: None,
        manipulation_filter: value["manipulation_filter"].as_str().map(str::to_string),
    }
}

fn row(value: &Value) -> MenuRow {
    let columns = value["columns"]
        .as_array()
        .expect("columns")
        .iter()
        .map(|pair| (pair[0].as_str().expect("name").to_string(), cell(&pair[1])))
        .collect();
    MenuRow::new(columns, value["decision_ns"].as_i64()).expect("no duplicate columns")
}

fn selection(value: &Value) -> TpSelection {
    if value.is_null() {
        TpSelection::Disabled
    } else if let Some(index) = value.as_i64() {
        TpSelection::Index(index)
    } else {
        TpSelection::Fraction(float(value))
    }
}

fn params(value: &Value) -> OrderParams {
    OrderParams {
        direction: value["direction"].as_i64().expect("direction"),
        entry_price: float(&value["entry_price"]),
        min_dist: float(&value["min_dist"]),
        sl_fraction: float(&value["sl_fraction"]),
        tp_fraction: float(&value["tp_fraction"]),
        exit_mode: value["exit_mode"].as_str().expect("exit mode").to_string(),
        buffer_pts: float(&value["buffer_pts"]),
        max_tp_distance: float(&value["max_tp_distance"]),
        rr_bounds: optional_pair(&value["rr_bounds"]),
        htf: strings(&value["htf"]),
        entry_timeframe_floor: value["entry_timeframe_floor"]
            .as_str()
            .expect("floor")
            .to_string(),
        standard_deviation_timeframes: (!value["standard_deviation_timeframes"].is_null())
            .then(|| strings(&value["standard_deviation_timeframes"])),
        tp_selections: value["tp_selections"].as_array().map(|items| {
            [
                selection(&items[0]),
                selection(&items[1]),
                selection(&items[2]),
            ]
        }),
        tp_z: optional_pair(&value["tp_z"]),
        allow_multi_tp: value["allow_multi_tp"].as_bool().expect("flag"),
        allow_simplex: value["allow_simplex"].as_bool().expect("flag"),
        target_front_run_pts: float(&value["target_front_run_pts"]),
        price_increment: optional_float(&value["price_increment"]),
        ema_runner_fraction: float(&value["ema_runner_fraction"]),
        trade_setup: (!value["trade_setup"].is_null()).then(|| SetupRef {
            idea: value["trade_setup"]["idea"]
                .as_str()
                .expect("idea")
                .to_string(),
            setup_timeframe: value["trade_setup"]["setup_timeframe"]
                .as_str()
                .expect("timeframe")
                .to_string(),
        }),
    }
}

fn encode_reference(reference: &TargetReference) -> Value {
    json!({
        "name": reference.name,
        "timeframe": reference.timeframe,
        "original_price": reference.original_price,
        "adjusted_price": reference.adjusted_price,
        "confirmed_at_ns": reference.confirmed_at_ns,
        "reason": reference.reason,
        "sources": reference.sources,
        "fallback_reason": reference.fallback_reason,
    })
}

fn encode(geometry: &OrderGeometry) -> Value {
    json!({
        "sl_price": geometry.sl_price,
        "tp_price": geometry.tp_price,
        "sl_ref": geometry.sl_ref,
        "tp_ref": geometry.tp_ref,
        "sl_buffer": geometry.sl_buffer,
        "planned_rr": geometry.planned_rr,
        "exit_mode": geometry.exit_mode,
        "manipulation": geometry.manipulation,
        "n_sl": geometry.n_sl,
        "n_tp": geometry.n_tp,
        "rejected": geometry.rejected,
        "reject_kind": geometry.reject_kind,
        "sl_index": geometry.sl_index,
        "tp_index": geometry.tp_index,
        "sl_menu": geometry.sl_menu.iter().map(|(name, price)| json!([name, price])).collect::<Vec<_>>(),
        "tp_menu": geometry.tp_menu.iter().map(|(name, price)| json!([name, price])).collect::<Vec<_>>(),
        "tp1_price": geometry.tp1_price,
        "tp2_price": geometry.tp2_price,
        "tp3_price": geometry.tp3_price,
        "tp1_ref": geometry.tp1_ref,
        "tp2_ref": geometry.tp2_ref,
        "tp3_ref": geometry.tp3_ref,
        "tp_lot_fractions": geometry.tp_lot_fractions,
        "tp_indices": geometry.tp_indices,
        "tp_references": geometry.tp_references.iter().map(encode_reference).collect::<Vec<_>>(),
        "ema_runner_fraction": geometry.ema_runner_fraction,
    })
}

#[test]
fn fixture_header_matches_the_contract() {
    let document = document();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_protective_menus.v1")
    );
    assert_eq!(document["cases"].as_array().map(Vec::len), Some(337));
}

#[test]
fn placement_reproduces_every_reference_case() {
    let document = document();
    let mut refused = 0usize;
    let mut geometries = 0usize;
    for case in document["cases"].as_array().expect("cases") {
        let snapshot = strategy(&case["strategy"]);
        let menu_row = row(&case["row"]);
        let order = params(&case["params"]);
        let result = place_strategy_order(&snapshot, &menu_row, &order);
        let expected = &case["expected"];
        if expected.get("refused").is_some() {
            assert!(result.is_err(), "case should be refused: {case}");
            refused += 1;
            continue;
        }
        let geometry =
            result.unwrap_or_else(|error| panic!("finite case refused: {error}; {case}"));
        assert_eq!(encode(&geometry), expected["geometry"], "case {case}");
        geometries += 1;
    }
    assert!(refused >= 8);
    assert!(geometries > 300);
}

/// A finite float as a JSON number, and NaN and the infinities as the fixture's text.
fn number(value: f64) -> Value {
    if value.is_nan() {
        json!("nan")
    } else if value.is_infinite() {
        json!(if value > 0.0 { "inf" } else { "-inf" })
    } else {
        json!(value)
    }
}

/// One audit row as the reference's dict: a key is present only where the reference sets it.
fn encode_audit_row(row: &AuditRow) -> Value {
    let mut out = serde_json::Map::new();
    out.insert("name".to_string(), json!(row.name));
    out.insert("reference_price".to_string(), number(row.reference_price));
    out.insert("stop_price".to_string(), number(row.stop_price));
    out.insert("distance".to_string(), number(row.distance));
    out.insert("status".to_string(), json!(row.status));
    out.insert("reason".to_string(), json!(row.reason));
    if let Some(schema) = &row.schema {
        out.insert("timeframe".to_string(), json!(schema.timeframe));
        out.insert(
            "pivot_time_ms".to_string(),
            schema.pivot_time_ms.map_or(Value::Null, number),
        );
        out.insert(
            "confirmed_at_ms".to_string(),
            schema.confirmed_at_ms.map_or(Value::Null, number),
        );
        out.insert(
            "age_bars".to_string(),
            schema.age_bars.map_or(Value::Null, number),
        );
    }
    if let Some(timeframes) = &row.timeframes {
        out.insert("timeframes".to_string(), json!(timeframes));
    }
    if let Some(floor) = &row.timeframe_floor {
        out.insert("timeframe_floor".to_string(), json!(floor));
    }
    if let Some(selected) = row.selected {
        out.insert("selected".to_string(), json!(selected));
    }
    if !row.provenance.is_empty() {
        let items: Vec<Value> = row
            .provenance
            .iter()
            .map(|meta| {
                json!({
                    "timeframe": meta.timeframe,
                    "pivot_time_ms": number(meta.pivot_time_ms),
                    "confirmed_at_ms": number(meta.confirmed_at_ms),
                    "age_bars": number(meta.age_bars),
                })
            })
            .collect();
        out.insert("provenance".to_string(), Value::Array(items));
    }
    Value::Object(out)
}

#[test]
fn the_stop_audit_reproduces_every_reference_case() {
    let document = document();
    let audit: Value = serde_json::from_str(AUDIT).expect("the audit fixture is valid JSON");
    assert_eq!(
        audit["schema_version"].as_str(),
        Some("native_sl_candidate_audit.v1")
    );
    let cases = document["cases"].as_array().expect("cases");
    let audited = audit["cases"].as_array().expect("audit cases");
    assert_eq!(audited.len(), cases.len());
    let mut rows = 0usize;
    for (position, (case, expected)) in cases.iter().zip(audited).enumerate() {
        assert_eq!(expected["index"].as_u64(), Some(position as u64));
        let snapshot = strategy(&case["strategy"]);
        let menu_row = row(&case["row"]);
        let order = params(&case["params"]);
        let result = place_strategy_order(&snapshot, &menu_row, &order);
        if expected["refused"].as_bool() == Some(true) {
            assert!(result.is_err(), "case {position} should be refused");
            continue;
        }
        let geometry = result.unwrap_or_else(|error| panic!("case {position} refused: {error}"));
        let found: Vec<Value> = geometry
            .sl_candidate_audit
            .iter()
            .map(encode_audit_row)
            .collect();
        rows += found.len();
        assert_eq!(
            Value::Array(found),
            expected["audit"],
            "audit of case {position}"
        );
    }
    assert_eq!(rows, 2919);
}
