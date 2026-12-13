//! Replays `tests/fixtures/parity/native/decisioning/env_candidate_snapshot_v1.json` (the recorded `TradingEnv` observation) against the
//! Rust tick-book lookup and assembly loop, with the recorded inputs of `tests/fixtures/parity/native/decisioning/env_candidate_inputs_v1.json`.
//!
//! For each recorded step the test checks, exactly: the tick-book quotes of the decision bar, the bar
//! fallback quote, the reference quote, the candidate identifiers, the feature vectors (float32 values,
//! compared as the float32 they were stored as), and the eligibility mask. The inputs fixture is recorded
//! from the same env as the snapshot; the snapshot itself is not changed.
//!
//! Encoding: a JSON number is a float; "nan", "inf" and "-inf" are the non-finite values; null is None.

use qrl_decisioning::candidate_observation::{
    assemble_observation, bar_quote, reference_quote, CandidateRecord, Constants,
    ObservationInputs, TickBook,
};
use serde_json::Value;

const SNAPSHOT: &str = include_str!(
    "../../../tests/fixtures/parity/native/decisioning/env_candidate_snapshot_v1.json"
);
const INPUTS: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/env_candidate_inputs_v1.json");

fn float(value: &Value) -> f64 {
    match value {
        Value::Number(number) => number.as_f64().expect("finite number"),
        Value::String(text) => match text.as_str() {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            other => panic!("unexpected float text {other}"),
        },
        other => panic!("unexpected float {other}"),
    }
}

fn optional_float(value: &Value) -> Option<f64> {
    (!value.is_null()).then(|| float(value))
}

fn pair(value: &Value) -> Option<(f64, f64)> {
    value
        .as_array()
        .map(|items| (float(&items[0]), float(&items[1])))
}

fn bounds(value: &Value) -> Option<[f64; 4]> {
    value.as_array().map(|items| {
        [
            float(&items[0]),
            float(&items[1]),
            float(&items[2]),
            float(&items[3]),
        ]
    })
}

fn constants(value: &Value) -> Constants {
    Constants {
        point_size: float(&value["point_size"]),
        default_spread_points: float(&value["spread_points"]),
        commission_per_lot: float(&value["commission_per_lot"]),
        point_value: float(&value["point_value"]),
        contract_size: float(&value["contract_size"]),
        tick_fill_slippage_points: float(&value["tick_fill_slippage_points"]),
        limit_order_max_ttl_bars: value["limit_order_max_ttl_bars"].as_i64().expect("ttl"),
        limit_order_max_offset_atr: float(&value["limit_order_max_offset_atr"]),
    }
}

fn candidate(value: &Value) -> CandidateRecord {
    CandidateRecord {
        candidate_id: value["candidate_id"].as_u64().expect("id") as usize,
        direction: value["direction"].as_i64().expect("direction"),
        zone: pair(&value["zone"]),
        age_fraction: optional_float(&value["age_fraction"]),
        raw_quality: optional_float(&value["raw_quality"]),
        distances: value["distances"]
            .as_array()
            .expect("distances")
            .iter()
            .map(|entry| {
                assert_ne!(
                    entry["bounds"].as_str(),
                    Some("refused"),
                    "the reference raised; no refusal is recorded in the fixture"
                );
                let bounds = if entry["bounds"].as_str() == Some("refused") {
                    None
                } else {
                    bounds(&entry["bounds"])
                };
                (float(&entry["entry_price"]), bounds)
            })
            .collect(),
    }
}

fn inputs_for(step: &Value, constants_value: &Value, constants: &Constants) -> ObservationInputs {
    let setup_ids = constants_value["setup_ids"].as_array().map(|ids| {
        ids.iter()
            .map(|id| id.as_u64().expect("id") as usize)
            .collect()
    });
    ObservationInputs {
        enabled: constants_value["candidate_geometry_actions"]
            .as_bool()
            .expect("candidate_geometry_actions"),
        in_range: step["in_range"].as_bool().expect("in_range"),
        setup_ids,
        bar_time_ns: step["bar_time_ns"].as_i64().expect("bar time"),
        tick_bar_minutes: constants_value["tick_bar_minutes"]
            .as_i64()
            .expect("bar minutes"),
        tick_execution_required: constants_value["tick_execution_required"]
            .as_bool()
            .expect("tick requirement"),
        bar_close: float(&step["bar_close"]),
        bar_spread_points: optional_float(&step["bar_spread_points"]),
        atr: optional_float(&step["atr"]),
        session: step["session_clock"].as_object().map(|clock| {
            (
                clock["bars_remaining"].as_i64().expect("bars remaining"),
                float(&clock["fraction"]),
            )
        }),
        trade_setup_mask: step["trade_setup_mask"]
            .as_array()
            .expect("mask")
            .iter()
            .map(float)
            .collect(),
        candidates: step["candidates"]
            .as_array()
            .expect("candidates")
            .iter()
            .map(candidate)
            .collect(),
        constants: constants.clone(),
    }
}

fn book(value: &Value) -> TickBook {
    let ts: Vec<i64> = value["ts_ns"]
        .as_array()
        .expect("ts")
        .iter()
        .map(|item| item.as_i64().expect("ts"))
        .collect();
    let bid: Vec<f64> = value["bid"]
        .as_array()
        .expect("bid")
        .iter()
        .map(float)
        .collect();
    let ask: Vec<f64> = value["ask"]
        .as_array()
        .expect("ask")
        .iter()
        .map(float)
        .collect();
    TickBook::new(ts, bid, ask).expect("the recorded tick book is well formed")
}

#[test]
fn fixtures_have_the_recorded_shape() {
    let snapshot: Value = serde_json::from_str(SNAPSHOT).expect("snapshot is JSON");
    let inputs: Value = serde_json::from_str(INPUTS).expect("inputs are JSON");
    assert_eq!(
        snapshot["schema_version"].as_str(),
        Some("native_env_candidate_snapshot.v1")
    );
    assert_eq!(
        inputs["schema_version"].as_str(),
        Some("native_env_candidate_inputs.v1")
    );
    assert_eq!(
        snapshot["snapshots"].as_array().map(Vec::len),
        inputs["steps"].as_array().map(Vec::len)
    );
}

#[test]
fn every_recorded_step_reproduces_the_tick_book_and_the_observation() {
    let snapshot: Value = serde_json::from_str(SNAPSHOT).expect("snapshot is JSON");
    let inputs: Value = serde_json::from_str(INPUTS).expect("inputs are JSON");
    let constants_value = &inputs["constants"];
    let constants = constants(constants_value);
    let tick_book = book(&inputs["tick_book"]);
    let mut live_slots = 0usize;
    let mut steps = 0usize;
    for (recorded, step) in snapshot["snapshots"]
        .as_array()
        .expect("snapshots")
        .iter()
        .zip(inputs["steps"].as_array().expect("steps"))
    {
        steps += 1;
        assert_eq!(recorded["step_index"], step["step_index"], "step order");
        let bar_time = recorded["bar_time_ns"].as_i64().expect("bar time");
        let minutes = constants_value["tick_bar_minutes"]
            .as_i64()
            .expect("minutes");

        let quotes = tick_book.bar_quotes(bar_time, minutes);
        let expected_quotes = recorded["tick_quotes"].as_array().expect("tick quotes");
        assert_eq!(quotes.len(), expected_quotes.len(), "tick quote count");
        for ((ts, bid, ask), want) in quotes.iter().zip(expected_quotes) {
            assert_eq!(*ts, want[0].as_i64().expect("tick ts"));
            assert_eq!(*bid, float(&want[1]));
            assert_eq!(*ask, float(&want[2]));
        }

        let fallback = bar_quote(
            float(&step["bar_close"]),
            optional_float(&step["bar_spread_points"]),
            constants.point_size,
            constants.default_spread_points,
        );
        assert_eq!(
            Some(fallback),
            pair(&recorded["bar_quote_fallback"]),
            "bar fallback quote"
        );

        let reference = reference_quote(
            Some(&tick_book),
            bar_time,
            minutes,
            constants_value["tick_execution_required"]
                .as_bool()
                .expect("tick requirement"),
            fallback,
        );
        assert_eq!(
            reference,
            pair(&recorded["reference_quote"]),
            "reference quote"
        );

        let observation_inputs = inputs_for(step, constants_value, &constants);
        let observation = assemble_observation(Some(&tick_book), &observation_inputs)
            .expect("the recorded inputs are valid");
        assert_eq!(observation.reference_quote, reference, "observation quote");

        let ids: Vec<i64> = observation.frame.candidate_ids().to_vec();
        let expected_ids: Vec<i64> = recorded["candidate_ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|id| id.as_i64().expect("id"))
            .collect();
        assert_eq!(ids, expected_ids, "candidate ids of step {}", steps);

        let mask = observation.frame.mask();
        let expected_mask: Vec<bool> = recorded["candidate_mask"]
            .as_array()
            .expect("mask")
            .iter()
            .map(|value| value.as_bool().expect("bool"))
            .collect();
        assert_eq!(mask.to_vec(), expected_mask, "mask of step {}", steps);

        for (slot, row) in observation.frame.features().iter().enumerate() {
            let want = recorded["candidate_features"][slot]
                .as_array()
                .expect("row");
            for (column, value) in row.iter().enumerate() {
                assert_eq!(
                    f64::from(*value),
                    float(&want[column]),
                    "feature {column} of slot {slot} at step {}",
                    steps
                );
            }
        }
        live_slots += mask.iter().filter(|admitted| **admitted).count() - 1;
    }
    assert_eq!(steps, 20);
    assert!(
        live_slots >= 6,
        "the recorded steps must exercise admitted candidate slots, got {live_slots}"
    );
}
