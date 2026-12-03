//! Replays the entry-lifecycle and input-resolution tapes recorded from the Python reference.
//!
//! The lifecycle tapes replay every operation of `simulation/entry_state.py` and compare the
//! returned value, the refusal kind and the full state snapshot after each step. The input tapes
//! pin the pure resolution steps of the candidate-geometry slot against the Python helpers.

mod common;

use common::{array, f64_vec, fixture, flag, names, number, scalar, text};
use qrl_decisioning::candidate_geometry::distance_bounds;
use qrl_decisioning::input_resolution::{
    age_fraction_from_sources, limit_price_from_atr_offset, reference_quote, resolve_atr,
    select_zone, standard_deviation_zone, ZoneRecord,
};
use qrl_decisioning::{DecisioningError, EntryCandidate, EntryEvidence, EntryStateMachine};
use serde_json::Value;

fn levels(value: &Value) -> Vec<(String, f64)> {
    array(value)
        .iter()
        .map(|pair| (text(&pair[0]).to_owned(), scalar(&pair[1])))
        .collect()
}

fn optional_scalar(value: &Value) -> Option<f64> {
    if value.is_null() {
        None
    } else {
        Some(scalar(value))
    }
}

fn evidence_of(value: &Value) -> EntryEvidence {
    EntryEvidence {
        bar: value["bar"].as_i64().expect("bar is an integer"),
        evidence_detected: flag(value, "evidence_detected"),
        invalidated: flag(value, "invalidated"),
        arm_condition: flag(value, "arm_condition"),
        retest_confirmed: flag(value, "retest_confirmed"),
        direction: value["direction"]
            .as_i64()
            .expect("direction is an integer"),
        setup_types: names(&value["setup_types"]),
        setup_levels: levels(&value["setup_levels"]),
    }
}

fn assert_candidate(actual: Option<&EntryCandidate>, expected: &Value, context: &str) {
    match actual {
        None => assert!(expected.is_null(), "{context}: candidate absent"),
        Some(candidate) => {
            assert!(!expected.is_null(), "{context}: candidate present");
            assert_eq!(
                candidate.direction(),
                expected["direction"].as_i64().expect("direction"),
                "{context}: direction"
            );
            assert_eq!(
                candidate.origin_bar(),
                expected["origin_bar"].as_i64().expect("origin"),
                "{context}: origin bar"
            );
            assert_eq!(
                candidate.setup_types().to_vec(),
                names(&expected["setup_types"]),
                "{context}: setup types"
            );
            assert_eq!(
                candidate.setup_levels().to_vec(),
                levels(&expected["setup_levels"]),
                "{context}: setup levels"
            );
        }
    }
}

fn assert_snapshot(fsm: &EntryStateMachine, expected: &Value, context: &str) {
    assert_eq!(
        fsm.state().as_str(),
        text(&expected["state"]),
        "{context}: state"
    );
    assert_candidate(fsm.candidate(), &expected["candidate"], context);
    let visits: Vec<u64> = fsm.visits().to_vec();
    let expected_visits: Vec<u64> = array(&expected["visits"])
        .iter()
        .map(|value| number(value) as u64)
        .collect();
    assert_eq!(visits, expected_visits, "{context}: visits");
    let counters = fsm.counters();
    let actual = [
        counters.candidate_created,
        counters.candidate_expired,
        counters.candidate_invalidated,
        counters.trigger_requested,
        counters.trigger_refused,
        counters.entered,
        counters.closed,
        counters.armed_bars,
    ];
    let expected_counters: Vec<u64> = array(&expected["counters"])
        .iter()
        .map(|value| number(value) as u64)
        .collect();
    assert_eq!(actual.to_vec(), expected_counters, "{context}: counters");
}

#[test]
fn entry_lifecycle_tapes_replay_every_transition_and_refusal() {
    let fixture = fixture();
    let lifecycle = &fixture["entry_state"];
    assert_eq!(
        names(&lifecycle["counter_names"]).len(),
        8,
        "eight lifecycle counters"
    );
    let mut refusals_seen = 0_usize;
    for (index, tape) in array(&lifecycle["tapes"]).iter().enumerate() {
        let config = &tape["config"];
        let max_age = config["candidate_max_age_bars"].as_i64().expect("max age");
        let retest = flag(config, "arm_requires_retest");
        let mut fsm = EntryStateMachine::new(max_age, retest).expect("recorded config is valid");
        for (step_index, step) in array(&tape["steps"]).iter().enumerate() {
            let context = format!("tape {index} step {step_index} ({})", text(&step["op"]));
            let result = &step["result"];
            let expected_error = result["error"].as_str();
            let outcome: Result<Option<String>, DecisioningError> = match text(&step["op"]) {
                "observe" => fsm
                    .observe(&evidence_of(&step["evidence"]))
                    .map(|state| Some(state.as_str().to_owned())),
                "request_trigger" => {
                    let triggered = fsm.request_trigger();
                    assert_candidate(triggered.as_ref(), &result["value"], &context);
                    Ok(None)
                }
                "reset" => {
                    fsm.reset();
                    Ok(None)
                }
                "mark_entered" => fsm.mark_entered().map(|()| None),
                "mark_external_entry" => fsm.mark_external_entry().map(|()| None),
                "mark_position_opened" => fsm.mark_position_opened().map(|()| None),
                "mark_closed" => fsm.mark_closed().map(|()| None),
                "invalidate" => {
                    fsm.invalidate();
                    Ok(None)
                }
                other => panic!("unknown lifecycle operation {other}"),
            };
            let observed_error = match &outcome {
                Ok(_) => None,
                Err(DecisioningError::EvidenceOutOfOrder) => Some("evidence_out_of_order"),
                Err(DecisioningError::InvalidTransition(_)) => Some("invalid_transition"),
                Err(other) => panic!("{context}: unexpected refusal {other}"),
            };
            assert_eq!(observed_error, expected_error, "{context}: refusal kind");
            if let Ok(Some(state)) = &outcome {
                assert_eq!(
                    state,
                    &text(&result["value"]).to_owned(),
                    "{context}: value"
                );
            }
            if observed_error.is_some() {
                refusals_seen += 1;
            }
            assert_snapshot(&fsm, &step["after"], &context);
        }
    }
    assert!(refusals_seen > 0, "the tapes exercise refusals");
}

#[test]
fn entry_lifecycle_constructor_refusals_match_the_reference() {
    let fixture = fixture();
    for case in array(&fixture["entry_state"]["refusals"]) {
        let refused = match text(&case["case"]) {
            "negative_max_age" => EntryStateMachine::new(-1, false).is_err(),
            "candidate_direction_0" => EntryCandidate::new(0, Vec::new(), 0, &[]).is_err(),
            "candidate_direction_2" => EntryCandidate::new(2, Vec::new(), 0, &[]).is_err(),
            other => panic!("unknown refusal case {other}"),
        };
        assert!(refused, "{} is refused", text(&case["case"]));
        assert!(flag(case, "refused"));
    }
}

#[test]
fn atr_resolution_matches_the_reference_rows() {
    let fixture = fixture();
    for case in array(&fixture["input_resolution"]["atr"]) {
        let row = &case["row"];
        let atr_5 = row.get("atr_5").map(scalar);
        let atr = row.get("atr").map(scalar);
        assert_eq!(
            resolve_atr(atr_5, atr),
            optional_scalar(&case["expected"]),
            "{case}"
        );
    }
}

#[test]
fn reference_quote_selection_matches_the_reference() {
    let fixture = fixture();
    for case in array(&fixture["input_resolution"]["reference_quote"]) {
        let pair = |value: &Value| -> (f64, f64) {
            let values: Vec<f64> = array(value).iter().map(scalar).collect();
            (values[0], values[1])
        };
        let last = (!case["last_quote"].is_null()).then(|| pair(&case["last_quote"]));
        let actual = reference_quote(
            flag(case, "tickbook_present"),
            last,
            flag(case, "tick_execution_required"),
            pair(&case["bar_quote"]),
        );
        let expected = (!case["expected"].is_null()).then(|| pair(&case["expected"]));
        assert_eq!(actual, expected, "{case}");
    }
}

#[test]
fn zone_selection_matches_the_reference() {
    let fixture = fixture();
    let zone_tables = &fixture["input_resolution"]["zones"];
    let mut selected_some = 0_usize;
    for case in array(&zone_tables["select"]) {
        let owned: Vec<(String, String, String, i64, f64, f64)> = array(&case["zones"])
            .iter()
            .map(|zone| {
                (
                    text(&zone["idea"]).to_owned(),
                    text(&zone["timeframe"]).to_owned(),
                    text(&zone["family"]).to_owned(),
                    zone["start_time_ns"].as_i64().unwrap_or(0),
                    scalar(&zone["low"]),
                    scalar(&zone["high"]),
                )
            })
            .collect();
        let records: Vec<ZoneRecord<'_>> = owned
            .iter()
            .map(|(idea, timeframe, family, start, low, high)| ZoneRecord {
                idea,
                timeframe,
                family,
                start_time_ns: *start,
                low: *low,
                high: *high,
            })
            .collect();
        let actual = select_zone(&records, text(&case["idea"]), text(&case["timeframe"]));
        let expected = if case["expected"].is_null() {
            None
        } else {
            let pair = f64_vec(&case["expected"]);
            Some((pair[0], pair[1]))
        };
        if actual.is_some() {
            selected_some += 1;
        }
        assert_eq!(actual, expected, "{case}");
    }
    assert!(selected_some > 0, "some queries select a zone");
    for case in array(&zone_tables["standard_deviation"]) {
        let actual = standard_deviation_zone(
            optional_scalar(&case["low"]),
            optional_scalar(&case["high"]),
        );
        let expected = if case["expected"].is_null() {
            None
        } else {
            let pair = f64_vec(&case["expected"]);
            Some((pair[0], pair[1]))
        };
        assert_eq!(actual, expected, "{case}");
    }
}

#[test]
fn candidate_age_matches_the_reference() {
    let fixture = fixture();
    for case in array(&fixture["input_resolution"]["age"]) {
        let sources: Vec<i64> = array(&case["source_ns"])
            .iter()
            .map(|value| value.as_i64().expect("source time"))
            .collect();
        let actual = age_fraction_from_sources(
            case["decision_ns"].as_i64().expect("decision time"),
            &sources,
            number(&case["minutes_per_step"]),
            case["max_age_bars"].as_i64().expect("max age"),
        );
        assert_eq!(actual, optional_scalar(&case["expected"]), "{case}");
    }
}

#[test]
fn distance_bounds_match_the_reference() {
    let fixture = fixture();
    for case in array(&fixture["input_resolution"]["distance_bounds"]) {
        let stops = f64_vec(&case["stop_prices"]);
        let targets = f64_vec(&case["target_prices"]);
        let actual = distance_bounds(
            number(&case["entry"]),
            number(&case["atr"]),
            &stops,
            &targets,
        );
        let expected = if case["expected"].is_null() {
            None
        } else {
            let values = f64_vec(&case["expected"]);
            Some([values[0], values[1], values[2], values[3]])
        };
        assert_eq!(actual, expected, "{case}");
    }
}

#[test]
fn limit_price_matches_the_reference_and_refuses_what_it_refuses() {
    let fixture = fixture();
    for case in array(&fixture["input_resolution"]["limit_price"]) {
        let actual = limit_price_from_atr_offset(
            case["direction"].as_i64().expect("direction"),
            scalar(&case["reference_price"]),
            scalar(&case["atr"]),
            scalar(&case["offset_atr"]),
            scalar(&case["point_size"]),
        );
        if flag(case, "error") {
            assert!(actual.is_err(), "{case}");
        } else {
            assert_eq!(actual.ok(), optional_scalar(&case["expected"]), "{case}");
        }
    }
}
