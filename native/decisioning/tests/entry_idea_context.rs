//! Replays `tests/fixtures/parity/native/decisioning/entry_idea_context_v1.json`, generated from
//! `features.context.entry_ideas.entry_idea_context` by
//! `tests/integration/parity/test_native_entry_idea_context_fixture.py`.
//!
//! Every case's context must reproduce the Python reference exactly, and every refused case must
//! be refused. Cells: null is missing, "invalid" is non-numeric, "inf" and "-inf" are infinities,
//! a JSON array is a duplicate-column value.

use std::collections::BTreeMap;

use qrl_decisioning::entry_ideas::{entry_idea_context, IdeaContext};
use qrl_decisioning::event_identity::{FeatureCell, FeatureRow};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/decisioning/entry_idea_context_v1.json");
const CASE_COUNT: usize = 430;

fn document() -> Value {
    serde_json::from_str(FIXTURE).expect("the committed fixture is valid JSON")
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

fn row(value: &Value) -> FeatureRow {
    value
        .as_object()
        .expect("row is an object")
        .iter()
        .map(|(column, cells)| {
            let cells = match cells.as_array() {
                Some(items) => items.iter().map(cell).collect(),
                None => vec![cell(cells)],
            };
            (column.clone(), cells)
        })
        .collect()
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("string list")
        .iter()
        .map(|item| item.as_str().expect("string").to_string())
        .collect()
}

fn string_map(value: &Value) -> BTreeMap<String, Vec<String>> {
    value
        .as_object()
        .expect("object of string lists")
        .iter()
        .map(|(key, items)| (key.clone(), strings(items)))
        .collect()
}

/// The context's fields as owned values: ideas, timeframes, floor, standard-deviation timeframes
/// and gap reactions, in the fixture's JSON shape.
type OwnedContext = (
    Vec<String>,
    BTreeMap<String, Vec<String>>,
    String,
    Vec<String>,
    BTreeMap<String, Vec<String>>,
);

/// The native context as owned strings, comparable with the fixture's JSON.
fn native_as_fixture(context: &IdeaContext) -> OwnedContext {
    let own = |frames: &[&str]| {
        frames
            .iter()
            .map(|frame| frame.to_string())
            .collect::<Vec<_>>()
    };
    (
        own(&context.ideas),
        context
            .timeframes
            .iter()
            .map(|(idea, frames)| (idea.to_string(), own(frames)))
            .collect(),
        context.stop_timeframe_floor.to_string(),
        own(&context.standard_deviation_timeframes),
        context
            .gap_reactions
            .iter()
            .map(|(label, frames)| (label.to_string(), own(frames)))
            .collect(),
    )
}

#[test]
fn fixture_header_matches_the_contract() {
    let document = document();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_entry_idea_context.v1")
    );
    assert_eq!(document["cases"].as_array().map(Vec::len), Some(CASE_COUNT));
}

#[test]
fn contexts_reproduce_every_reference_case() {
    let document = document();
    for case in document["cases"].as_array().expect("cases") {
        let features = row(&case["row"]);
        let direction = case["direction"].as_i64().expect("direction");
        let result = entry_idea_context(&features, direction);
        if case["refused"].as_bool().expect("refused flag") {
            assert!(result.is_err(), "case should be refused: {case}");
            continue;
        }
        let found = result.unwrap_or_else(|error| panic!("finite case refused: {error}; {case}"));
        let expected = &case["result"];
        let (ideas, timeframes, floor, sd, gaps) = native_as_fixture(&found);
        assert_eq!(ideas, strings(&expected["ideas"]), "ideas, case {case}");
        assert_eq!(
            timeframes,
            string_map(&expected["timeframes"]),
            "timeframes, case {case}"
        );
        assert_eq!(
            Some(floor.as_str()),
            expected["stop_timeframe_floor"].as_str(),
            "floor, case {case}"
        );
        assert_eq!(
            sd,
            strings(&expected["standard_deviation_timeframes"]),
            "standard deviation timeframes, case {case}"
        );
        assert_eq!(
            gaps,
            string_map(&expected["gap_reactions"]),
            "gap reactions, case {case}"
        );
    }
}

#[test]
fn an_infinite_confirmation_code_is_refused_only_when_confirmed() {
    let active: FeatureRow = [
        ("ifvg_bull_confirmed", vec![FeatureCell::Number(1.0)]),
        (
            "ifvg_bull_confirmation_tf_code",
            vec![FeatureCell::Number(f64::INFINITY)],
        ),
    ]
    .into_iter()
    .map(|(name, cells)| (name.to_string(), cells))
    .collect();
    assert!(entry_idea_context(&active, 1).is_err());

    let inactive: FeatureRow = active
        .iter()
        .map(|(name, cells)| {
            let cells = if name == "ifvg_bull_confirmed" {
                vec![FeatureCell::Number(0.0)]
            } else {
                cells.clone()
            };
            (name.clone(), cells)
        })
        .collect();
    assert!(entry_idea_context(&inactive, 1).is_ok());
}

#[test]
fn a_direction_that_is_not_a_side_gives_the_empty_context() {
    let features: FeatureRow = FeatureRow::new();
    for direction in [0_i64, 2, -2] {
        let context = entry_idea_context(&features, direction).expect("empty context");
        assert!(context.ideas.is_empty());
        assert_eq!(context.stop_timeframe_floor, "M1");
    }
}
