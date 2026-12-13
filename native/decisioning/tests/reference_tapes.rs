//! Reference tapes for the overlay direction gate, the candidate-geometry arithmetic and the
//! checkpoint identity check. Every expectation is recorded from the Python reference by
//! `tests/integration/parity/test_native_decisioning_fixture.py`; this file only replays it.

mod common;

use common::{array, f32_vec, fixture, flag, names, number, scalar, text};
use qrl_decisioning::candidate_geometry::{feature_vector, CandidateInputs};
use qrl_decisioning::checkpoint::{verify_action_identity, ActionIdentity, CheckpointRecord};
use qrl_decisioning::coordinates::{clip_signed, unit_f32};
use qrl_decisioning::overlay::{
    gate_direction, DirectionGate, GateInput, GateReason, OverlayFlags, OverlaySchema,
};
use qrl_decisioning::trade_setup::EntryType;
use qrl_decisioning::DecisioningError;

fn overlay_flags(value: &serde_json::Value) -> OverlayFlags {
    OverlayFlags {
        has_direction: flag(value, "has_direction"),
        has_sl_mode: flag(value, "has_sl_mode"),
        has_tp_mode: flag(value, "has_tp_mode"),
        has_multi_tp: flag(value, "has_multi_tp"),
        has_simplex: flag(value, "has_simplex"),
    }
}

fn reason_of(name: &str) -> GateReason {
    match name {
        "no_feature_row" => GateReason::NoFeatureRow,
        "low_intensity" => GateReason::LowIntensity,
        "no_context" => GateReason::NoContext,
        "decided" => GateReason::Decided,
        other => panic!("unknown gate reason {other}"),
    }
}

#[test]
fn overlay_direction_gate_reproduces_the_reference_tapes() {
    let fixture = fixture();
    let tapes = array(&fixture["overlay_gating_tapes"]);
    assert_eq!(tapes.len(), 24, "one gating tape per overlay layout");
    let mut replayed = 0_usize;
    for tape in tapes {
        let flags = overlay_flags(&tape["flags"]);
        let schema = OverlaySchema::new(flags).expect("fixture flags form a valid schema");
        assert_eq!(
            names(&tape["names"]),
            schema
                .names()
                .iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
        );
        let intensity = schema
            .names()
            .iter()
            .position(|name| *name == "intensity")
            .expect("every overlay layout has intensity");
        let direction = schema.names().iter().position(|name| *name == "direction");
        for case in array(&tape["cases"]) {
            let action = f32_vec(&case["action"]);
            let unit: Vec<f32> = action
                .iter()
                .map(|value| unit_f32(clip_signed(*value)))
                .collect();
            let gate = DirectionGate {
                entry_intensity_threshold: number(&case["entry_intensity_threshold"]),
                direction_override_threshold: number(&case["direction_override_threshold"]),
            };
            let input = GateInput {
                direction_offset: direction.is_some(),
                has_feature_row: case["has_feature_row"].as_bool().expect("flag"),
                intensity_unit: unit[intensity],
                direction_unit: direction.map_or(0.5, |index| unit[index]),
                context_direction: case["context_direction"]
                    .as_i64()
                    .expect("context is an integer"),
            };
            let outcome = gate_direction(gate, input).expect("reference inputs are finite");
            let expected = &case["expected"];
            assert_eq!(
                outcome.discrete_action,
                expected["discrete_action"]
                    .as_i64()
                    .expect("discrete action"),
                "gate differs for {:?}",
                case
            );
            assert_eq!(outcome.reason, reason_of(text(&expected["reason"])));
            replayed += 1;
        }
    }
    assert!(replayed > 0);
}

#[test]
fn candidate_feature_vectors_reproduce_the_reference_bit_for_bit() {
    let fixture = fixture();
    let cases = array(&fixture["candidate_feature_tape"]);
    assert!(cases.len() >= 32);
    for case in cases {
        let zone = f32_vec_scalar(&case["zone"]);
        let distances = f32_vec_scalar(&case["distances"]);
        let inputs = CandidateInputs {
            direction: case["direction"].as_i64().expect("direction"),
            entry: match text(&case["entry_type"]) {
                "limit" => EntryType::Limit,
                _ => EntryType::Market,
            },
            entry_price: number(&case["entry_price"]),
            reference_price: number(&case["reference_price"]),
            zone_low: zone[0],
            zone_high: zone[1],
            atr: number(&case["atr"]),
            spread: number(&case["spread"]),
            round_trip_cost: number(&case["round_trip_cost"]),
            distances: [distances[0], distances[1], distances[2], distances[3]],
            ttl_fraction: number(&case["ttl_fraction"]),
            age_fraction: number(&case["age_fraction"]),
            session_fraction: number(&case["session_fraction"]),
            source_zone_width_atr: number(&case["source_zone_width_atr"]),
        };
        let values = feature_vector(&inputs).expect("reference scalars are valid");
        let expected = f32_vec(&case["expected"]);
        assert_eq!(
            values.to_vec(),
            expected,
            "feature vector differs for {case}"
        );
    }
}

fn f32_vec_scalar(value: &serde_json::Value) -> Vec<f64> {
    common::array(value).iter().map(scalar).collect()
}

#[test]
fn checkpoint_identity_accepts_only_exact_identity_and_matches_the_reference() {
    let fixture = fixture();
    let cases = array(&fixture["checkpoint_identity_cases"]);
    assert!(cases.len() >= 100);
    for case in cases {
        let expected = &case["expected"];
        let record = &case["record"];
        let version_text = record["version"].as_str();
        let layout_text = record["layout_key"].as_str();
        let identity = ActionIdentity {
            version: text(&expected["version"]),
            key: text(&expected["key"]),
            width: expected["width"].as_u64().expect("width") as usize,
        };
        let recorded = CheckpointRecord {
            width: record["width"].as_u64().expect("width") as usize,
            version: version_text,
            layout_key: layout_text,
        };
        let accepted = verify_action_identity(recorded, identity, false).is_ok();
        assert_eq!(
            accepted,
            case["accept"].as_bool().expect("accept flag"),
            "identity outcome differs for case {}",
            case["case"]
        );
    }
}

#[test]
fn legacy_opt_in_is_an_explicit_migration_refusal_never_an_acceptance() {
    let fixture = fixture();
    let schema = &fixture["schemas"]["overlay"][0];
    let identity = ActionIdentity {
        version: text(&schema["version"]),
        key: text(&schema["key"]),
        width: schema["width"].as_u64().expect("width") as usize,
    };
    let unversioned = CheckpointRecord {
        width: identity.width,
        version: None,
        layout_key: None,
    };
    assert!(matches!(
        verify_action_identity(unversioned, identity, true),
        Err(DecisioningError::MigrationRefused(_))
    ));
    assert!(matches!(
        verify_action_identity(unversioned, identity, false),
        Err(DecisioningError::CheckpointRefused(_))
    ));
    // The legacy four-coordinate migration is performed by Python only, so a four-wide
    // unversioned checkpoint is refused here whatever the opt-in.
    let four = CheckpointRecord {
        width: 4,
        version: None,
        layout_key: Some("legacy4_no_exit_v1"),
    };
    assert!(verify_action_identity(four, identity, true).is_err());
}
