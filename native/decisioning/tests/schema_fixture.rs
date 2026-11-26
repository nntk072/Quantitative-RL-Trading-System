//! Schema identity, catalog, slot, observation-name and invalid-input checks against the
//! cross-language fixture generated from the Python reference.

mod common;

use common::{array, f32_vec, f64_vec, fixture, flag, names, number, text};
use qrl_decisioning::coordinates::{ManagementMode, TpMode};
use qrl_decisioning::discrete::DiscreteSchema;
use qrl_decisioning::observation::{
    ACCOUNT_STATE_V1_COORDINATES, ACCOUNT_STATE_V2_COORDINATES, CANDIDATE_GEOMETRY_ENTRY_TYPES,
    CANDIDATE_GEOMETRY_FEATURE_NAMES, ENTRY_STATES, REGIME_FEATURES,
};
use qrl_decisioning::overlay::{decode_overlay, OverlayFlags, OverlayParams, OverlaySchema};
use qrl_decisioning::trade_setup::{
    candidate, candidate_center, candidate_slot, decode_action, id_from_box, slot_semantics,
    EntryType, TradeSetupFlags, TradeSetupParams, TradeSetupSchema,
};
use qrl_decisioning::{fnv1a64, DecisioningError, CANDIDATE_SLOT_COUNT, FINGERPRINT_ALGORITHM};

fn overlay_flags(value: &serde_json::Value) -> OverlayFlags {
    OverlayFlags {
        has_direction: flag(value, "has_direction"),
        has_sl_mode: flag(value, "has_sl_mode"),
        has_tp_mode: flag(value, "has_tp_mode"),
        has_multi_tp: flag(value, "has_multi_tp"),
        has_simplex: flag(value, "has_simplex"),
    }
}

fn trade_setup_flags(value: &serde_json::Value) -> TradeSetupFlags {
    TradeSetupFlags {
        has_sl_mode: flag(value, "has_sl_mode"),
        has_tp_mode: flag(value, "has_tp_mode"),
        has_multi_tp: flag(value, "has_multi_tp"),
        has_simplex: flag(value, "has_simplex"),
        has_entry_execution: flag(value, "has_entry_execution"),
    }
}

fn any_params() -> OverlayParams {
    OverlayParams {
        risk_frac_range: (0.005, 0.02),
        allow_ema_exit: true,
        config_sl_mode: ManagementMode::Fixed,
        default_sl_mode: ManagementMode::Fixed,
        config_tp_mode: TpMode::Managed(ManagementMode::Fixed),
        allow_agent_tp_mode: false,
        sl_mode_defer_threshold: 0.1,
        tp_mode_defer_threshold: 0.1,
    }
}

#[test]
fn fingerprint_algorithm_is_named_as_in_the_fixture() {
    assert_eq!(
        text(&fixture()["schemas"]["fingerprint_algorithm"]),
        FINGERPRINT_ALGORITHM
    );
}

#[test]
fn discrete_menu_matches_the_fixture_and_refuses_out_of_menu_indices() {
    let fixture = fixture();
    let schema = DiscreteSchema;
    assert_eq!(
        text(&fixture["schemas"]["discrete"]["version"]),
        "discrete-trading-v1"
    );
    assert_eq!(text(&fixture["schemas"]["discrete"]["key"]), schema.key());
    assert_eq!(
        number(&fixture["schemas"]["discrete"]["width"]) as usize,
        schema.width()
    );
    let expected = names(&fixture["schemas"]["discrete"]["names"]);
    let actual: Vec<String> = schema
        .names()
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    assert_eq!(actual, expected);
    for entry in array(&fixture["discrete_tape"]) {
        let index = number(&entry["index"]) as i64;
        assert_eq!(schema.name_of(index), Ok(text(&entry["name"])));
    }
    assert_eq!(
        schema.name_of(20),
        Err(DecisioningError::UnknownDiscreteAction(20))
    );
}

#[test]
fn overlay_layouts_match_the_python_canonical_text_and_fingerprint() {
    let fixture = fixture();
    let entries = array(&fixture["schemas"]["overlay"]);
    assert_eq!(entries.len(), 24);
    for entry in entries {
        let schema = OverlaySchema::new(overlay_flags(&entry["flags"])).expect("valid layout");
        assert_eq!(schema.canonical(), text(&entry["canonical"]));
        assert_eq!(schema.key(), text(&entry["key"]));
        let fingerprint = fnv1a64(schema.canonical().as_bytes());
        assert_eq!(format!("{fingerprint:016x}"), text(&entry["fingerprint"]));
    }
}

#[test]
fn trade_setup_layouts_match_the_python_canonical_text_and_verify_fingerprints() {
    let fixture = fixture();
    let entries = array(&fixture["schemas"]["trade_setup"]);
    assert_eq!(entries.len(), 24);
    for entry in entries {
        let schema = TradeSetupSchema::new(trade_setup_flags(&entry["flags"])).expect("valid");
        assert_eq!(schema.canonical(), text(&entry["canonical"]));
        assert_eq!(schema.version(), text(&entry["version"]));
        let expected = u64::from_str_radix(text(&entry["fingerprint"]), 16).expect("hex");
        assert_eq!(schema.verify_fingerprint(expected), Ok(()));
        assert!(matches!(
            schema.verify_fingerprint(expected ^ 1),
            Err(DecisioningError::FingerprintMismatch { .. })
        ));
    }
}

#[test]
fn catalog_candidates_centers_and_box_decoding_match_the_python_reference() {
    let fixture = fixture();
    let catalog = &fixture["catalog"];
    assert_eq!(number(&catalog["category_count"]) as usize, 109);
    assert_eq!(
        number(&catalog["slot_count"]) as usize,
        CANDIDATE_SLOT_COUNT
    );
    for row in array(&catalog["candidates"]) {
        let id = number(&row[0]) as usize;
        let entry = candidate(id).expect("catalog id");
        assert_eq!(entry.direction, number(&row[3]) as i64);
        assert_eq!(entry.idea, row[1].as_str());
        assert_eq!(entry.timeframe, row[2].as_str());
    }
    let centers = f64_vec(&catalog["centers"]);
    for (id, expected) in centers.iter().enumerate() {
        assert_eq!(
            candidate_center(id),
            Ok(*expected),
            "center of category {id}"
        );
    }
    for row in array(&catalog["box_tape"]) {
        let value = number(&row[0]);
        assert_eq!(
            id_from_box(value),
            Ok(number(&row[1]) as usize),
            "box value {value}"
        );
    }
    for (slot, expected) in array(&catalog["slot_semantics"]).iter().enumerate() {
        let entry = match text(&expected[1]) {
            "market" => EntryType::Market,
            _ => EntryType::Limit,
        };
        let (setup, actual_entry) = slot_semantics(slot as i64).expect("slot in range");
        assert_eq!(setup as f64, number(&expected[0]), "slot {slot}");
        assert_eq!(
            actual_entry,
            if slot == 0 { EntryType::Market } else { entry }
        );
        if slot > 0 {
            assert_eq!(candidate_slot(setup, actual_entry), Ok(slot));
        }
    }
    assert_eq!(candidate_slot(1, EntryType::Market), Ok(1));
    assert_eq!(candidate_slot(1, EntryType::Limit), Ok(2));
}

#[test]
fn observation_names_and_widths_match_the_python_reference() {
    let fixture = fixture();
    let obs = &fixture["observations"];
    assert_eq!(
        ACCOUNT_STATE_V1_COORDINATES
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>(),
        names(&obs["account_state_v1"]["names"])
    );
    assert_eq!(
        ACCOUNT_STATE_V2_COORDINATES
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>(),
        names(&obs["account_state_v2"]["names"])
    );
    assert_eq!(
        ENTRY_STATES
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>(),
        names(&obs["entry_states"])
    );
    assert_eq!(
        CANDIDATE_GEOMETRY_FEATURE_NAMES
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>(),
        names(&obs["candidate_geometry_features"])
    );
    assert_eq!(
        CANDIDATE_GEOMETRY_ENTRY_TYPES
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>(),
        names(&obs["candidate_geometry_entry_types"])
    );
    assert_eq!(
        REGIME_FEATURES
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>(),
        names(&obs["regime_features"])
    );
}

#[test]
fn invalid_inputs_fail_closed_with_the_expected_refusal() {
    let fixture = fixture();
    for case in array(&fixture["invalid_cases"]) {
        let flags = &case["flags"];
        let action = f32_vec(&case["action"]);
        let refusal = match text(&case["path"]) {
            "overlay" => {
                let schema = OverlaySchema::new(overlay_flags(flags)).expect("valid");
                decode_overlay(&schema, &action, &any_params()).expect_err("must refuse")
            }
            _ => {
                let schema = TradeSetupSchema::new(trade_setup_flags(flags)).expect("valid");
                let params = TradeSetupParams {
                    risk_frac_range: (0.005, 0.02),
                    allow_ema_exit: true,
                    default_sl_mode: ManagementMode::Fixed,
                    config_tp_mode: TpMode::Managed(ManagementMode::Fixed),
                    allow_agent_tp_mode: false,
                    sl_mode_defer_threshold: 0.1,
                    tp_mode_defer_threshold: 0.1,
                    entry_limits: None,
                };
                decode_action(&schema, &action, None, &params).expect_err("must refuse")
            }
        };
        match text(&case["expect"]) {
            "width_mismatch" => {
                assert!(
                    matches!(refusal, DecisioningError::WidthMismatch { .. }),
                    "{refusal}"
                )
            }
            _ => assert!(
                matches!(refusal, DecisioningError::NonFiniteAction { .. }),
                "{refusal}"
            ),
        }
    }
}

#[test]
fn fixture_float_arrays_parse_exactly() {
    // Guards the exact-equality comparisons above: the fixture stores shortest round-trip floats.
    let fixture = fixture();
    let sample = f64_vec(&fixture["catalog"]["centers"]);
    assert_eq!(sample.len(), 109);
    assert_eq!(sample[0], 2.0 * 0.5 / 109.0 - 1.0);
}
