//! Fixed-action tape checks: every case recorded from the Python environment and the Python
//! trade-setup decoders must be reproduced exactly (bit for bit) by the native decoders.

mod common;

use common::{array, f32_vec, f64_vec, fixture, flag, number, text};
use qrl_decisioning::coordinates::{ExitMode, ManagementMode, TpMode};
use qrl_decisioning::discrete::decode_action as decode_discrete;
use qrl_decisioning::overlay::{decode_overlay, OverlayFlags, OverlayParams, OverlaySchema};
use qrl_decisioning::trade_setup::{
    decode_action, decode_execution_choice, decode_geometry_choice, mask_from_candidate_features,
    EntryLimits, EntryType, SetupStatus, TradeSetupFlags, TradeSetupParams, TradeSetupSchema,
};
use qrl_decisioning::TRADE_SETUP_CATEGORY_COUNT;
use serde_json::Value;
use std::collections::HashMap;

fn sl_mode(value: &Value, name: &str) -> ManagementMode {
    ManagementMode::parse(text(value.get(name).expect(name))).expect("fixture stop mode")
}

fn tp_mode(value: &Value, name: &str) -> TpMode {
    TpMode::parse(text(value.get(name).expect(name))).expect("fixture take-profit mode")
}

fn range(value: &Value, name: &str) -> (f64, f64) {
    let pair = f64_vec(value.get(name).expect(name));
    (pair[0], pair[1])
}

fn overlay_flags(value: &Value) -> OverlayFlags {
    OverlayFlags {
        has_direction: flag(value, "has_direction"),
        has_sl_mode: flag(value, "has_sl_mode"),
        has_tp_mode: flag(value, "has_tp_mode"),
        has_multi_tp: flag(value, "has_multi_tp"),
        has_simplex: flag(value, "has_simplex"),
    }
}

fn trade_setup_flags(value: &Value) -> TradeSetupFlags {
    TradeSetupFlags {
        has_sl_mode: flag(value, "has_sl_mode"),
        has_tp_mode: flag(value, "has_tp_mode"),
        has_multi_tp: flag(value, "has_multi_tp"),
        has_simplex: flag(value, "has_simplex"),
        has_entry_execution: flag(value, "has_entry_execution"),
    }
}

fn assert_names(schema_names: &[&str], fixture_names: &Value) {
    let expected: Vec<&str> = array(fixture_names).iter().map(text).collect();
    assert_eq!(schema_names, expected.as_slice());
}

fn exit_text(mode: ExitMode) -> &'static str {
    mode.as_str()
}

#[test]
fn overlay_tapes_match_the_environment_for_every_flag_combination() {
    let fixture = fixture();
    let tapes = array(&fixture["overlay_tapes"]);
    assert_eq!(
        tapes.len(),
        48,
        "24 overlay layouts, with and without EMA exits"
    );
    let mut exits_checked = 0_usize;
    let mut exits_unavailable = 0_usize;
    for tape in tapes {
        let flags = overlay_flags(&tape["flags"]);
        let schema = OverlaySchema::new(flags).expect("fixture layouts are valid");
        let expected_schema = &tape["schema"];
        assert_names(schema.names(), &expected_schema["names"]);
        assert_eq!(schema.key(), text(&expected_schema["key"]));
        assert_eq!(schema.width(), number(&expected_schema["width"]) as usize);

        let params_value = &tape["params"];
        let params = OverlayParams {
            risk_frac_range: range(params_value, "risk_frac_range"),
            allow_ema_exit: flag(tape, "allow_ema_exit"),
            config_sl_mode: sl_mode(params_value, "config_sl_mode"),
            default_sl_mode: sl_mode(params_value, "default_sl_mode"),
            config_tp_mode: tp_mode(params_value, "config_tp_mode"),
            allow_agent_tp_mode: flag(params_value, "allow_agent_tp_mode"),
            sl_mode_defer_threshold: number(&params_value["sl_mode_defer_threshold"]),
            tp_mode_defer_threshold: number(&params_value["tp_mode_defer_threshold"]),
        };

        for case in array(&tape["cases"]) {
            let action = f32_vec(&case["action"]);
            let expected = &case["expected"];
            let choice =
                decode_overlay(&schema, &action, &params).expect("recorded action decodes");

            assert_eq!(
                choice.risk_frac,
                number(&expected["risk_frac"]),
                "risk_frac"
            );
            assert_eq!(choice.rr_ratio, number(&expected["rr_ratio"]), "rr_ratio");
            assert_eq!(
                choice.stop_anchor_fraction,
                number(&expected["stop_anchor_fraction"]),
                "stop anchor"
            );
            assert_eq!(choice.target_fraction, number(&expected["target_fraction"]));
            let selections = f64_vec(&expected["target_selections"]);
            assert_eq!(
                choice.target_selections.to_vec(),
                selections,
                "target selections"
            );
            let logits = f64_vec(&expected["simplex_logits"]);
            assert_eq!(
                choice.simplex_logits,
                (logits[0], logits[1]),
                "simplex logits"
            );
            match &expected["exit_mode"] {
                Value::Null => {
                    assert!(
                        !params.allow_ema_exit,
                        "null exit only when EMA exits are off"
                    );
                    assert!(choice.exit_mode.is_none());
                    exits_unavailable += 1;
                }
                other => {
                    let exit = choice
                        .exit_mode
                        .expect("exit decoded when EMA exits are on");
                    assert_eq!(exit_text(exit), text(other), "exit_mode");
                    exits_checked += 1;
                }
            }
            assert_eq!(
                choice.sl_mode.as_str(),
                text(&expected["sl_mode"]),
                "sl_mode"
            );
            assert_eq!(choice.sl_mode_explicit, flag(expected, "sl_mode_explicit"));
            assert_eq!(
                choice.tp_mode.as_str(),
                text(&expected["tp_mode"]),
                "tp_mode return"
            );
            assert_eq!(
                choice.tp_mode.as_str(),
                text(&expected["tp_mode_selected"]),
                "selected tp_mode"
            );
            assert_eq!(choice.tp_mode_explicit, flag(expected, "tp_mode_explicit"));
        }
    }
    assert!(exits_checked > 0 && exits_unavailable > 0);
}

#[test]
fn trade_setup_tapes_match_the_environment_for_every_flag_combination() {
    let fixture = fixture();
    let tapes = array(&fixture["trade_setup_tapes"]);
    assert_eq!(tapes.len(), 24, "24 trade-setup layouts");
    let frame = &fixture["entry_idea_frame"];
    assert_eq!(
        array(&frame["candidate_columns"]).len(),
        TRADE_SETUP_CATEGORY_COUNT - 1,
        "one entry-idea column per candidate"
    );
    let frame_rows: HashMap<usize, Vec<f64>> = array(&frame["rows"])
        .iter()
        .map(|entry| (number(&entry["row"]) as usize, f64_vec(&entry["values"])))
        .collect();
    let mut active_cases = 0_usize;
    let mut inactive_cases = 0_usize;
    let mut no_trade_cases = 0_usize;
    for tape in tapes {
        let flags = trade_setup_flags(&tape["flags"]);
        let schema = TradeSetupSchema::new(flags).expect("fixture layouts are valid");
        let expected_schema = &tape["schema"];
        assert_names(schema.names(), &expected_schema["names"]);
        assert_eq!(schema.key(), text(&expected_schema["key"]));
        assert_eq!(schema.version(), text(&expected_schema["version"]));

        let params_value = &tape["params"];
        let entry_limits = if flags.has_entry_execution {
            Some(EntryLimits {
                max_offset_atr: number(&params_value["entry_limits"]["max_offset_atr"]),
                max_ttl_bars: number(&params_value["entry_limits"]["max_ttl_bars"]) as i64,
            })
        } else {
            None
        };
        let params = TradeSetupParams {
            risk_frac_range: range(params_value, "risk_frac_range"),
            allow_ema_exit: flag(tape, "allow_ema_exit"),
            default_sl_mode: sl_mode(params_value, "default_sl_mode"),
            config_tp_mode: tp_mode(params_value, "config_tp_mode"),
            allow_agent_tp_mode: flag(params_value, "allow_agent_tp_mode"),
            sl_mode_defer_threshold: number(&params_value["sl_mode_defer_threshold"]),
            tp_mode_defer_threshold: number(&params_value["tp_mode_defer_threshold"]),
            entry_limits,
        };

        for case in array(&tape["cases"]) {
            let action = f32_vec(&case["action"]);
            let mask_value = &case["mask"];
            // The mask of a feature row is derived here from that row's candidate features, and
            // must equal the eligible identifiers the Python environment read from the same row.
            let mask_storage: Option<Vec<f32>> = match &mask_value["row"] {
                Value::Null => None,
                row => {
                    let values = frame_rows
                        .get(&(number(row) as usize))
                        .expect("every case row is recorded in the entry-idea frame");
                    let mask =
                        mask_from_candidate_features(values).expect("row has every candidate");
                    let derived: Vec<usize> = mask
                        .iter()
                        .enumerate()
                        .filter(|(_, value)| **value == 1.0)
                        .map(|(id, _)| id)
                        .collect();
                    let recorded: Vec<usize> = array(&mask_value["eligible_ids"])
                        .iter()
                        .map(|id| number(id) as usize)
                        .collect();
                    assert_eq!(derived, recorded, "feature-driven eligibility");
                    Some(mask)
                }
            };
            let expected = &case["expected"];
            let choice = decode_action(&schema, &action, mask_storage.as_deref(), &params)
                .expect("recorded action decodes");

            let status = match choice.status {
                SetupStatus::NoTrade => "no_trade",
                SetupStatus::Inactive => "inactive",
                SetupStatus::Active => "active",
            };
            assert_eq!(status, text(&expected["status"]), "status");
            match choice.status {
                SetupStatus::NoTrade => no_trade_cases += 1,
                SetupStatus::Inactive => inactive_cases += 1,
                SetupStatus::Active => active_cases += 1,
            }
            assert_eq!(
                choice.candidate_id as f64,
                number(&expected["candidate_id"])
            );
            assert_eq!(
                choice.direction as f64,
                number(&expected["direction"]),
                "direction"
            );
            assert_eq!(
                choice.risk_frac,
                number(&expected["risk_frac"]),
                "risk_frac"
            );
            assert_eq!(
                choice.target_fraction,
                number(&expected["rr_ratio"]),
                "rr_ratio"
            );
            assert_eq!(choice.target_fraction, number(&expected["target_fraction"]));
            assert_eq!(
                choice.stop_anchor_fraction,
                number(&expected["stop_anchor_fraction"])
            );
            assert_eq!(
                choice.target_selections.to_vec(),
                f64_vec(&expected["target_selections"]),
                "target selections"
            );
            let logits = f64_vec(&expected["simplex_logits"]);
            assert_eq!(
                choice.simplex_logits,
                (logits[0], logits[1]),
                "simplex logits"
            );
            assert_eq!(
                choice.exit_mode.as_str(),
                text(&expected["exit_mode"]),
                "exit_mode"
            );
            assert_eq!(
                choice.sl_mode.as_str(),
                text(&expected["sl_mode"]),
                "sl_mode"
            );
            assert_eq!(choice.sl_mode_explicit, flag(expected, "sl_mode_explicit"));
            assert_eq!(
                choice.tp_mode.as_str(),
                text(&expected["tp_mode"]),
                "tp_mode return"
            );
            assert_eq!(choice.tp_mode.as_str(), text(&expected["tp_mode_selected"]));
            assert_eq!(choice.tp_mode_explicit, flag(expected, "tp_mode_explicit"));
            let order = match choice.entry.order_type {
                EntryType::Market => "market",
                EntryType::Limit => "limit",
            };
            assert_eq!(
                order,
                text(&expected["entry_order_type"]),
                "entry order type"
            );
            assert_eq!(
                choice.entry.limit_offset_atr,
                number(&expected["limit_offset_atr"])
            );
            assert_eq!(
                choice.entry.ttl_bars as f64,
                number(&expected["limit_ttl_bars"])
            );
        }
    }
    assert!(active_cases > 0, "tapes must exercise active setups");
    assert!(inactive_cases > 0, "tapes must exercise masked-out setups");
    assert!(no_trade_cases > 0, "tapes must exercise no-trade");
}

#[test]
fn strict_trade_setup_decoders_match_the_python_reference() {
    let fixture = fixture();
    let tapes = array(&fixture["strict_trade_setup_tapes"]);
    assert_eq!(
        tapes.len(),
        96,
        "four in-range vectors for each of the 24 layouts"
    );
    for tape in tapes {
        let flags = trade_setup_flags(&tape["flags"]);
        let schema = TradeSetupSchema::new(flags).expect("fixture layouts are valid");
        let values = f64_vec(&tape["values"]);
        if let Value::Object(entry) = &tape["entry"] {
            let choice = decode_execution_choice(&values, &schema, 2.0, 5).expect("in range");
            let order = match choice.order_type {
                EntryType::Market => "market",
                EntryType::Limit => "limit",
            };
            assert_eq!(order, text(&entry["order_type"]));
            assert_eq!(choice.limit_offset_atr, number(&entry["limit_offset_atr"]));
            assert_eq!(choice.ttl_bars as f64, number(&entry["ttl_bars"]));
        } else {
            assert!(!flags.has_entry_execution);
        }
        let geometry = &tape["geometry"];
        let decoded = decode_geometry_choice(
            &values,
            &schema,
            true,
            ManagementMode::Fixed,
            TpMode::Managed(ManagementMode::Fixed),
            0.1,
            0.1,
        )
        .expect("in range");
        assert_eq!(
            decoded.stop_anchor_fraction,
            number(&geometry["stop_anchor_fraction"])
        );
        assert_eq!(
            decoded.target_fraction,
            number(&geometry["target_fraction"])
        );
        match &geometry["target_selections"] {
            Value::Null => assert!(decoded.target_selections.is_none()),
            other => assert_eq!(
                decoded.target_selections.expect("multi-target").to_vec(),
                f64_vec(other)
            ),
        }
        match &geometry["simplex_logits"] {
            Value::Null => assert!(decoded.simplex_logits.is_none()),
            other => {
                let pair = f64_vec(other);
                assert_eq!(decoded.simplex_logits, Some((pair[0], pair[1])));
            }
        }
        assert_eq!(decoded.exit_mode.as_str(), text(&geometry["exit_mode"]));
        assert_eq!(decoded.sl_mode.as_str(), text(&geometry["sl_mode"]));
        assert_eq!(decoded.sl_mode_explicit, flag(geometry, "sl_mode_explicit"));
        assert_eq!(decoded.tp_mode.as_str(), text(&geometry["tp_mode"]));
        assert_eq!(decoded.tp_mode_explicit, flag(geometry, "tp_mode_explicit"));
    }
}

#[test]
fn legacy_discrete_tapes_match_the_environment() {
    let fixture = fixture();
    let tapes = array(&fixture["discrete_decode_tape"]);
    assert_eq!(tapes.len(), 2, "two range configurations");
    for tape in tapes {
        let risk = range(tape, "risk_frac_range");
        let rr = range(tape, "rr_ratio_range");
        for case in array(&tape["cases"]) {
            let index = number(&case["index"]) as i64;
            let choice = decode_discrete(index, risk, rr).expect("menu index decodes");
            assert_eq!(
                choice.direction as f64,
                number(&case["direction"]),
                "direction {index}"
            );
            assert_eq!(choice.risk_frac, number(&case["risk_frac"]), "risk {index}");
            assert_eq!(choice.rr_ratio, number(&case["rr_ratio"]), "rr {index}");
            assert_eq!(text(&case["tp_mode"]), "rr");
        }
    }
}
