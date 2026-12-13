//! Seeded property checks for the decoders: totality on finite input, output bounds, mask
//! polarity, clipping on the environment path, and fail-closed refusal of malformed input.
//! The seed is fixed, so every failure reproduces on each run.

use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
use qrl_decisioning::coordinates::{ManagementMode, TpMode};
use qrl_decisioning::overlay::{decode_overlay, OverlayFlags, OverlayParams, OverlaySchema};
use qrl_decisioning::trade_setup::{
    decode_action, id_from_box, EntryLimits, SetupStatus, TradeSetupFlags, TradeSetupParams,
    TradeSetupSchema,
};
use qrl_decisioning::{DecisioningError, TRADE_SETUP_CATEGORY_COUNT};

const SEED: [u8; 32] = *b"qrl-decisioning-prop-seed-000001";
const CASES: u32 = 256;

fn fixed_runner() -> TestRunner {
    let rng = TestRng::from_seed(RngAlgorithm::ChaCha, &SEED);
    TestRunner::new_with_rng(
        Config {
            cases: CASES,
            failure_persistence: None,
            ..Config::default()
        },
        rng,
    )
}

fn all_overlay_schemas() -> Vec<OverlaySchema> {
    let mut schemas = Vec::new();
    for bits in 0_u8..32 {
        let flags = OverlayFlags {
            has_direction: bits & 1 != 0,
            has_sl_mode: bits & 2 != 0,
            has_tp_mode: bits & 4 != 0,
            has_multi_tp: bits & 8 != 0,
            has_simplex: bits & 16 != 0,
        };
        if let Ok(schema) = OverlaySchema::new(flags) {
            schemas.push(schema);
        }
    }
    schemas
}

fn all_trade_setup_schemas() -> Vec<TradeSetupSchema> {
    let mut schemas = Vec::new();
    for bits in 0_u8..32 {
        let flags = TradeSetupFlags {
            has_sl_mode: bits & 1 != 0,
            has_tp_mode: bits & 2 != 0,
            has_multi_tp: bits & 4 != 0,
            has_simplex: bits & 8 != 0,
            has_entry_execution: bits & 16 != 0,
        };
        if let Ok(schema) = TradeSetupSchema::new(flags) {
            schemas.push(schema);
        }
    }
    schemas
}

fn overlay_params() -> OverlayParams {
    OverlayParams {
        risk_frac_range: (0.005, 0.02),
        allow_ema_exit: true,
        config_sl_mode: ManagementMode::Breakeven,
        default_sl_mode: ManagementMode::Fixed,
        config_tp_mode: TpMode::Managed(ManagementMode::Trailing),
        allow_agent_tp_mode: true,
        sl_mode_defer_threshold: 0.1,
        tp_mode_defer_threshold: 0.1,
    }
}

fn trade_setup_params() -> TradeSetupParams {
    TradeSetupParams {
        risk_frac_range: (0.005, 0.02),
        allow_ema_exit: true,
        default_sl_mode: ManagementMode::Fixed,
        config_tp_mode: TpMode::Rr,
        allow_agent_tp_mode: false,
        sl_mode_defer_threshold: 0.1,
        tp_mode_defer_threshold: 0.1,
        entry_limits: Some(EntryLimits {
            max_offset_atr: 2.0,
            max_ttl_bars: 5,
        }),
    }
}

#[test]
fn overlay_decoding_is_total_and_bounded_on_finite_input() {
    let schemas = all_overlay_schemas();
    assert_eq!(schemas.len(), 24);
    let params = overlay_params();
    fixed_runner()
        .run(
            &(0..schemas.len(), prop::collection::vec(-3.0_f32..3.0, 12)),
            |(which, values)| {
                let schema = &schemas[which];
                let action = &values[..schema.width()];
                let choice = decode_overlay(schema, action, &params)
                    .expect("finite input of the right width decodes");
                let eps = 1e-12;
                prop_assert!(
                    choice.stop_anchor_fraction >= 0.0 && choice.stop_anchor_fraction <= 2.0
                );
                prop_assert!(choice.risk_frac >= 0.005 - eps && choice.risk_frac <= 0.02 + eps);
                prop_assert!(choice.target_fraction >= 0.0 && choice.target_fraction <= 1.0);
                prop_assert!(choice.rr_ratio == choice.target_fraction);
                if schema.flags().has_multi_tp {
                    prop_assert!(choice
                        .target_selections
                        .iter()
                        .all(|v| (0.0..=1.0).contains(v)));
                } else {
                    prop_assert_eq!(choice.target_selections, [-1.0, -1.0, -1.0]);
                }
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn trade_setup_decoding_keeps_mask_polarity_and_bounds() {
    let schemas = all_trade_setup_schemas();
    assert_eq!(schemas.len(), 24);
    let params = trade_setup_params();
    fixed_runner()
        .run(
            &(
                0..schemas.len(),
                prop::collection::vec(-1.5_f32..1.5, 14),
                prop::collection::vec(prop::bool::weighted(0.2), TRADE_SETUP_CATEGORY_COUNT),
                any::<bool>(),
            ),
            |(which, values, bits, supply_mask)| {
                let schema = &schemas[which];
                let action = &values[..schema.width()];
                let mut mask: Vec<f32> = bits.iter().map(|bit| f32::from(u8::from(*bit))).collect();
                mask[0] = 1.0;
                let mask_arg = supply_mask.then_some(mask.as_slice());
                let choice = decode_action(schema, action, mask_arg, &params)
                    .expect("finite input of the right width decodes");

                let id = choice.candidate_id;
                let expected_status = if id == 0 {
                    SetupStatus::NoTrade
                } else if supply_mask && mask[id] == 1.0 {
                    SetupStatus::Active
                } else {
                    SetupStatus::Inactive
                };
                prop_assert_eq!(choice.status, expected_status);
                prop_assert_eq!(choice.direction != 0, choice.status == SetupStatus::Active);
                if choice.status != SetupStatus::Active {
                    prop_assert_eq!(choice.risk_frac, 0.0);
                } else {
                    prop_assert!(
                        choice.risk_frac >= 0.005 - 1e-12 && choice.risk_frac <= 0.02 + 1e-12
                    );
                }
                prop_assert!(choice.entry.ttl_bars >= 1 && choice.entry.ttl_bars <= 5);
                prop_assert!(
                    choice.entry.limit_offset_atr >= 0.0 && choice.entry.limit_offset_atr <= 2.0
                );
                prop_assert!(
                    choice.stop_anchor_fraction >= 0.0 && choice.stop_anchor_fraction <= 2.0
                );
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn a_non_finite_value_is_refused_at_its_index_for_every_layout() {
    let overlay = all_overlay_schemas();
    let trade = all_trade_setup_schemas();
    fixed_runner()
        .run(
            &(
                0_usize..1000,
                prop_oneof![Just(f32::NAN), Just(f32::INFINITY), Just(f32::NEG_INFINITY)],
            ),
            |(seed, bad)| {
                let schema = &overlay[seed % overlay.len()];
                let index = seed % schema.width();
                let mut action = vec![0.0_f32; schema.width()];
                action[index] = bad;
                prop_assert_eq!(
                    decode_overlay(schema, &action, &overlay_params()),
                    Err(DecisioningError::NonFiniteAction { index })
                );
                let schema = &trade[seed % trade.len()];
                let index = seed % schema.width();
                let mut action = vec![0.0_f32; schema.width()];
                action[index] = bad;
                prop_assert_eq!(
                    decode_action(schema, &action, None, &trade_setup_params()).err(),
                    Some(DecisioningError::NonFiniteAction { index })
                );
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn malformed_masks_are_refused() {
    let schema = &all_trade_setup_schemas()[0];
    let action = vec![0.0_f32; schema.width()];
    let params = trade_setup_params();
    let mut good = vec![0.0_f32; TRADE_SETUP_CATEGORY_COUNT];
    good[0] = 1.0;
    assert!(decode_action(schema, &action, Some(&good), &params).is_ok());

    let short = vec![1.0_f32; TRADE_SETUP_CATEGORY_COUNT - 1];
    assert!(matches!(
        decode_action(schema, &action, Some(&short), &params),
        Err(DecisioningError::InvalidMask(_))
    ));
    let mut fractional = good.clone();
    fractional[5] = 0.5;
    assert!(matches!(
        decode_action(schema, &action, Some(&fractional), &params),
        Err(DecisioningError::InvalidMask(_))
    ));
    let mut no_trade_blocked = good.clone();
    no_trade_blocked[0] = 0.0;
    assert!(matches!(
        decode_action(schema, &action, Some(&no_trade_blocked), &params),
        Err(DecisioningError::InvalidMask(_))
    ));
    let mut nan_mask = good;
    nan_mask[7] = f32::NAN;
    assert!(matches!(
        decode_action(schema, &action, Some(&nan_mask), &params),
        Err(DecisioningError::InvalidMask(_))
    ));
}

#[test]
fn finite_out_of_range_values_are_clipped_on_the_environment_path() {
    // The reference clips finite values to [-1, 1] before decoding. A value of 1.5 at the risk
    // coordinate therefore selects the top of the risk range, not an error.
    let schema = OverlaySchema::new(OverlayFlags::default()).expect("valid");
    let params = overlay_params();
    let top = decode_overlay(&schema, &[1.0, 1.0, 1.0, 1.0, 1.0], &params).expect("decodes");
    let clipped = decode_overlay(&schema, &[1.0, 1.0, 1.5, 1.0, 1.0], &params).expect("decodes");
    assert_eq!(clipped.risk_frac, top.risk_frac);
    assert_eq!(clipped.risk_frac, 0.02);
}

#[test]
fn box_decoding_is_monotone_over_the_unit_interval() {
    fixed_runner()
        .run(
            &(prop::collection::vec(-1.0_f64..=1.0, 2..64)),
            |mut values| {
                values.sort_by(f64::total_cmp);
                let ids: Vec<usize> = values
                    .iter()
                    .map(|value| id_from_box(*value).expect("in range"))
                    .collect();
                prop_assert!(ids.windows(2).all(|pair| pair[0] <= pair[1]));
                prop_assert!(ids.iter().all(|id| *id < TRADE_SETUP_CATEGORY_COUNT));
                Ok(())
            },
        )
        .unwrap();
}
