//! Ordered observation coordinate names and version identifiers.
//!
//! Only names, order and widths are represented here, together with the check that a
//! `qrl_domain::abi` observation window carries one of these account schemas with the matching
//! width. Observation assembly (the account-state formulas and window gathers) stays in the
//! Python reference until a benchmark justifies a port; see the ledger entry for
//! NATIVE-DECISIONING.

use qrl_domain::abi::{observation_width, ObservationWindow, SchemaId};

use crate::DecisioningError;

/// Legacy six-coordinate account observation (`account-state-v1`).
pub const ACCOUNT_STATE_V1_VERSION: &str = "account-state-v1";
/// Current account observation (`account-state-v2`).
pub const ACCOUNT_STATE_V2_VERSION: &str = "account-state-v2";
/// Candidate-geometry observation version.
pub const CANDIDATE_GEOMETRY_OBSERVATION_VERSION: &str = "candidate-geometry-observation-v3";
/// Candidate-geometry feature version.
pub const CANDIDATE_GEOMETRY_FEATURE_VERSION: &str = "candidate-geometry-features-v2";

/// Entry lifecycle states, one-hot encoded in this order.
pub const ENTRY_STATES: [&str; 4] = ["FLAT", "CANDIDATE", "ARMED", "IN_POSITION"];

/// Coordinates of `account-state-v1`, in order.
pub const ACCOUNT_STATE_V1_COORDINATES: [&str; 6] = [
    "log_equity_over_initial",
    "position_direction",
    "open_pnl_over_initial",
    "unrealized_r_legacy",
    "initial_stop_width_over_price",
    "trailing_drawdown_pct",
];

/// Coordinates of `account-state-v2`, in order, before any entry-state one-hot.
pub const ACCOUNT_STATE_V2_COORDINATES: [&str; 28] = [
    "log_equity_over_initial",
    "position_direction",
    "open_pnl_over_initial",
    "unrealized_r",
    "trailing_drawdown_over_limit",
    "daily_loss_over_limit",
    "remaining_daily_loss_budget_over_limit",
    "loss_from_initial_over_limit",
    "remaining_max_loss_budget_over_limit",
    "planned_risk_over_limit",
    "initial_stop_distance_over_price",
    "active_sl_headroom_over_initial_risk",
    "remaining_size_fraction",
    "position_age_over_scale",
    "tp1_hit",
    "tp2_hit",
    "tp3_hit",
    "distance_to_tp1_over_initial_risk",
    "distance_to_tp2_over_initial_risk",
    "distance_to_tp3_over_initial_risk",
    "sl_mode_fixed",
    "sl_mode_breakeven",
    "sl_mode_trailing",
    "tp_mode_fixed",
    "tp_mode_breakeven",
    "tp_mode_trailing",
    "exit_mode_structural",
    "exit_mode_ema",
];

/// Candidate-geometry feature names, in order.
pub const CANDIDATE_GEOMETRY_FEATURE_NAMES: [&str; 16] = [
    "direction",
    "entry_type_limit",
    "entry_price_offset_atr",
    "source_zone_low_offset_atr",
    "source_zone_high_offset_atr",
    "atr_over_reference_price",
    "spread_atr",
    "round_trip_cost_atr",
    "minimum_stop_distance_atr",
    "maximum_stop_distance_atr",
    "minimum_target_distance_atr",
    "maximum_target_distance_atr",
    "limit_ttl_fraction",
    "candidate_age_fraction",
    "session_close_time_fraction",
    "source_zone_width_atr",
];

/// Candidate entry hypotheses, in slot order.
pub const CANDIDATE_GEOMETRY_ENTRY_TYPES: [&str; 2] = ["market", "limit"];

/// Slow-regime coordinates (completed D1 technical features), in order.
pub const REGIME_FEATURES: [&str; 7] = [
    "D1_ret_5",
    "D1_ret_30",
    "D1_ema_21_dist",
    "D1_ema_50_dist",
    "D1_ema_200_dist",
    "D1_adx",
    "D1_realized_vol",
];

/// Coordinate names of an ABI account-state schema.
pub fn account_coordinates(schema: SchemaId) -> Result<&'static [&'static str], DecisioningError> {
    match schema {
        SchemaId::AccountStateV1 => Ok(&ACCOUNT_STATE_V1_COORDINATES),
        SchemaId::AccountStateV2 => Ok(&ACCOUNT_STATE_V2_COORDINATES),
        other => Err(DecisioningError::UnsupportedObservationSchema(
            other.as_str(),
        )),
    }
}

/// Parses a schema identity string and keeps only the account-state schemas.
pub fn parse_account_schema(text: &str) -> Result<SchemaId, DecisioningError> {
    match SchemaId::parse(text) {
        Some(schema) => account_coordinates(schema).map(|_| schema),
        None => Err(DecisioningError::UnsupportedObservationSchema(
            "unrecognised",
        )),
    }
}

/// Checks that an ABI observation window carries an account schema with that schema's width.
///
/// The ABI constructor already validates the window; this check pins the decisioning
/// coordinate tables to the same identity and width before any decoder reads the window.
pub fn verify_account_window(window: &ObservationWindow) -> Result<SchemaId, DecisioningError> {
    let schema = window.schema();
    let names = account_coordinates(schema)?;
    if observation_width(schema) != Some(names.len()) {
        return Err(DecisioningError::WidthMismatch {
            expected: names.len(),
            found: observation_width(schema).unwrap_or(0),
        });
    }
    if window.width() != names.len() {
        return Err(DecisioningError::WidthMismatch {
            expected: names.len(),
            found: window.width(),
        });
    }
    Ok(schema)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_match_the_documented_counts() {
        assert_eq!(ACCOUNT_STATE_V1_COORDINATES.len(), 6);
        assert_eq!(ACCOUNT_STATE_V2_COORDINATES.len(), 28);
        assert_eq!(CANDIDATE_GEOMETRY_FEATURE_NAMES.len(), 16);
    }

    #[test]
    fn names_are_unique_within_each_schema() {
        let unique = |names: &[&str]| {
            let mut sorted = names.to_vec();
            sorted.sort_unstable();
            sorted.windows(2).all(|pair| pair[0] != pair[1])
        };
        assert!(unique(&ACCOUNT_STATE_V1_COORDINATES));
        assert!(unique(&ACCOUNT_STATE_V2_COORDINATES));
        assert!(unique(&CANDIDATE_GEOMETRY_FEATURE_NAMES));
    }

    #[test]
    fn account_schemas_are_the_only_schemas_accepted_here() {
        assert_eq!(
            account_coordinates(SchemaId::AccountStateV1).unwrap().len(),
            6
        );
        assert_eq!(
            account_coordinates(SchemaId::AccountStateV2).unwrap().len(),
            28
        );
        assert!(account_coordinates(SchemaId::FeatureRowV1).is_err());
        assert_eq!(
            parse_account_schema("account-state-v2"),
            Ok(SchemaId::AccountStateV2)
        );
        assert!(parse_account_schema("feature-row.v1").is_err());
        assert!(parse_account_schema("not-a-schema").is_err());
    }

    #[test]
    fn abi_widths_agree_with_the_coordinate_tables() {
        assert_eq!(
            observation_width(SchemaId::AccountStateV1),
            Some(ACCOUNT_STATE_V1_COORDINATES.len())
        );
        assert_eq!(
            observation_width(SchemaId::AccountStateV2),
            Some(ACCOUNT_STATE_V2_COORDINATES.len())
        );
    }

    #[test]
    fn an_abi_window_is_verified_against_its_account_schema() {
        use qrl_domain::abi::{Column, ObservationWindowColumns};
        let width = ACCOUNT_STATE_V1_COORDINATES.len();
        let mut values = vec![0.0_f32; 3 * width];
        for (slot, value) in values[width..].iter_mut().enumerate() {
            *value = slot as f32;
        }
        let window = ObservationWindow::try_new(
            "account-state-v1",
            ObservationWindowColumns {
                values: Column::matrix(3, width, values),
                mask: Column::vector(vec![0, 1, 1]),
            },
        )
        .unwrap();
        assert_eq!(verify_account_window(&window), Ok(SchemaId::AccountStateV1));
        // The ABI rejects a feature-row identity before any decoder sees it.
        let rejected = ObservationWindow::try_new(
            "feature-row.v1",
            ObservationWindowColumns {
                values: Column::matrix(3, width, vec![0.0; 3 * width]),
                mask: Column::vector(vec![0, 1, 1]),
            },
        );
        assert!(rejected.is_err());
    }
}
