//! Ordered observation coordinate names and version identifiers.
//!
//! Only names, order and widths are represented here. Observation assembly (the account-state
//! formulas and window gathers) stays in the Python reference until a benchmark justifies a
//! port; see the ledger entry for NATIVE-DECISIONING.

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
}
