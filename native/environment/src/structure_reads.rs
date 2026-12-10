//! Structural value reads of the PO3/IFVG and distribution strategies (NATIVE-ENVIRONMENT, D-45): the stop
//! reference (`sl_reference`) and the named target candidates (`target_candidates`). Each is a read of named
//! levels with the reference's finiteness rule: a non-finite level is absent (the stop reference) or NaN (the
//! target candidates). The caller resolves each column (absent is NaN).

/// `sl_reference` of the PO3/IFVG strategy: the manipulation low for a long, the high for a short.
pub fn po3_sl_reference(
    direction: i8,
    manipulation_low: f64,
    manipulation_high: f64,
) -> Option<f64> {
    let level = if direction == 1 {
        manipulation_low
    } else {
        manipulation_high
    };
    level.is_finite().then_some(level)
}

/// `sl_reference` of the distribution strategy: the swept low for a long, the swept high for a short.
pub fn distribution_sl_reference(
    direction: i8,
    sweep_low_level: f64,
    sweep_high_level: f64,
) -> Option<f64> {
    let level = if direction == 1 {
        sweep_low_level
    } else {
        sweep_high_level
    };
    level.is_finite().then_some(level)
}

/// `target_candidates` of both strategies: the long side reads the sweep high and the previous day high; the
/// short side reads the sweep low and the previous day low. Non-finite levels are NaN.
pub fn target_candidates(
    direction: i8,
    sweep_high_level: f64,
    sweep_low_level: f64,
    prev_day_high: f64,
    prev_day_low: f64,
) -> [(&'static str, f64); 2] {
    let finite = |value: f64| if value.is_finite() { value } else { f64::NAN };
    if direction == 1 {
        [
            ("buyside_liquidity", finite(sweep_high_level)),
            ("previous_day_high_low", finite(prev_day_high)),
        ]
    } else {
        [
            ("sellside_liquidity", finite(sweep_low_level)),
            ("previous_day_high_low", finite(prev_day_low)),
        ]
    }
}
