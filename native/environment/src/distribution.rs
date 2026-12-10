//! Distribution strategy (NATIVE-ENVIRONMENT, strategy predicates, D-44): `trading/strategies/distribution.py::
//! DistributionStrategy`, with its context direction, `distribution_ready` (all three entry modes) and the
//! evidence of `simulation/entry_evidence.py::build_entry_evidence` for it.
//!
//! The strategy reads exact column names (no suffix matching). The caller resolves each column to its value,
//! with the reference default when the column is absent (0.0, or -1.0 for the IFVG ages); NaN stays NaN and
//! takes the reference's branch on it.

use crate::baseline_evidence::BaselineInputs;
use crate::dataset::EntryFlags;

/// The entry mode of the distribution strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistributionMode {
    /// The default: a distribution after the IFVG.
    Legacy,
    /// The IFVG confirmation (or the per-side confirmation) must hold.
    ConfirmedFirstEligible,
    /// A retest of the IFVG on a candidate age.
    ConfirmedRetest,
}

/// The resolved column values of one bar that the distribution strategy reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistributionRow {
    pub po3_distribution: f64,
    pub po3_distribution_direction: f64,
    pub htf_day_bias: f64,
    pub po3_distribution_after_ifvg: f64,
    pub po3_ifvg_confirmed: f64,
    pub ifvg_bull_confirmed: f64,
    pub ifvg_bear_confirmed: f64,
    pub ifvg_retest_bull: f64,
    pub ifvg_retest_bear: f64,
    pub ifvg_bull_age: f64,
    pub ifvg_bear_age: f64,
}

impl Default for DistributionRow {
    fn default() -> Self {
        Self {
            po3_distribution: 0.0,
            po3_distribution_direction: 0.0,
            htf_day_bias: 0.0,
            po3_distribution_after_ifvg: 0.0,
            po3_ifvg_confirmed: 0.0,
            ifvg_bull_confirmed: 0.0,
            ifvg_bear_confirmed: 0.0,
            ifvg_retest_bull: 0.0,
            ifvg_retest_bear: 0.0,
            ifvg_bull_age: -1.0,
            ifvg_bear_age: -1.0,
        }
    }
}

/// The strategy settings the readiness rule reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DistributionConfig {
    pub mode: DistributionMode,
    pub candidate_max_age_bars: i64,
}

/// `distribution_ready`: a distribution bar after the matching inverse gap, on the side's bias.
pub fn distribution_ready(
    row: &DistributionRow,
    config: DistributionConfig,
    direction: i8,
) -> bool {
    if direction != 1 && direction != -1 {
        return false;
    }
    // Python `float(x or 0.0) <= 0.0`: NaN is not <= 0, so it passes this check.
    if row.po3_distribution <= 0.0 {
        return false;
    }
    let dist = row.po3_distribution_direction;
    let bias = row.htf_day_bias;
    if !dist.is_finite() || !bias.is_finite() || dist == 0.0 || bias == 0.0 {
        return false;
    }
    let sign = |value: f64| if value > 0.0 { 1 } else { -1 };
    if sign(dist) != direction || sign(bias) != direction {
        return false;
    }
    let (ifvg_confirmed, retest, age) = if direction == 1 {
        (
            row.ifvg_bull_confirmed,
            row.ifvg_retest_bull,
            row.ifvg_bull_age,
        )
    } else {
        (
            row.ifvg_bear_confirmed,
            row.ifvg_retest_bear,
            row.ifvg_bear_age,
        )
    };
    match config.mode {
        DistributionMode::ConfirmedFirstEligible => {
            if row.po3_ifvg_confirmed > 0.0 {
                true
            } else {
                ifvg_confirmed > 0.0
            }
        }
        DistributionMode::ConfirmedRetest => {
            if row.po3_distribution_after_ifvg <= 0.0 {
                return false;
            }
            if retest <= 0.0 {
                return false;
            }
            1.0 <= age && age <= config.candidate_max_age_bars as f64
        }
        DistributionMode::Legacy => row.po3_distribution_after_ifvg > 0.0,
    }
}

/// `DistributionStrategy.context_direction`: long when the long distribution is ready, else short.
pub fn distribution_context(row: &DistributionRow, config: DistributionConfig) -> i8 {
    if distribution_ready(row, config, 1) {
        1
    } else if distribution_ready(row, config, -1) {
        -1
    } else {
        0
    }
}

/// The evidence of the distribution strategy: the setup is the context direction (it has no entry-setup
/// predicate), the distribution arm is its readiness on the final direction, and the direction follows the
/// idea counts and retests when the context is flat.
pub fn distribution_evidence(
    row: &DistributionRow,
    config: DistributionConfig,
    inputs: BaselineInputs,
    candidate: Option<i8>,
) -> EntryFlags {
    let in_side = |direction: i8| direction == 1 || direction == -1;
    let context = distribution_context(row, config);
    let mut setup_matches = in_side(context);
    let mut direction = context;
    if !in_side(direction) {
        direction = if inputs.idea_long != inputs.idea_short {
            if inputs.idea_long {
                1
            } else {
                -1
            }
        } else if inputs.bull_retest && !inputs.bear_retest {
            1
        } else if inputs.bear_retest && !inputs.bull_retest {
            -1
        } else {
            0
        };
    }
    let active_ideas = match direction {
        1 => inputs.ideas_active_long,
        -1 => inputs.ideas_active_short,
        _ => false,
    };
    setup_matches = setup_matches || active_ideas;
    let distribution_arm = in_side(direction) && distribution_ready(row, config, direction);
    let retest_confirmed =
        (direction == 1 && inputs.bull_retest) || (direction == -1 && inputs.bear_retest);
    let invalidated = (inputs.sweep_low && inputs.sweep_high)
        || (inputs.swing_low_event && inputs.swing_high_event)
        || (inputs.bull_retest && inputs.bear_retest)
        || (inputs.idea_long && inputs.idea_short);
    let arm_condition = setup_matches
        || retest_confirmed
        || distribution_arm
        || candidate.is_some_and(|live| direction == live);
    EntryFlags {
        evidence_detected: setup_matches,
        invalidated,
        arm_condition,
        retest_confirmed,
        direction: i64::from(direction),
    }
}
