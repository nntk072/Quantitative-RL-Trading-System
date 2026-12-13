//! Baseline entry evidence (NATIVE-ENVIRONMENT, strategy predicates, D-39): the evidence of
//! `simulation/entry_evidence.py::build_entry_evidence` for the baseline strategy. The baseline has a flat
//! context direction, no setup predicate and no distribution check, so the evidence follows the feature
//! flags, the entry-idea counts and the live candidate only.
//!
//! The per-bar inputs are the named feature flags, derived by the caller (`flagged` in Python): the retest,
//! sweep and swing events, the entry-idea counts, and whether each side's entry-idea context has any idea.
//! The candidate is the entry-state machine's, passed at observation time.

use crate::dataset::EntryFlags;

/// The per-bar inputs of the baseline evidence, as the caller derives them from the feature row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BaselineInputs {
    /// `ifvg_retest_bull` or `fvg_retest_bull` is positive.
    pub bull_retest: bool,
    /// `ifvg_retest_bear` or `fvg_retest_bear` is positive.
    pub bear_retest: bool,
    pub sweep_low: bool,
    pub sweep_high: bool,
    pub swing_low_event: bool,
    pub swing_high_event: bool,
    /// `entry_idea_long_count` is positive.
    pub idea_long: bool,
    /// `entry_idea_short_count` is positive.
    pub idea_short: bool,
    /// The long side's entry-idea context has at least one idea.
    pub ideas_active_long: bool,
    /// The short side's entry-idea context has at least one idea.
    pub ideas_active_short: bool,
}

/// The evidence flags of one bar, as `build_entry_evidence` returns them for the baseline strategy.
/// `state_machine_enabled` and `candidate` come from the entry-state machine.
pub fn baseline_flags(
    inputs: BaselineInputs,
    state_machine_enabled: bool,
    candidate: Option<i8>,
) -> EntryFlags {
    let in_side = |direction: i8| direction == 1 || direction == -1;
    // The direction from the entry-idea counts, then from the retest flags.
    let mut direction: i8 = if inputs.idea_long != inputs.idea_short {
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
    let baseline_sweep_setup =
        state_machine_enabled && inputs.sweep_low != inputs.sweep_high && !in_side(direction);
    if !in_side(direction) && baseline_sweep_setup {
        direction = if inputs.sweep_low { 1 } else { -1 };
    }
    if !in_side(direction) {
        if let Some(live) = candidate {
            direction = live;
        }
    }
    let mut setup_matches = baseline_sweep_setup && in_side(direction);
    let retest_confirmed =
        (direction == 1 && inputs.bull_retest) || (direction == -1 && inputs.bear_retest);
    let active_ideas = match direction {
        1 => inputs.ideas_active_long,
        -1 => inputs.ideas_active_short,
        _ => false,
    };
    setup_matches = setup_matches || active_ideas;
    let invalidated = (inputs.sweep_low && inputs.sweep_high)
        || (inputs.swing_low_event && inputs.swing_high_event)
        || (inputs.bull_retest && inputs.bear_retest)
        || (inputs.idea_long && inputs.idea_short);
    let arm_condition =
        setup_matches || retest_confirmed || candidate.is_some_and(|live| direction == live);
    EntryFlags {
        evidence_detected: setup_matches,
        invalidated,
        arm_condition,
        retest_confirmed,
        direction: i64::from(direction),
    }
}
