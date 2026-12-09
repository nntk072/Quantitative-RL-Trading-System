//! PO3/IFVG legacy context direction (NATIVE-ENVIRONMENT, strategy predicates, D-42): the default `legacy`
//! entry mode of `trading/strategies/po3_ifvg.py::PO3IFVGStrategy._independent_idea_direction`, with the
//! readiness rule `_po3_ready`.
//!
//! The flags are the reference's named-column matches, derived by the caller with the reference matcher
//! (`_any`, and the signed scan of the distribution direction). The rules here are the strategy's own.

/// The caller-derived flags of one bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Po3Flags {
    /// `po3_distribution_after_ifvg` is positive.
    pub dist_after_ifvg: bool,
    /// Some `po3_distribution_direction` column is positive (a long distribution).
    pub dist_long: bool,
    /// Some `po3_distribution_direction` column is negative (a short distribution).
    pub dist_short: bool,
    pub ifvg_bull_active: bool,
    pub ifvg_bear_active: bool,
    pub ob_bull_retest: bool,
    pub ob_bear_retest: bool,
    pub sd_long: bool,
    pub sd_short: bool,
    pub fvg_retest_bull: bool,
    pub ifvg_retest_bull: bool,
    pub fvg_retest_bear: bool,
    pub ifvg_retest_bear: bool,
    pub fvg_bull_active: bool,
    pub fvg_bear_active: bool,
}

/// `_po3_ready`: a same-leg post-IFVG distribution and a live IFVG on that side.
pub fn po3_ready(flags: Po3Flags, long: bool) -> bool {
    if !flags.dist_after_ifvg {
        return false;
    }
    let matching_distribution = if long {
        flags.dist_long
    } else {
        flags.dist_short
    };
    let live_ifvg = if long {
        flags.ifvg_bull_active
    } else {
        flags.ifvg_bear_active
    };
    matching_distribution && live_ifvg
}

/// `_independent_idea_direction`: the side with a PO3 readiness, an order-block retest, a standard-deviation
/// entry or a gap context wins; a tie (both or neither) is flat.
pub fn po3_legacy_direction(flags: Po3Flags, require_price_retest: bool) -> i8 {
    let long_gap = if require_price_retest {
        flags.fvg_retest_bull || flags.ifvg_retest_bull
    } else {
        flags.fvg_bull_active || flags.ifvg_bull_active
    };
    let short_gap = if require_price_retest {
        flags.fvg_retest_bear || flags.ifvg_retest_bear
    } else {
        flags.fvg_bear_active || flags.ifvg_bear_active
    };
    let long_idea = po3_ready(flags, true) || flags.ob_bull_retest || flags.sd_long || long_gap;
    let short_idea = po3_ready(flags, false) || flags.ob_bear_retest || flags.sd_short || short_gap;
    match (long_idea, short_idea) {
        (true, false) => 1,
        (false, true) => -1,
        _ => 0,
    }
}

/// The PO3/IFVG evidence flags of one bar (`build_entry_evidence` for the PO3 strategy). The context is the
/// selected mode's `context_direction`; the retest, sweep, swing and idea inputs are the baseline's
/// caller-derived flags; the candidate is the machine's.
pub fn po3_evidence(
    po3: Po3Flags,
    mode: Po3Mode,
    mode_inputs: Po3ModeInputs,
    inputs: crate::baseline_evidence::BaselineInputs,
    require_price_retest: bool,
    candidate: Option<i8>,
) -> crate::dataset::EntryFlags {
    let in_side = |direction: i8| direction == 1 || direction == -1;
    let context = po3_context_direction(mode, po3, mode_inputs, require_price_retest);
    // `entry_setup(row, context)` holds exactly when the context is a side.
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
    let retest_confirmed =
        (direction == 1 && inputs.bull_retest) || (direction == -1 && inputs.bear_retest);
    let invalidated = (inputs.sweep_low && inputs.sweep_high)
        || (inputs.swing_low_event && inputs.swing_high_event)
        || (inputs.bull_retest && inputs.bear_retest)
        || (inputs.idea_long && inputs.idea_short);
    let arm_condition =
        setup_matches || retest_confirmed || candidate.is_some_and(|live| direction == live);
    crate::dataset::EntryFlags {
        evidence_detected: setup_matches,
        invalidated,
        arm_condition,
        retest_confirmed,
        direction: i64::from(direction),
    }
}

/// The PO3/IFVG entry mode of the context direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Po3Mode {
    /// The default: the independent idea direction (`po3_legacy_direction`).
    Legacy,
    /// A confirmed IFVG with the distribution direction.
    ConfirmedFirstEligible,
    /// A confirmed IFVG first, else the retest on a candidate age.
    ConfirmedRetest,
    /// A fair-value-gap retest candidate.
    PreconfirmationExploratory,
}

impl Po3Mode {
    /// The mode named by its configuration value (`strategy.entry.mode`), or `None` when unknown.
    pub fn from_name(name: &str) -> Option<Po3Mode> {
        match name {
            "legacy" => Some(Po3Mode::Legacy),
            "confirmed_first_eligible" => Some(Po3Mode::ConfirmedFirstEligible),
            "confirmed_retest" => Some(Po3Mode::ConfirmedRetest),
            "preconfirmation_exploratory" => Some(Po3Mode::PreconfirmationExploratory),
            _ => None,
        }
    }
}

/// The caller-derived flags of the non-legacy modes. `age_ok_*` is the reference `_candidate_age_ok` for the side.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Po3ModeInputs {
    /// `po3_ifvg_confirmed` is positive.
    pub ifvg_confirmed: bool,
    /// `po3_distribution_direction` (its value, sign taken; NaN is not a direction).
    pub distribution_direction: f64,
    /// `po3_distribution_after_ifvg` is positive.
    pub after_ifvg: bool,
    /// `ifvg_retest_bull` (any matching column) is positive.
    pub ifvg_retest_bull: bool,
    pub ifvg_retest_bear: bool,
    pub age_ok_bull: bool,
    pub age_ok_bear: bool,
    /// `fvg_retest_bull` (any matching column) is positive.
    pub fvg_retest_bull: bool,
    pub fvg_retest_bear: bool,
}

fn sign_of(direction: f64) -> i8 {
    if !direction.is_finite() || direction == 0.0 {
        0
    } else if direction > 0.0 {
        1
    } else {
        -1
    }
}

/// `_confirmed_ifvg_direction`: the distribution sign when the IFVG is confirmed.
fn confirmed_direction(inputs: Po3ModeInputs) -> i8 {
    if !inputs.ifvg_confirmed {
        0
    } else {
        sign_of(inputs.distribution_direction)
    }
}

/// `_retest_direction`: the retest side on a candidate age, when it agrees with the distribution sign.
fn retest_direction(inputs: Po3ModeInputs) -> i8 {
    if !inputs.after_ifvg {
        return 0;
    }
    let sign = sign_of(inputs.distribution_direction);
    if sign == 0 {
        return 0;
    }
    let bull = inputs.ifvg_retest_bull && inputs.age_ok_bull;
    let bear = inputs.ifvg_retest_bear && inputs.age_ok_bear;
    let retest = if bull == bear {
        0
    } else if bull {
        1
    } else {
        -1
    };
    if retest == sign {
        retest
    } else {
        0
    }
}

/// `_fvg_candidate_direction`: the fair-value-gap retest side, flat when both or neither.
fn fvg_candidate_direction(inputs: Po3ModeInputs) -> i8 {
    if inputs.fvg_retest_bull == inputs.fvg_retest_bear {
        0
    } else if inputs.fvg_retest_bull {
        1
    } else {
        -1
    }
}

/// `PO3IFVGStrategy.context_direction` for each entry mode.
pub fn po3_context_direction(
    mode: Po3Mode,
    flags: Po3Flags,
    inputs: Po3ModeInputs,
    require_price_retest: bool,
) -> i8 {
    match mode {
        Po3Mode::Legacy => po3_legacy_direction(flags, require_price_retest),
        Po3Mode::ConfirmedFirstEligible => confirmed_direction(inputs),
        Po3Mode::ConfirmedRetest => {
            if confirmed_direction(inputs) != 0 {
                0
            } else {
                retest_direction(inputs)
            }
        }
        Po3Mode::PreconfirmationExploratory => fvg_candidate_direction(inputs),
    }
}
