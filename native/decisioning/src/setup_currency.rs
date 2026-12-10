//! Liveness of a resting order's source setup: `features/context/trade_setup_candidates.py`'s
//! `trade_setup_event_is_current`, with its helpers `_numeric_values`, `_all_values_are_active`
//! and `_signal_value`.
//!
//! The reference reads a pandas row of arbitrary Python objects. This port reads the typed
//! [`FeatureRow`] of [`crate::event_identity`] (see that module for the cell encoding), and reuses
//! its source-time normalizer and field table, so the identity and the currency check cannot
//! disagree about a column.
//!
//! The check returns one reason for a stale setup, in the reference's order: an unavailable
//! identity, an unavailable state column, an invalidated state, or a replaced source time. A
//! source time outside `i64` is refused by the shared normalizer; the reference keeps the integer
//! and reports `source_setup_replaced` (a recorded divergence, pinned by
//! `tests/integration/parity/test_native_setup_currency_fixture.py`).
//!
//! The checks are pinned by `tests/fixtures/parity/native/decisioning/setup_currency_v1.json`, which the Python reference
//! generates. The identity's candidate identifier is a `usize`, so the reference's negative
//! identifiers, which it reports as unavailable, cannot be expressed here and are not in the
//! fixture.

use std::collections::HashMap;

use crate::event_identity::{
    fields_for, time_values, EventIdentity, FeatureCell, FeatureRow, IdentityStatus, TimeState,
};
use crate::trade_setup::candidate;
use crate::{DecisioningError, NO_TRADE_ID, TRADE_SETUP_CATEGORY_COUNT};

/// Why a source setup is no longer current, as the reference's reason codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaleReason {
    /// The identity is absent, unresolved, empty, or names no executable category.
    IdentityUnavailable,
    /// A source-time or state column the setup needs is absent from the row.
    StateUnavailable,
    /// A source time is missing, partial, conflicting or invalid, or a state column is not active.
    Invalidated,
    /// A source time resolves to a different value than the submission.
    Replaced,
}

impl StaleReason {
    /// Reason code, as in the reference.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IdentityUnavailable => "source_setup_identity_unavailable",
            Self::StateUnavailable => "source_setup_state_unavailable",
            Self::Invalidated => "source_setup_invalidated",
            Self::Replaced => "source_setup_replaced",
        }
    }
}

/// Result of the currency check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupCurrency {
    /// The source setup is still active on the row.
    Current,
    /// The source setup is no longer current, for the given reason.
    Stale(StaleReason),
}

impl SetupCurrency {
    /// The reference's `(current, reason)` pair, with an empty reason when current.
    pub const fn as_pair(self) -> (bool, &'static str) {
        match self {
            Self::Current => (true, ""),
            Self::Stale(reason) => (false, reason.as_str()),
        }
    }
}

/// Whether every value is finite and on the candidate's side, as the reference's direction test.
/// An empty column fails.
fn direction_agrees(cells: &[FeatureCell], direction: i64) -> bool {
    !cells.is_empty()
        && cells.iter().all(|cell| {
            matches!(cell, FeatureCell::Number(value)
                if value.is_finite() && value * (direction as f64) > 0.0)
        })
}

/// Whether every value is finite and positive, as the reference's `_all_values_are_active`.
/// An empty column fails.
fn all_active(cells: &[FeatureCell]) -> bool {
    !cells.is_empty()
        && cells.iter().all(
            |cell| matches!(cell, FeatureCell::Number(value) if value.is_finite() && *value > 0.0),
        )
}

fn stale(reason: StaleReason) -> SetupCurrency {
    SetupCurrency::Stale(reason)
}

/// Checks whether the source of a submitted setup remains active on a later row, as the
/// reference's `trade_setup_event_is_current`.
///
/// `identity` is the source identity captured at submission; `None` means it was never captured.
/// A retest-confirmation time (`*_retest_confirmed_at_time_ns`) that is missing alone is an event
/// pulse and does not end the source zone, as in the reference.
pub fn trade_setup_event_is_current(
    identity: Option<&EventIdentity>,
    row: &FeatureRow,
) -> Result<SetupCurrency, DecisioningError> {
    let unavailable = stale(StaleReason::IdentityUnavailable);
    let Some(identity) = identity else {
        return Ok(unavailable);
    };
    let has_source_id = matches!(&identity.source_event_id, Some(id) if !id.is_empty());
    if identity.status != IdentityStatus::Identified || !has_source_id {
        return Ok(unavailable);
    }
    if identity.candidate_id >= TRADE_SETUP_CATEGORY_COUNT || identity.candidate_id == NO_TRADE_ID {
        return Ok(unavailable);
    }
    let entry = candidate(identity.candidate_id)?;
    let (Some(idea), Some(timeframe)) = (entry.idea, entry.timeframe) else {
        return Ok(unavailable);
    };

    let fields = fields_for(&entry)?;
    // A dictionary of the identity's times: a repeated name keeps its last value, as in Python.
    let expected: HashMap<String, i64> = identity
        .source_event_times_ns
        .iter()
        .map(|(name, timestamp_ns)| (name.clone(), *timestamp_ns))
        .collect();
    if expected.len() != fields.len() || fields.iter().any(|(name, _)| !expected.contains_key(name))
    {
        return Ok(unavailable);
    }

    let prefix = if timeframe == "M1" {
        String::new()
    } else {
        format!("{timeframe}_")
    };
    let side = if entry.direction == 1 { "bull" } else { "bear" };
    // Only a pulse that the identity carries may be absent: the reference's
    // pulse_confirmation_fields.
    let pulse_field = match idea {
        "order_block" => Some(format!("{prefix}ob_{side}_retest_confirmed_at_time_ns")),
        "fvg_retest" => Some(format!("{prefix}fvg_{side}_retest_confirmed_at_time_ns")),
        "ifvg_retest" => Some(format!("{prefix}ifvg_{side}_retest_confirmed_at_time_ns")),
        _ => None,
    }
    .filter(|name| expected.contains_key(name));

    for (field, scale) in &fields {
        let Some(cells) = row.get(field) else {
            return Ok(stale(StaleReason::StateUnavailable));
        };
        let (values, state) = time_values(cells, *scale)?;
        if state == TimeState::Missing && pulse_field.as_deref() == Some(field.as_str()) {
            continue;
        }
        if state != TimeState::Valid {
            return Ok(stale(StaleReason::Invalidated));
        }
        if expected.get(field) != Some(&values[0]) {
            return Ok(stale(StaleReason::Replaced));
        }
    }

    let (active_columns, direction_column): (Vec<String>, Option<String>) = match idea {
        "po3" => (
            vec![
                format!("{prefix}po3_distribution_after_ifvg"),
                format!("{prefix}ifvg_{side}_active"),
            ],
            Some(format!("{prefix}po3_distribution_direction")),
        ),
        "order_block" => (vec![format!("{prefix}ob_{side}_active")], None),
        "fvg_retest" => (vec![format!("{prefix}fvg_{side}_active")], None),
        "ifvg_retest" | "ifvg_unretested" => (vec![format!("{prefix}ifvg_{side}_active")], None),
        "standard_deviation" => (
            vec![format!("{prefix}standard_deviation_leg_valid")],
            Some(format!("{prefix}standard_deviation_leg_direction")),
        ),
        _ => return Ok(stale(StaleReason::StateUnavailable)),
    };

    if let Some(direction_column) = &direction_column {
        let Some(cells) = row.get(direction_column) else {
            return Ok(stale(StaleReason::StateUnavailable));
        };
        if !direction_agrees(cells, entry.direction) {
            return Ok(stale(StaleReason::Invalidated));
        }
    }
    if active_columns
        .iter()
        .any(|column| !row.contains_key(column))
    {
        return Ok(stale(StaleReason::StateUnavailable));
    }
    let all_state_active = active_columns
        .iter()
        .all(|column| row.get(column).is_some_and(|cells| all_active(cells)));
    if !all_state_active {
        return Ok(stale(StaleReason::Invalidated));
    }
    Ok(SetupCurrency::Current)
}
