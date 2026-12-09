//! Source-time identity of trade-setup candidates (`features/context/trade_setup_candidates.py`:
//! `trade_setup_candidate_event_identities` and `trade_setup_candidate_event_time_fields`, with
//! their private helpers `_event_time_fields`, `_time_values` and the activity gate).
//!
//! The Python reference reads a feature row of arbitrary Python objects. This port reads typed
//! cells instead: [`FeatureCell::Missing`] is `None` or NaN, [`FeatureCell::Invalid`] is a value
//! that Python cannot read as a float, and [`FeatureCell::Number`] is any float (infinities
//! included). A column that is absent from the row is absent from the [`FeatureRow`] map.
//!
//! Failure policy: an out-of-range category, or the NO_TRADE category, is refused, as the
//! reference raises. A source time whose nanosecond value does not fit `i64` is refused: the
//! reference keeps an arbitrary-precision integer there, so this is a recorded divergence pinned
//! by `tests/integration/parity/test_native_event_identity_fixture.py`, not a repair.
//!
//! The steps are pinned by `tests/fixtures/parity/native/decisioning/event_identity_v1.json`, which the Python reference
//! generates.

use std::collections::HashMap;

use crate::trade_setup::{candidate, Candidate};
use crate::{DecisioningError, NO_TRADE_ID, TRADE_SETUP_CATEGORY_COUNT};

/// Version string of the identity algorithm, as in the Python reference.
pub const EVENT_IDENTITY_VERSION: &str = "candidate-scoped-source-time-identity.v1";

/// One feature value of a row: a missing value, a value Python cannot read as a float, or a float.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FeatureCell {
    /// `None` or NaN in the reference.
    Missing,
    /// A non-numeric value in the reference.
    Invalid,
    /// A float, which may be infinite.
    Number(f64),
}

/// A feature row: each present column maps to its duplicate-column values (one value for an
/// ordinary column).
pub type FeatureRow = HashMap<String, Vec<FeatureCell>>;

/// Status of one active candidate's identity, as in the reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityStatus {
    /// Every source time resolved unambiguously.
    Identified,
    /// At least one source time is missing and none is conflicting.
    MissingSourceEventTime,
    /// At least one source time is partial, conflicting or invalid.
    ConflictingSourceEventTimes,
}

impl IdentityStatus {
    /// Canonical name, as in the reference.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identified => "identified",
            Self::MissingSourceEventTime => "missing_source_event_time",
            Self::ConflictingSourceEventTimes => "conflicting_source_event_times",
        }
    }
}

/// Source-time identity of one active candidate on one row.
#[derive(Debug, Clone, PartialEq)]
pub struct EventIdentity {
    pub candidate_id: usize,
    pub source_event_id: Option<String>,
    pub source_event_times_ns: Vec<(String, i64)>,
    pub status: IdentityStatus,
}

/// Classification of one source-time column, as in `_time_values`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimeState {
    Valid,
    Missing,
    Partial,
    Conflicting,
    Invalid,
}

/// Source timestamp columns of a category, each with its conversion to nanoseconds.
///
/// Refuses the NO_TRADE category and any identifier outside the catalog.
pub fn event_time_fields(candidate_id: usize) -> Result<Vec<(String, i64)>, DecisioningError> {
    if candidate_id == NO_TRADE_ID {
        return Err(DecisioningError::InvalidParameter(
            "NO_TRADE has no source-event timestamp fields",
        ));
    }
    fields_for(&candidate(candidate_id)?)
}

pub(crate) fn fields_for(entry: &Candidate) -> Result<Vec<(String, i64)>, DecisioningError> {
    let (Some(idea), Some(timeframe)) = (entry.idea, entry.timeframe) else {
        return Err(DecisioningError::InvalidParameter(
            "NO_TRADE has no source-event timestamp fields",
        ));
    };
    let is_m1 = timeframe == "M1";
    let prefix = if is_m1 {
        String::new()
    } else {
        format!("{timeframe}_")
    };
    let side = if entry.direction == 1 { "bull" } else { "bear" };
    let names: Vec<(String, i64)> = match idea {
        "po3" => {
            // M1 PO3 reads the shared aligned IFVG origin; other timeframes carry their own.
            let origin = if is_m1 {
                format!("ifvg_{side}_fvg_origin_time_ns")
            } else {
                "po3_ifvg_fvg_origin_time_ns".to_string()
            };
            vec![
                ("po3_sweep_time_ns".to_string(), 1),
                ("po3_reclaim_time_ns".to_string(), 1),
                (format!("ifvg_{side}_confirmed_at_time_ns"), 1),
                (origin, 1),
            ]
        }
        "order_block" => vec![
            (format!("ob_{side}_origin_time_ms"), 1_000_000),
            (format!("ob_{side}_retest_confirmed_at_time_ns"), 1),
        ],
        "standard_deviation" => vec![
            ("standard_deviation_leg_start_time_ns".to_string(), 1),
            ("standard_deviation_leg_end_time_ns".to_string(), 1),
        ],
        "fvg_retest" => vec![
            (format!("fvg_{side}_retest_confirmed_at_time_ns"), 1),
            (format!("fvg_{side}_retest_origin_time_ns"), 1),
        ],
        "ifvg_retest" => vec![
            (format!("ifvg_{side}_confirmed_at_time_ns"), 1),
            (format!("ifvg_{side}_retest_confirmed_at_time_ns"), 1),
            (format!("ifvg_{side}_fvg_origin_time_ns"), 1),
        ],
        "ifvg_unretested" => {
            // This family carries no timeframe prefix, as in the reference.
            return Ok(vec![
                (format!("ifvg_{side}_confirmed_at_time_ns"), 1),
                (format!("ifvg_{side}_fvg_origin_time_ns"), 1),
            ]);
        }
        _ => return Err(DecisioningError::UnknownSemantics),
    };
    Ok(names
        .into_iter()
        .map(|(name, scale)| (format!("{prefix}{name}"), scale))
        .collect())
}

/// Normalizes one source-time column to distinct nanosecond keys, as in `_time_values`.
///
/// An invalid value ends the scan at once, as the reference returns on its first invalid item.
pub(crate) fn time_values(
    cells: &[FeatureCell],
    scale: i64,
) -> Result<(Vec<i64>, TimeState), DecisioningError> {
    let mut result: Vec<i64> = Vec::new();
    let mut saw_missing = false;
    for cell in cells {
        match *cell {
            FeatureCell::Missing => saw_missing = true,
            FeatureCell::Invalid => return Ok((Vec::new(), TimeState::Invalid)),
            FeatureCell::Number(value) => {
                if !value.is_finite() {
                    return Ok((Vec::new(), TimeState::Invalid));
                }
                // Python rounds half to even, then converts to an integer.
                let scaled = (value * scale as f64).round_ties_even();
                if !scaled.is_finite()
                    || !(-9.223_372_036_854_776e18..9.223_372_036_854_776e18).contains(&scaled)
                {
                    return Err(DecisioningError::InvalidCandidate(
                        "source event time is outside the i64 nanosecond range",
                    ));
                }
                let timestamp_ns = scaled as i64;
                if !result.contains(&timestamp_ns) {
                    result.push(timestamp_ns);
                }
            }
        }
    }
    if result.is_empty() {
        let state = if saw_missing {
            TimeState::Missing
        } else {
            TimeState::Invalid
        };
        return Ok((Vec::new(), state));
    }
    let state = if saw_missing {
        TimeState::Partial
    } else if result.len() > 1 {
        TimeState::Conflicting
    } else {
        TimeState::Valid
    };
    Ok((result, state))
}

/// Feature column that gates a category: `entry_idea_<idea>_<timeframe>_<long|short>`.
fn gate_column(entry: &Candidate) -> String {
    let side = if entry.direction == 1 {
        "long"
    } else {
        "short"
    };
    format!(
        "entry_idea_{}_{}_{side}",
        entry.idea.unwrap_or_default(),
        entry.timeframe.unwrap_or_default()
    )
}

/// A column is active when some value is finite and positive; an absent column is inactive.
fn is_active(cells: Option<&Vec<FeatureCell>>) -> bool {
    cells.is_some_and(|cells| {
        cells.iter().any(
            |cell| matches!(cell, FeatureCell::Number(value) if value.is_finite() && *value > 0.0),
        )
    })
}

/// Source-event identities of the active candidates of one row, as in
/// `trade_setup_candidate_event_identities`.
///
/// With `candidate_ids` of `None`, every active executable category is resolved in catalog
/// order. With `Some`, each identifier is resolved once, in the order given, when it is active;
/// NO_TRADE is skipped, and an identifier outside the catalog is refused.
pub fn candidate_event_identities(
    row: &FeatureRow,
    candidate_ids: Option<&[usize]>,
) -> Result<Vec<EventIdentity>, DecisioningError> {
    let candidates: Vec<Candidate> = match candidate_ids {
        None => (1..TRADE_SETUP_CATEGORY_COUNT)
            .map(candidate)
            .collect::<Result<Vec<_>, _>>()?,
        Some(ids) => {
            let mut unique: Vec<usize> = Vec::new();
            for &id in ids {
                if id >= TRADE_SETUP_CATEGORY_COUNT {
                    return Err(DecisioningError::UnknownCategory(id as i64));
                }
                if id != NO_TRADE_ID && !unique.contains(&id) {
                    unique.push(id);
                }
            }
            unique
                .into_iter()
                .map(candidate)
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    let active: Vec<Candidate> = candidates
        .into_iter()
        .filter(|entry| is_active(row.get(&gate_column(entry))))
        .collect();

    let mut identities = Vec::with_capacity(active.len());
    for entry in active {
        let mut resolved: Vec<(String, i64)> = Vec::new();
        let mut conflict = false;
        let mut missing = false;
        for (column, scale) in fields_for(&entry)? {
            let Some(cells) = row.get(&column) else {
                missing = true;
                continue;
            };
            let (values, state) = time_values(cells, scale)?;
            match state {
                TimeState::Partial | TimeState::Conflicting | TimeState::Invalid => conflict = true,
                TimeState::Missing => missing = true,
                TimeState::Valid => resolved.push((column, values[0])),
            }
        }
        let status = if conflict {
            IdentityStatus::ConflictingSourceEventTimes
        } else if missing {
            IdentityStatus::MissingSourceEventTime
        } else {
            IdentityStatus::Identified
        };
        let source_event_id = (status == IdentityStatus::Identified).then(|| {
            let key = resolved
                .iter()
                .map(|(name, value)| format!("{name}={value}"))
                .collect::<Vec<_>>()
                .join(":");
            format!(
                "{EVENT_IDENTITY_VERSION}:{}:{}:{}:{key}",
                entry.idea.unwrap_or_default(),
                entry.timeframe.unwrap_or_default(),
                entry.direction
            )
        });
        identities.push(EventIdentity {
            candidate_id: entry.id,
            source_event_id,
            source_event_times_ns: resolved,
            status,
        });
    }
    Ok(identities)
}

/// Ledger record of one resolved identity, as `trade_setup_event_identity_record` serializes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentityRecord {
    /// Identity algorithm version, [`EVENT_IDENTITY_VERSION`].
    pub version: &'static str,
    /// Deterministic identifier, present only when every source time resolved.
    pub source_event_id: Option<String>,
    /// Canonical status name, as [`IdentityStatus::as_str`].
    pub status: &'static str,
    /// Source-time keys in identity order, normalized to integer nanoseconds.
    pub source_event_times_ns: Vec<(String, i64)>,
}

/// Ledger record of one identity, as `trade_setup_event_identity_record`.
///
/// An absent identity serializes to the empty mapping, which this returns as `None`. The record
/// is a pure copy of the identity fields: nothing is recomputed or refused.
pub fn trade_setup_event_identity_record(
    identity: Option<&EventIdentity>,
) -> Option<IdentityRecord> {
    identity.map(|identity| IdentityRecord {
        version: EVENT_IDENTITY_VERSION,
        source_event_id: identity.source_event_id.clone(),
        status: identity.status.as_str(),
        source_event_times_ns: identity.source_event_times_ns.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(entries: &[(&str, Vec<FeatureCell>)]) -> FeatureRow {
        entries
            .iter()
            .map(|(name, cells)| ((*name).to_string(), cells.clone()))
            .collect()
    }

    #[test]
    fn m1_standard_deviation_identifies_from_two_ns_columns() {
        let r = row(&[
            (
                "entry_idea_standard_deviation_M1_long",
                vec![FeatureCell::Number(1.0)],
            ),
            (
                "standard_deviation_leg_start_time_ns",
                vec![FeatureCell::Number(1_700_000_000_000_000_000.0)],
            ),
            (
                "standard_deviation_leg_end_time_ns",
                vec![FeatureCell::Number(1_700_000_060_000_000_000.0)],
            ),
        ]);
        let found = candidate_event_identities(&r, None).expect("valid row");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].status, IdentityStatus::Identified);
        assert_eq!(
            found[0].source_event_id.as_deref(),
            Some("candidate-scoped-source-time-identity.v1:standard_deviation:M1:1:standard_deviation_leg_start_time_ns=1700000000000000000:standard_deviation_leg_end_time_ns=1700000060000000000")
        );
    }

    #[test]
    fn order_block_converts_milliseconds_and_flags_conflicts() {
        let r = row(&[
            (
                "entry_idea_order_block_M5_short",
                vec![FeatureCell::Number(2.0)],
            ),
            (
                "M5_ob_bear_origin_time_ms",
                vec![FeatureCell::Number(1.0), FeatureCell::Number(2.0)],
            ),
            (
                "M5_ob_bear_retest_confirmed_at_time_ns",
                vec![FeatureCell::Number(5.0)],
            ),
        ]);
        let found =
            candidate_event_identities(&r, Some(&[candidate_id_for("order_block", "M5", -1)]))
                .expect("valid row");
        assert_eq!(found[0].status, IdentityStatus::ConflictingSourceEventTimes);
        assert_eq!(found[0].source_event_id, None);
    }

    #[test]
    fn partial_and_absent_sources_are_missing_or_conflicting_never_guessed() {
        assert_eq!(
            time_values(&[FeatureCell::Number(1.0), FeatureCell::Missing], 1)
                .expect("ok")
                .1,
            TimeState::Partial
        );
        assert_eq!(
            time_values(&[FeatureCell::Missing], 1).expect("ok").1,
            TimeState::Missing
        );
        assert_eq!(
            time_values(&[FeatureCell::Number(f64::INFINITY)], 1)
                .expect("ok")
                .1,
            TimeState::Invalid
        );
        assert_eq!(
            time_values(&[FeatureCell::Number(3.0), FeatureCell::Number(3.0)], 1)
                .expect("ok")
                .1,
            TimeState::Valid
        );
    }

    #[test]
    fn rounding_is_half_to_even_before_integer_conversion() {
        assert_eq!(
            time_values(&[FeatureCell::Number(2.5)], 1).expect("ok").0,
            vec![2]
        );
        assert_eq!(
            time_values(&[FeatureCell::Number(3.5)], 1).expect("ok").0,
            vec![4]
        );
    }

    #[test]
    fn inactive_gates_and_no_trade_produce_no_identity() {
        let r = row(&[("entry_idea_po3_M1_long", vec![FeatureCell::Number(0.0)])]);
        assert!(candidate_event_identities(&r, None)
            .expect("valid")
            .is_empty());
        assert!(candidate_event_identities(&r, Some(&[NO_TRADE_ID]))
            .expect("valid")
            .is_empty());
    }

    #[test]
    fn out_of_range_and_no_trade_fields_are_refused() {
        assert!(event_time_fields(NO_TRADE_ID).is_err());
        assert!(event_time_fields(TRADE_SETUP_CATEGORY_COUNT).is_err());
        assert!(candidate_event_identities(
            &FeatureRow::new(),
            Some(&[TRADE_SETUP_CATEGORY_COUNT])
        )
        .is_err());
    }

    #[test]
    fn source_time_outside_i64_is_refused() {
        assert!(time_values(&[FeatureCell::Number(1e30)], 1).is_err());
    }

    fn candidate_id_for(idea: &str, timeframe: &str, direction: i64) -> usize {
        crate::trade_setup::candidate_id(idea, timeframe, direction).expect("catalog entry")
    }
}
