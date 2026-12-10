//! Idea, timeframe, gap-reaction and stop-floor computation of `features/context/entry_ideas.py`:
//! `entry_idea_context` with `include_zones` off. The zone construction it feeds is
//! [`crate::entry_idea_zones`].
//!
//! The reference reads a pandas row (a Series), so a duplicate column contributes each of its
//! values. This port reads the typed [`FeatureRow`] of [`crate::event_identity`], where a name maps
//! to all of its cells in column order. A cell is read as a float only where the reference's
//! `float()` would succeed: [`FeatureCell::Missing`] and [`FeatureCell::Invalid`] are never
//! numbers, and infinities are numbers that the reference refuses where it converts them to an
//! integer.
//!
//! Failure policy: an infinite `ifvg_<side>_confirmation_tf_code` raises OverflowError in the
//! reference (`int(float(...))` is not caught there), so it is refused here, and only when the
//! confirmation is active, as the reference reads the code only then. A finite code outside the
//! `i64` range matches no timeframe in the reference and matches none here, because the
//! conversion saturates and no catalog code is that large.
//!
//! The reference's direction is `int(direction)`; this port takes an `i64`, and any direction
//! other than `1` or `-1` returns the empty context, as the reference does.
//!
//! The steps are pinned by `tests/fixtures/parity/native/decisioning/entry_idea_context_v1.json`, which the Python reference
//! generates.

use std::collections::{BTreeMap, BTreeSet};

use crate::entry_idea_zones::{first_present, number, po3_timeframe, positive, Side};
use crate::event_identity::{FeatureCell, FeatureRow};
use crate::trade_setup::IDEAS;
use crate::DecisioningError;

/// The reference's `_TIMEFRAMES`, lowest first. A timeframe's rank is its index.
const TIMEFRAMES: [&str; 9] = ["M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"];

/// Result of `entry_idea_context` without zones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdeaContext {
    /// Active ideas, in catalog order.
    pub ideas: Vec<&'static str>,
    /// Sorted (lexicographically, as the reference sorts) source timeframes of each active idea.
    /// An active idea always has at least one timeframe; `M1` is the default.
    pub timeframes: BTreeMap<&'static str, Vec<&'static str>>,
    /// Highest-ranked timeframe over all active ideas, or `M1` when none is active.
    pub stop_timeframe_floor: &'static str,
    /// Timeframes of the standard-deviation idea, ordered by rank.
    pub standard_deviation_timeframes: Vec<&'static str>,
    /// Gap reactions `FVG` and `IFVG`, each with its sorted timeframes. A label is absent when it
    /// has no timeframe.
    pub gap_reactions: BTreeMap<&'static str, Vec<&'static str>>,
}

impl IdeaContext {
    fn empty() -> Self {
        Self {
            ideas: Vec::new(),
            timeframes: BTreeMap::new(),
            stop_timeframe_floor: "M1",
            standard_deviation_timeframes: Vec::new(),
            gap_reactions: BTreeMap::new(),
        }
    }
}

/// Rank of a timeframe in [`TIMEFRAMES`]. Every timeframe this module produces is in the table.
fn rank(timeframe: &str) -> usize {
    TIMEFRAMES
        .iter()
        .position(|known| *known == timeframe)
        .unwrap_or(0)
}

/// Whether `column` equals `suffix` or ends with `_<suffix>`, as the reference's name tests.
fn matches_suffix(column: &str, suffix: &str) -> bool {
    column == suffix
        || column
            .strip_suffix(suffix)
            .is_some_and(|head| head.ends_with('_'))
}

/// Timeframe of a column: the first table entry whose `<tf>_` prefix the name carries, else `M1`.
fn timeframe_for_column(column: &str) -> &'static str {
    TIMEFRAMES
        .iter()
        .copied()
        .find(|timeframe| {
            column
                .strip_prefix(*timeframe)
                .is_some_and(|rest| rest.starts_with('_'))
        })
        .unwrap_or("M1")
}

/// Timeframes of the columns whose name matches `suffix` and that carry a positive value.
fn active_timeframes(row: &FeatureRow, suffix: &str) -> BTreeSet<&'static str> {
    row.keys()
        .filter(|column| matches_suffix(column, suffix) && positive(row, column))
        .map(|column| timeframe_for_column(column))
        .collect()
}

/// Timeframes of the PO3 idea: a distribution direction that agrees with the side, on a
/// distribution armed after an IFVG, and an active IFVG gap on the side. Empty when no
/// distribution is armed.
fn po3_timeframes(row: &FeatureRow, side: Side) -> BTreeSet<&'static str> {
    let armed = row.keys().any(|column| {
        matches_suffix(column, "po3_distribution_after_ifvg") && positive(row, column)
    });
    if !armed {
        return BTreeSet::new();
    }
    let sign = match side {
        Side::Long => 1.0,
        Side::Short => -1.0,
    };
    let mut timeframes = BTreeSet::new();
    for (column, cells) in row {
        if !matches_suffix(column, "po3_distribution_direction") {
            continue;
        }
        // Each cell is read on its own, as the reference reads each duplicate value.
        let agrees = cells
            .iter()
            .filter_map(number)
            .any(|direction| direction.is_finite() && direction * sign > 0.0);
        if agrees {
            timeframes.insert(timeframe_for_column(column));
        }
    }
    let gap = format!("ifvg_{}_active", side.source());
    for column in row.keys() {
        if matches_suffix(column, &gap) && positive(row, column) {
            timeframes.insert(timeframe_for_column(column));
        }
    }
    timeframes
}

/// The integer confirmation code of the side's IFVG, as the reference's `int(float(...))` with
/// a failed conversion read as 0. A finite code is truncated toward zero; an infinite one is
/// refused.
fn confirmation_code(row: &FeatureRow, source: &str) -> Result<i64, DecisioningError> {
    match first_present(row, &format!("ifvg_{source}_confirmation_tf_code")) {
        Some(FeatureCell::Number(value)) if value.is_infinite() => Err(
            DecisioningError::InvalidCandidate("IFVG confirmation timeframe code is infinite"),
        ),
        Some(FeatureCell::Number(value)) => Ok(value.trunc() as i64),
        Some(FeatureCell::Missing | FeatureCell::Invalid) | None => Ok(0),
    }
}

fn sorted(timeframes: BTreeSet<&'static str>) -> Vec<&'static str> {
    timeframes.into_iter().collect()
}

/// The idea, timeframe, gap-reaction and stop-floor context of one row for a signed direction,
/// as `entry_idea_context` returns it with `include_zones` off.
///
/// Errors are refusals, never repairs: an infinite IFVG confirmation code is refused when the
/// IFVG confirmation is active.
pub fn entry_idea_context(
    row: &FeatureRow,
    direction: i64,
) -> Result<IdeaContext, DecisioningError> {
    let side = match direction {
        1 => Side::Long,
        -1 => Side::Short,
        _ => return Ok(IdeaContext::empty()),
    };
    let token = match side {
        Side::Long => "long",
        Side::Short => "short",
    };
    let source = side.source();

    let mut ideas = Vec::new();
    let mut timeframes = BTreeMap::new();
    for idea in IDEAS {
        if !positive(row, &format!("entry_idea_{idea}_{token}")) {
            continue;
        }
        ideas.push(idea);
        let mut active = match idea {
            "po3" => po3_timeframes(row, side),
            "order_block" => active_timeframes(row, &format!("ob_{source}_retest")),
            "standard_deviation" => {
                active_timeframes(row, &format!("standard_deviation_entry_{token}"))
            }
            "fvg_retest" => active_timeframes(row, &format!("fvg_retest_{source}")),
            "ifvg_retest" => active_timeframes(row, &format!("ifvg_retest_{source}")),
            "ifvg_unretested" => active_timeframes(row, &format!("ifvg_{source}_confirmed")),
            _ => return Err(DecisioningError::UnknownSemantics),
        };
        // A confirmed IFVG body close names its own timeframe; M1 is dropped unless the code is 1.
        if idea == "ifvg_unretested" && positive(row, &format!("ifvg_{source}_confirmed")) {
            let code = confirmation_code(row, source)?;
            if let Some(timeframe) = po3_timeframe(code) {
                if code != 1 {
                    active.remove(&"M1");
                }
                active.insert(timeframe);
            }
        }
        let frames = if active.is_empty() {
            vec!["M1"]
        } else {
            sorted(active)
        };
        timeframes.insert(idea, frames);
    }

    let mut gap_reactions = BTreeMap::new();
    for (label, suffix) in [
        ("FVG", format!("fvg_retest_{source}")),
        ("IFVG", format!("ifvg_retest_{source}")),
    ] {
        let mut active = active_timeframes(row, &suffix);
        if label == "IFVG" && positive(row, &format!("ifvg_{source}_confirmed")) {
            let code = confirmation_code(row, source)?;
            if let Some(timeframe) = po3_timeframe(code) {
                active.insert(timeframe);
            } else if code == 0 {
                active.insert("M1");
            }
        }
        if !active.is_empty() {
            gap_reactions.insert(label, sorted(active));
        }
    }

    let stop_timeframe_floor = timeframes
        .values()
        .flatten()
        .copied()
        .max_by_key(|timeframe| rank(timeframe))
        .unwrap_or("M1");
    let mut standard_deviation_timeframes = timeframes
        .get("standard_deviation")
        .cloned()
        .unwrap_or_default();
    standard_deviation_timeframes.sort_by_key(|timeframe| rank(timeframe));

    Ok(IdeaContext {
        ideas,
        timeframes,
        stop_timeframe_floor,
        standard_deviation_timeframes,
        gap_reactions,
    })
}
