//! Zone construction of `features/context/entry_ideas.py`: the reference's `_zone_contexts`, with
//! its PO3 gap branch and the row lookups it uses (`_row_values`, `_row_first_value`,
//! `_row_positive`).
//!
//! The reference reads a pandas row, with duplicate-column values preserved. This port reads the
//! typed [`FeatureRow`] of [`crate::event_identity`]: [`FeatureCell::Missing`] is `None` or NaN,
//! [`FeatureCell::Invalid`] is a value Python cannot read as a float, and [`FeatureCell::Number`]
//! is any float, infinities included.
//!
//! The active ideas and their source timeframes are inputs. `entry_idea_context` computes them
//! from the gate and source columns; that function (its timeframe discovery, gap reactions and
//! stop-timeframe floor) is not ported here. A timeframe list absent for an idea defaults to
//! `M1`, as in the reference.
//!
//! Failure policy: an idea outside the catalog is refused when it reaches a timeframe, as the
//! reference raises a KeyError there. An infinite PO3 confirmation code, PO3 confirmation time or
//! PO3 origin time raises OverflowError in the reference, which it does not catch, so it is
//! refused here too. A PO3 integer time outside `i64` is refused: the reference keeps an
//! arbitrary-precision integer there. That is a recorded divergence, pinned by
//! `tests/integration/parity/test_native_entry_idea_zones_fixture.py`, not a repair.
//!
//! The steps are pinned by `tests/fixtures/parity/native/decisioning/entry_idea_zones_v1.json`, which the Python reference
//! generates.

use std::collections::BTreeMap;

use crate::event_identity::{FeatureCell, FeatureRow};
use crate::trade_setup::IDEAS;
use crate::DecisioningError;

/// Side of a zone query: the reference's `"long"` (direction 1) or `"short"` (direction -1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Direction 1.
    Long,
    /// Direction -1.
    Short,
}

impl Side {
    /// Source-side token of the feature columns: `bull` for long and `bear` for short.
    pub const fn source(self) -> &'static str {
        match self {
            Self::Long => "bull",
            Self::Short => "bear",
        }
    }
}

/// One live zone linked to an active idea, as in the reference's zone mapping.
#[derive(Debug, Clone, PartialEq)]
pub struct ZoneContext {
    /// Catalog idea that selected the zone.
    pub idea: &'static str,
    /// Zone family: `fvg`, `ifvg` or `ob`.
    pub family: &'static str,
    /// Upper-cased source timeframe.
    pub timeframe: String,
    /// Source side: `bull` or `bear`.
    pub side: &'static str,
    /// Lower bound, finite.
    pub low: f64,
    /// Upper bound, finite and at least `low`.
    pub high: f64,
    /// Source time of a PO3 gap zone. `None` for every other zone, and for a PO3 zone whose
    /// time is absent (the reference's absent key and its None value are both recorded as None).
    pub start_time_ns: Option<i64>,
}

/// Feature columns of the PO3 gap source of one row, parsed as the reference's try-block does.
struct Po3Gap {
    code: i64,
    low: f64,
    high: f64,
    confirmation_time_ns: Option<i64>,
}

/// Catalog idea and its zone families, as the reference's `zone_families` (`standard_deviation`
/// has none). An idea outside the catalog is refused.
fn catalog_idea(idea: &str) -> Result<(&'static str, &'static [&'static str]), DecisioningError> {
    let name = IDEAS
        .iter()
        .copied()
        .find(|known| *known == idea)
        .ok_or(DecisioningError::UnknownSemantics)?;
    let families: &'static [&'static str] = match name {
        "po3" => &["fvg", "ifvg"],
        "order_block" => &["ob"],
        "standard_deviation" => &[],
        "fvg_retest" => &["fvg"],
        "ifvg_retest" | "ifvg_unretested" => &["ifvg"],
        _ => return Err(DecisioningError::UnknownSemantics),
    };
    Ok((name, families))
}

/// Timeframe of a PO3 IFVG confirmation code, as the reference's `tf_by_code`.
pub(crate) fn po3_timeframe(code: i64) -> Option<&'static str> {
    Some(match code {
        1 => "M1",
        3 => "M3",
        5 => "M5",
        10 => "M10",
        15 => "M15",
        30 => "M30",
        60 => "H1",
        240 => "H4",
        1440 => "D1",
        _ => return None,
    })
}

fn cells<'a>(row: &'a FeatureRow, name: &str) -> &'a [FeatureCell] {
    row.get(name).map_or(&[], Vec::as_slice)
}

/// The first value that is not missing, as the reference's `_row_first_value`. A NaN number is
/// missing; an invalid value is not missing and is returned.
pub(crate) fn first_present(row: &FeatureRow, name: &str) -> Option<FeatureCell> {
    cells(row, name).iter().copied().find(|cell| match cell {
        FeatureCell::Missing => false,
        FeatureCell::Number(value) => !value.is_nan(),
        FeatureCell::Invalid => true,
    })
}

/// A value read as a float, or `None` where the reference's `float()` raises.
pub(crate) fn number(cell: &FeatureCell) -> Option<f64> {
    match cell {
        FeatureCell::Number(value) => Some(*value),
        FeatureCell::Missing | FeatureCell::Invalid => None,
    }
}

/// Any value that is finite and positive, as the reference's `_row_positive`.
pub(crate) fn positive(row: &FeatureRow, name: &str) -> bool {
    cells(row, name)
        .iter()
        .any(|cell| matches!(cell, FeatureCell::Number(value) if value.is_finite() && *value > 0.0))
}

/// Truncates a float to an integer, as Python's `int(float(value))`. A value that is infinite or
/// outside `i64` is refused, as the reference either raises OverflowError or keeps an integer
/// that this port cannot represent.
fn to_integer(value: f64) -> Result<i64, DecisioningError> {
    let truncated = value.trunc();
    if (-9.223_372_036_854_776e18..9.223_372_036_854_776e18).contains(&truncated) {
        Ok(truncated as i64)
    } else {
        Err(DecisioningError::InvalidCandidate(
            "PO3 time or code is not a finite value inside i64",
        ))
    }
}

/// Parses the PO3 IFVG columns in the reference's order: code, low, high, confirmation time.
///
/// A value that Python cannot convert (TypeError or ValueError, caught by the reference) gives
/// `None`, which means the row has no PO3 gap source. The confirmation time and the code are
/// converted by the same `int(float(...))` rule, so an infinite value of either is refused.
fn po3_gap(row: &FeatureRow) -> Result<Option<Po3Gap>, DecisioningError> {
    let code = match first_present(row, "po3_ifvg_confirmation_tf_code") {
        Some(FeatureCell::Number(value)) if value.is_infinite() => {
            return Err(DecisioningError::InvalidCandidate(
                "PO3 confirmation code is infinite",
            ))
        }
        // A code outside i64 saturates, which matches no timeframe, as the reference's lookup.
        Some(FeatureCell::Number(value)) => value.trunc() as i64,
        _ => return Ok(None),
    };
    let low = match first_present(row, "po3_ifvg_low").as_ref().and_then(number) {
        Some(value) => value,
        None => return Ok(None),
    };
    let high = match first_present(row, "po3_ifvg_high")
        .as_ref()
        .and_then(number)
    {
        Some(value) => value,
        None => return Ok(None),
    };
    let confirmation_time_ns = match first_present(row, "po3_ifvg_time_ns") {
        None => None,
        Some(FeatureCell::Number(value)) => Some(to_integer(value)?),
        Some(FeatureCell::Invalid) => return Ok(None),
        Some(FeatureCell::Missing) => None,
    };
    Ok(Some(Po3Gap {
        code,
        low,
        high,
        confirmation_time_ns,
    }))
}

/// The two PO3 zones (FVG origin and IFVG confirmation) of a row whose PO3 gap source is valid,
/// or `None` when the reference falls through to the timeframe loop.
fn po3_zones(row: &FeatureRow, side: Side) -> Result<Option<[ZoneContext; 2]>, DecisioningError> {
    let Some(gap) = po3_gap(row)? else {
        return Ok(None);
    };
    let Some(timeframe) = po3_timeframe(gap.code) else {
        return Ok(None);
    };
    if !(gap.low + gap.high).is_finite() || gap.low > gap.high {
        return Ok(None);
    }
    // The reference converts the origin time only once the gap is accepted; a missing or invalid
    // origin is None, and an infinite or out-of-range one is refused.
    let origin_time_ns = match first_present(row, "po3_ifvg_fvg_origin_time_ns") {
        Some(FeatureCell::Number(value)) => Some(to_integer(value)?),
        _ => None,
    };
    let side_name = side.source();
    let zone = |family: &'static str, start_time_ns: Option<i64>| ZoneContext {
        idea: "po3",
        family,
        timeframe: timeframe.to_string(),
        side: side_name,
        low: gap.low,
        high: gap.high,
        start_time_ns,
    };
    Ok(Some([
        zone("fvg", origin_time_ns),
        zone("ifvg", gap.confirmation_time_ns),
    ]))
}

/// Live, direction-matched zones linked to the active ideas, as the reference's `_zone_contexts`.
///
/// `ideas` lists the active ideas in order; `timeframes` maps each idea to its source timeframes
/// (an absent idea defaults to `M1`). Zones come out in the reference's order: idea, then
/// timeframe, then family, then zone index.
pub fn zone_contexts(
    row: &FeatureRow,
    side: Side,
    ideas: &[&str],
    timeframes: &BTreeMap<String, Vec<String>>,
) -> Result<Vec<ZoneContext>, DecisioningError> {
    let source = side.source();
    let default_timeframes = vec!["M1".to_string()];
    let mut contexts = Vec::new();
    for &idea in ideas {
        if idea == "po3" {
            if let Some(pair) = po3_zones(row, side)? {
                contexts.extend(pair);
                continue;
            }
        }
        let active_timeframes = timeframes.get(idea).unwrap_or(&default_timeframes);
        for timeframe in active_timeframes {
            let timeframe = timeframe.to_ascii_uppercase();
            // The reference looks the families up inside this loop, so an unknown idea with no
            // timeframe is not refused.
            let (idea_name, families) = catalog_idea(idea)?;
            for &family in families {
                let prefix = if timeframe == "M1" && (family == "ob" || family == "ifvg") {
                    String::new()
                } else {
                    format!("{timeframe}_")
                };
                let stem = format!("{family}_{source}");
                if !positive(row, &format!("{prefix}{stem}_active")) {
                    continue;
                }
                let lows = cells(row, &format!("{prefix}{stem}_low"));
                let highs = cells(row, &format!("{prefix}{stem}_high"));
                if lows.is_empty() || highs.is_empty() {
                    continue;
                }
                for zone_index in 0..lows.len().max(highs.len()) {
                    let low = number(&lows[zone_index.min(lows.len() - 1)]);
                    let high = number(&highs[zone_index.min(highs.len() - 1)]);
                    let (Some(low), Some(high)) = (low, high) else {
                        continue;
                    };
                    if !(low + high).is_finite() || low > high {
                        continue;
                    }
                    contexts.push(ZoneContext {
                        idea: idea_name,
                        family,
                        timeframe: timeframe.clone(),
                        side: source,
                        low,
                        high,
                        start_time_ns: None,
                    });
                }
            }
        }
    }
    Ok(contexts)
}
