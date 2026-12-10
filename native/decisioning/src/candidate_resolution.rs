//! Resolutions of `simulation/environment/candidate_geometry_observation.py` read from the feature row
//! and the environment's strategy: the source zone of a candidate slot (`_source_zone`,
//! `_standard_deviation_zone`, `_select_zone`), the signal quality (`_finite(row.get(...))`), the
//! minimum stop distance (`TradingEnv._min_sl_distance`) and the protective distance bounds of a
//! candidate at an entry price (`_geometry_distances`, `_distance_bounds`).
//!
//! Each function is pure over its inputs: a feature row, the candidate's idea, timeframe and direction,
//! and, for the bounds, the strategy snapshot and the environment constants. The environment values that
//! the reference reads from the env object are inputs here ([`DistanceEnv`]); `_max_tp_here` is an
//! input because it reads an array at the current step.
//!
//! Row model: a [`FeatureRow`] name maps to its cells in column order. A name that appears more than once
//! is read the way the reference reads a duplicate pandas column: `row.get(name)` returns a Series, and
//! `float()` of a Series of length two or more raises TypeError, which `_finite` catches and turns into
//! `None`. So a duplicated name gives no value here.
//!
//! Failure policy: a value the reference's `float()` cannot convert, where the reference does not catch
//! the error (an invalid `atr_5` in `_min_sl_distance`), and an error of `entry_idea_context` or of
//! `place_strategy_order`, are refusals here. Where the reference catches the conversion (`_finite`), the
//! result is `None`.
//!
//! The steps are pinned by `tests/fixtures/parity/native/decisioning/candidate_resolution_v1.json` and `tests/fixtures/parity/native/decisioning/candidate_distance_v1.json`,
//! which the Python reference generates.

use std::collections::BTreeMap;

use crate::candidate_geometry::distance_bounds;
use crate::entry_idea_zones::{zone_contexts, Side, ZoneContext};
use crate::entry_ideas::entry_idea_context;
use crate::event_identity::{FeatureCell, FeatureRow};
use crate::protective_menus::{
    place_strategy_order, MenuRow, OrderParams, SetupRef, StrategySnapshot,
};
use crate::DecisioningError;

/// The finite value of a cell, as the reference's `_finite`: a number that is finite, else `None`.
pub fn finite_value(cell: Option<FeatureCell>) -> Option<f64> {
    match cell {
        Some(FeatureCell::Number(value)) if value.is_finite() => Some(value),
        _ => None,
    }
}

/// `row.get(name)` read as one scalar: the cell of a name that appears once; `None` when the name is
/// absent or repeated, since the reference's `float()` then fails on the Series it returns.
fn scalar(row: &FeatureRow, name: &str) -> Option<FeatureCell> {
    match row.get(name) {
        Some(cells) if cells.len() == 1 => Some(cells[0]),
        _ => None,
    }
}

/// The side token of a direction: `long` for `1`, `short` for `-1`.
fn side_token(direction: i64) -> Result<&'static str, DecisioningError> {
    match direction {
        1 => Ok("long"),
        -1 => Ok("short"),
        _ => Err(DecisioningError::InvalidParameter(
            "direction must be -1 or 1",
        )),
    }
}

/// `_finite(row.get("entry_idea_<idea>_<timeframe>_<side>", nan))`: the signal quality of a candidate.
/// The caller decides whether a positive value makes the candidate eligible.
pub fn signal_quality(
    row: &FeatureRow,
    idea: &str,
    timeframe: &str,
    direction: i64,
) -> Result<Option<f64>, DecisioningError> {
    let side = side_token(direction)?;
    let name = format!("entry_idea_{idea}_{timeframe}_{side}");
    Ok(finite_value(scalar(row, &name)))
}

/// `_standard_deviation_zone`: the standard-deviation band of a timeframe, accepted only when both edges
/// are finite and ordered. The band columns carry the timeframe prefix, except for M1.
pub fn standard_deviation_zone(row: &FeatureRow, timeframe: &str) -> Option<(f64, f64)> {
    let timeframe = timeframe.to_ascii_uppercase();
    let prefix = if timeframe == "M1" {
        String::new()
    } else {
        format!("{timeframe}_")
    };
    let low = finite_value(scalar(row, &format!("{prefix}standard_deviation_band_low")));
    let high = finite_value(scalar(
        row,
        &format!("{prefix}standard_deviation_band_high"),
    ));
    match (low, high) {
        (Some(low), Some(high)) if low <= high => Some((low, high)),
        _ => None,
    }
}

/// `_select_zone`: the latest zone of one idea and timeframe, preferring IFVG zones for PO3. Zones are
/// ordered by (start time or 0, low, high), descending, keeping the input order among equal keys.
pub fn select_zone(zones: &[ZoneContext], idea: &str, timeframe: &str) -> Option<(f64, f64)> {
    let wanted = timeframe.to_ascii_uppercase();
    let mut matching: Vec<&ZoneContext> = zones
        .iter()
        .filter(|zone| zone.idea == idea && zone.timeframe.to_ascii_uppercase() == wanted)
        .collect();
    if idea == "po3" {
        let ifvg: Vec<&ZoneContext> = matching
            .iter()
            .copied()
            .filter(|zone| zone.family.eq_ignore_ascii_case("ifvg"))
            .collect();
        if !ifvg.is_empty() {
            matching = ifvg;
        }
    }
    if matching.is_empty() {
        return None;
    }
    let key = |zone: &ZoneContext| (zone.start_time_ns.unwrap_or(0), zone.low, zone.high);
    matching.sort_by(|a, b| {
        let (ka, kb) = (key(a), key(b));
        kb.0.cmp(&ka.0)
            .then(kb.1.partial_cmp(&ka.1).unwrap_or(std::cmp::Ordering::Equal))
            .then(kb.2.partial_cmp(&ka.2).unwrap_or(std::cmp::Ordering::Equal))
    });
    let first = matching[0];
    (first.low.is_finite() && first.high.is_finite() && first.low <= first.high)
        .then_some((first.low, first.high))
}

/// `_source_zone`: the source zone of a candidate of `idea` on `timeframe` in direction `direction`.
///
/// A standard-deviation candidate reads its band; any other candidate takes the zones of the row's active
/// entry ideas (`entry_idea_context` with zones) and selects its own. Errors of the zone construction (an
/// infinite PO3 value) are refusals.
pub fn source_zone(
    row: &FeatureRow,
    idea: &str,
    timeframe: &str,
    direction: i64,
) -> Result<Option<(f64, f64)>, DecisioningError> {
    if idea == "standard_deviation" {
        return Ok(standard_deviation_zone(row, timeframe));
    }
    let side = match direction {
        1 => Side::Long,
        -1 => Side::Short,
        _ => {
            return Err(DecisioningError::InvalidParameter(
                "direction must be -1 or 1",
            ))
        }
    };
    let context = entry_idea_context(row, direction)?;
    let ideas: Vec<&str> = context.ideas.clone();
    let timeframes: BTreeMap<String, Vec<String>> = context
        .timeframes
        .iter()
        .map(|(idea, frames)| {
            (
                idea.to_string(),
                frames.iter().map(|frame| frame.to_string()).collect(),
            )
        })
        .collect();
    let zones = zone_contexts(row, side, &ideas, &timeframes)?;
    Ok(select_zone(&zones, idea, timeframe))
}

/// The environment values that `_geometry_distances` reads from the env, as recorded.
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceEnv {
    /// `env.min_sl_points`.
    pub min_sl_points: f64,
    /// `env.min_sl_atr_mult`.
    pub min_sl_atr_mult: f64,
    /// `env._max_tp_here()` at the decision step; NaN when unavailable.
    pub max_tp_distance: f64,
    /// `env.rr_ratio_range`.
    pub rr_bounds: (f64, f64),
    /// `env._target_timeframes`.
    pub htf: Vec<String>,
    /// `env.sl_buffer_pts`.
    pub buffer_pts: f64,
    /// `env.cost_model.point_size`.
    pub point_size: f64,
}

/// The decision ATR that `_min_sl_distance` reads: `atr_5` when the column is present, else `atr`; a
/// present but non-positive or non-finite value gives 0. A non-numeric value is refused (the reference's
/// `float()` raises ValueError, which is not caught there).
fn min_sl_atr(row: &MenuRow) -> Result<f64, DecisioningError> {
    let cell = row.cell("atr_5").or_else(|| row.cell("atr"));
    let value = match cell {
        None | Some(FeatureCell::Missing) => f64::NAN,
        Some(FeatureCell::Number(value)) => value,
        Some(FeatureCell::Invalid) => {
            return Err(DecisioningError::InvalidCandidate(
                "decision ATR is not numeric",
            ))
        }
    };
    Ok(if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    })
}

/// `TradingEnv._min_sl_distance(row)`: `max(min_sl_points, min_sl_atr_mult * atr)`.
pub fn min_sl_distance(
    row: &MenuRow,
    min_sl_points: f64,
    min_sl_atr_mult: f64,
) -> Result<f64, DecisioningError> {
    let atr = min_sl_atr(row)?;
    Ok(min_sl_points.max(min_sl_atr_mult * atr))
}

/// `_geometry_distances(env, row, candidate, entry_price, atr)`: the protective distance bounds of a
/// candidate at an entry price, in ATR units, from the stop and target menus of `place_strategy_order`.
///
/// Returns `None` when the menus give no finite positive bounds, as `_distance_bounds` does. A refusal of
/// `place_strategy_order` or of the minimum distance is an error (the reference raises).
pub fn geometry_distances(
    strategy: &StrategySnapshot,
    row: &MenuRow,
    env: &DistanceEnv,
    setup: &SetupRef,
    direction: i64,
    entry_price: f64,
    atr: f64,
) -> Result<Option<[f64; 4]>, DecisioningError> {
    let min_dist = min_sl_distance(row, env.min_sl_points, env.min_sl_atr_mult)?;
    let standard_deviation_timeframes =
        (setup.idea == "standard_deviation").then(|| vec![setup.setup_timeframe.clone()]);
    let params = OrderParams {
        direction,
        entry_price,
        min_dist,
        sl_fraction: 0.5,
        tp_fraction: 0.5,
        exit_mode: "structural".to_string(),
        buffer_pts: env.buffer_pts,
        max_tp_distance: env.max_tp_distance,
        rr_bounds: Some(env.rr_bounds),
        htf: env.htf.clone(),
        entry_timeframe_floor: setup.setup_timeframe.clone(),
        standard_deviation_timeframes,
        tp_selections: None,
        tp_z: None,
        allow_multi_tp: false,
        allow_simplex: true,
        target_front_run_pts: 0.0,
        price_increment: Some(env.point_size),
        ema_runner_fraction: 0.0,
        trade_setup: Some(setup.clone()),
    };
    let placed = place_strategy_order(strategy, row, &params)?;
    let stops: Vec<f64> = placed.sl_menu.iter().map(|(_, price)| *price).collect();
    let targets: Vec<f64> = placed.tp_menu.iter().map(|(_, price)| *price).collect();
    Ok(distance_bounds(entry_price, atr, &stops, &targets))
}
