//! Python binding for the decisioning contracts.
//!
//! Only conversions and error mapping live here. Layout, gating, candidate and checkpoint
//! decisions belong to `qrl-decisioning`. Refusals raise `ValueError` with the crate's message.
//! Observation windows enter as validated shared-data-ABI objects, so the binding never reads a
//! raw account array.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::PyErr;
use qrl_decisioning::candidate_geometry::{
    feature_vector, CandidateGeometryFrame, CandidateInputs,
};
use qrl_decisioning::checkpoint::{verify_action_identity, ActionIdentity, CheckpointRecord};
use qrl_decisioning::discrete::{self, DiscreteSchema};
use qrl_decisioning::observation::verify_account_window;
use qrl_decisioning::overlay::{
    gate_direction, DirectionGate, GateInput, GateReason, OverlayFlags, OverlaySchema,
    OVERLAY_ACTION_VERSION,
};
use qrl_decisioning::trade_setup::{EntryType, TradeSetupFlags, TradeSetupSchema};
use qrl_decisioning::DecisioningError;

use crate::abi::PyObservationWindow;

/// Number of scalars in one candidate: entry, reference, zone low and high, ATR, spread, cost,
/// four distances, ttl, age, session and the zone width in ATR.
const CANDIDATE_SCALARS: usize = 15;

fn to_py(err: DecisioningError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Stable name of a gate outcome, as the reference diagnostics name them.
fn reason_name(reason: GateReason) -> &'static str {
    match reason {
        GateReason::NoFeatureRow => "no_feature_row",
        GateReason::LowIntensity => "low_intensity",
        GateReason::NoContext => "no_context",
        GateReason::Decided => "decided",
    }
}

/// Builds candidate inputs from the scalar list in the documented order.
fn candidate_from_scalars(
    direction: i64,
    limit: bool,
    scalars: &[f64],
) -> Result<CandidateInputs, DecisioningError> {
    if scalars.len() != CANDIDATE_SCALARS {
        return Err(DecisioningError::InvalidCandidate(
            "candidate scalars must hold fifteen values",
        ));
    }
    Ok(CandidateInputs {
        direction,
        entry: if limit {
            EntryType::Limit
        } else {
            EntryType::Market
        },
        entry_price: scalars[0],
        reference_price: scalars[1],
        zone_low: scalars[2],
        zone_high: scalars[3],
        atr: scalars[4],
        spread: scalars[5],
        round_trip_cost: scalars[6],
        distances: [scalars[7], scalars[8], scalars[9], scalars[10]],
        ttl_fraction: scalars[11],
        age_fraction: scalars[12],
        session_fraction: scalars[13],
        source_zone_width_atr: scalars[14],
    })
}

/// Overlay layout for a flag combination: `(version, key, width, names)`.
#[pyfunction]
#[pyo3(signature = (*, has_direction=false, has_sl_mode=false, has_tp_mode=false, has_multi_tp=false, has_simplex=false))]
fn overlay_layout(
    has_direction: bool,
    has_sl_mode: bool,
    has_tp_mode: bool,
    has_multi_tp: bool,
    has_simplex: bool,
) -> PyResult<(String, String, usize, Vec<String>)> {
    let schema = OverlaySchema::new(OverlayFlags {
        has_direction,
        has_sl_mode,
        has_tp_mode,
        has_multi_tp,
        has_simplex,
    })
    .map_err(to_py)?;
    Ok((
        OVERLAY_ACTION_VERSION.to_owned(),
        schema.key(),
        schema.width(),
        schema
            .names()
            .iter()
            .map(|name| (*name).to_owned())
            .collect(),
    ))
}

/// Trade-setup layout for a flag combination: `(version, key, width, names)`.
#[pyfunction]
#[pyo3(signature = (*, has_sl_mode=false, has_tp_mode=false, has_multi_tp=false, has_simplex=false, has_entry_execution=false))]
fn trade_setup_layout(
    has_sl_mode: bool,
    has_tp_mode: bool,
    has_multi_tp: bool,
    has_simplex: bool,
    has_entry_execution: bool,
) -> PyResult<(String, String, usize, Vec<String>)> {
    let schema = TradeSetupSchema::new(TradeSetupFlags {
        has_sl_mode,
        has_tp_mode,
        has_multi_tp,
        has_simplex,
        has_entry_execution,
    })
    .map_err(to_py)?;
    Ok((
        schema.version().to_owned(),
        schema.key(),
        schema.width(),
        schema
            .names()
            .iter()
            .map(|name| (*name).to_owned())
            .collect(),
    ))
}

/// Discrete outcome of an overlay bar: `(discrete_action, reason)`.
#[pyfunction]
#[pyo3(signature = (entry_intensity_threshold, direction_override_threshold, direction_offset, has_feature_row, intensity_unit, direction_unit, context_direction))]
fn gate_overlay_direction(
    entry_intensity_threshold: f64,
    direction_override_threshold: f64,
    direction_offset: bool,
    has_feature_row: bool,
    intensity_unit: f32,
    direction_unit: f32,
    context_direction: i64,
) -> PyResult<(i64, &'static str)> {
    let outcome = gate_direction(
        DirectionGate {
            entry_intensity_threshold,
            direction_override_threshold,
        },
        GateInput {
            direction_offset,
            has_feature_row,
            intensity_unit,
            direction_unit,
            context_direction,
        },
    )
    .map_err(to_py)?;
    Ok((outcome.discrete_action, reason_name(outcome.reason)))
}

/// Accepts a checkpoint only when its recorded action identity equals the expected one.
#[pyfunction]
#[pyo3(signature = (record_width, record_version, record_layout_key, expected_version, expected_key, expected_width, legacy_opt_in=false))]
fn verify_checkpoint_identity(
    record_width: usize,
    record_version: Option<&str>,
    record_layout_key: Option<&str>,
    expected_version: &str,
    expected_key: &str,
    expected_width: usize,
    legacy_opt_in: bool,
) -> PyResult<()> {
    verify_action_identity(
        CheckpointRecord {
            width: record_width,
            version: record_version,
            layout_key: record_layout_key,
        },
        ActionIdentity {
            version: expected_version,
            key: expected_key,
            width: expected_width,
        },
        legacy_opt_in,
    )
    .map_err(to_py)
}

/// Feature vector of one admitted candidate slot, in `CANDIDATE_GEOMETRY_FEATURE_NAMES` order.
///
/// `scalars` holds entry price, reference price, zone low, zone high, ATR, spread, round-trip
/// cost, the four distance bounds, the TTL, age and session fractions and the zone width in ATR.
#[pyfunction]
fn candidate_feature_vector(direction: i64, limit: bool, scalars: Vec<f64>) -> PyResult<Vec<f32>> {
    let inputs = candidate_from_scalars(direction, limit, &scalars).map_err(to_py)?;
    Ok(feature_vector(&inputs).map_err(to_py)?.to_vec())
}

/// Empty candidate frame: `(candidate_ids, mask)` over every slot, with no-trade always eligible.
#[pyfunction]
#[pyo3(signature = (setup_ids=None))]
fn candidate_frame(setup_ids: Option<Vec<usize>>) -> PyResult<(Vec<i64>, Vec<bool>)> {
    let frame = CandidateGeometryFrame::new(setup_ids.as_deref()).map_err(to_py)?;
    Ok((frame.candidate_ids().to_vec(), frame.mask().to_vec()))
}

/// Discrete 20-action menu outcome: `(direction, risk_frac, rr_ratio)`.
#[pyfunction]
fn decode_discrete_action(
    index: i64,
    risk_low: f64,
    risk_high: f64,
    rr_low: f64,
    rr_high: f64,
) -> PyResult<(i64, f64, f64)> {
    let choice =
        discrete::decode_action(index, (risk_low, risk_high), (rr_low, rr_high)).map_err(to_py)?;
    Ok((choice.direction, choice.risk_frac, choice.rr_ratio))
}

/// Names of the discrete menu, in index order.
#[pyfunction]
fn discrete_action_names() -> Vec<&'static str> {
    DiscreteSchema.names().to_vec()
}

/// Verifies a shared-data-ABI account window against its coordinate table; returns its schema.
#[pyfunction]
fn verify_observation_window(window: PyRef<'_, PyObservationWindow>) -> PyResult<&'static str> {
    verify_account_window(window.window())
        .map(|schema| schema.as_str())
        .map_err(to_py)
}

/// Registers the decisioning functions on the extension module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(overlay_layout, module)?)?;
    module.add_function(wrap_pyfunction!(trade_setup_layout, module)?)?;
    module.add_function(wrap_pyfunction!(gate_overlay_direction, module)?)?;
    module.add_function(wrap_pyfunction!(verify_checkpoint_identity, module)?)?;
    module.add_function(wrap_pyfunction!(candidate_feature_vector, module)?)?;
    module.add_function(wrap_pyfunction!(candidate_frame, module)?)?;
    module.add_function(wrap_pyfunction!(decode_discrete_action, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_action_names, module)?)?;
    module.add_function(wrap_pyfunction!(verify_observation_window, module)?)?;
    module.add_class::<PyTickBook>()?;
    module.add_function(wrap_pyfunction!(native_trade_setup_mask, module)?)?;
    module.add_function(wrap_pyfunction!(native_source_zone, module)?)?;
    module.add_function(wrap_pyfunction!(native_signal_quality, module)?)?;
    module.add_function(wrap_pyfunction!(native_geometry_distances, module)?)?;
    module.add_function(wrap_pyfunction!(native_candidate_step, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_reasons_have_the_reference_diagnostic_names() {
        assert_eq!(reason_name(GateReason::NoFeatureRow), "no_feature_row");
        assert_eq!(reason_name(GateReason::LowIntensity), "low_intensity");
        assert_eq!(reason_name(GateReason::NoContext), "no_context");
        assert_eq!(reason_name(GateReason::Decided), "decided");
    }

    #[test]
    fn candidate_scalars_must_be_exactly_fifteen() {
        let scalars = [1.0; CANDIDATE_SCALARS];
        let inputs = candidate_from_scalars(1, true, &scalars).unwrap();
        assert_eq!(inputs.entry, EntryType::Limit);
        assert_eq!(inputs.distances, [1.0; 4]);
        assert!(candidate_from_scalars(1, false, &scalars[1..]).is_err());
    }
}

// ---- Live-environment bridge: the candidate resolutions and the observation step. ----

use pyo3::types::{PyDict, PyTuple};
use std::collections::BTreeMap;

use qrl_decisioning::candidate_geometry::CANDIDATE_FEATURE_WIDTH;
use qrl_decisioning::candidate_observation::{
    assemble_observation_with, trade_setup_mask, CandidateRecord, Constants, ObservationInputs,
    StepResolver, TickBook,
};
use qrl_decisioning::candidate_resolution::{
    geometry_distances, signal_quality, source_zone, DistanceEnv,
};
use qrl_decisioning::event_identity::{FeatureCell, FeatureRow};
use qrl_decisioning::protective_menus::{MenuRow, SetupRef, StrategySnapshot};

/// A tick book held by the binding: built once per environment and read at every decision step.
#[pyclass(name = "NativeTickBook", module = "qrl_native")]
pub struct PyTickBook {
    inner: TickBook,
}

#[pymethods]
impl PyTickBook {
    #[new]
    fn new(ts_ns: Vec<i64>, bid: Vec<f64>, ask: Vec<f64>) -> PyResult<Self> {
        Ok(Self {
            inner: TickBook::new(ts_ns, bid, ask).map_err(to_py)?,
        })
    }

    /// Quotes of the half-open decision bar as `(ts_ns, bid, ask)` triples, in stored order.
    fn bar_quotes(&self, bar_start_ns: i64, bar_minutes: i64) -> Vec<(i64, f64, f64)> {
        self.inner.bar_quotes(bar_start_ns, bar_minutes)
    }
}

/// Feature row of the decision bar: names in column order and their values (NaN is missing).
fn feature_row(names: &[String], values: &[f64]) -> PyResult<FeatureRow> {
    if names.len() != values.len() {
        return Err(PyValueError::new_err(
            "row names and values differ in length",
        ));
    }
    let mut row: FeatureRow = FeatureRow::new();
    for (name, value) in names.iter().zip(values) {
        let cell = if value.is_nan() {
            FeatureCell::Missing
        } else {
            FeatureCell::Number(*value)
        };
        row.entry(name.clone()).or_default().push(cell);
    }
    Ok(row)
}

/// The same row as a menu row, with the decision time in milliseconds (the row's `decision_at_ms`).
fn menu_row(names: &[String], values: &[f64], decision_ms: i64) -> PyResult<MenuRow> {
    let columns = names
        .iter()
        .zip(values)
        .map(|(name, value)| {
            let cell = if value.is_nan() {
                FeatureCell::Missing
            } else {
                FeatureCell::Number(*value)
            };
            (name.clone(), cell)
        })
        .collect();
    let decision_ns = decision_ms.checked_mul(1_000_000).ok_or_else(|| {
        pyo3::exceptions::PyOverflowError::new_err("decision_ms timestamp overflow")
    })?;
    MenuRow::new(columns, Some(decision_ns)).map_err(to_py)
}

fn strategy_snapshot(
    sl_candidates: Vec<(String, f64)>,
    sl_reference: Option<f64>,
    manipulation_filter: Option<String>,
) -> StrategySnapshot {
    StrategySnapshot {
        sl_candidates,
        sl_reference,
        entry_reference: None,
        manipulation_filter,
    }
}

/// Trade-setup mask of one step: index zero is eligible; a candidate is eligible when its feature value is
/// finite and positive. `values[i]` is the feature of `candidate_ids[i]`.
#[pyfunction]
fn native_trade_setup_mask(values: Vec<f64>, candidate_ids: Vec<usize>) -> PyResult<Vec<f32>> {
    trade_setup_mask(&values, &candidate_ids).map_err(to_py)
}

/// Source zone of a candidate on a feature row, as `_source_zone`. Returns `None` when unavailable and
/// raises `ValueError` where the reference raises.
#[pyfunction]
fn native_source_zone(
    row_names: Vec<String>,
    row_values: Vec<f64>,
    idea: String,
    timeframe: String,
    direction: i64,
) -> PyResult<Option<(f64, f64)>> {
    let row = feature_row(&row_names, &row_values)?;
    source_zone(&row, &idea, &timeframe, direction).map_err(to_py)
}

/// Signal quality of a candidate on a feature row, as `_finite(row.get(...))`.
#[pyfunction]
fn native_signal_quality(
    row_names: Vec<String>,
    row_values: Vec<f64>,
    idea: String,
    timeframe: String,
    direction: i64,
) -> PyResult<Option<f64>> {
    let row = feature_row(&row_names, &row_values)?;
    signal_quality(&row, &idea, &timeframe, direction).map_err(to_py)
}

/// Protective distance bounds of a candidate at an entry price, as `_geometry_distances`: the strategy's
/// reads are passed as values, and `env` carries the environment constants the reference reads.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn native_geometry_distances(
    sl_candidates: Vec<(String, f64)>,
    sl_reference: Option<f64>,
    manipulation_filter: Option<String>,
    row_names: Vec<String>,
    row_values: Vec<f64>,
    decision_ms: i64,
    idea: String,
    timeframe: String,
    direction: i64,
    entry_price: f64,
    atr: f64,
    env: &Bound<'_, PyDict>,
) -> PyResult<Option<[f64; 4]>> {
    let snapshot = strategy_snapshot(sl_candidates, sl_reference, manipulation_filter);
    let menu = menu_row(&row_names, &row_values, decision_ms)?;
    let rr: Bound<'_, PyTuple> = env
        .get_item("rr_bounds")?
        .ok_or_else(|| PyValueError::new_err("env is missing rr_bounds"))?
        .cast_into()?;
    let distance_env = DistanceEnv {
        min_sl_points: env_f64(env, "min_sl_points")?,
        min_sl_atr_mult: env_f64(env, "min_sl_atr_mult")?,
        max_tp_distance: env_f64(env, "max_tp_distance")?,
        rr_bounds: (rr.get_item(0)?.extract()?, rr.get_item(1)?.extract()?),
        htf: env
            .get_item("htf")?
            .ok_or_else(|| PyValueError::new_err("env is missing htf"))?
            .extract()?,
        buffer_pts: env_f64(env, "buffer_pts")?,
        point_size: env_f64(env, "point_size")?,
    };
    let setup = SetupRef {
        idea,
        setup_timeframe: timeframe,
    };
    geometry_distances(
        &snapshot,
        &menu,
        &distance_env,
        &setup,
        direction,
        entry_price,
        atr,
    )
    .map_err(to_py)
}

fn env_f64(env: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    env.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("env is missing {key}")))?
        .extract()
}

fn field<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, pyo3::PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("step inputs are missing {key}")))
}

/// One decision step of the candidate observation, as `build_candidate_geometry_observation` computes it.
///
/// `ages` maps each active candidate to its age fraction (or `None`). `bounds(candidate_id, entry_price)`
/// returns the protective bounds (a sequence of four floats) or `None`; a Python exception it raises is
/// re-raised unchanged. Returns `reference_quote`, `candidate_ids`, `features` (float32 values as floats)
/// and `mask`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn native_candidate_step<'py>(
    py: Python<'py>,
    book: Option<PyRef<'py, PyTickBook>>,
    row_names: Vec<String>,
    row_values: Vec<f64>,
    ages: &Bound<'py, PyDict>,
    inputs: &Bound<'py, PyDict>,
    bounds: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let row = feature_row(&row_names, &row_values)?;
    let mut age_map: BTreeMap<usize, Option<f64>> = BTreeMap::new();
    for (key, value) in ages.iter() {
        age_map.insert(key.extract()?, value.extract()?);
    }
    let session: Option<(i64, f64)> = field(inputs, "session")?.extract()?;
    let constants = Constants {
        point_size: field(inputs, "point_size")?.extract()?,
        default_spread_points: field(inputs, "default_spread_points")?.extract()?,
        commission_per_lot: field(inputs, "commission_per_lot")?.extract()?,
        point_value: field(inputs, "point_value")?.extract()?,
        contract_size: field(inputs, "contract_size")?.extract()?,
        tick_fill_slippage_points: field(inputs, "tick_fill_slippage_points")?.extract()?,
        limit_order_max_ttl_bars: field(inputs, "limit_order_max_ttl_bars")?.extract()?,
        limit_order_max_offset_atr: field(inputs, "limit_order_max_offset_atr")?.extract()?,
    };
    let input = ObservationInputs {
        enabled: field(inputs, "enabled")?.extract()?,
        in_range: field(inputs, "in_range")?.extract()?,
        setup_ids: field(inputs, "setup_ids")?.extract()?,
        bar_time_ns: field(inputs, "bar_time_ns")?.extract()?,
        tick_bar_minutes: field(inputs, "tick_bar_minutes")?.extract()?,
        tick_execution_required: field(inputs, "tick_execution_required")?.extract()?,
        bar_close: field(inputs, "bar_close")?.extract()?,
        bar_spread_points: field(inputs, "bar_spread_points")?.extract()?,
        atr: field(inputs, "atr")?.extract()?,
        session,
        trade_setup_mask: field(inputs, "trade_setup_mask")?.extract()?,
        candidates: Vec::<CandidateRecord>::new(),
        constants,
    };

    // The resolver's bounds callback reads the Python bounds function; a Python exception is kept and
    // re-raised after the step, since the observation's own error type cannot carry it.
    let mut python_error: Option<PyErr> = None;
    let observation = {
        let bounds_callback = |candidate_id: usize, entry: f64| {
            let answer = bounds.call1((candidate_id, entry)).map_err(|error| {
                python_error = Some(error);
                DecisioningError::InvalidCandidate("the bounds callback raised")
            })?;
            if answer.is_none() {
                return Ok(None);
            }
            let values: [f64; 4] = answer
                .extract::<Vec<f64>>()
                .map_err(|error| {
                    python_error = Some(error);
                    DecisioningError::InvalidCandidate(
                        "the bounds callback returned no four values",
                    )
                })?
                .try_into()
                .map_err(|_| DecisioningError::InvalidCandidate("bounds need four values"))?;
            Ok(Some(values))
        };
        let mut resolver = StepResolver {
            row: &row,
            ages: &age_map,
            bounds: bounds_callback,
        };
        assemble_observation_with(book.as_ref().map(|book| &book.inner), &input, &mut resolver)
    };
    if let Some(error) = python_error {
        return Err(error);
    }
    let observation = observation.map_err(to_py)?;

    let out = PyDict::new(py);
    match observation.reference_quote {
        Some((bid, ask)) => out.set_item("reference_quote", (bid, ask))?,
        None => out.set_item("reference_quote", py.None())?,
    }
    out.set_item("candidate_ids", observation.frame.candidate_ids().to_vec())?;
    let features: Vec<Vec<f64>> = observation
        .frame
        .features()
        .iter()
        .map(|row| row.iter().map(|value| f64::from(*value)).collect())
        .collect();
    debug_assert!(features
        .iter()
        .all(|row| row.len() == CANDIDATE_FEATURE_WIDTH));
    out.set_item("features", features)?;
    out.set_item("mask", observation.frame.mask().to_vec())?;
    Ok(out)
}
