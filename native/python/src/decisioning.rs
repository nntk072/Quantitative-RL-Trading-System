//! Python binding for the decisioning contracts.
//!
//! Only conversions and error mapping live here. Layout, gating, candidate and checkpoint
//! decisions belong to `qrl-decisioning`. Refusals raise `ValueError` with the crate's message.
//! Observation windows enter as validated shared-data-ABI objects, so the binding never reads a
//! raw account array.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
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
