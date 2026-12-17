//! Python parsing of the trade-setup inputs (NATIVE-ENVIRONMENT, D-71): the schema flags, the decoder
//! parameters, the placement parameters, and one row per decision bar with its feature row, candidate mask and
//! strategy snapshot. Decoding and placement stay in the decisioning crate; this module only reads the values.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qrl_decisioning::protective_menus::{ColumnSchema, MenuRow, StrategySnapshot};
use qrl_decisioning::trade_setup::{
    EntryLimits, TradeSetupFlags, TradeSetupParams, TradeSetupSchema,
};
use qrl_decisioning::{ManagementMode, TpMode};
use qrl_environment::trade_setup::{PlacementBar, PlacementSpec, TradeSetupInputs};

use crate::environment::{optional, required};

fn management(name: &str) -> PyResult<ManagementMode> {
    match name {
        "fixed" => Ok(ManagementMode::Fixed),
        "breakeven" => Ok(ManagementMode::Breakeven),
        "trailing" => Ok(ManagementMode::Trailing),
        other => Err(PyValueError::new_err(format!(
            "unknown management mode {other:?}"
        ))),
    }
}

fn tp_mode(name: &str) -> PyResult<TpMode> {
    match name {
        "rr" => Ok(TpMode::Rr),
        other => Ok(TpMode::Managed(management(other)?)),
    }
}

fn parse_schema(spec: &Bound<'_, PyDict>) -> PyResult<TradeSetupSchema> {
    let flags = TradeSetupFlags {
        has_sl_mode: required(spec, "has_sl_mode")?,
        has_tp_mode: required(spec, "has_tp_mode")?,
        has_multi_tp: required(spec, "has_multi_tp")?,
        has_simplex: required(spec, "has_simplex")?,
        has_entry_execution: required(spec, "has_entry_execution")?,
    };
    TradeSetupSchema::new(flags).map_err(|error| PyValueError::new_err(format!("{error:?}")))
}

fn parse_params(spec: &Bound<'_, PyDict>) -> PyResult<TradeSetupParams> {
    let range: (f64, f64) = required(spec, "risk_frac_range")?;
    let entry_limits = match spec.get_item("entry_limits")? {
        Some(value) if !value.is_none() => {
            let limits = value.cast::<PyDict>()?;
            Some(EntryLimits {
                max_offset_atr: required(limits, "max_offset_atr")?,
                max_ttl_bars: required(limits, "max_ttl_bars")?,
            })
        }
        _ => None,
    };
    Ok(TradeSetupParams {
        risk_frac_range: range,
        allow_ema_exit: required(spec, "allow_ema_exit")?,
        default_sl_mode: management(&required::<String>(spec, "default_sl_mode")?)?,
        config_tp_mode: tp_mode(&required::<String>(spec, "config_tp_mode")?)?,
        allow_agent_tp_mode: required(spec, "allow_agent_tp_mode")?,
        sl_mode_defer_threshold: required(spec, "sl_mode_defer_threshold")?,
        tp_mode_defer_threshold: required(spec, "tp_mode_defer_threshold")?,
        entry_limits,
    })
}

fn parse_placement(spec: &Bound<'_, PyDict>) -> PyResult<PlacementSpec> {
    Ok(PlacementSpec {
        buffer_pts: required(spec, "buffer_pts")?,
        price_increment: optional(spec, "price_increment")?,
        target_front_run_pts: required(spec, "target_front_run_pts")?,
        htf: required(spec, "htf")?,
        entry_timeframe_floor: required(spec, "entry_timeframe_floor")?,
        standard_deviation_timeframes: optional(spec, "standard_deviation_timeframes")?,
        rr_bounds: optional(spec, "rr_bounds")?,
        allow_multi_tp: required(spec, "allow_multi_tp")?,
        allow_simplex: required(spec, "allow_simplex")?,
        ema_runner_fraction: required(spec, "ema_runner_fraction")?,
        point_size: required(spec, "point_size")?,
        require_trade_through: required(spec, "require_trade_through")?,
    })
}

/// Feature cells of a menu row: `None` or NaN is missing, every other number is a value.
/// Reuses `cached_schema` whenever a bar's column names match the cached schema in order.
fn parse_menu(
    bar: &Bound<'_, PyDict>,
    cached_schema: &mut Option<Arc<ColumnSchema>>,
) -> PyResult<MenuRow> {
    use qrl_decisioning::event_identity::FeatureCell;
    let columns: Vec<(String, Option<f64>)> = required(bar, "columns")?;
    let decision_ns: Option<i64> = optional(bar, "decision_ns")?;
    let schema_matches = cached_schema.as_ref().is_some_and(|schema| {
        schema.names().len() == columns.len()
            && schema
                .names()
                .iter()
                .zip(columns.iter())
                .all(|(expected, (actual, _))| expected == actual)
    });
    let mut cells = Vec::with_capacity(columns.len());
    if let (true, Some(schema)) = (schema_matches, cached_schema.as_ref()) {
        for (_, value) in columns {
            let cell = match value {
                Some(number) if number.is_nan() => FeatureCell::Missing,
                Some(number) => FeatureCell::Number(number),
                None => FeatureCell::Missing,
            };
            cells.push(cell);
        }
        return MenuRow::from_schema(Arc::clone(schema), cells, decision_ns)
            .map_err(|error| PyValueError::new_err(format!("{error:?}")));
    }
    let mut names = Vec::with_capacity(columns.len());
    for (name, value) in columns {
        names.push(name);
        let cell = match value {
            Some(number) if number.is_nan() => FeatureCell::Missing,
            Some(number) => FeatureCell::Number(number),
            None => FeatureCell::Missing,
        };
        cells.push(cell);
    }
    let schema = Arc::new(
        ColumnSchema::new(names).map_err(|error| PyValueError::new_err(format!("{error:?}")))?,
    );
    *cached_schema = Some(Arc::clone(&schema));
    MenuRow::from_schema(schema, cells, decision_ns)
        .map_err(|error| PyValueError::new_err(format!("{error:?}")))
}

fn parse_strategy(bar: &Bound<'_, PyDict>, key: &str) -> PyResult<StrategySnapshot> {
    let strategy = required::<Bound<'_, PyDict>>(bar, key)?;
    Ok(StrategySnapshot {
        sl_candidates: required(&strategy, "sl_candidates")?,
        sl_reference: optional(&strategy, "sl_reference")?,
        entry_reference: optional(&strategy, "entry_reference")?,
        manipulation_filter: optional(&strategy, "manipulation_filter")?,
    })
}

fn parse_bar(
    bar: &Bound<'_, PyDict>,
    cached_schema: &mut Option<Arc<ColumnSchema>>,
) -> PyResult<PlacementBar> {
    let mask: Option<Vec<f32>> = optional(bar, "mask")?;
    let stop_pattern_bands: Option<Vec<qrl_environment::trade_setup::CandidateStopBands>> =
        optional(bar, "stop_pattern_bands")?;
    Ok(PlacementBar {
        mask,
        menu: parse_menu(bar, cached_schema)?,
        strategy_long: parse_strategy(bar, "strategy_long")?,
        strategy_short: parse_strategy(bar, "strategy_short")?,
        min_dist: required(bar, "min_dist")?,
        max_tp_distance: required(bar, "max_tp_distance")?,
        atr: required(bar, "atr")?,
        stop_pattern_bands,
    })
}

/// Parses the trade-setup inputs: `spec` carries the schema flags, the decoder parameters under `params`, and the
/// placement parameters under `placement`; `bars` is one dict per decision bar.
pub(crate) fn parse_trade_setup_inputs(
    spec: &Bound<'_, PyDict>,
    bars: &Bound<'_, PyList>,
) -> PyResult<TradeSetupInputs> {
    let schema = parse_schema(spec)?;
    let params_dict = required::<Bound<'_, PyDict>>(spec, "params")?;
    let placement_dict = required::<Bound<'_, PyDict>>(spec, "placement")?;
    let mut parsed = Vec::with_capacity(bars.len());
    let mut cached_menu_schema: Option<Arc<ColumnSchema>> = None;
    for item in bars.iter() {
        let bar = item.cast::<PyDict>()?;
        parsed.push(parse_bar(bar, &mut cached_menu_schema)?);
    }
    Ok(TradeSetupInputs {
        schema,
        params: parse_params(&params_dict)?,
        placement: parse_placement(&placement_dict)?,
        bars: parsed,
    })
}
