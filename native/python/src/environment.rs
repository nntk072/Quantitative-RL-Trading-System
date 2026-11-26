//! Python binding for the native trading environment (NATIVE-ENVIRONMENT).
//!
//! Conversions and error mapping only. The semantics live in `qrl-environment`. Snapshot and
//! restore are not exposed yet; see the NATIVE-ENVIRONMENT ledger entry.

use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qrl_domain::Side;
use qrl_environment::{
    Action, Dataset, EnvError, EnvSpec, Observation, RewardSpec, TradingEnvironment, Transition,
};
use qrl_execution::config::LotRule;
use qrl_execution::{
    BarEvent, EntryKind, EventKey, ExecutionConfig, ExecutionMode, LedgerEntry, Reason,
    TerminalPolicy,
};

fn to_py_err(error: EnvError) -> PyErr {
    match error {
        EnvError::NotReady(_) | EnvError::Truncated | EnvError::BreachNotModelled => {
            PyRuntimeError::new_err(error.to_string())
        }
        _ => PyValueError::new_err(error.to_string()),
    }
}

fn required<'py, T>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    match dict.get_item(key)? {
        Some(value) => value.extract::<T>().map_err(Into::into),
        None => Err(PyValueError::new_err(format!("missing key {key}"))),
    }
}

fn optional<'py, T>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<T>>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => Ok(Some(value.extract::<T>().map_err(Into::into)?)),
        _ => Ok(None),
    }
}

fn parse_mode(name: &str) -> PyResult<ExecutionMode> {
    match name {
        "bar_reference" => Ok(ExecutionMode::BarReference),
        "conservative_interval" => Ok(ExecutionMode::ConservativeInterval),
        other => Err(PyValueError::new_err(format!(
            "unsupported execution mode {other:?}"
        ))),
    }
}

fn parse_terminal(name: &str) -> PyResult<TerminalPolicy> {
    match name {
        "liquidate" => Ok(TerminalPolicy::Liquidate),
        "leave_open" => Ok(TerminalPolicy::LeaveOpen),
        other => Err(PyValueError::new_err(format!(
            "unknown terminal policy {other:?}"
        ))),
    }
}

pub(crate) fn parse_spec(spec: &Bound<'_, PyDict>) -> PyResult<EnvSpec> {
    let execution: Bound<'_, PyDict> = required(spec, "execution")?;
    let rule: Bound<'_, PyDict> = required(&execution, "lot_rule")?;
    let config = ExecutionConfig {
        mode: parse_mode(&required::<String>(&execution, "mode")?)?,
        cents_per_tick_per_lot: required(&execution, "cents_per_tick_per_lot")?,
        commission_cents_per_lot: required(&execution, "commission_cents_per_lot")?,
        lot_rule: LotRule {
            min_lots: required(&rule, "min_lots")?,
            max_lots: required(&rule, "max_lots")?,
            step_lots: required(&rule, "step_lots")?,
        },
        default_spread_ticks: required(&execution, "default_spread_ticks")?,
        protective_slippage_ticks: required(&execution, "protective_slippage_ticks")?,
        market_slippage_ticks: required(&execution, "market_slippage_ticks")?,
        liquidity_cap_lots: optional(&execution, "liquidity_cap_lots")?,
        terminal: parse_terminal(&required::<String>(&execution, "terminal")?)?,
        starting_cash_cents: required(&execution, "starting_cash_cents")?,
    };
    let reward: Bound<'_, PyDict> = required(spec, "reward")?;
    let reward = match required::<String>(&reward, "kind")?.as_str() {
        "equity_log_growth" => RewardSpec::EquityLogGrowth {
            scale: required(&reward, "scale")?,
        },
        "equity_delta_r" => RewardSpec::EquityDeltaR {
            fixed_risk_usd: required(&reward, "fixed_risk_usd")?,
        },
        other => return Err(PyValueError::new_err(format!("unknown reward {other:?}"))),
    };
    Ok(EnvSpec {
        execution: config,
        obs_window: required(spec, "obs_window")?,
        feature_width: required(spec, "feature_width")?,
        tick_size_price: required(spec, "tick_size_price")?,
        reward,
    })
}

pub(crate) fn parse_bar(bar: &Bound<'_, PyDict>) -> PyResult<BarEvent> {
    Ok(BarEvent {
        key: EventKey {
            time_ns: required(bar, "time_ns")?,
            seq: required(bar, "seq")?,
        },
        close_time_ns: required(bar, "close_time_ns")?,
        open: required(bar, "open")?,
        high: required(bar, "high")?,
        low: required(bar, "low")?,
        close: required(bar, "close")?,
        spread_ticks: optional(bar, "spread_ticks")?,
    })
}

fn parse_action(action: &Bound<'_, PyDict>) -> PyResult<Action> {
    match required::<String>(action, "kind")?.as_str() {
        "hold" => Ok(Action::Hold),
        "enter" => {
            let side = match required::<String>(action, "side")?.as_str() {
                "buy" => Side::Buy,
                "sell" => Side::Sell,
                other => return Err(PyValueError::new_err(format!("unknown side {other:?}"))),
            };
            Ok(Action::Enter {
                side,
                lots: required(action, "lots")?,
                stop_ticks: required(action, "stop_ticks")?,
                target_ticks: required(action, "target_ticks")?,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown action kind {other:?}"
        ))),
    }
}

fn observation_dict<'py>(
    py: Python<'py>,
    observation: &Observation,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("decision_index", observation.decision_index)?;
    dict.set_item("seq", observation.seq.clone())?;
    dict.set_item("seq_mask", observation.seq_mask.clone())?;
    dict.set_item("account", observation.account.to_vec())?;
    Ok(dict)
}

fn transition_dict<'py>(py: Python<'py>, transition: &Transition) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item(
        "observation",
        observation_dict(py, &transition.observation)?,
    )?;
    dict.set_item("reward", transition.reward)?;
    dict.set_item("terminated", transition.terminated)?;
    dict.set_item("truncated", transition.truncated)?;
    dict.set_item("equity_cents", transition.equity_cents)?;
    dict.set_item("decision_index", transition.decision_index)?;
    Ok(dict)
}

fn kind_name(kind: EntryKind) -> &'static str {
    match kind {
        EntryKind::Accepted => "accepted",
        EntryKind::Rejected => "rejected",
        EntryKind::Cancelled => "cancelled",
        EntryKind::Expired => "expired",
        EntryKind::Fill => "fill",
        EntryKind::Mark => "mark",
    }
}

fn reason_name(reason: Reason) -> &'static str {
    match reason {
        Reason::None => "none",
        Reason::LotConstraint => "lot_constraint",
        Reason::ProtectionSide => "protection_side",
        Reason::Expired => "expired",
        Reason::TerminalNoFill => "terminal_no_fill",
        Reason::PositionClosed => "position_closed",
        Reason::EntryFill => "entry_fill",
        Reason::StopLoss => "stop_loss",
        Reason::TakeProfit => "take_profit",
        Reason::ForcedExit => "forced_exit",
        Reason::TerminalClose => "terminal_close",
    }
}

pub(crate) fn ledger_dict<'py>(
    py: Python<'py>,
    entry: &LedgerEntry,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("time_ns", entry.key.time_ns)?;
    dict.set_item("seq", entry.key.seq)?;
    dict.set_item("kind", kind_name(entry.kind))?;
    dict.set_item("reason", reason_name(entry.reason))?;
    dict.set_item("order_id", entry.order_id)?;
    dict.set_item(
        "side",
        entry.side.map(|side| match side {
            Side::Buy => "buy",
            Side::Sell => "sell",
        }),
    )?;
    dict.set_item("price_ticks", entry.price_ticks)?;
    dict.set_item("lots", entry.lots)?;
    dict.set_item("fee_cents", entry.fee_cents)?;
    dict.set_item("cash_cents", entry.cash_cents)?;
    dict.set_item("realized_gross_cents", entry.realized_gross_cents)?;
    dict.set_item("position_lots", entry.position_lots)?;
    dict.set_item("equity_cents", entry.equity_cents)?;
    dict.set_item("ambiguous", entry.ambiguous)?;
    dict.set_item("alt_realized_delta_cents", entry.alt_realized_delta_cents)?;
    Ok(dict)
}

/// One episode of the native trading environment over an immutable dataset.
///
/// Bars are dicts with `time_ns`, `seq`, `close_time_ns`, `open`, `high`, `low`, `close` and
/// optional `spread_ticks`. `features` is a list of rows of `feature_width` floats. Actions are
/// dicts: `{"kind": "hold"}` or `{"kind": "enter", "side", "lots", "stop_ticks", "target_ticks"}`.
#[pyclass(name = "TradingEnvironment", module = "qrl_native", unsendable)]
pub struct PyTradingEnvironment {
    inner: TradingEnvironment,
}

#[pymethods]
impl PyTradingEnvironment {
    #[new]
    #[pyo3(signature = (spec, bars, features, session_ids=None))]
    fn new(
        spec: &Bound<'_, PyDict>,
        bars: &Bound<'_, PyList>,
        features: Vec<Vec<f64>>,
        session_ids: Option<Vec<i64>>,
    ) -> PyResult<Self> {
        let spec = parse_spec(spec)?;
        let bars = bars
            .iter()
            .map(|item| parse_bar(item.cast::<PyDict>()?))
            .collect::<PyResult<Vec<_>>>()?;
        let flat: Vec<f64> = features.into_iter().flatten().collect();
        let dataset =
            Dataset::new(bars, flat, spec.feature_width, session_ids).map_err(to_py_err)?;
        let inner = TradingEnvironment::new(spec, Arc::new(dataset)).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Starts an episode at bar 0 and returns the observation.
    fn reset<'py>(&mut self, py: Python<'py>, seed: u64) -> PyResult<Bound<'py, PyDict>> {
        let observation = self.inner.reset(seed).map_err(to_py_err)?;
        observation_dict(py, &observation)
    }

    /// Applies one action and returns the transition. A refused action raises and changes nothing.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        action: &Bound<'_, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let action = parse_action(action)?;
        let transition = self.inner.step(action).map_err(to_py_err)?;
        transition_dict(py, &transition)
    }

    /// The execution ledger of the episode in clock order.
    fn ledger<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .ledger()
            .iter()
            .map(|entry| ledger_dict(py, entry))
            .collect()
    }

    /// Ends the episode. Further calls other than `ledger` raise.
    fn close(&mut self) {
        self.inner.close();
    }
}
