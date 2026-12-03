//! Python binding for the native trading environment (NATIVE-ENVIRONMENT).
//!
//! Conversions and error mapping only. The semantics live in `qrl-environment`. Snapshot and
//! restore are replay recipes (see `qrl_environment::env`); the binding converts them to and from
//! the same dict shape as the batch binding.

use std::sync::Arc;

use crate::batch_environment::{parse_snapshot, snapshot_dict};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qrl_domain::Side;
use qrl_environment::{
    Action, BreachReason, BreachSpec, DailyBasis, Dataset, DayAccounting, Diagnostics,
    DrawdownAnchor, DsrSpec, EnvError, EnvSpec, Observation, RewardSpec, Snapshot,
    TradingEnvironment, Transition, ENVIRONMENT_SEMANTICS_VERSION,
};
use qrl_execution::config::LotRule;
use qrl_execution::{
    BarEvent, EntryKind, EventKey, ExecutionConfig, ExecutionMode, LedgerEntry, Reason,
    TerminalPolicy,
};

pub(crate) fn to_py_err(error: EnvError) -> PyErr {
    match error {
        EnvError::NotReady(_)
        | EnvError::Truncated
        | EnvError::Terminated
        | EnvError::BreachNotModelled => PyRuntimeError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

/// Flattens feature rows row-major. `None` is a missing value and becomes NaN, which the kernel
/// sanitises (see `qrl_environment::observation`).
pub(crate) fn flatten_features(features: Vec<Vec<Option<f64>>>) -> Vec<f64> {
    features
        .into_iter()
        .flatten()
        .map(|value| value.unwrap_or(f64::NAN))
        .collect()
}

pub(crate) fn parse_diagnostics(name: &str) -> PyResult<Diagnostics> {
    Diagnostics::parse(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown diagnostics level {name:?}; use full, standard or benchmark"
        ))
    })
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

/// Spec features the native environment does not port. A spec that enables one is refused, so a
/// configuration cannot run on the native path with the feature silently ignored.
const NOT_PORTED_FEATURES: [&str; 3] = ["repeated_payout", "survival", "eod_lock"];

fn refuse_unported_features(spec: &Bound<'_, PyDict>) -> PyResult<()> {
    for feature in NOT_PORTED_FEATURES {
        if let Some(value) = spec.get_item(feature)? {
            if value.is_truthy()? {
                return Err(PyValueError::new_err(format!(
                    "spec feature {feature} is not ported to the native environment; use the Python environment"
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn parse_spec(spec: &Bound<'_, PyDict>) -> PyResult<EnvSpec> {
    refuse_unported_features(spec)?;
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
        "dsr" => RewardSpec::Dsr(DsrSpec {
            eta: required(&reward, "eta")?,
            soft_max_loss_usd: optional(&reward, "soft_max_loss_usd")?,
            max_loss_usd: required(&reward, "max_loss_usd")?,
            soft_trailing_dd: optional(&reward, "soft_trailing_dd")?,
            trailing_dd_limit: required(&reward, "trailing_dd_limit")?,
        }),
        other => return Err(PyValueError::new_err(format!("unknown reward {other:?}"))),
    };
    let breach = match optional::<Bound<'_, PyDict>>(spec, "breach")? {
        None => None,
        Some(breach) => {
            let anchor: Option<String> = optional(&breach, "drawdown_anchor")?;
            Some(BreachSpec {
                drawdown_anchor: parse_anchor(anchor.as_deref())?,
                max_loss_allowance_cents: optional(&breach, "max_loss_allowance_cents")?,
                trailing_dd_fraction: required(&breach, "trailing_dd_fraction")?,
                max_loss_floor_cents: optional(&breach, "max_loss_floor_cents")?,
                breach_penalty: required(&breach, "breach_penalty")?,
            })
        }
    };
    let day_accounting = match optional::<Bound<'_, PyDict>>(spec, "day_accounting")? {
        None => None,
        Some(day) => {
            let basis: String = required(&day, "basis")?;
            Some(DayAccounting {
                basis: parse_basis(&basis)?,
                daily_loss_limit_cents: optional(&day, "daily_loss_limit_cents")?,
                soft_daily_loss_limit_cents: optional(&day, "soft_daily_loss_limit_cents")?,
            })
        }
    };
    Ok(EnvSpec {
        day_accounting,
        execution: config,
        obs_window: required(spec, "obs_window")?,
        feature_width: required(spec, "feature_width")?,
        feature_validity_channels: optional(spec, "feature_validity_channels")?.unwrap_or(false),
        breach,
        tick_size_price: required(spec, "tick_size_price")?,
        reward,
    })
}

fn parse_anchor(name: Option<&str>) -> PyResult<DrawdownAnchor> {
    match name.unwrap_or("static") {
        "static" => Ok(DrawdownAnchor::Static),
        "end_of_day" => Ok(DrawdownAnchor::EndOfDay),
        "intraday_trailing" => Ok(DrawdownAnchor::IntradayTrailing),
        other => Err(PyValueError::new_err(format!(
            "unknown drawdown_anchor {other:?}"
        ))),
    }
}

fn parse_basis(name: &str) -> PyResult<DailyBasis> {
    match name {
        "session_equity" => Ok(DailyBasis::SessionEquity),
        "midnight_balance" => Ok(DailyBasis::MidnightBalance),
        other => Err(PyValueError::new_err(format!(
            "unknown day basis {other:?}"
        ))),
    }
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
        "enter_sized" => {
            let side = match required::<String>(action, "side")?.as_str() {
                "buy" => Side::Buy,
                "sell" => Side::Sell,
                other => return Err(PyValueError::new_err(format!("unknown side {other:?}"))),
            };
            Ok(Action::EnterSized {
                side,
                risk_input: required(action, "risk_input")?,
                stop_ticks: required(action, "stop_ticks")?,
                target_ticks: required(action, "target_ticks")?,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown action kind {other:?}"
        ))),
    }
}

pub(crate) fn breach_name(reason: Option<BreachReason>) -> Option<&'static str> {
    reason.map(BreachReason::name)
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
    dict.set_item("breach", breach_name(transition.breach))?;
    let parts = PyDict::new(py);
    for (name, value) in &transition.reward_parts {
        parts.set_item(*name, *value)?;
    }
    dict.set_item("reward_parts", parts)?;
    let delta = transition
        .ledger_delta
        .iter()
        .map(|entry| ledger_dict(py, entry))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("ledger_delta", delta)?;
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
/// optional `spread_ticks`. `features` is a list of rows of `feature_width` floats; non-finite
/// values are missing and sanitised to zero. Actions are dicts: `{"kind": "hold"}` or
/// `{"kind": "enter", "side", "lots", "stop_ticks", "target_ticks"}`.
///
/// `diagnostics` is `"full"` (reward parts and the transition's ledger entries), `"standard"`
/// (reward parts) or `"benchmark"` (neither). The ledger is always retained. A benchmark level is
/// an engineering measurement and is not scientific evidence.
#[pyclass(name = "TradingEnvironment", module = "qrl_native", unsendable)]
pub struct PyTradingEnvironment {
    inner: TradingEnvironment,
}

#[pymethods]
impl PyTradingEnvironment {
    #[new]
    #[pyo3(signature = (spec, bars, features, session_ids=None, diagnostics="full", day_ids=None))]
    fn new(
        spec: &Bound<'_, PyDict>,
        bars: &Bound<'_, PyList>,
        features: Vec<Vec<Option<f64>>>,
        session_ids: Option<Vec<i64>>,
        diagnostics: &str,
        day_ids: Option<Vec<i64>>,
    ) -> PyResult<Self> {
        let spec = parse_spec(spec)?;
        let level = parse_diagnostics(diagnostics)?;
        let bars = bars
            .iter()
            .map(|item| parse_bar(item.cast::<PyDict>()?))
            .collect::<PyResult<Vec<_>>>()?;
        let flat = flatten_features(features);
        let mut dataset =
            Dataset::new(bars, flat, spec.feature_width, session_ids).map_err(to_py_err)?;
        if let Some(ids) = day_ids {
            dataset = dataset.with_day_ids(ids).map_err(to_py_err)?;
        }
        let mut inner = TradingEnvironment::new(spec, Arc::new(dataset)).map_err(to_py_err)?;
        inner.set_diagnostics(level);
        Ok(Self { inner })
    }

    /// Sets the risk policy that `enter_sized` actions use. Keys: mode (fixed, dollar_band or
    /// dynamic), fixed_risk_usd, risk_band_max_usd, risk_frac_low, risk_frac_high,
    /// max_loss_per_trade_usd and guardrail_per_trade_limit_usd.
    fn set_risk_policy(&mut self, policy: &Bound<'_, PyDict>) -> PyResult<()> {
        let mode = qrl_environment::sizing::RiskMode::parse(&required::<String>(policy, "mode")?)
            .map_err(PyValueError::new_err)?;
        let policy = qrl_environment::sizing::RiskPolicy {
            mode,
            fixed_risk_usd: required(policy, "fixed_risk_usd")?,
            risk_band_max_usd: required(policy, "risk_band_max_usd")?,
            risk_frac_low: required(policy, "risk_frac_low")?,
            risk_frac_high: required(policy, "risk_frac_high")?,
            max_loss_per_trade_usd: required(policy, "max_loss_per_trade_usd")?,
            guardrail_per_trade_limit_usd: required(policy, "guardrail_per_trade_limit_usd")?,
        };
        self.inner.set_risk_policy(policy).map_err(to_py_err)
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

    /// Captures a replay recipe of the episode so far, as the batch binding does.
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snapshot = self.inner.snapshot().map_err(to_py_err)?;
        snapshot_dict(py, &snapshot)
    }

    /// Rebuilds an episode from a snapshot by replaying its actions. Raises when the spec, the
    /// dataset, the semantics version or the replayed trajectory differs from the snapshot.
    #[staticmethod]
    #[pyo3(signature = (spec, bars, features, snapshot, session_ids=None, diagnostics="full", day_ids=None))]
    fn restore(
        spec: &Bound<'_, PyDict>,
        bars: &Bound<'_, PyList>,
        features: Vec<Vec<Option<f64>>>,
        snapshot: &Bound<'_, PyDict>,
        session_ids: Option<Vec<i64>>,
        diagnostics: &str,
        day_ids: Option<Vec<i64>>,
    ) -> PyResult<Self> {
        let spec = parse_spec(spec)?;
        let level = parse_diagnostics(diagnostics)?;
        let bars = bars
            .iter()
            .map(|item| parse_bar(item.cast::<PyDict>()?))
            .collect::<PyResult<Vec<_>>>()?;
        let flat = flatten_features(features);
        let mut dataset =
            Dataset::new(bars, flat, spec.feature_width, session_ids).map_err(to_py_err)?;
        if let Some(ids) = day_ids {
            dataset = dataset.with_day_ids(ids).map_err(to_py_err)?;
        }
        let snapshot: Snapshot = parse_snapshot(snapshot)?;
        let mut inner =
            TradingEnvironment::restore(spec, Arc::new(dataset), &snapshot).map_err(to_py_err)?;
        inner.set_diagnostics(level);
        Ok(Self { inner })
    }

    /// Sets the diagnostics level of the following transitions.
    fn set_diagnostics(&mut self, diagnostics: &str) -> PyResult<()> {
        self.inner.set_diagnostics(parse_diagnostics(diagnostics)?);
        Ok(())
    }

    /// The diagnostics level in force.
    #[getter]
    fn diagnostics(&self) -> &'static str {
        self.inner.diagnostics().name()
    }

    /// Signed lot steps of the open position; zero when flat.
    #[getter]
    fn position_lots(&self) -> i64 {
        self.inner.position_lots()
    }

    /// Whether the breach latch has terminated the episode.
    #[getter]
    fn is_terminated(&self) -> bool {
        self.inner.is_terminated()
    }

    /// The guardrail that latched the breach of the episode, or None.
    #[getter]
    fn breach(&self) -> Option<&'static str> {
        breach_name(self.inner.breach())
    }

    /// The execution ledger of the episode in clock order.
    fn ledger<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .ledger()
            .iter()
            .map(|entry| ledger_dict(py, entry))
            .collect()
    }

    /// Ends the episode. Further calls other than `ledger` and `snapshot` raise.
    fn close(&mut self) {
        self.inner.close();
    }
}

/// The semantics version the snapshots and fixtures carry.
#[pyfunction]
pub(crate) fn environment_semantics_version() -> &'static str {
    ENVIRONMENT_SEMANTICS_VERSION
}

/// Entry lots that fit a dollar risk budget after modeled execution costs (`trading/risk/sizing.py`).
#[pyfunction]
#[pyo3(signature = (total_risk_budget_usd, entry_price, sl_price, contract_size, execution_reserve_per_lot, min_lot, max_lot, point_value, lot_step))]
#[allow(clippy::too_many_arguments)] // Python keywords are the API; see the batch constructor.
pub fn size_entry_lots(
    total_risk_budget_usd: f64,
    entry_price: f64,
    sl_price: f64,
    contract_size: f64,
    execution_reserve_per_lot: f64,
    min_lot: f64,
    max_lot: f64,
    point_value: f64,
    lot_step: f64,
) -> PyResult<f64> {
    qrl_environment::sizing::compute_lots_with_execution_reserve(
        qrl_environment::sizing::EntrySizing {
            total_risk_budget_usd,
            entry_price,
            sl_price,
            contract_size,
            execution_reserve_per_lot,
            min_lot,
            max_lot,
            point_value,
            lot_step,
        },
    )
    .map_err(PyValueError::new_err)
}

/// Modeled execution reserve in dollars for `lots` lots (`trading/risk/execution_reserve.py`).
#[pyfunction]
#[pyo3(signature = (lots, slippage_points, commission_per_lot, contract_size, point_value))]
pub fn modeled_reserve_usd(
    lots: f64,
    slippage_points: f64,
    commission_per_lot: f64,
    contract_size: f64,
    point_value: f64,
) -> PyResult<f64> {
    if ![
        lots,
        slippage_points,
        commission_per_lot,
        contract_size,
        point_value,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(PyValueError::new_err("reserve inputs must be finite"));
    }
    Ok(qrl_environment::sizing::modeled_execution_reserve_usd(
        lots,
        slippage_points,
        commission_per_lot,
        contract_size,
        point_value,
    ))
}

/// Entry lots for one trade under a risk policy: the approved dollar budget, then the lots that
/// fit it after the modeled execution reserve. Covers the non-repeated-payout path of
/// `simulation/environment/risk_runtime.py::_compute_lots_for`.
#[pyfunction]
#[pyo3(signature = (mode, risk_frac, equity, fixed_risk_usd, risk_band_max_usd, risk_frac_low, risk_frac_high, max_loss_per_trade_usd, guardrail_limit_usd, entry_price, sl_price, contract_size, slippage_points, commission_per_lot, point_value, min_lot, max_lot, lot_step))]
#[allow(clippy::too_many_arguments)] // Python keywords are the API; see the batch constructor.
pub fn size_entry_for_policy(
    mode: &str,
    risk_frac: f64,
    equity: f64,
    fixed_risk_usd: f64,
    risk_band_max_usd: f64,
    risk_frac_low: f64,
    risk_frac_high: f64,
    max_loss_per_trade_usd: f64,
    guardrail_limit_usd: f64,
    entry_price: f64,
    sl_price: f64,
    contract_size: f64,
    slippage_points: f64,
    commission_per_lot: f64,
    point_value: f64,
    min_lot: f64,
    max_lot: f64,
    lot_step: f64,
) -> PyResult<f64> {
    use qrl_environment::sizing::{
        compute_lots_with_execution_reserve, modeled_execution_reserve_usd, risk_budget_usd,
        EntrySizing, RiskBudgetInput, RiskMode,
    };
    let mode = RiskMode::parse(mode).map_err(PyValueError::new_err)?;
    let budget = risk_budget_usd(RiskBudgetInput {
        mode,
        risk_frac,
        equity,
        fixed_risk_usd,
        risk_band_max_usd,
        risk_frac_low,
        risk_frac_high,
        max_loss_per_trade_usd,
        guardrail_per_trade_limit_usd: guardrail_limit_usd,
    })
    .map_err(PyValueError::new_err)?;
    let reserve_per_lot = modeled_execution_reserve_usd(
        1.0,
        slippage_points,
        commission_per_lot,
        contract_size,
        point_value,
    );
    compute_lots_with_execution_reserve(EntrySizing {
        total_risk_budget_usd: budget,
        entry_price,
        sl_price,
        contract_size,
        execution_reserve_per_lot: reserve_per_lot,
        min_lot,
        max_lot,
        point_value,
        lot_step,
    })
    .map_err(PyValueError::new_err)
}
