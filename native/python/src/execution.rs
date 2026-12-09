//! Python binding for the native execution engine (NATIVE-EXECUTION).
//!
//! Conversions and error mapping only. The semantics live in `qrl-execution`. Ledger dicts use the
//! layout of `tests/fixtures/parity/native/execution/execution_differential_v1.json`, so a Python test can
//! compare the binding against the committed fixture entry by entry.

use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qrl_domain::{DomainError, Side};
use qrl_execution::config::LotRule;
use qrl_execution::engine::Target;
use qrl_execution::market::{BarEvent, QuoteEvent};
use qrl_execution::{
    check_decision_clock, EntryKind, EntryRequest, EventKey, ExecError, ExecutionConfig,
    ExecutionEngine as CoreEngine, ExecutionMode, FeatureAvailability, LedgerEntry, MarketEvent,
    Protection, Reason, TerminalPolicy,
};

fn to_py_err(error: ExecError) -> PyErr {
    match error {
        ExecError::Domain(DomainError::Overflow) => PyOverflowError::new_err(error.to_string()),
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

fn parse_side(name: &str) -> PyResult<Side> {
    match name {
        "buy" => Ok(Side::Buy),
        "sell" => Ok(Side::Sell),
        other => Err(PyValueError::new_err(format!("unknown side {other:?}"))),
    }
}

fn parse_config(config: &Bound<'_, PyDict>) -> PyResult<ExecutionConfig> {
    let rule: Bound<'_, PyDict> = required(config, "lot_rule")?;
    let mode = match required::<String>(config, "mode")?.as_str() {
        "bar_reference" => ExecutionMode::BarReference,
        "quote_replay" => ExecutionMode::QuoteReplay,
        "conservative_interval" => ExecutionMode::ConservativeInterval,
        other => return Err(PyValueError::new_err(format!("unknown mode {other:?}"))),
    };
    let terminal = match required::<String>(config, "terminal")?.as_str() {
        "liquidate" => TerminalPolicy::Liquidate,
        "leave_open" => TerminalPolicy::LeaveOpen,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown terminal policy {other:?}"
            )))
        }
    };
    Ok(ExecutionConfig {
        mode,
        cents_per_tick_per_lot: required(config, "cents_per_tick_per_lot")?,
        commission_cents_per_lot: required(config, "commission_cents_per_lot")?,
        lot_rule: LotRule {
            min_lots: required(&rule, "min_lots")?,
            max_lots: required(&rule, "max_lots")?,
            step_lots: required(&rule, "step_lots")?,
        },
        default_spread_ticks: required(config, "default_spread_ticks")?,
        protective_slippage_ticks: required(config, "protective_slippage_ticks")?,
        market_slippage_ticks: required(config, "market_slippage_ticks")?,
        liquidity_cap_lots: optional(config, "liquidity_cap_lots")?,
        terminal,
        starting_cash_cents: required(config, "starting_cash_cents")?,
    })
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
        Reason::ManualClose => "manual_close",
        Reason::TerminalClose => "terminal_close",
        Reason::EmaExit => "ema_21_exit",
        Reason::SessionEndBeforeFill => "session_end_before_limit_fill",
        Reason::EodStale => "stale",
        Reason::SessionBlockedBeforeFill => "session_blocked_before_limit_fill",

        Reason::InsufficientMargin => "insufficient_margin",
    }
}

fn ledger_dict<'py>(py: Python<'py>, entry: &LedgerEntry) -> PyResult<Bound<'py, PyDict>> {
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

/// Deterministic execution of one instrument. Errors raised by the core engine map to
/// `ValueError`, and an overflow to `OverflowError`. After an error past admission the engine
/// refuses further calls, as the Rust engine does. The object is unsendable because the execution
/// model is a boxed trait object that is not `Sync`; one engine is used by one thread.
#[pyclass(name = "ExecutionEngine", module = "qrl_native", unsendable)]
struct PyExecutionEngine {
    inner: CoreEngine,
}

#[pymethods]
impl PyExecutionEngine {
    /// Builds an engine from a config dict with the fixture's keys. Missing keys raise
    /// `ValueError`; no value is defaulted.
    #[new]
    fn new(config: &Bound<'_, PyDict>) -> PyResult<Self> {
        let inner = CoreEngine::new(parse_config(config)?).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Submits an entry keyed at `(time_ns, seq)`. `targets` is a list of `(ticks, lots)` pairs,
    /// nearest first. Returns the order id; a lot-constraint violation is recorded as a rejection.
    #[pyo3(signature = (side, lots, time_ns, seq, expires_at_ns=None, stop_ticks=None, targets=Vec::new(), forced_exit_at_ns=None, rr_target=None))]
    #[allow(clippy::too_many_arguments)]
    fn submit(
        &mut self,
        side: &str,
        lots: i64,
        time_ns: i64,
        seq: u64,
        expires_at_ns: Option<i64>,
        stop_ticks: Option<i64>,
        targets: Vec<(i64, i64)>,
        forced_exit_at_ns: Option<i64>,
        rr_target: Option<f64>,
    ) -> PyResult<u64> {
        let request = EntryRequest {
            limit: None,
            key: EventKey { time_ns, seq },
            side: parse_side(side)?,
            lots,
            expires_at_ns,
            protection: Protection {
                stop_ticks,
                targets: targets
                    .into_iter()
                    .map(|(ticks, lots)| Target { ticks, lots })
                    .collect(),
                forced_exit_at_ns,
                rr_target,
            },
        };
        self.inner.submit(request).map_err(to_py_err)
    }

    /// Processes one OHLC bar. `spread_ticks` of `None` means the configured default applies.
    #[pyo3(signature = (time_ns, seq, close_time_ns, open, high, low, close, spread_ticks=None))]
    #[allow(clippy::too_many_arguments)]
    fn process_bar(
        &mut self,
        time_ns: i64,
        seq: u64,
        close_time_ns: i64,
        open: i64,
        high: i64,
        low: i64,
        close: i64,
        spread_ticks: Option<i64>,
    ) -> PyResult<()> {
        self.inner
            .process(MarketEvent::Bar(BarEvent {
                key: EventKey { time_ns, seq },
                close_time_ns,
                open,
                high,
                low,
                close,
                spread_ticks,
            }))
            .map_err(to_py_err)
    }

    /// Processes one observed bid/ask quote; only quote-replay engines accept it.
    fn process_quote(&mut self, time_ns: i64, seq: u64, bid: i64, ask: i64) -> PyResult<()> {
        self.inner
            .process(MarketEvent::Quote(QuoteEvent {
                key: EventKey { time_ns, seq },
                bid,
                ask,
            }))
            .map_err(to_py_err)
    }

    /// Ends the run: cancels a pending entry and applies the terminal policy.
    fn finish(&mut self) -> PyResult<()> {
        self.inner.finish().map_err(to_py_err)
    }

    /// The ledger in clock order, one dict per entry.
    fn ledger<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .ledger()
            .iter()
            .map(|entry| ledger_dict(py, entry))
            .collect()
    }

    /// The run manifest as canonical JSON text, for persistence next to the run's results.
    fn manifest_json(&self) -> String {
        self.inner.config().manifest().canonical_json()
    }

    /// Account cash in cents after every processed action.
    fn cash_cents(&self) -> i64 {
        self.inner.account().cash_cents()
    }

    /// Whether `finish` has run.
    fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }
}

/// Checks a decision's clock against the feature row it uses (see `check_decision_clock`).
/// Raises `ValueError` when the decision is not admissible.
#[pyfunction(name = "check_decision_clock")]
#[pyo3(signature = (feature_event_ns, feature_close_ns, feature_available_ns, decision_time_ns, decision_seq, fill_time_ns, fill_seq))]
#[allow(clippy::too_many_arguments)]
fn check_decision_clock_py(
    feature_event_ns: i64,
    feature_close_ns: i64,
    feature_available_ns: i64,
    decision_time_ns: i64,
    decision_seq: u64,
    fill_time_ns: i64,
    fill_seq: u64,
) -> PyResult<()> {
    check_decision_clock(
        FeatureAvailability {
            event_time_ns: feature_event_ns,
            close_time_ns: feature_close_ns,
            available_at_ns: feature_available_ns,
        },
        EventKey {
            time_ns: decision_time_ns,
            seq: decision_seq,
        },
        EventKey {
            time_ns: fill_time_ns,
            seq: fill_seq,
        },
    )
    .map_err(to_py_err)
}

/// Version of the execution semantics recorded in every manifest.
#[pyfunction]
fn execution_semantics_version() -> &'static str {
    qrl_execution::EXECUTION_SEMANTICS_VERSION
}

/// Registers the execution classes and functions on the `qrl_native` module.
pub(crate) fn register(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add_class::<PyExecutionEngine>()?;
    module.add_function(wrap_pyfunction!(check_decision_clock_py, module)?)?;
    module.add_function(wrap_pyfunction!(execution_semantics_version, module)?)?;
    Ok(())
}
