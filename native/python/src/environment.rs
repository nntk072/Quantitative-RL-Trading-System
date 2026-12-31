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
    AccountV2Spec, Action, BreachReason, BreachSpec, DailyBasis, Dataset, DayAccounting,
    Diagnostics, DrawdownAnchor, DsrSpec, EnvError, EnvSpec, EquityLogGrowthDrawdownSpec,
    Observation, PayoutSpec, PnlSpec, RewardSpec, Snapshot, SweepBase, SweepComposite,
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

pub(crate) fn required<'py, T>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    match dict.get_item(key)? {
        Some(value) => value.extract::<T>().map_err(Into::into),
        None => Err(PyValueError::new_err(format!("missing key {key}"))),
    }
}

pub(crate) fn optional<'py, T>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<T>>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => Ok(Some(value.extract::<T>().map_err(Into::into)?)),
        _ => Ok(None),
    }
}

/// One bar of PO3 mode inputs as Python passes it (see `attach_po3_mode`).
type PoModeRow = (bool, f64, bool, bool, bool, bool, bool, bool, bool);

/// One bar of baseline evidence inputs as Python passes it.
type BaselineRow = (bool, bool, bool, bool, bool, bool, bool, bool, bool, bool);

/// Parses an exit layer: `max_age_hours` and `adverse_cut` are optional; a missing or None key leaves the
/// guard off. Shared by the single and the batched environment bindings.
pub(crate) fn parse_exit_layer(
    layer: &Bound<'_, PyDict>,
) -> PyResult<qrl_environment::exits::ExitLayer> {
    let adverse_cut = match layer.get_item("adverse_cut")? {
        Some(value) if !value.is_none() => {
            let cut = value.cast::<PyDict>()?;
            Some(qrl_environment::exits::AdverseCut {
                max_loss_usd: required(cut, "max_loss_usd")?,
                respect_planned_risk: required(cut, "respect_planned_risk")?,
                planned_risk_mult: required(cut, "planned_risk_mult")?,
            })
        }
        _ => None,
    };
    let breakeven = match layer.get_item("breakeven")? {
        Some(value) if !value.is_none() => {
            let rule = value.cast::<PyDict>()?;
            Some(qrl_environment::exits::Breakeven {
                trigger_r: required(rule, "trigger_r")?,
                buffer_ticks: required(rule, "buffer_ticks")?,
            })
        }
        _ => None,
    };
    let take_profit = match layer.get_item("take_profit")? {
        Some(value) if !value.is_none() => {
            let rule = value.cast::<PyDict>()?;
            Some(qrl_environment::exits::TakeProfitRule {
                alpha: required(rule, "alpha")?,
            })
        }
        _ => None,
    };
    let ema = match layer.get_item("ema")? {
        Some(value) if !value.is_none() => {
            let rule = value.cast::<PyDict>()?;
            let runner_fraction: f64 = required(rule, "runner_fraction")?;
            if !(0.0..1.0).contains(&runner_fraction) {
                return Err(PyValueError::new_err(
                    "ema runner_fraction must be in [0, 1)",
                ));
            }
            Some(qrl_environment::exits::EmaRule {
                column: required(rule, "column")?,
                runner_fraction,
            })
        }
        _ => None,
    };
    let progress = match layer.get_item("progress")? {
        Some(value) if !value.is_none() => {
            let rule = value.cast::<PyDict>()?;
            let stale_bars: i64 = required(rule, "stale_bars")?;
            let stale_bars = u32::try_from(stale_bars)
                .map_err(|_| PyValueError::new_err("progress stale_bars must be non-negative"))?;
            Some(qrl_environment::exits::ProgressRule {
                atr_column: required(rule, "atr_column")?,
                progress_atr: required(rule, "progress_atr")?,
                stale_bars,
            })
        }
        _ => None,
    };
    Ok(qrl_environment::exits::ExitLayer {
        max_age_hours: optional(layer, "max_age_hours")?,
        adverse_cut,
        breakeven,
        take_profit,
        ema,
        progress,
        tick_exits: optional::<bool>(layer, "tick_exits")?.unwrap_or(false),
        session_end: optional::<bool>(layer, "session_end")?.unwrap_or(false),
        trailing: optional::<f64>(layer, "trailing_buffer_points")?
            .map(|buffer_points| qrl_environment::exits::Trailing { buffer_points }),
        swing: match (
            optional::<usize>(layer, "swing_high_column")?,
            optional::<usize>(layer, "swing_low_column")?,
        ) {
            (Some(high), Some(low)) => Some(qrl_environment::exits::SwingColumns {
                high,
                low,
                close: optional::<usize>(layer, "close_column")?,
            }),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "swing_high_column and swing_low_column must be given together",
                ))
            }
        },
    })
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
// Spec keys that name an unported feature. Repeated payout (a dict) and survival are ported (D-75, D-79).
const NOT_PORTED_FEATURES: [&str; 1] = ["eod_lock"];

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
        "equity_log_growth_drawdown" => {
            RewardSpec::EquityLogGrowthDrawdown(EquityLogGrowthDrawdownSpec {
                scale: required(&reward, "scale")?,
                peak_drawdown_weight: required(&reward, "peak_drawdown_weight")?,
                daily_drawdown_weight: required(&reward, "daily_drawdown_weight")?,
                breach_penalty: required(&reward, "breach_penalty")?,
                daily_room_weight: required(&reward, "daily_room_weight")?,
                max_loss_room_weight: required(&reward, "max_loss_room_weight")?,
                daily_room_start: required(&reward, "daily_room_start")?,
                daily_room_end: required(&reward, "daily_room_end")?,
                max_loss_room_start: required(&reward, "max_loss_room_start")?,
                max_loss_room_end: required(&reward, "max_loss_room_end")?,
                entry_friction_weight: required(&reward, "entry_friction_weight")?,
                entry_friction_free: required(&reward, "entry_friction_free")?,
                realized_r_weight: required(&reward, "realized_r_weight")?,
            })
        }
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
        "survival" => RewardSpec::Survival,
        "sweep" => {
            let base = match required::<String>(&reward, "base")?.as_str() {
                "dsr" => SweepBase::Dsr(DsrSpec {
                    eta: required(&reward, "eta")?,
                    soft_max_loss_usd: optional(&reward, "soft_max_loss_usd")?,
                    max_loss_usd: required(&reward, "max_loss_usd")?,
                    soft_trailing_dd: optional(&reward, "soft_trailing_dd")?,
                    trailing_dd_limit: required(&reward, "trailing_dd_limit")?,
                }),
                "pnl" => SweepBase::Pnl(PnlSpec {
                    soft_loss_frac: required(&reward, "soft_loss_frac")?,
                    soft_band_weight: required(&reward, "soft_band_weight")?,
                    soft_max_loss_usd: optional(&reward, "soft_max_loss_usd")?,
                    max_loss_usd: required(&reward, "max_loss_usd")?,
                    soft_trailing_dd: optional(&reward, "soft_trailing_dd")?,
                    trailing_dd_limit: required(&reward, "trailing_dd_limit")?,
                }),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown sweep base {other:?}"
                    )));
                }
            };
            RewardSpec::Sweep(SweepComposite {
                base,
                dsr_weight: required(&reward, "dsr_weight")?,
                sweep_weight: required(&reward, "sweep_weight")?,
                alpha: required(&reward, "alpha")?,
                beta: required(&reward, "beta")?,
                hold_bars: required(&reward, "hold_bars")?,
                decay_grace_min: required(&reward, "decay_grace_min")?,
                decay_horizon_min: required(&reward, "decay_horizon_min")?,
            })
        }
        "rr" => RewardSpec::RMultiple(PnlSpec {
            soft_loss_frac: required(&reward, "soft_loss_frac")?,
            soft_band_weight: required(&reward, "soft_band_weight")?,
            soft_max_loss_usd: optional(&reward, "soft_max_loss_usd")?,
            max_loss_usd: required(&reward, "max_loss_usd")?,
            soft_trailing_dd: optional(&reward, "soft_trailing_dd")?,
            trailing_dd_limit: required(&reward, "trailing_dd_limit")?,
        }),
        "pnl" => RewardSpec::Pnl(PnlSpec {
            soft_loss_frac: required(&reward, "soft_loss_frac")?,
            soft_band_weight: required(&reward, "soft_band_weight")?,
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
                episodic: optional(&breach, "episodic")?.unwrap_or(true),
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
    let repeated_payout = match optional::<Bound<'_, PyDict>>(spec, "repeated_payout")? {
        None => None,
        Some(payout) => Some(PayoutSpec {
            operating_balance_cents: required(&payout, "operating_balance_cents")?,
            profit_target_cents: required(&payout, "profit_target_cents")?,
            max_agent_risk_frac: required(&payout, "max_agent_risk_frac")?,
            execution_reserve_usd: required(&payout, "execution_reserve_usd")?,
        }),
    };
    let margin_cents_per_tick_per_lot: Option<f64> =
        optional(spec, "margin_cents_per_tick_per_lot")?;
    let account_v2 = match optional::<Bound<'_, PyDict>>(spec, "account_v2")? {
        None => None,
        Some(account) => Some(AccountV2Spec {
            age_scale_bars: required(&account, "age_scale_bars")?,
            minutes_per_step: required(&account, "minutes_per_step")?,
            risk_per_trade_usd: optional(&account, "risk_per_trade_usd")?.unwrap_or(0.0),
            risk_per_trade_pct: optional(&account, "risk_per_trade_pct")?,
            daily_loss_limit_usd: required(&account, "daily_loss_limit_usd")?,
            max_loss_limit_usd: required(&account, "max_loss_limit_usd")?,
            trailing_dd_limit: required(&account, "trailing_dd_limit")?,
        }),
    };
    Ok(EnvSpec {
        account_v2,
        margin_cents_per_tick_per_lot,
        repeated_payout,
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

/// The explicit stop and take-profit modes of an entry: `"fixed"`, `"breakeven"` or `"trailing"` per key. A
/// missing or None key defers that mode to the default state machine.
fn parse_modes(action: &Bound<'_, PyDict>) -> PyResult<qrl_environment::exits::TradeModes> {
    fn mode(name: Option<String>) -> PyResult<Option<qrl_environment::exits::SlMode>> {
        use qrl_environment::exits::SlMode;
        match name.as_deref() {
            None => Ok(None),
            Some("fixed") => Ok(Some(SlMode::Fixed)),
            Some("breakeven") => Ok(Some(SlMode::Breakeven)),
            Some("trailing") => Ok(Some(SlMode::Trailing)),
            Some(other) => Err(PyValueError::new_err(format!("unknown mode {other:?}"))),
        }
    }
    Ok(qrl_environment::exits::TradeModes {
        sl: mode(optional(action, "sl_mode")?)?,
        tp: mode(optional(action, "tp_mode")?)?,
        ema_exit: optional::<bool>(action, "ema_exit")?.unwrap_or(false),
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
                modes: parse_modes(action)?,
            })
        }
        "strategy" => {
            let direction: i64 = required(action, "direction")?;
            let direction = i8::try_from(direction)
                .map_err(|_| PyValueError::new_err("strategy direction must be 1 or -1"))?;
            Ok(Action::Strategy {
                direction,
                sl_fraction: required(action, "sl_fraction")?,
                tp_fraction: required(action, "tp_fraction")?,
                ema_exit: optional::<bool>(action, "ema_exit")?.unwrap_or(false),
                risk_frac: required(action, "risk_frac")?,
            })
        }
        "trade_setup" => {
            let raw: Vec<f32> = required(action, "raw")?;
            Ok(Action::TradeSetup {
                raw: qrl_environment::action::TradeSetupVector::new(&raw).map_err(to_py_err)?,
            })
        }
        "decided" => Ok(Action::Decided {
            index: required(action, "index")?,
            stop_buffer_ticks: required(action, "stop_buffer_ticks")?,
            risk_frac_low: required(action, "risk_frac_low")?,
            risk_frac_high: required(action, "risk_frac_high")?,
            rr_low: required(action, "rr_low")?,
            rr_high: required(action, "rr_high")?,
            modes: parse_modes(action)?,
        }),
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
    dict.set_item("payout_cents", transition.payout_cents)?;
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
        Reason::ManualClose => "manual_close",
        Reason::TerminalClose => "terminal_close",
        Reason::EmaExit => "ema_21_exit",
        Reason::SessionEndBeforeFill => "session_end_before_limit_fill",
        Reason::EodStale => "stale",
        Reason::SessionBlockedBeforeFill => "session_blocked_before_limit_fill",

        Reason::InsufficientMargin => "insufficient_margin",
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
        let entry_state_visibility =
            optional::<bool>(spec, "entry_state_visibility")?.unwrap_or(false);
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
        inner.set_entry_state_visibility(entry_state_visibility);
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
            guardrail_per_trade_fraction: optional(policy, "guardrail_per_trade_fraction")?,
            max_room_risk_frac: optional::<f64>(policy, "max_room_risk_frac")?.unwrap_or(0.0),
        };
        self.inner.set_risk_policy(policy).map_err(to_py_err)
    }

    /// Attaches the feature column names, in the feature matrix's column order, before the first reset. With
    /// names, the baseline evidence's per-side idea result comes from the native entry-idea context.
    fn attach_feature_names(&mut self, names: Vec<String>) -> PyResult<()> {
        self.inner.set_feature_names(names).map_err(to_py_err)
    }

    /// Attaches the structural levels, one list per bar in order: `(po3_manipulation_low,
    /// po3_manipulation_high, sweep_low_level, sweep_high_level, prev_day_high, prev_day_low)`, NaN when absent.
    fn attach_structure_levels(&mut self, levels: Vec<Vec<f64>>) -> PyResult<()> {
        let levels = levels
            .into_iter()
            .map(|r| {
                if r.len() != 6 {
                    return Err(PyValueError::new_err(
                        "each structure row must hold 6 levels",
                    ));
                }
                Ok(qrl_environment::dataset::StructureLevels {
                    po3_manipulation_low: r[0],
                    po3_manipulation_high: r[1],
                    sweep_low_level: r[2],
                    sweep_high_level: r[3],
                    prev_day_high: r[4],
                    prev_day_low: r[5],
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.inner.set_structure_levels(levels).map_err(to_py_err)
    }

    /// Selects the distribution strategy's evidence before the first reset. One list per bar, in order:
    /// `(po3_distribution, po3_distribution_direction, htf_day_bias, po3_distribution_after_ifvg,
    /// po3_ifvg_confirmed, ifvg_bull_confirmed, ifvg_bear_confirmed, ifvg_retest_bull, ifvg_retest_bear,
    /// ifvg_bull_age, ifvg_bear_age)`, the reference's resolved values (NaN allowed). `mode` is `legacy`,
    /// `confirmed_first_eligible` or `confirmed_retest`.
    fn attach_distribution_strategy(
        &mut self,
        rows: Vec<Vec<f64>>,
        mode: &str,
        candidate_max_age_bars: i64,
    ) -> PyResult<()> {
        let mode = match mode {
            "legacy" => qrl_environment::distribution::DistributionMode::Legacy,
            "confirmed_first_eligible" => {
                qrl_environment::distribution::DistributionMode::ConfirmedFirstEligible
            }
            "confirmed_retest" => qrl_environment::distribution::DistributionMode::ConfirmedRetest,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown distribution mode {other:?}"
                )))
            }
        };
        let rows = rows
            .into_iter()
            .map(|r| {
                if r.len() != 11 {
                    return Err(PyValueError::new_err(
                        "each distribution row must hold 11 values",
                    ));
                }
                Ok(qrl_environment::distribution::DistributionRow {
                    po3_distribution: r[0],
                    po3_distribution_direction: r[1],
                    htf_day_bias: r[2],
                    po3_distribution_after_ifvg: r[3],
                    po3_ifvg_confirmed: r[4],
                    ifvg_bull_confirmed: r[5],
                    ifvg_bear_confirmed: r[6],
                    ifvg_retest_bull: r[7],
                    ifvg_retest_bear: r[8],
                    ifvg_bull_age: r[9],
                    ifvg_bear_age: r[10],
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let config = qrl_environment::distribution::DistributionConfig {
            mode,
            candidate_max_age_bars,
        };
        self.inner
            .set_distribution_strategy(rows, config)
            .map_err(to_py_err)
    }

    /// Selects the PO3/IFVG strategy's evidence before the first reset. One tuple per bar, in order:
    /// `(dist_after_ifvg, dist_long, dist_short, ifvg_bull_active, ifvg_bear_active, ob_bull_retest,
    /// ob_bear_retest, sd_long, sd_short, fvg_retest_bull, ifvg_retest_bull, fvg_retest_bear, ifvg_retest_bear,
    /// fvg_bull_active, fvg_bear_active)`. `require_price_retest` is the strategy's setting.
    fn attach_po3_strategy(
        &mut self,
        flags: Vec<Vec<bool>>,
        require_price_retest: bool,
    ) -> PyResult<()> {
        let flags = flags
            .into_iter()
            .map(|r| {
                if r.len() != 15 {
                    return Err(PyValueError::new_err("each PO3 row must hold 15 flags"));
                }
                Ok(qrl_environment::po3_direction::Po3Flags {
                    dist_after_ifvg: r[0],
                    dist_long: r[1],
                    dist_short: r[2],
                    ifvg_bull_active: r[3],
                    ifvg_bear_active: r[4],
                    ob_bull_retest: r[5],
                    ob_bear_retest: r[6],
                    sd_long: r[7],
                    sd_short: r[8],
                    fvg_retest_bull: r[9],
                    ifvg_retest_bull: r[10],
                    fvg_retest_bear: r[11],
                    ifvg_retest_bear: r[12],
                    fvg_bull_active: r[13],
                    fvg_bear_active: r[14],
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.inner
            .set_po3_strategy(flags, require_price_retest)
            .map_err(to_py_err)
    }

    /// Selects the PO3/IFVG entry mode (`legacy`, `confirmed_first_eligible`, `confirmed_retest`,
    /// `preconfirmation_exploratory`), with one tuple per bar `(ifvg_confirmed, distribution_direction,
    /// after_ifvg, ifvg_retest_bull, ifvg_retest_bear, age_ok_bull, age_ok_bear, fvg_retest_bull,
    /// fvg_retest_bear)`. The legacy mode ignores the inputs. Before the first reset; the PO3 flags first.
    fn attach_po3_mode(&mut self, mode: &str, inputs: Vec<PoModeRow>) -> PyResult<()> {
        let mode = qrl_environment::po3_direction::Po3Mode::from_name(mode)
            .ok_or_else(|| PyValueError::new_err(format!("unknown PO3 entry mode: {mode}")))?;
        let inputs = inputs
            .into_iter()
            .map(|r| qrl_environment::po3_direction::Po3ModeInputs {
                ifvg_confirmed: r.0,
                distribution_direction: r.1,
                after_ifvg: r.2,
                ifvg_retest_bull: r.3,
                ifvg_retest_bear: r.4,
                age_ok_bull: r.5,
                age_ok_bear: r.6,
                fvg_retest_bull: r.7,
                fvg_retest_bear: r.8,
            })
            .collect();
        self.inner.set_po3_mode(mode, inputs).map_err(to_py_err)
    }

    /// Attaches the baseline evidence inputs: one tuple per bar `(bull_retest, bear_retest, sweep_low,
    /// sweep_high, swing_low_event, swing_high_event, idea_long, idea_short, ideas_active_long,
    /// ideas_active_short)`. Before the first reset.
    fn attach_baseline_inputs(&mut self, inputs: Vec<BaselineRow>) -> PyResult<()> {
        let inputs = inputs
            .into_iter()
            .map(|row| qrl_environment::baseline_evidence::BaselineInputs {
                bull_retest: row.0,
                bear_retest: row.1,
                sweep_low: row.2,
                sweep_high: row.3,
                swing_low_event: row.4,
                swing_high_event: row.5,
                idea_long: row.6,
                idea_short: row.7,
                ideas_active_long: row.8,
                ideas_active_short: row.9,
            })
            .collect();
        self.inner.set_baseline_inputs(inputs).map_err(to_py_err)
    }

    /// Attaches the per-bar entry evidence: one tuple `(evidence_detected, invalidated, arm_condition,
    /// retest_confirmed, direction)` per bar, from the strategy's predicates. Before the first reset. With
    /// evidence, a decided entry is gated by the entry-state machine.
    fn attach_entry_evidence(&mut self, flags: Vec<(bool, bool, bool, bool, i64)>) -> PyResult<()> {
        let flags = flags
            .into_iter()
            .map(
                |(evidence_detected, invalidated, arm_condition, retest_confirmed, direction)| {
                    qrl_environment::dataset::EntryFlags {
                        evidence_detected,
                        invalidated,
                        arm_condition,
                        retest_confirmed,
                        direction,
                    }
                },
            )
            .collect();
        self.inner.set_entry_evidence(flags).map_err(to_py_err)
    }

    /// Attaches the news and spike guard mask (one flag per bar, from `market_data/news/guard.py`) before the
    /// first reset. True bars refuse new entries.
    fn attach_news_mask(&mut self, mask: Vec<bool>) -> PyResult<()> {
        self.inner.set_news_mask(mask).map_err(to_py_err)
    }

    /// Attaches the trade-setup inputs (schema, decoder and placement parameters, and one row per decision bar)
    /// before the first reset. The trade-setup action resolves against them (D-71).
    fn attach_trade_setup(
        &mut self,
        spec: &Bound<'_, PyDict>,
        bars: &Bound<'_, PyList>,
    ) -> PyResult<()> {
        let inputs = crate::trade_setup::parse_trade_setup_inputs(spec, bars)?;
        self.inner.set_trade_setup(inputs).map_err(to_py_err)
    }

    /// Attaches the peak drawdown rules before the first reset: the intraday fraction of the account peak and the
    /// end-of-day dollar limit (zero disables each).
    fn set_peak_dd(&mut self, intraday_fraction: f64, eod_usd: f64) -> PyResult<()> {
        self.inner
            .set_peak_dd(intraday_fraction, eod_usd)
            .map_err(to_py_err)
    }

    /// Attaches the per-bar sweep inputs before the first reset: one tuple per bar of `(close, london_high,
    /// london_low, asian_high, asian_low, minutes_since_open)`, NaN for an absent level.
    fn set_sweep_inputs(&mut self, rows: Vec<(f64, f64, f64, f64, f64, f64)>) -> PyResult<()> {
        let bars = rows
            .into_iter()
            .map(
                |(price, london_high, london_low, asian_high, asian_low, minutes_since_open)| {
                    qrl_environment::reward::SweepBar {
                        price,
                        london_high,
                        london_low,
                        asian_high,
                        asian_low,
                        minutes_since_open,
                    }
                },
            )
            .collect();
        self.inner.set_sweep_inputs(bars).map_err(to_py_err)
    }

    /// Attaches per-bar weighted strategy-reward bonuses `(long_bonus, short_bonus)` before the first reset.
    fn set_strategy_reward_inputs(&mut self, rows: Vec<(f64, f64)>) -> PyResult<()> {
        self.inner
            .set_strategy_reward_inputs(rows)
            .map_err(to_py_err)
    }

    /// Attaches the NY decision bar indices (sorted, inside the dataset) before the first reset. Without them every
    /// bar is a decision bar; with them an overnight gap is replayed when the position is held across it.
    fn attach_ny_indices(&mut self, indices: Vec<usize>) -> PyResult<()> {
        self.inner.set_ny_indices(indices).map_err(to_py_err)
    }

    /// Attaches the quote ticks (`ts_ns`, `bid`, `ask`, in ticks) before the first reset. The tick-execution
    /// exits read them when `tick_exits` is set in the exit layer.
    fn attach_ticks(&mut self, ts_ns: Vec<i64>, bid: Vec<f64>, ask: Vec<f64>) -> PyResult<()> {
        self.inner
            .set_tick_series(qrl_environment::dataset::TickSeries { ts_ns, bid, ask })
            .map_err(to_py_err)
    }

    /// Sets the first decision bar of every episode, before the first reset.
    fn set_start_index(&mut self, index: usize) -> PyResult<()> {
        self.inner.set_start_index(index).map_err(to_py_err)
    }

    /// Sets the optional episode step cap (`max_episode_steps`).
    fn set_max_episode_steps(&mut self, max_steps: Option<usize>) -> PyResult<()> {
        self.inner
            .set_max_episode_steps(max_steps)
            .map_err(to_py_err)
    }

    /// Sets the randomized fill latency bound in nanoseconds, before the first reset. Zero draws nothing.
    fn set_randomized_latency_ns(&mut self, bound_ns: i64) -> PyResult<()> {
        self.inner
            .set_randomized_latency_ns(bound_ns)
            .map_err(to_py_err)
    }

    /// Sets the longest wait for an executable tick quote after an order, in nanoseconds, before the first reset.
    fn set_tick_quote_wait_ns(&mut self, wait_ns: i64) -> PyResult<()> {
        self.inner
            .set_tick_quote_wait_ns(wait_ns)
            .map_err(to_py_err)
    }

    /// Sets the stop reference level (in ticks, or None) of the next entry. It is consumed when that entry
    /// fills, and is used by the default stop-mode state machine of the exit layer.
    fn set_entry_reference(&mut self, reference_ticks: Option<i64>) {
        self.inner.set_entry_reference(reference_ticks);
    }

    /// Sets the exit layer. Keys: `max_age_hours` (optional, a positive number of hours) and
    /// `adverse_cut` (optional dict with `max_loss_usd`, `respect_planned_risk` and `planned_risk_mult`).
    /// A missing or None key leaves that guard off. Not part of the snapshot.
    fn set_exit_layer(&mut self, layer: &Bound<'_, PyDict>) -> PyResult<()> {
        let layer = parse_exit_layer(layer)?;
        self.inner.set_exit_layer(layer).map_err(to_py_err)
    }

    /// Starts an episode at bar 0 and returns the observation.
    fn reset<'py>(&mut self, py: Python<'py>, seed: u64) -> PyResult<Bound<'py, PyDict>> {
        let observation = py.detach(|| self.inner.reset(seed)).map_err(to_py_err)?;
        observation_dict(py, &observation)
    }

    /// Applies one action and returns the transition. A refused action raises and changes nothing.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        action: &Bound<'_, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let action = parse_action(action)?;
        let transition = py.detach(|| self.inner.step(action)).map_err(to_py_err)?;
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
    #[allow(clippy::too_many_arguments)] // Python staticmethod keywords are the API; adding `py` for GIL detach crosses 7.
    fn restore(
        py: Python<'_>,
        spec: &Bound<'_, PyDict>,
        bars: &Bound<'_, PyList>,
        features: Vec<Vec<Option<f64>>>,
        snapshot: &Bound<'_, PyDict>,
        session_ids: Option<Vec<i64>>,
        diagnostics: &str,
        day_ids: Option<Vec<i64>>,
    ) -> PyResult<Self> {
        let entry_state_visibility =
            optional::<bool>(spec, "entry_state_visibility")?.unwrap_or(false);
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
        let shared_dataset = Arc::new(dataset);
        let mut inner = py
            .detach(|| TradingEnvironment::restore(spec, shared_dataset, &snapshot))
            .map_err(to_py_err)?;
        inner.set_entry_state_visibility(entry_state_visibility);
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
