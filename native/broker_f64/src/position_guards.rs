//! Position guards of a long position in close-quote mode (D-8): the maximum age, the stale-progress
//! counter, and the adverse-loss cut, applied after the bar's excursion update.
//!
//! Mirrors `TradingEnv._apply_position_guards` for a fixed stop mode, the default take-profit mode
//! and no tick book (the close-quote path). Expressions keep the Python order. A force close books
//! the bar's own quote with the tick slippage on the transacted side, as `_force_close_guard` does.

use crate::tick_exit::adverse_tick_fill_quote;
use crate::{Account, Broker, BrokerError, Position, Quote};

/// Guard parameters of the environment (`_eod_*` attributes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardConfig {
    pub max_age_hours: f64,
    pub stale_bars: i64,
    pub progress_atr: f64,
    pub max_loss_usd: f64,
    pub respect_planned_risk: bool,
    pub planned_risk_multiplier: f64,
}

/// The excursion and progress state the guards read and update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardState {
    pub mfe: f64,
    pub mae: f64,
    pub best_favorable: f64,
    pub stale_counter: i64,
    pub last_progress_favorable: f64,
}

/// The bar a guard evaluates: its time, range and the close quote (bid and ask).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardBar {
    pub time_ns: i64,
    pub high: f64,
    pub low: f64,
    pub bid: f64,
    pub ask: f64,
}

/// What the guards did on the bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GuardOutcome {
    /// The position stays open.
    Open,
    /// A guard force-closed the position: its reason, the fill price and the P&L.
    Closed {
        reason: &'static str,
        price: f64,
        pnl: f64,
    },
}

/// `adverse_position_loss_limit_usd`: the cut, never inside the planned risk when it is respected.
pub fn adverse_loss_limit_usd(
    configured_limit_usd: f64,
    planned_risk_usd: f64,
    respect_planned_risk: bool,
    planned_risk_multiplier: f64,
) -> Result<f64, BrokerError> {
    if ![
        configured_limit_usd,
        planned_risk_usd,
        planned_risk_multiplier,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(BrokerError::NonFinite);
    }
    if configured_limit_usd < 0.0 || planned_risk_usd < 0.0 || planned_risk_multiplier < 0.0 {
        return Err(BrokerError::InvalidStop);
    }
    if !respect_planned_risk || planned_risk_usd <= 0.0 {
        return Ok(configured_limit_usd);
    }
    Ok(configured_limit_usd.max(planned_risk_multiplier * planned_risk_usd))
}

/// Applies the guards to one bar. `entry_ns` is the entry timestamp when known; `entry_atr` and
/// `planned_risk_usd` are the position's ATR and planned risk (zero when unknown).
#[allow(clippy::too_many_arguments)]
pub fn apply_position_guards(
    broker: &Broker,
    account: &mut Account,
    position: &mut Position,
    entry_ns: Option<i64>,
    entry_atr: f64,
    planned_risk_usd: f64,
    state: &mut GuardState,
    bar: GuardBar,
    eod: bool,
    tick_slippage_points: f64,
    config: &GuardConfig,
) -> Result<GuardOutcome, BrokerError> {
    let force_close = |broker: &Broker,
                       account: &mut Account,
                       position: &mut Position,
                       reason: &'static str|
     -> Result<GuardOutcome, BrokerError> {
        let adjusted = adverse_tick_fill_quote(
            Quote {
                bid: bar.bid,
                ask: bar.ask,
            },
            position.direction,
            tick_slippage_points,
        )?;
        let (pnl, price) = broker.close_position(account, position, adjusted, None)?;
        Ok(GuardOutcome::Closed { reason, price, pnl })
    };

    if let Some(entry) = entry_ns {
        // Python: (bar_time - entry).total_seconds() / 3600.
        let age_hours = ((bar.time_ns - entry) as f64 / 1e9) / 3600.0;
        if age_hours > config.max_age_hours {
            return force_close(broker, account, position, "max_age");
        }
    }
    let entry_price = position.entry_price;
    let favorable = bar.high - entry_price;
    let adverse = entry_price - bar.low;
    state.mfe = state.mfe.max(favorable);
    state.mae = state.mae.max(adverse);
    state.best_favorable = state.best_favorable.max(favorable);

    let threshold = config.progress_atr * entry_atr;
    if threshold > 0.0 && (favorable - state.last_progress_favorable) >= threshold {
        state.last_progress_favorable = favorable;
        state.stale_counter = 0;
    } else {
        state.stale_counter += 1;
    }

    let notional_adverse = adverse * position.size * broker.contract_size * broker.cost.point_value;
    let cut = adverse_loss_limit_usd(
        config.max_loss_usd,
        planned_risk_usd,
        config.respect_planned_risk,
        config.planned_risk_multiplier,
    )?;
    if notional_adverse >= cut {
        return force_close(broker, account, position, "eod_max_loss");
    }
    if eod && state.stale_counter >= config.stale_bars {
        return force_close(broker, account, position, "stale");
    }
    Ok(GuardOutcome::Open)
}
