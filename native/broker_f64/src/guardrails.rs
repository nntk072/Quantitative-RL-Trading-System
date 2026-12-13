//! Account breach guardrails (D-8): the first breached hard limit, in the Python order of
//! `FTMOGuardrails.breach_reason` (trailing drawdown, maximum loss floor, daily loss).
//!
//! The daily P&L is the equity against the session anchor of the chosen basis; the maximum-loss floor
//! follows the drawdown mode (static, end-of-day or intraday trailing) and the payout floor.

/// The equity reference of the maximum-loss floor (`FTMOGuardrails.max_drawdown_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawdownMode {
    Static,
    EndOfDay,
    IntradayTrailing,
}

/// The daily P&L basis (`RISK_DAILY_PNL_BASIS_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DailyBasis {
    /// Equity minus the session-start equity (`session_net_equity`, the default).
    SessionEquity,
    /// Equity minus the balance at the session start (`ftmo_midnight_balance`).
    MidnightBalance,
}

/// The hard limits and modes of the guardrails.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardrailConfig {
    pub daily_loss_limit_pct: f64,
    pub max_loss_limit_initial_pct: f64,
    /// Peak-to-trough cap as a fraction of the initial balance. Zero disables it.
    pub trailing_dd_limit: f64,
    pub mode: DrawdownMode,
}

/// The account quantities the breach checks read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccountView {
    pub initial_balance: f64,
    pub equity: f64,
    pub peak_equity: f64,
    pub peak_eod_equity: f64,
    pub session_start_equity: f64,
    pub session_start_balance: f64,
    pub payout_drawdown_floor: Option<f64>,
    pub basis: DailyBasis,
}

/// The first breached guardrail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreachReason {
    TrailingDd,
    MaxDrawdown,
    DailyLoss,
}

impl BreachReason {
    /// The stable reason code of the Python guardrail.
    pub fn code(self) -> &'static str {
        match self {
            BreachReason::TrailingDd => "trailing_dd",
            BreachReason::MaxDrawdown => "max_drawdown",
            BreachReason::DailyLoss => "daily_loss",
        }
    }
}

/// `max(0, initial) * pct`, the daily and maximum-loss allowances.
fn allowance(initial: f64, pct: f64) -> f64 {
    initial.max(0.0) * pct
}

/// The hard daily-loss threshold (`daily_limit_for`).
pub fn daily_limit(config: &GuardrailConfig, account: &AccountView) -> f64 {
    allowance(account.initial_balance, config.daily_loss_limit_pct)
}

/// The active maximum-loss floor, capped at the initial balance (`max_loss_floor_for`).
pub fn max_loss_floor(config: &GuardrailConfig, account: &AccountView) -> f64 {
    let initial = account.initial_balance;
    let allowed = allowance(initial, config.max_loss_limit_initial_pct);
    let mut floor = initial - allowed;
    match config.mode {
        DrawdownMode::Static => {}
        DrawdownMode::EndOfDay => floor = floor.max(account.peak_eod_equity - allowed),
        DrawdownMode::IntradayTrailing => floor = floor.max(account.peak_equity - allowed),
    }
    if config.mode != DrawdownMode::Static {
        if let Some(payout) = account.payout_drawdown_floor {
            floor = floor.max(payout);
        }
    }
    initial.min(floor)
}

/// The signed daily P&L on the chosen basis (`to_risk_state().daily_pnl`).
pub fn daily_pnl(account: &AccountView) -> f64 {
    match account.basis {
        DailyBasis::SessionEquity => account.equity - account.session_start_equity,
        DailyBasis::MidnightBalance => account.equity - account.session_start_balance,
    }
}

/// The first breached guardrail, or `None` when every limit holds (`breach_reason`).
pub fn breach_reason(config: &GuardrailConfig, account: &AccountView) -> Option<BreachReason> {
    if config.trailing_dd_limit > 0.0 {
        let cap = config.trailing_dd_limit * account.initial_balance;
        if account.peak_equity - account.equity >= cap {
            return Some(BreachReason::TrailingDd);
        }
    }
    if account.equity < max_loss_floor(config, account) {
        return Some(BreachReason::MaxDrawdown);
    }
    if daily_pnl(account) < -daily_limit(config, account) {
        return Some(BreachReason::DailyLoss);
    }
    None
}
