//! The approved dollar risk of a trade in the default dynamic mode (D-8): the least of the requested
//! equity-times-fraction budget, the configured per-trade loss, and the guardrail's per-trade limit
//! (`_compute_lots_for`, `risk_budget_from_equity`, `FTMOGuardrails.risk_per_trade_limit_for`).

/// `risk_budget_from_equity`: the non-negative dollar request.
pub fn risk_budget_from_equity(equity: f64, risk_fraction: f64) -> f64 {
    (equity * risk_fraction).max(0.0)
}

/// The guardrail's per-trade limit: a fraction of equity in the percent mode, else the fixed dollar limit.
pub fn risk_per_trade_limit(equity: f64, pct: f64, percent_mode: bool, fixed_usd: f64) -> f64 {
    if percent_mode {
        equity.max(0.0) * pct
    } else {
        fixed_usd
    }
}

/// The approved budget: the least of the request, the per-trade loss (non-negative) and the guardrail limit.
pub fn approved_risk_budget(requested: f64, max_loss_per_trade: f64, guard_limit: f64) -> f64 {
    requested.min(max_loss_per_trade.max(0.0)).min(guard_limit)
}

/// The three sizing modes of the environment's `_risk_budget_usd` (non-payout path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiskMode {
    /// The fixed dollar risk, whatever the fraction or equity.
    Fixed,
    /// The fraction normalised into the configured range, times the band ceiling.
    DollarBand,
    /// Equity times the fraction.
    Dynamic,
}

/// `_risk_budget_usd`: the requested dollar risk in the given mode. The dollar band clips the normalised
/// fraction to `[0, 1]`, as the environment does.
pub fn risk_budget_usd(
    mode: RiskMode,
    risk_frac: f64,
    equity: f64,
    fixed_risk_usd: f64,
    band_max_usd: f64,
    band_low: f64,
    band_high: f64,
) -> f64 {
    match mode {
        RiskMode::Fixed => fixed_risk_usd,
        RiskMode::DollarBand => {
            let unit = ((risk_frac - band_low) / (band_high - band_low)).clamp(0.0, 1.0);
            unit * band_max_usd
        }
        RiskMode::Dynamic => risk_budget_from_equity(equity, risk_frac),
    }
}

/// The approved decision of the repeated-payout path (`RiskBudgetDecision`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PayoutDecision {
    pub requested_usd: f64,
    pub approved_usd: f64,
    pub policy_cap_usd: f64,
    pub execution_reserve_usd: f64,
}

/// `approve_dynamic_risk`: the request is equity times the fraction; the policy cap is the least of the
/// policy fraction of equity, the daily capacity and the account capacity; the execution reserve comes
/// off the cap; the approval is the lesser of the request and what remains, never negative.
pub fn approve_dynamic_risk(
    equity: f64,
    risk_frac: f64,
    max_agent_risk_frac: f64,
    daily_capacity: f64,
    account_capacity: f64,
    execution_reserve_usd: f64,
) -> PayoutDecision {
    let requested = risk_budget_from_equity(equity, risk_frac);
    let policy_cap = risk_budget_from_equity(equity, max_agent_risk_frac)
        .min(daily_capacity.max(0.0))
        .min(account_capacity.max(0.0));
    let reserve = execution_reserve_usd.max(0.0);
    let approved = requested.min((policy_cap - reserve).max(0.0)).max(0.0);
    PayoutDecision {
        requested_usd: requested,
        approved_usd: approved,
        policy_cap_usd: policy_cap,
        execution_reserve_usd: reserve,
    }
}
