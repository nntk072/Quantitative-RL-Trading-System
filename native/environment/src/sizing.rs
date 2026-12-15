//! Entry sizing: the lots that fit a dollar risk budget after modeled execution costs.
//!
//! Mirrors `trading/risk/sizing.py::compute_lots_with_execution_reserve`, the stop-loss risk,
//! and `trading/risk/execution_reserve.py::modeled_execution_reserve_usd`, for finite inputs.
//! Non-finite inputs are refused, where the Python reference would propagate NaN.

/// Inputs of one entry-sizing call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntrySizing {
    /// Dollar risk budget for the trade, before execution costs are reserved.
    pub total_risk_budget_usd: f64,
    /// Price at which the position is opened (the fill price).
    pub entry_price: f64,
    /// Protective stop price.
    pub sl_price: f64,
    /// Units represented by one lot.
    pub contract_size: f64,
    /// Modeled execution reserve per lot, in dollars.
    pub execution_reserve_per_lot: f64,
    /// Smallest tradable lot size.
    pub min_lot: f64,
    /// Largest tradable lot size.
    pub max_lot: f64,
    /// Account-currency value of one price unit per contract-size unit.
    pub point_value: f64,
    /// Broker volume increment; the result is rounded down to this step.
    pub lot_step: f64,
}

/// Dollar stop-loss risk of `lots` lots over a stop distance in price units.
pub fn stop_loss_risk_usd(
    stop_distance: f64,
    lots: f64,
    contract_size: f64,
    point_value: f64,
) -> f64 {
    stop_distance.abs() * lots * contract_size * point_value
}

/// Dollar reserve for adverse stop slippage and round-trip commission on `lots` lots.
pub fn modeled_execution_reserve_usd(
    lots: f64,
    slippage_points: f64,
    commission_per_lot: f64,
    contract_size: f64,
    point_value: f64,
) -> f64 {
    let lots = lots.max(0.0);
    let adverse_stop_slippage = slippage_points * lots * contract_size * point_value;
    let round_trip_commission = 2.0 * commission_per_lot * lots;
    (adverse_stop_slippage + round_trip_commission).max(0.0)
}

/// Lots whose stop risk plus modeled costs fit the budget, rounded down to the lot step.
///
/// Returns `Ok(0.0)` when no tradable size fits, and an error for a non-finite input or a lot
/// step that is not finite and positive.
pub fn compute_lots_with_execution_reserve(input: EntrySizing) -> Result<f64, &'static str> {
    let finite = [
        input.total_risk_budget_usd,
        input.entry_price,
        input.sl_price,
        input.contract_size,
        input.execution_reserve_per_lot,
        input.min_lot,
        input.max_lot,
        input.point_value,
        input.lot_step,
    ];
    if finite.iter().any(|value| !value.is_finite()) {
        return Err("sizing inputs must be finite");
    }
    if input.lot_step <= 0.0 {
        return Err("lot_step must be positive");
    }
    let stop_risk_per_lot = stop_loss_risk_usd(
        input.entry_price - input.sl_price,
        1.0,
        input.contract_size,
        input.point_value,
    );
    if input.total_risk_budget_usd <= 0.0 || stop_risk_per_lot <= 0.0 {
        return Ok(0.0);
    }
    let all_in_risk_per_lot = stop_risk_per_lot + input.execution_reserve_per_lot;
    if all_in_risk_per_lot <= 0.0 {
        return Ok(0.0);
    }
    let stop_risk_budget = input.total_risk_budget_usd * stop_risk_per_lot / all_in_risk_per_lot;
    let sl_distance = (input.entry_price - input.sl_price).abs();
    // A near-zero stop distance returns the minimum lot in the Python reference (no division).
    let lots = if sl_distance < 1e-8 {
        input.min_lot
    } else {
        let raw = stop_risk_budget / (sl_distance * input.contract_size * input.point_value);
        // numpy.clip order: the lower bound is applied first, then the upper bound.
        raw.max(input.min_lot).min(input.max_lot)
    };
    let lots_at_budget = input.total_risk_budget_usd / all_in_risk_per_lot;
    if lots_at_budget < input.min_lot {
        return Ok(0.0);
    }
    let affordable = lots.min(lots_at_budget).min(input.max_lot);
    let stepped = (affordable / input.lot_step).floor() * input.lot_step;
    if stepped < input.min_lot {
        return Ok(0.0);
    }
    Ok(stepped)
}

/// Dollar risk budget of one trade, for the policies the native port covers.
///
/// Covers the non-repeated-payout path of `simulation/environment/risk_runtime.py`:
/// `fixed` (a fixed dollar budget), `dollar_band` (a normalized risk action times a dollar
/// ceiling) and `dynamic` (equity times the risk fraction). The per-trade cap
/// `min(requested, max(0, max_loss_per_trade), guardrail_limit)` is applied last, as Python does.
/// The repeated-payout path, which depends on daily and account capacity, is not ported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiskMode {
    /// Fixed dollar budget per trade.
    Fixed,
    /// Normalized risk action times a dollar ceiling.
    DollarBand,
    /// Equity times the risk fraction.
    Dynamic,
}

impl RiskMode {
    /// Parses the configured mode name.
    pub fn parse(name: &str) -> Result<Self, &'static str> {
        match name {
            "fixed" => Ok(RiskMode::Fixed),
            "dollar_band" => Ok(RiskMode::DollarBand),
            "dynamic" => Ok(RiskMode::Dynamic),
            _ => Err("unknown risk mode"),
        }
    }
}

/// The configured risk policy of a sized environment (the non-repeated-payout path).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiskPolicy {
    /// Configured risk mode.
    pub mode: RiskMode,
    /// Fixed dollar budget (fixed mode).
    pub fixed_risk_usd: f64,
    /// Dollar ceiling of the dollar band.
    pub risk_band_max_usd: f64,
    /// Lower bound of the risk-action range.
    pub risk_frac_low: f64,
    /// Upper bound of the risk-action range.
    pub risk_frac_high: f64,
    /// Configured per-trade loss cap in dollars.
    pub max_loss_per_trade_usd: f64,
    /// Per-trade limit of the guardrails, in dollars (`fixed_usd` mode).
    pub guardrail_per_trade_limit_usd: f64,
    /// Fraction of the current equity that is the per-trade limit (`percent_equity` mode, Python
    /// `FTMOGuardrails.risk_per_trade_limit_for`). When set, it replaces `guardrail_per_trade_limit_usd`.
    pub guardrail_per_trade_fraction: Option<f64>,
    /// Share of remaining daily/account capacity that caps one trade's risk limit when positive.
    pub max_room_risk_frac: f64,
}

/// Inputs of the risk budget: the mode, the account state and the configured limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiskBudgetInput {
    /// Configured risk mode.
    pub mode: RiskMode,
    /// Agent's risk fraction (dynamic) or risk action (dollar band).
    pub risk_frac: f64,
    /// Account equity at the decision.
    pub equity: f64,
    /// Fixed dollar budget (fixed mode).
    pub fixed_risk_usd: f64,
    /// Dollar ceiling of the dollar band.
    pub risk_band_max_usd: f64,
    /// Lower bound of the risk-action range.
    pub risk_frac_low: f64,
    /// Upper bound of the risk-action range.
    pub risk_frac_high: f64,
    /// Configured per-trade loss cap in dollars.
    pub max_loss_per_trade_usd: f64,
    /// Per-trade limit of the guardrails for the current account.
    pub guardrail_per_trade_limit_usd: f64,
}

/// Approved dollar risk for one trade.
pub fn risk_budget_usd(input: RiskBudgetInput) -> Result<f64, &'static str> {
    let finite = [
        input.risk_frac,
        input.equity,
        input.fixed_risk_usd,
        input.risk_band_max_usd,
        input.risk_frac_low,
        input.risk_frac_high,
        input.max_loss_per_trade_usd,
        input.guardrail_per_trade_limit_usd,
    ];
    if finite.iter().any(|value| !value.is_finite()) {
        return Err("risk budget inputs must be finite");
    }
    let requested = match input.mode {
        RiskMode::Fixed => input.fixed_risk_usd,
        RiskMode::DollarBand => {
            if input.risk_frac_high <= input.risk_frac_low {
                return Err("dollar-band risk action requires a nonempty risk_frac_range");
            }
            let unit = ((input.risk_frac - input.risk_frac_low)
                / (input.risk_frac_high - input.risk_frac_low))
                .clamp(0.0, 1.0);
            unit * input.risk_band_max_usd
        }
        // risk_budget_from_equity: max(0, equity * risk_fraction).
        RiskMode::Dynamic => (input.equity * input.risk_frac).max(0.0),
    };
    Ok(requested
        .min(input.max_loss_per_trade_usd.max(0.0))
        .min(input.guardrail_per_trade_limit_usd))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> EntrySizing {
        EntrySizing {
            total_risk_budget_usd: 100.0,
            entry_price: 100.0,
            sl_price: 99.0,
            contract_size: 1.0,
            execution_reserve_per_lot: 0.0,
            min_lot: 0.01,
            max_lot: 100.0,
            point_value: 1.0,
            lot_step: 0.01,
        }
    }

    #[test]
    fn budget_over_stop_distance_sets_the_lots() {
        // A $100 budget over a $1 stop is 100 lots: stop risk is 1 per lot.
        let lots = compute_lots_with_execution_reserve(base()).unwrap();
        assert!((lots - 100.0).abs() < 1e-12);
    }

    #[test]
    fn execution_reserve_reduces_the_affordable_lots() {
        let with_reserve = EntrySizing {
            execution_reserve_per_lot: 1.0,
            ..base()
        };
        let lots = compute_lots_with_execution_reserve(with_reserve).unwrap();
        // A reserve of 1 per lot doubles the all-in risk per lot, so half the lots fit.
        assert!((lots - 50.0).abs() < 1e-12);
    }

    #[test]
    fn no_budget_or_no_stop_distance_gives_zero() {
        assert_eq!(
            compute_lots_with_execution_reserve(EntrySizing {
                total_risk_budget_usd: 0.0,
                ..base()
            }),
            Ok(0.0)
        );
        assert_eq!(
            compute_lots_with_execution_reserve(EntrySizing {
                sl_price: 100.0,
                ..base()
            }),
            Ok(0.0)
        );
    }

    #[test]
    fn a_budget_below_the_minimum_lot_gives_zero() {
        let tiny = EntrySizing {
            total_risk_budget_usd: 0.005,
            ..base()
        };
        assert_eq!(compute_lots_with_execution_reserve(tiny), Ok(0.0));
    }

    #[test]
    fn non_finite_or_bad_lot_step_is_refused() {
        assert!(compute_lots_with_execution_reserve(EntrySizing {
            entry_price: f64::NAN,
            ..base()
        })
        .is_err());
        assert!(compute_lots_with_execution_reserve(EntrySizing {
            lot_step: 0.0,
            ..base()
        })
        .is_err());
    }

    #[test]
    fn reserve_matches_the_python_formula() {
        // slippage 2 points, commission 3.5 per lot, contract 100, point value 1, two lots.
        let reserve = modeled_execution_reserve_usd(2.0, 2.0, 3.5, 100.0, 1.0);
        assert!((reserve - (2.0 * 2.0 * 100.0 + 2.0 * 3.5 * 2.0)).abs() < 1e-12);
    }
}
