//! Discrete(20) intent decoding and lot sizing (NATIVE-ENVIRONMENT item 1, partial).
//!
//! Ports `ActionDecodingMixin._decode_discrete_action` (simulation/environment/action_runtime.py)
//! and `trading.risk.sizing.compute_lots`. Both are pure functions of their arguments; they touch
//! no account, feature or ledger state. Not ported here: the structural stop and target levels of
//! `protective_level_runtime.py`, the FTMO guardrail caps, and the entry state machine. The
//! environment step still takes explicit lots and levels through [`crate::Action`].
//!
//! Divergence: the Python decoder maps any action outside `0..=19` to hold. This decoder refuses
//! it, so a malformed index cannot pass silently.

use std::fmt;

/// Number of categorical actions of the discrete trading space.
pub const DISCRETE_ACTION_COUNT: u8 = 20;

/// Smallest price distance treated as a real stop. Below it, sizing returns the minimum lot, as the
/// Python `compute_lots` does.
pub const MIN_STOP_DISTANCE: f64 = 1e-8;

/// Refusal of an intent decoding or sizing request.
#[derive(Debug, Clone, PartialEq)]
pub enum IntentError {
    /// The categorical index is outside `0..=19`.
    ActionOutOfRange(u8),
    /// A range is not finite or its low end exceeds its high end.
    InvalidRange(&'static str),
    /// A sizing input is not finite or outside its domain.
    InvalidSizing(&'static str),
}

impl fmt::Display for IntentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntentError::ActionOutOfRange(action) => {
                write!(f, "discrete action {action} is outside 0..=19")
            }
            IntentError::InvalidRange(reason) => write!(f, "invalid range: {reason}"),
            IntentError::InvalidSizing(reason) => write!(f, "invalid sizing input: {reason}"),
        }
    }
}

impl std::error::Error for IntentError {}

/// Direction and sizing controls of one categorical action.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscreteDecision {
    /// `1` long, `-1` short, `0` hold (also action `19`).
    pub direction: i8,
    /// Risk fraction of equity chosen by the action.
    pub risk_frac: f64,
    /// Reward-to-risk ratio chosen by the action.
    pub rr_ratio: f64,
}

/// Inclusive `(low, high)` range of a control.
pub type Range = (f64, f64);

fn check_range(range: Range, reason: &'static str) -> Result<(), IntentError> {
    let (low, high) = range;
    if !low.is_finite() || !high.is_finite() || low > high {
        return Err(IntentError::InvalidRange(reason));
    }
    Ok(())
}

/// The three levels of a range, as the Python decoder builds them: low, midpoint, high.
fn levels(range: Range) -> [f64; 3] {
    [range.0, (range.0 + range.1) / 2.0, range.1]
}

/// Decodes a categorical action `0..=19` into direction, risk fraction and reward-to-risk ratio.
///
/// `0` and `19` hold at the low levels of both ranges. `1..=9` go long and `10..=18` go short; for
/// those, `idx = action - 1` (or `action - 10`) selects the risk level `idx / 3` and the reward-to-
/// risk level `idx % 3`, each one of low, midpoint and high.
pub fn decode_discrete20(
    action: u8,
    risk_frac_range: Range,
    rr_ratio_range: Range,
) -> Result<DiscreteDecision, IntentError> {
    check_range(risk_frac_range, "risk fraction range")?;
    check_range(rr_ratio_range, "reward-to-risk range")?;
    if action >= DISCRETE_ACTION_COUNT {
        return Err(IntentError::ActionOutOfRange(action));
    }
    let (direction, index) = match action {
        0 | 19 => (0, None),
        1..=9 => (1, Some(usize::from(action - 1))),
        _ => (-1, Some(usize::from(action - 10))),
    };
    let (risk_idx, rr_idx) = match index {
        Some(idx) => (idx / 3, idx % 3),
        None => (0, 0),
    };
    Ok(DiscreteDecision {
        direction,
        risk_frac: levels(risk_frac_range)[risk_idx],
        rr_ratio: levels(rr_ratio_range)[rr_idx],
    })
}

/// Inputs of [`compute_lots`], named as the Python arguments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SizingInput {
    /// Account equity; ignored when `risk_usd` is given.
    pub equity: f64,
    /// Fraction of equity at risk; ignored when `risk_usd` is given.
    pub risk_frac: f64,
    pub entry_price: f64,
    pub sl_price: f64,
    pub contract_size: f64,
    pub point_value: f64,
    pub min_lot: f64,
    pub max_lot: f64,
    /// Optional cap of the loss in account currency, applied only to fractional sizing.
    pub max_loss_cap: Option<f64>,
    /// Explicit dollar risk; takes precedence over `equity * risk_frac` and disables the cap.
    pub risk_usd: Option<f64>,
}

fn finite(value: f64, reason: &'static str) -> Result<f64, IntentError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(IntentError::InvalidSizing(reason))
    }
}

/// Lot size from the risk budget and the stop distance, clipped to `[min_lot, max_lot]`.
///
/// Mirrors `trading.risk.sizing.compute_lots`: the budget is `risk_usd` when given, otherwise
/// `equity * risk_frac`; a stop closer than [`MIN_STOP_DISTANCE`] returns `min_lot` unclipped; the
/// fractional-sizing cap is applied only when `risk_usd` is absent.
pub fn compute_lots(input: &SizingInput) -> Result<f64, IntentError> {
    let budget = match input.risk_usd {
        Some(risk) => finite(risk, "risk_usd must be finite")?,
        None => {
            finite(input.equity, "equity must be finite")?
                * finite(input.risk_frac, "risk fraction must be finite")?
        }
    };
    let entry = finite(input.entry_price, "entry price must be finite")?;
    let stop = finite(input.sl_price, "stop price must be finite")?;
    let contract = finite(input.contract_size, "contract size must be finite")?;
    let point = finite(input.point_value, "point value must be finite")?;
    let min_lot = finite(input.min_lot, "minimum lot must be finite")?;
    let max_lot = finite(input.max_lot, "maximum lot must be finite")?;
    if contract <= 0.0 || point <= 0.0 {
        return Err(IntentError::InvalidSizing(
            "contract size and point value must be positive",
        ));
    }
    if min_lot <= 0.0 || max_lot < min_lot {
        return Err(IntentError::InvalidSizing(
            "lot bounds must satisfy 0 < min <= max",
        ));
    }
    let sl_distance = (entry - stop).abs();
    if sl_distance < MIN_STOP_DISTANCE {
        return Ok(min_lot);
    }
    let unit = sl_distance * contract * point;
    let mut lots = budget / unit;
    if let (Some(cap), None) = (input.max_loss_cap, input.risk_usd) {
        let cap = finite(cap, "loss cap must be finite")?;
        lots = lots.min(cap / unit);
    }
    Ok(lots.max(min_lot).min(max_lot))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RISK: Range = (0.002, 0.01);
    const RR: Range = (1.0, 3.0);

    fn sizing() -> SizingInput {
        SizingInput {
            equity: 100_000.0,
            risk_frac: 0.01,
            entry_price: 20_000.0,
            sl_price: 19_990.0,
            contract_size: 1.0,
            point_value: 1.0,
            min_lot: 0.01,
            max_lot: 100.0,
            max_loss_cap: None,
            risk_usd: None,
        }
    }

    #[test]
    fn hold_actions_use_the_low_levels_and_no_direction() {
        for action in [0_u8, 19] {
            let decision = decode_discrete20(action, RISK, RR).expect("valid action");
            assert_eq!(decision.direction, 0);
            assert_eq!(decision.risk_frac, 0.002);
            assert_eq!(decision.rr_ratio, 1.0);
        }
    }

    #[test]
    fn long_and_short_blocks_index_risk_then_reward_levels() {
        let first = decode_discrete20(1, RISK, RR).expect("valid action");
        assert_eq!(
            (first.direction, first.risk_frac, first.rr_ratio),
            (1, 0.002, 1.0)
        );
        let mid_rr = decode_discrete20(3, RISK, RR).expect("valid action");
        assert_eq!(
            (mid_rr.direction, mid_rr.risk_frac, mid_rr.rr_ratio),
            (1, 0.002, 3.0)
        );
        let mid_risk = decode_discrete20(4, RISK, RR).expect("valid action");
        assert_eq!(
            (mid_risk.direction, mid_risk.risk_frac, mid_risk.rr_ratio),
            (1, 0.006, 1.0)
        );
        let short_high = decode_discrete20(18, RISK, RR).expect("valid action");
        assert_eq!(
            (
                short_high.direction,
                short_high.risk_frac,
                short_high.rr_ratio
            ),
            (-1, 0.01, 3.0)
        );
        let short_first = decode_discrete20(10, RISK, RR).expect("valid action");
        assert_eq!(short_first.direction, -1);
    }

    #[test]
    fn out_of_range_action_and_invalid_ranges_are_refused() {
        assert_eq!(
            decode_discrete20(20, RISK, RR),
            Err(IntentError::ActionOutOfRange(20))
        );
        assert!(matches!(
            decode_discrete20(1, (0.01, 0.002), RR),
            Err(IntentError::InvalidRange(_))
        ));
        assert!(matches!(
            decode_discrete20(1, RISK, (f64::NAN, 3.0)),
            Err(IntentError::InvalidRange(_))
        ));
    }

    #[test]
    fn sizing_uses_risk_budget_over_stop_distance() {
        // 1000 USD budget over a 10 point stop at one unit per point.
        let lots = compute_lots(&sizing()).expect("valid sizing");
        assert!((lots - 1000.0 / 10.0).abs() < 1e-12);
    }

    #[test]
    fn explicit_risk_usd_overrides_equity_and_disables_the_cap() {
        let input = SizingInput {
            risk_usd: Some(500.0),
            max_loss_cap: Some(100.0),
            ..sizing()
        };
        let lots = compute_lots(&input).expect("valid sizing");
        assert!((lots - 50.0).abs() < 1e-12);
    }

    #[test]
    fn cap_lowers_fractional_sizing_and_never_raises_it() {
        let capped = SizingInput {
            max_loss_cap: Some(100.0),
            ..sizing()
        };
        assert!((compute_lots(&capped).expect("valid") - 10.0).abs() < 1e-12);
        let loose = SizingInput {
            max_loss_cap: Some(1e9),
            ..sizing()
        };
        assert!((compute_lots(&loose).expect("valid") - 100.0).abs() < 1e-12);
    }

    #[test]
    fn tiny_stop_returns_min_lot_and_bounds_clip() {
        let tiny = SizingInput {
            sl_price: 20_000.0,
            ..sizing()
        };
        assert_eq!(compute_lots(&tiny), Ok(0.01));
        let huge = SizingInput {
            equity: 1e12,
            ..sizing()
        };
        assert_eq!(compute_lots(&huge), Ok(100.0));
        let small = SizingInput {
            equity: 1.0,
            ..sizing()
        };
        assert_eq!(compute_lots(&small), Ok(0.01));
    }

    #[test]
    fn non_finite_or_out_of_domain_sizing_inputs_are_refused() {
        let nan = SizingInput {
            equity: f64::NAN,
            ..sizing()
        };
        assert!(matches!(
            compute_lots(&nan),
            Err(IntentError::InvalidSizing(_))
        ));
        let zero_point = SizingInput {
            point_value: 0.0,
            ..sizing()
        };
        assert!(matches!(
            compute_lots(&zero_point),
            Err(IntentError::InvalidSizing(_))
        ));
        let inverted = SizingInput {
            min_lot: 5.0,
            max_lot: 1.0,
            ..sizing()
        };
        assert!(matches!(
            compute_lots(&inverted),
            Err(IntentError::InvalidSizing(_))
        ));
    }
}
