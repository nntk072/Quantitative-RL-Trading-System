//! Discrete(20) intent decoding, structural stop and target construction, and lot sizing
//! (NATIVE-ENVIRONMENT item 1, partial).
//!
//! Ports `ActionDecodingMixin._decode_discrete_action` (simulation/environment/action_runtime.py),
//! `trading.risk.sizing` (`compute_lots`, `compute_sl_tp_from_structure`, `resolve_tp_target`,
//! `compute_lots_with_execution_reserve`), `trading.risk.execution_reserve` and the per-trade ceilings
//! of `RiskRuntimeMixin._compute_lots_for` (non-repeated-payout path). All are pure functions of their
//! arguments; they touch no account, feature or ledger state. The step does not call them: the
//! environment still takes explicit lots and levels through [`crate::Action`]. Not ported: the
//! repeated-payout sizing (`approve_dynamic_risk`), the runtime exit checks of
//! `protective_level_runtime.py` (tick and quote fills), and the entry state machine.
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
    /// A structural level or target geometry is not finite, or lies on the wrong side of the entry.
    InvalidStructure(&'static str),
}

impl fmt::Display for IntentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntentError::ActionOutOfRange(action) => {
                write!(f, "discrete action {action} is outside 0..=19")
            }
            IntentError::InvalidRange(reason) => write!(f, "invalid range: {reason}"),
            IntentError::InvalidSizing(reason) => write!(f, "invalid sizing input: {reason}"),
            IntentError::InvalidStructure(reason) => write!(f, "invalid structure: {reason}"),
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

fn finite_structure(value: f64, reason: &'static str) -> Result<f64, IntentError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(IntentError::InvalidStructure(reason))
    }
}

/// Structural price levels of one bar, named as the Python feature columns. `None` is a missing
/// level (Python NaN), which is skipped.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StructureLevels {
    pub sweep_high_level: Option<f64>,
    pub london_high: Option<f64>,
    pub asian_high: Option<f64>,
    pub sweep_low_level: Option<f64>,
    pub london_low: Option<f64>,
    pub asian_low: Option<f64>,
    pub prev_day_high: Option<f64>,
    pub prev_day_low: Option<f64>,
}

/// Take-profit mode of an entry (Python `resolve_tp_target`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetMode {
    /// Entry plus `rr_ratio` times the stop distance.
    Rr,
    /// First buy-side liquidity level above the entry (long only), else the RR target.
    BuysideLiquidity,
    /// First sell-side liquidity level below the entry (short only), else the RR target.
    SellsideLiquidity,
    /// Previous day's high (long) or low (short), else the RR target.
    PreviousDayHighLow,
}

/// Structural stop and RR take profit of an entry (Python `compute_sl_tp_long` and `_short`).
///
/// Long: stop at `structure_level - buffer`, target at `entry + rr * (entry - stop)`. Short is the
/// mirror image. Returns `(stop, target)`.
///
/// Divergence: Python returns NaN for a NaN level or entry without raising; this refuses it.
/// A level on the wrong side of the entry is refused in both.
pub fn compute_sl_tp_from_structure(
    direction: i8,
    entry: f64,
    structure_level: f64,
    rr_ratio: f64,
    buffer: f64,
) -> Result<(f64, f64), IntentError> {
    let entry = finite_structure(entry, "entry price must be finite")?;
    let level = finite_structure(structure_level, "structure level must be finite")?;
    let rr = finite_structure(rr_ratio, "reward-to-risk must be finite")?;
    let buffer = finite_structure(buffer, "buffer must be finite")?;
    match direction {
        1 => {
            if level >= entry {
                return Err(IntentError::InvalidStructure(
                    "long structure level must lie below the entry",
                ));
            }
            let stop = level - buffer;
            let risk = entry - stop;
            Ok((stop, entry + rr * risk))
        }
        -1 => {
            if level <= entry {
                return Err(IntentError::InvalidStructure(
                    "short structure level must lie above the entry",
                ));
            }
            let stop = level + buffer;
            let risk = stop - entry;
            Ok((stop, entry - rr * risk))
        }
        _ => Err(IntentError::InvalidStructure("direction must be +1 or -1")),
    }
}

/// Structural candidates of a mode and direction, in the Python priority order.
fn structural_candidates(
    levels: &StructureLevels,
    mode: TargetMode,
    direction: i8,
) -> [Option<f64>; 3] {
    match (mode, direction) {
        (TargetMode::BuysideLiquidity, 1) => [
            levels.sweep_high_level,
            levels.london_high,
            levels.asian_high,
        ],
        (TargetMode::SellsideLiquidity, -1) => {
            [levels.sweep_low_level, levels.london_low, levels.asian_low]
        }
        (TargetMode::PreviousDayHighLow, 1) => [levels.prev_day_high, None, None],
        (TargetMode::PreviousDayHighLow, -1) => [levels.prev_day_low, None, None],
        _ => [None, None, None],
    }
}

/// The first finite candidate on the profitable side of the entry (Python `_structural_target`).
fn structural_target(
    direction: i8,
    mode: TargetMode,
    levels: &StructureLevels,
    entry: f64,
) -> Option<f64> {
    structural_candidates(levels, mode, direction)
        .into_iter()
        .flatten()
        .find(|level| {
            level.is_finite()
                && if direction == 1 {
                    *level > entry
                } else {
                    *level < entry
                }
        })
}

/// Take-profit price of an entry (Python `resolve_tp_target`).
///
/// A structural mode takes its first valid liquidity level; when none is valid, or the mode is
/// `Rr`, the RR target applies. The RR target needs a positive stop distance on the trade's side,
/// otherwise the geometry is refused, so an invalid target is never created.
pub fn resolve_tp_target(
    direction: i8,
    entry: f64,
    sl: f64,
    rr_ratio: f64,
    mode: TargetMode,
    levels: &StructureLevels,
) -> Result<f64, IntentError> {
    let entry = finite_structure(entry, "entry price must be finite")?;
    let sl = finite_structure(sl, "stop price must be finite")?;
    let rr = finite_structure(rr_ratio, "reward-to-risk must be finite")?;
    let risk = if direction == 1 {
        entry - sl
    } else {
        sl - entry
    };
    let rr_target = entry + f64::from(direction) * rr * risk;
    let fallback_ok = risk > 0.0 && (direction == 1 || direction == -1);
    if mode == TargetMode::Rr {
        return if fallback_ok {
            Ok(rr_target)
        } else {
            Err(IntentError::InvalidStructure(
                "RR geometry needs a positive stop distance on the trade side",
            ))
        };
    }
    if let Some(level) = structural_target(direction, mode, levels, entry) {
        return Ok(level);
    }
    if fallback_ok {
        Ok(rr_target)
    } else {
        Err(IntentError::InvalidStructure(
            "invalid structural target and no RR fallback",
        ))
    }
}

/// Modeled execution reserve in account currency for `lots` (Python
/// `modeled_execution_reserve_usd`): adverse stop slippage plus round-trip commission.
pub fn modeled_execution_reserve_usd(
    lots: f64,
    slippage_points: f64,
    commission_per_lot: f64,
    contract_size: f64,
    point_value: f64,
) -> Result<f64, IntentError> {
    let lots = finite(lots, "lots must be finite")?.max(0.0);
    let slippage = finite(slippage_points, "slippage must be finite")?;
    let commission = finite(commission_per_lot, "commission must be finite")?;
    let contract = finite(contract_size, "contract size must be finite")?;
    let point = finite(point_value, "point value must be finite")?;
    let adverse = slippage * lots * contract * point;
    let round_trip = 2.0 * commission * lots;
    Ok((adverse + round_trip).max(0.0))
}

/// Inputs of [`lots_with_execution_reserve`]. Python passes an equity and a risk fraction too, but
/// `compute_lots` ignores them when an explicit dollar risk is given, so they are not carried here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReserveSizing {
    /// Total dollar risk the stop and the execution reserve must fit in.
    pub total_risk_budget_usd: f64,
    pub entry_price: f64,
    pub sl_price: f64,
    pub contract_size: f64,
    /// Modeled execution reserve per lot in account currency.
    pub execution_reserve_per_lot: f64,
    pub min_lot: f64,
    pub max_lot: f64,
    pub point_value: f64,
    /// Broker volume increment; the result is rounded down to it.
    pub lot_step: f64,
}

/// Lots whose stop loss plus execution reserve fit the budget, rounded down to the lot step
/// (Python `compute_lots_with_execution_reserve`). Returns `0.0` when the budget cannot afford the
/// minimum lot.
///
/// Divergence: Python returns `0.0` for a zero contract size or point value (the stop risk is then
/// zero) without raising; this refuses the non-positive units, as `compute_lots` does.
pub fn lots_with_execution_reserve(input: &ReserveSizing) -> Result<f64, IntentError> {
    let total = finite(
        input.total_risk_budget_usd,
        "total risk budget must be finite",
    )?;
    let entry = finite(input.entry_price, "entry price must be finite")?;
    let sl = finite(input.sl_price, "stop price must be finite")?;
    let contract = finite(input.contract_size, "contract size must be finite")?;
    let reserve = finite(input.execution_reserve_per_lot, "reserve must be finite")?;
    let min_lot = finite(input.min_lot, "minimum lot must be finite")?;
    let max_lot = finite(input.max_lot, "maximum lot must be finite")?;
    let point = finite(input.point_value, "point value must be finite")?;
    let lot_step = finite(input.lot_step, "lot step must be finite")?;
    if lot_step <= 0.0 {
        return Err(IntentError::InvalidSizing("lot step must be positive"));
    }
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
    let stop_risk_per_lot = (entry - sl).abs() * 1.0 * contract * point;
    if total <= 0.0 || stop_risk_per_lot <= 0.0 {
        return Ok(0.0);
    }
    let all_in_risk_per_lot = stop_risk_per_lot + reserve;
    if all_in_risk_per_lot <= 0.0 {
        return Ok(0.0);
    }
    let stop_risk_budget = total * stop_risk_per_lot / all_in_risk_per_lot;
    let lots = compute_lots(&SizingInput {
        equity: 0.0,
        risk_frac: 0.0,
        entry_price: entry,
        sl_price: sl,
        contract_size: contract,
        point_value: point,
        min_lot,
        max_lot,
        max_loss_cap: None,
        risk_usd: Some(stop_risk_budget),
    })?;
    let lots_at_budget = total / all_in_risk_per_lot;
    if lots_at_budget < min_lot {
        return Ok(0.0);
    }
    let affordable = lots.min(lots_at_budget).min(max_lot);
    // No epsilon before the floor: Python does not add one either (0.89 must not round up to 0.90).
    let stepped = (affordable / lot_step).floor() * lot_step;
    if stepped < min_lot {
        Ok(0.0)
    } else {
        Ok(stepped)
    }
}

/// The guardrail limit on the risk of one trade (Python `FTMOGuardrails.risk_per_trade_limit_for`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RiskPerTradeLimit {
    /// Fixed dollar limit (`limit_value_mode: fixed_usd`).
    FixedUsd(f64),
    /// `fraction * max(equity, 0)` (`limit_value_mode: percent_equity`).
    PercentEquity { fraction: f64, equity: f64 },
}

impl RiskPerTradeLimit {
    /// The limit in account currency.
    pub fn usd(self) -> Result<f64, IntentError> {
        match self {
            RiskPerTradeLimit::FixedUsd(usd) => finite(usd, "per-trade limit must be finite"),
            RiskPerTradeLimit::PercentEquity { fraction, equity } => {
                let equity = finite(equity, "equity must be finite")?;
                let fraction = finite(fraction, "per-trade fraction must be finite")?;
                Ok(equity.max(0.0) * fraction)
            }
        }
    }
}

/// Dollar risk budget of one trade after the ceilings of Python `_compute_lots_for`: the requested
/// budget, the configured per-trade maximum (floored at zero) and the guardrail limit.
pub fn approved_risk_budget_usd(
    requested_usd: f64,
    max_loss_per_trade_usd: f64,
    limit: RiskPerTradeLimit,
) -> Result<f64, IntentError> {
    let requested = finite(requested_usd, "requested risk must be finite")?;
    let max_loss = finite(max_loss_per_trade_usd, "max loss per trade must be finite")?.max(0.0);
    Ok(requested.min(max_loss).min(limit.usd()?))
}

/// Inputs of [`entry_lots`]: the sizing chain of one entry from requested risk to lots.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntrySizing {
    pub requested_risk_usd: f64,
    pub max_loss_per_trade_usd: f64,
    pub limit: RiskPerTradeLimit,
    pub entry_price: f64,
    pub sl_price: f64,
    pub contract_size: f64,
    pub slippage_points: f64,
    pub commission_per_lot: f64,
    pub point_value: f64,
    pub min_lot: f64,
    pub max_lot: f64,
    pub lot_step: f64,
}

/// Lots of one entry (Python `RiskRuntimeMixin._compute_lots_for` on the non-repeated-payout path):
/// the approved risk budget, sized with the modeled execution reserve of one lot.
pub fn entry_lots(input: &EntrySizing) -> Result<f64, IntentError> {
    let budget = approved_risk_budget_usd(
        input.requested_risk_usd,
        input.max_loss_per_trade_usd,
        input.limit,
    )?;
    let reserve = modeled_execution_reserve_usd(
        1.0,
        input.slippage_points,
        input.commission_per_lot,
        input.contract_size,
        input.point_value,
    )?;
    lots_with_execution_reserve(&ReserveSizing {
        total_risk_budget_usd: budget,
        entry_price: input.entry_price,
        sl_price: input.sl_price,
        contract_size: input.contract_size,
        execution_reserve_per_lot: reserve,
        min_lot: input.min_lot,
        max_lot: input.max_lot,
        point_value: input.point_value,
        lot_step: input.lot_step,
    })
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
