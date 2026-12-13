//! Stop management (D-8.4): the confirmed-swing trail, the tightened breakeven stop, and the
//! favourable-R breakeven trigger.
//!
//! Mirrors `trading/risk/stop_management.py`. Each function validates its inputs in the Python order
//! of refusal: the direction, the finiteness of every supplied amount, the buffer and favourable
//! sign rules, then the rule itself. `math.isclose` is reproduced with its default-free form
//! `|a - b| <= max(rel * max(|a|, |b|), abs)`.

use crate::BrokerError;

/// `math.isclose(a, b, rel_tol, abs_tol)` for finite inputs.
fn isclose(a: f64, b: f64, rel_tol: f64, abs_tol: f64) -> bool {
    (a - b).abs() <= (rel_tol * a.abs().max(b.abs())).max(abs_tol)
}

fn check_direction(direction: i8) -> Result<f64, BrokerError> {
    if direction == 1 || direction == -1 {
        Ok(f64::from(direction))
    } else {
        Err(BrokerError::InvalidDirection)
    }
}

fn check_finite(values: &[Option<f64>]) -> Result<(), BrokerError> {
    if values.iter().flatten().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(BrokerError::NonFinite)
    }
}

/// A confirmed-swing trailing stop, returned only when it tightens the stop and stays on the
/// protective side of the current close (`confirmed_swing_trailing_stop_price`).
pub fn confirmed_swing_trailing_stop_price(
    direction: i8,
    swing_price: f64,
    current_close: Option<f64>,
    current_stop_price: Option<f64>,
    buffer_points: f64,
) -> Result<Option<f64>, BrokerError> {
    let sign = check_direction(direction)?;
    check_finite(&[
        Some(swing_price),
        Some(buffer_points),
        current_close,
        current_stop_price,
    ])?;
    if buffer_points < 0.0 {
        return Err(BrokerError::InvalidStop);
    }
    let candidate = swing_price - sign * buffer_points;
    if !candidate.is_finite() {
        return Err(BrokerError::NonFinite);
    }
    if let Some(current_stop) = current_stop_price {
        if isclose(candidate, current_stop, 1e-12, 1e-12) {
            return Ok(None);
        }
        if sign * (candidate - current_stop) <= 0.0 {
            return Ok(None);
        }
    }
    if let Some(close) = current_close {
        if sign * (close - candidate) <= 0.0 {
            return Ok(None);
        }
    }
    Ok(Some(candidate))
}

/// The entry plus the buffer, when it tightens the current stop (`tightened_breakeven_stop_price`).
pub fn tightened_breakeven_stop_price(
    direction: i8,
    entry_price: f64,
    current_stop_price: Option<f64>,
    buffer_points: f64,
) -> Result<Option<f64>, BrokerError> {
    let sign = check_direction(direction)?;
    check_finite(&[Some(entry_price), Some(buffer_points), current_stop_price])?;
    if buffer_points < 0.0 {
        return Err(BrokerError::InvalidStop);
    }
    let proposed = entry_price + sign * buffer_points;
    if !proposed.is_finite() {
        return Err(BrokerError::NonFinite);
    }
    match (direction, current_stop_price) {
        (1, None) => Ok(Some(proposed)),
        (1, Some(current)) if proposed > current => Ok(Some(proposed)),
        (-1, None) => Ok(Some(proposed)),
        (-1, Some(current)) if proposed < current => Ok(Some(proposed)),
        _ => Ok(None),
    }
}

/// A breakeven stop once the favourable excursion reaches `trigger_r` times the initial risk
/// (`breakeven_stop_price`). `None` when the trigger is disabled, the initial stop is unknown, or
/// the excursion has not reached the trigger, or the stop would not tighten.
#[allow(clippy::too_many_arguments)]
pub fn breakeven_stop_price(
    direction: i8,
    entry_price: f64,
    initial_stop_price: Option<f64>,
    current_stop_price: Option<f64>,
    best_favorable_points: f64,
    trigger_r: f64,
    buffer_points: f64,
) -> Result<Option<f64>, BrokerError> {
    check_direction(direction)?;
    check_finite(&[
        Some(entry_price),
        Some(best_favorable_points),
        Some(trigger_r),
        Some(buffer_points),
        initial_stop_price,
        current_stop_price,
    ])?;
    if best_favorable_points < 0.0 || buffer_points < 0.0 {
        return Err(BrokerError::InvalidStop);
    }
    if trigger_r <= 0.0 {
        return Ok(None);
    }
    let Some(initial_stop) = initial_stop_price else {
        return Ok(None);
    };
    if initial_stop == entry_price {
        return Ok(None);
    }
    if (direction == 1 && initial_stop >= entry_price)
        || (direction == -1 && initial_stop <= entry_price)
    {
        return Err(BrokerError::InvalidStop);
    }
    let risk_points = (entry_price - initial_stop).abs();
    let trigger_points = trigger_r * risk_points;
    if !risk_points.is_finite() || !trigger_points.is_finite() {
        return Err(BrokerError::NonFinite);
    }
    if risk_points <= 0.0 || best_favorable_points < trigger_points {
        return Ok(None);
    }
    tightened_breakeven_stop_price(direction, entry_price, current_stop_price, buffer_points)
}

/// The take-profit breakeven target: entry plus (or minus, for a short) `alpha` times the initial
/// risk, where the risk is the distance from entry to the initial stop (`_apply_tp_breakeven`).
/// `None` when there is no positive risk distance.
pub fn tp_breakeven_target(
    direction: i8,
    entry_price: f64,
    initial_stop: f64,
    alpha: f64,
) -> Result<Option<f64>, BrokerError> {
    let sign = check_direction(direction)?;
    check_finite(&[Some(entry_price), Some(initial_stop), Some(alpha)])?;
    let risk = (entry_price - initial_stop).abs();
    if risk <= 0.0 {
        return Ok(None);
    }
    Ok(Some(entry_price + sign * alpha * risk))
}
