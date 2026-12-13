//! Trailing take-profit (D-8.2): `TradingEnv._apply_tp_trailing` and `reorder_remaining_targets`.
//!
//! The nearest unhit target with a price moves outward to the next executable swing high (rounded
//! up to the price increment) when that is beyond it, unless it would overtake a later active target
//! within the tolerance. Afterwards the targets are reordered: any target that is not beyond entry
//! or not ordered after the previous valid target is disabled.

/// The environment's price tolerance (`_PRICE_TOL`).
pub const PRICE_TOL: f64 = 1e-4;

/// The candidate target from a swing high (long) rounded up to the increment, with the Python
/// `ceil(scaled - 1e-12)` rounding.
pub fn trailing_candidate(swing_high: f64, increment: f64) -> f64 {
    let inc = if increment.is_finite() && increment > 0.0 {
        increment
    } else {
        PRICE_TOL
    };
    let scaled = swing_high / inc;
    (scaled - 1e-12).ceil() * inc
}

/// Updates the nearest unhit target from a confirmed swing high. Returns the slot (1 to 3) and the new
/// price when a target moved. `prices` are the slot targets (`None` when absent) and `hit_mask` the
/// hit bits; `entry` is the entry price used by the reorder.
pub fn tp_trailing_update(
    prices: &mut [Option<f64>; 3],
    hit_mask: u8,
    swing_high: f64,
    increment: f64,
) -> Option<(usize, f64)> {
    let candidate = trailing_candidate(swing_high, increment);
    for slot in 1..=3usize {
        if hit_mask & (1u8 << (slot - 1)) != 0 {
            continue;
        }
        let Some(old) = prices[slot - 1] else {
            continue;
        };
        if candidate - old > 0.0 {
            let tol = PRICE_TOL.max(increment / 2.0);
            for later in (slot + 1)..=3usize {
                if hit_mask & (1u8 << (later - 1)) != 0 {
                    continue;
                }
                if let Some(price) = prices[later - 1] {
                    if candidate >= price - tol {
                        return None;
                    }
                }
            }
            prices[slot - 1] = Some(candidate);
            return Some((slot, candidate));
        }
        return None;
    }
    None
}

/// Disables targets that are not beyond entry or not ordered after the previous valid target
/// (`reorder_remaining_targets`, long side).
pub fn reorder_remaining_targets(
    prices: &mut [Option<f64>; 3],
    hit_mask: u8,
    entry: f64,
    point_size: f64,
) {
    let tol = (1e-8f64).max(point_size / 2.0);
    let mut last: Option<f64> = None;
    for slot in 1..=3usize {
        if hit_mask & (1u8 << (slot - 1)) != 0 {
            continue;
        }
        let Some(price) = prices[slot - 1] else {
            continue;
        };
        let mut valid = price.is_finite() && price > entry + tol;
        if valid {
            if let Some(previous) = last {
                valid = price > previous + tol;
            }
        }
        if valid {
            last = Some(price);
        } else {
            prices[slot - 1] = None;
        }
    }
}
