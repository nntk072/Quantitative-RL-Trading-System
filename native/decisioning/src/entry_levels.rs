//! Entry-level selection and the reachable-reward target (`trading/orders/entries.py`:
//! `select_index` and `dynamic_tp`; the trader-TP path of `simulation/environment/entry_runtime.py`).
//!
//! Both steps take scalar inputs only and are pinned by `tests/fixtures/parity/native/decisioning/entry_levels_v1.json`, which the
//! Python reference generates. Refusal policy, fail closed:
//!
//! - `select_index` refuses a NaN fraction and a zero candidate count. Infinite fractions are
//!   clipped to `[0, 1]`, as the reference clips them.
//! - `dynamic_tp` refuses a non-finite entry, stop or reward fraction. The reference returns a NaN
//!   target for these inputs instead; that difference is recorded in the decisioning ledger and
//!   pinned by the Python test, not repaired here.
//! - A non-finite reachable-distance cap means "no cap", as in the reference.

use crate::DecisioningError;

/// Outcome of [`dynamic_tp`], mirroring the reference's `(target, rejected)` pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TpResolution {
    /// A target price was produced.
    Target(f64),
    /// No target: a direction other than +1/-1, or a stop at the entry (risk within `1e-12`).
    NoTarget,
    /// The reachable distance is shorter than the stop distance, so the trade is refused.
    Rejected,
}

/// Maps a fraction in `[0, 1]` onto `[0, n)`. Index 0 is the nearest candidate.
///
/// Truncation, not rounding, so that half of two candidates lands on the farther one.
pub fn select_index(fraction: f64, n: usize) -> Result<usize, DecisioningError> {
    if n == 0 {
        return Err(DecisioningError::InvalidParameter("n must be positive"));
    }
    if fraction.is_nan() {
        return Err(DecisioningError::InvalidParameter(
            "fraction must not be NaN",
        ));
    }
    let clipped = fraction.clamp(0.0, 1.0);
    let scaled = (clipped * n as f64) as usize;
    Ok(scaled.min(n - 1))
}

/// The reachable-reward target: the stop distance, extended by `reward_fraction` of any spare room
/// up to `max_tp_distance`. A cap shorter than the stop distance rejects the trade.
pub fn dynamic_tp(
    direction: i64,
    entry_price: f64,
    sl_price: f64,
    reward_fraction: f64,
    max_tp_distance: Option<f64>,
) -> Result<TpResolution, DecisioningError> {
    if ![entry_price, sl_price, reward_fraction]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(DecisioningError::InvalidParameter(
            "entry price, stop price and reward fraction must be finite",
        ));
    }
    if direction != 1 && direction != -1 {
        return Ok(TpResolution::NoTarget);
    }
    let risk = (entry_price - sl_price).abs();
    if risk <= 1e-12 {
        return Ok(TpResolution::NoTarget);
    }
    let frac = reward_fraction.clamp(0.0, 1.0);
    let room = match max_tp_distance {
        Some(value) if value.is_finite() => value,
        _ => f64::NAN,
    };
    if room.is_finite() && room + 1e-9 < risk {
        return Ok(TpResolution::Rejected);
    }
    let extra = if room.is_finite() && room > risk {
        room - risk
    } else {
        0.0
    };
    let dist = risk + frac * extra;
    Ok(TpResolution::Target(
        entry_price + (direction as f64) * dist,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_truncates_and_clips() {
        assert_eq!(select_index(0.5, 2), Ok(1));
        assert_eq!(select_index(0.0, 3), Ok(0));
        assert_eq!(select_index(0.34, 3), Ok(1));
        assert_eq!(select_index(0.67, 3), Ok(2));
        assert_eq!(select_index(1.0, 3), Ok(2));
        assert_eq!(select_index(f64::INFINITY, 3), Ok(2));
        assert_eq!(select_index(f64::NEG_INFINITY, 3), Ok(0));
    }

    #[test]
    fn index_refuses_nan_and_empty_menus() {
        assert!(select_index(f64::NAN, 3).is_err());
        assert!(select_index(0.5, 0).is_err());
    }

    #[test]
    fn target_extends_by_the_reward_fraction_of_spare_room() {
        assert_eq!(
            dynamic_tp(1, 100.0, 99.0, 0.5, None),
            Ok(TpResolution::Target(101.0))
        );
        assert_eq!(
            dynamic_tp(-1, 100.0, 101.0, 0.5, Some(4.0)),
            Ok(TpResolution::Target(97.5))
        );
        assert_eq!(
            dynamic_tp(1, 100.0, 99.0, 1.0, Some(4.0)),
            Ok(TpResolution::Target(104.0))
        );
    }

    #[test]
    fn cap_shorter_than_the_stop_rejects_and_degenerate_inputs_have_no_target() {
        assert_eq!(
            dynamic_tp(1, 100.0, 99.0, 1.0, Some(0.5)),
            Ok(TpResolution::Rejected)
        );
        assert_eq!(
            dynamic_tp(0, 100.0, 99.0, 1.0, None),
            Ok(TpResolution::NoTarget)
        );
        assert_eq!(
            dynamic_tp(1, 100.0, 100.0, 1.0, None),
            Ok(TpResolution::NoTarget)
        );
    }

    #[test]
    fn non_finite_entry_stop_or_reward_is_refused() {
        assert!(dynamic_tp(1, f64::NAN, 99.0, 0.5, None).is_err());
        assert!(dynamic_tp(1, 100.0, f64::INFINITY, 0.5, None).is_err());
        assert!(dynamic_tp(1, 100.0, 99.0, f64::NAN, None).is_err());
    }

    #[test]
    fn non_finite_cap_means_no_cap() {
        assert_eq!(
            dynamic_tp(1, 100.0, 99.0, 1.0, Some(f64::INFINITY)),
            Ok(TpResolution::Target(101.0))
        );
    }
}
