//! The default stop-mode state machine of a long position (D-8): `_default_sl_mode` and its monotone
//! advance (`fixed` -> `breakeven` -> `trailing`), with `_SL_MODE_RANK` = 0, 1, 2.
//!
//! The reference is tested when the adverse excursion reaches its distance from entry; the target is
//! farther when it lies beyond the current swing high. The mode is `fixed` when the reference is untested
//! and the target is farther, `breakeven` when the reference is tested, `trailing` when a new swing high
//! formed above the entry swing, and `fixed` otherwise.

/// The stop mode, ordered by rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SlMode {
    Fixed = 0,
    Breakeven = 1,
    Trailing = 2,
}

/// The state-machine default for a long position.
#[allow(clippy::too_many_arguments)]
pub fn default_sl_mode_long(
    entry_price: f64,
    entry_sl_ref_price: Option<f64>,
    mae: f64,
    tp_price: Option<f64>,
    swing_high: Option<f64>,
    entry_last_swing_high: Option<f64>,
    swing_low: Option<f64>,
    entry_last_swing_low: Option<f64>,
) -> SlMode {
    let _ = (swing_low, entry_last_swing_low);
    let ref_taken = match entry_sl_ref_price {
        Some(reference) => mae >= entry_price - reference,
        None => false,
    };
    let tp_farther = match (tp_price, swing_high) {
        (Some(tp), Some(swing)) => tp > swing,
        _ => false,
    };
    let new_swing = match (swing_high, entry_last_swing_high) {
        (Some(current), Some(entry_swing)) => current > entry_swing,
        _ => false,
    };
    if !ref_taken && tp_farther {
        return SlMode::Fixed;
    }
    if ref_taken {
        return SlMode::Breakeven;
    }
    if new_swing {
        return SlMode::Trailing;
    }
    SlMode::Fixed
}

/// The monotone advance: the mode moves to the default only when the default ranks higher.
pub fn advance(current: SlMode, default: SlMode) -> SlMode {
    if default > current {
        default
    } else {
        current
    }
}
