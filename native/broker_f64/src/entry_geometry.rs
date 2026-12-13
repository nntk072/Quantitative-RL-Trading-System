//! Structural stop and target of an entry (D-8): `trading/risk/sizing.py` `compute_sl_tp_long` and
//! `compute_sl_tp_short`. The stop sits beyond the confirmed swing by the buffer; the target lies at
//! `rr` times the stop distance from entry. A swing on the wrong side of entry is refused.

use crate::BrokerError;

/// `compute_sl_tp_long`: `(stop, target)` for a long entry.
pub fn sl_tp_long(
    entry: f64,
    swing_low: f64,
    buffer: f64,
    rr: f64,
) -> Result<(f64, f64), BrokerError> {
    if swing_low >= entry {
        return Err(BrokerError::InvalidStop);
    }
    let sl = swing_low - buffer;
    let r = entry - sl;
    Ok((sl, entry + rr * r))
}

/// `compute_sl_tp_short`: `(stop, target)` for a short entry.
pub fn sl_tp_short(
    entry: f64,
    swing_high: f64,
    buffer: f64,
    rr: f64,
) -> Result<(f64, f64), BrokerError> {
    if swing_high <= entry {
        return Err(BrokerError::InvalidStop);
    }
    let sl = swing_high + buffer;
    let r = sl - entry;
    Ok((sl, entry - rr * r))
}
