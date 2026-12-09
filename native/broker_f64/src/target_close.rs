//! Multi-level target leg size (D-8): `trading/positions/multi_tp.py` `target_close_size`.
//!
//! Python's `round(x, 2)` rounds the exact binary value; `format!("{:.2}")` rounds the same way, and
//! the replay test pins that on 2000 seeded positions.

/// Two-decimal rounding as Python `round(x, 2)`.
fn round2(value: f64) -> f64 {
    format!("{value:.2}").parse().unwrap_or(value)
}

/// The lots a target leg closes, keeping the configured runner on the final leg.
#[allow(clippy::too_many_arguments)]
pub fn target_close_size(
    size: f64,
    initial_size: f64,
    tp_initial_size: Option<f64>,
    tp_lot_fractions: &[f64],
    tp_hit_mask: u8,
    tp_prices: [Option<f64>; 3],
    runner_fraction: f64,
    slot: usize,
    is_final: bool,
) -> f64 {
    let init_size = tp_initial_size.unwrap_or(initial_size);
    let active: Vec<usize> = (1..=3usize)
        .filter(|s| (tp_hit_mask & (1u8 << (s - 1))) != 0 || tp_prices[s - 1].is_some())
        .collect();
    if is_final && runner_fraction <= 0.0 {
        return size;
    }
    let Some(index) = active.iter().position(|&s| s == slot) else {
        return 0.0;
    };
    let fraction = tp_lot_fractions
        .get(index)
        .copied()
        .unwrap_or(1.0 / (active.len().max(1) as f64));
    let mut close = round2(fraction * init_size).min(size);
    if is_final && runner_fraction > 0.0 {
        let minimum_runner = round2(init_size * runner_fraction);
        close = close.min((size - minimum_runner).max(0.0));
    }
    if close > 0.0 {
        close
    } else {
        0.0
    }
}
