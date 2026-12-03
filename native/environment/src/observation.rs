//! Observation assembly: the sequence window and the account-state-v1 vector.
//!
//! Formulas mirror `decisioning/observations.py` (`pad_observation_window`,
//! `normalized_account_vector`) and `simulation/environment/observation_runtime.py`. The Python
//! side emits float32; this crate emits float64, and the differential tolerance covers the cast.

use crate::dataset::Dataset;
use crate::EnvError;

/// Width of the account-state-v1 vector without the entry-state one-hot.
pub const ACCOUNT_WIDTH: usize = 6;

/// One observation at a decision bar.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    /// Decision index the observation was assembled at.
    pub decision_index: usize,
    /// Sequence window, `obs_window x width`, row-major, left-padded with zeros.
    pub seq: Vec<f64>,
    /// One entry per window row: 1.0 for a real bar, 0.0 for padding.
    pub seq_mask: Vec<f64>,
    /// account-state-v1 coordinates in the Python order.
    pub account: [f64; ACCOUNT_WIDTH],
}

/// Inputs of the account vector, all in integer units plus the declared tick size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccountInputs {
    pub equity_cents: i64,
    pub initial_cents: i64,
    /// Signed lot steps of the open position; zero when flat.
    pub position_lots: i64,
    pub open_pnl_cents: i64,
    /// Average fill price of the open position in ticks.
    pub entry_ticks: Option<i64>,
    /// Stop price of the open position in ticks.
    pub stop_ticks: Option<i64>,
    /// Peak equity in cents, including the initial balance.
    pub peak_cents: i64,
    /// Close of the current bar in ticks.
    pub close_ticks: i64,
    pub tick_size_price: f64,
}

/// Sequence window of the decision at `current`: feature rows strictly before `current`, clipped to
/// the session of `current` when sessions are present. Returns `(seq, mask)` with `obs_window`
/// rows of `width` channels, where `width` is the feature width doubled when `validity` is set.
///
/// Non-finite feature values are sanitised to zero, as `prepare_observation_feature_channels`
/// does. With `validity`, each row holds the sanitised values followed by one indicator per
/// channel (1.0 for a finite value, 0.0 otherwise); padding rows are all zero.
pub fn sequence_window(
    dataset: &Dataset,
    current: usize,
    obs_window: usize,
    validity: bool,
) -> (Vec<f64>, Vec<f64>) {
    let feature_width = dataset.width();
    let width = if validity {
        2 * feature_width
    } else {
        feature_width
    };
    let floor = current.saturating_sub(obs_window);
    let start = match dataset.session_id(current) {
        None => floor,
        Some(session) => {
            let mut index = current;
            while index > floor && dataset.session_id(index - 1) == Some(session) {
                index -= 1;
            }
            index
        }
    };
    let real = current - start;
    let mut seq = vec![0.0; obs_window * width];
    let mut mask = vec![0.0; obs_window];
    let pad = obs_window - real;
    for (offset, row) in (start..current).enumerate() {
        let target = pad + offset;
        let base = target * width;
        for (channel, value) in dataset.feature_row(row).iter().enumerate() {
            if value.is_finite() {
                seq[base + channel] = *value;
                if validity {
                    seq[base + feature_width + channel] = 1.0;
                }
            }
        }
        mask[target] = 1.0;
    }
    (seq, mask)
}

/// account-state-v1 coordinates, in the order of `normalized_account_vector`.
pub fn account_vector(inputs: &AccountInputs) -> Result<[f64; ACCOUNT_WIDTH], EnvError> {
    if inputs.equity_cents <= 0 {
        return Err(EnvError::BreachNotModelled);
    }
    let equity = inputs.equity_cents as f64 / 100.0;
    let initial = inputs.initial_cents as f64 / 100.0;
    let flat = inputs.position_lots == 0;
    let open_pnl = if flat {
        0.0
    } else {
        inputs.open_pnl_cents as f64 / 100.0
    };
    let pos_dir = inputs.position_lots.signum() as f64;
    let dist_to_sl = match (inputs.entry_ticks, inputs.stop_ticks, flat) {
        (Some(entry), Some(stop), false) => {
            let ticks = if inputs.position_lots > 0 {
                entry - stop
            } else {
                stop - entry
            };
            ticks as f64 * inputs.tick_size_price
        }
        _ => 0.0,
    };
    let close = inputs.close_ticks as f64 * inputs.tick_size_price;
    let peak = inputs.peak_cents as f64 / 100.0;
    let trailing_dd = if peak <= 0.0 {
        0.0
    } else {
        ((peak - equity) / peak).max(0.0)
    };
    let norm_equity = (equity / initial).ln();
    let norm_pnl = open_pnl / initial;
    let unrealised_r = open_pnl / equity * 100.0;
    let norm_dist = if close > 0.0 { dist_to_sl / close } else { 0.0 };
    let values = [
        norm_equity,
        pos_dir,
        norm_pnl,
        unrealised_r,
        norm_dist,
        trailing_dd,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(EnvError::InvalidDataset(
            "account coordinates must be finite",
        ));
    }
    Ok(values)
}
