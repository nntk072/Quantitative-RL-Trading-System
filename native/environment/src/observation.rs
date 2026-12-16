//! Observation assembly: the sequence window and the account-state-v1 vector.
//!
//! Formulas mirror `decisioning/observations.py` (`pad_observation_window`,
//! `normalized_account_vector`) and `simulation/environment/observation_runtime.py`. The Python
//! side emits float32; this crate emits float64, and the differential tolerance covers the cast.

use crate::dataset::Dataset;
use crate::exits::SlMode;
use crate::spec::AccountV2Spec;
use crate::EnvError;
use qrl_domain::MONEY_UNITS_PER_USD;

/// Width of the account-state-v1 vector without the entry-state one-hot.
pub const ACCOUNT_WIDTH: usize = 6;

/// Width of the account-state-v2 vector without the entry-state one-hot (`decisioning.observations.account_state_v2`).
pub const ACCOUNT_V2_WIDTH: usize = 28;

/// One observation at a decision bar.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    /// Decision index the observation was assembled at.
    pub decision_index: usize,
    /// Sequence window, `obs_window x width`, row-major, left-padded with zeros.
    pub seq: Vec<f64>,
    /// One entry per window row: 1.0 for a real bar, 0.0 for padding.
    pub seq_mask: Vec<f64>,
    /// Account coordinates in the Python order: account-state-v1 (`ACCOUNT_WIDTH`) or account-state-v2
    /// (`ACCOUNT_V2_WIDTH`), by the environment's observation schema.
    pub account: Vec<f64>,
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
/// Inputs of the account-state-v2 vector for a single structural target: the account, the open position and its
/// trade state, all in account currency, lot steps, ticks and bars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccountV2Inputs {
    pub equity_cents: i64,
    pub initial_cents: i64,
    /// Signed lot steps of the open position; zero when flat.
    pub position_lots: i64,
    pub open_pnl_cents: i64,
    /// Planned risk of the open trade in account currency; zero when none.
    pub planned_risk_usd: f64,
    /// Peak equity in cents, including the initial balance.
    pub peak_cents: i64,
    /// Daily loss in cents (the policy's session-equity loss, clamped at zero).
    pub daily_loss_cents: i64,
    /// Loss from the initial balance in cents, clamped at zero.
    pub loss_from_initial_cents: i64,
    /// Average fill price of the open position in ticks.
    pub entry_ticks: Option<i64>,
    /// Stop of the trade as entered, in ticks.
    pub initial_stop_ticks: Option<i64>,
    /// Active stop of the open position in ticks.
    pub active_stop_ticks: Option<i64>,
    /// The three structural target slots of the trade in ticks (`tp1`, `tp2`, `tp3`).
    pub tp_ticks: [Option<i64>; 3],
    /// Bitmask of hit take-profit slots (`1 << 0` = tp1, `1 << 1` = tp2, `1 << 2` = tp3).
    pub tp_hit_mask: u8,
    /// Remaining lot steps of the open position (absolute).
    pub remaining_lots: i64,
    /// Lot steps of the trade at entry.
    pub initial_lots: i64,
    /// Bars from the entry fill to the decision bar, from the fill time and the bar spacing.
    pub position_age_bars: f64,
    /// Close of the current bar in ticks.
    pub close_ticks: i64,
    pub tick_size_price: f64,
    /// Stop mode of the trade (`SlMode`, the state machine of the stop).
    pub sl_mode: SlMode,
    /// Take-profit mode of the trade.
    pub tp_mode: SlMode,
    /// The EMA exit replaces the structural exit.
    pub ema_exit: bool,
    /// Hard limits, in account currency and fractions, and the age scale.
    pub limits: AccountV2Spec,
}

/// `numerator / denominator` when the denominator is positive, else zero (Python `_ratio`).
fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

/// The account-state-v2 vector, coordinate for coordinate in the Python order (`account_state_v2`): account
/// ratios, position and stop geometry, the take-profit hits and distances, then the one-hot stop, take-profit and
/// exit modes. A flat account has zero position coordinates.
pub fn account_vector_v2(inputs: &AccountV2Inputs) -> Result<Vec<f64>, EnvError> {
    if inputs.equity_cents <= 0 {
        return Err(EnvError::BreachNotModelled);
    }
    let tick = inputs.tick_size_price;
    let equity = inputs.equity_cents as f64 / MONEY_UNITS_PER_USD as f64;
    let initial = inputs.initial_cents as f64 / MONEY_UNITS_PER_USD as f64;
    let has = inputs.position_lots != 0;
    let direction = inputs.position_lots.signum() as f64;
    let open_pnl = if has {
        inputs.open_pnl_cents as f64 / MONEY_UNITS_PER_USD as f64
    } else {
        0.0
    };
    let current = inputs.close_ticks as f64 * tick;
    let entry = inputs.entry_ticks.map(|ticks| ticks as f64 * tick);
    let initial_stop = inputs.initial_stop_ticks.map(|ticks| ticks as f64 * tick);
    let initial_risk = match (has, entry, initial_stop) {
        (true, Some(entry), Some(stop)) => (entry - stop).abs(),
        _ => 0.0,
    };
    let headroom = match (has, inputs.active_stop_ticks) {
        (true, Some(stop)) => direction * (current - stop as f64 * tick),
        _ => 0.0,
    };
    let peak = inputs.peak_cents as f64 / MONEY_UNITS_PER_USD as f64;
    let trailing_dd = if peak <= 0.0 {
        0.0
    } else {
        ((peak - equity) / peak).max(0.0)
    };
    let limits = inputs.limits;
    let daily_loss = inputs.daily_loss_cents as f64 / MONEY_UNITS_PER_USD as f64;
    let daily_limit = limits.daily_loss_limit_usd;
    let daily_ratio = ratio(daily_loss, daily_limit);
    let loss_from_initial = inputs.loss_from_initial_cents as f64 / MONEY_UNITS_PER_USD as f64;
    let max_loss_limit = limits.max_loss_limit_usd;
    let max_loss_ratio = ratio(loss_from_initial, max_loss_limit);
    let planned = if has { inputs.planned_risk_usd } else { 0.0 };
    // `risk_per_trade_limit_for`: a fixed amount, or a fraction of the current equity in percent-of-equity mode.
    let risk_limit = match limits.risk_per_trade_pct {
        Some(pct) => equity.max(0.0) * pct,
        None => limits.risk_per_trade_usd,
    };
    let target_distances = inputs.tp_ticks.map(|slot| match (has, slot) {
        (true, Some(target)) => direction * (target as f64 * tick - current),
        _ => 0.0,
    });
    let sl_modes = mode_one_hot(has, inputs.sl_mode);
    let tp_modes = mode_one_hot(has, inputs.tp_mode);
    let (structural, ema) = if has {
        (
            f64::from(u8::from(!inputs.ema_exit)),
            f64::from(u8::from(inputs.ema_exit)),
        )
    } else {
        (0.0, 0.0)
    };
    let log_equity = if initial > 0.0 && equity > 0.0 {
        (equity / initial).ln()
    } else {
        0.0
    };
    let mut values = vec![
        log_equity,
        direction,
        ratio(open_pnl, initial),
        if has {
            ratio(open_pnl, inputs.planned_risk_usd)
        } else {
            0.0
        },
        ratio(trailing_dd, limits.trailing_dd_limit),
        daily_ratio,
        if daily_limit > 0.0 {
            1.0 - daily_ratio
        } else {
            0.0
        },
        max_loss_ratio,
        if max_loss_limit > 0.0 {
            1.0 - max_loss_ratio
        } else {
            0.0
        },
        ratio(planned, risk_limit),
        ratio(initial_risk, current),
        ratio(headroom, initial_risk),
        if has {
            ratio(inputs.remaining_lots as f64, inputs.initial_lots as f64)
        } else {
            0.0
        },
        if has {
            ratio(inputs.position_age_bars, limits.age_scale_bars)
        } else {
            0.0
        },
        if has && (inputs.tp_hit_mask & 0b001) != 0 {
            1.0
        } else {
            0.0
        },
        if has && (inputs.tp_hit_mask & 0b010) != 0 {
            1.0
        } else {
            0.0
        },
        if has && (inputs.tp_hit_mask & 0b100) != 0 {
            1.0
        } else {
            0.0
        },
        ratio(target_distances[0], initial_risk),
        ratio(target_distances[1], initial_risk),
        ratio(target_distances[2], initial_risk),
    ];
    values.extend_from_slice(&sl_modes);
    values.extend_from_slice(&tp_modes);
    values.extend_from_slice(&[structural, ema]);
    if values.len() != ACCOUNT_V2_WIDTH || values.iter().any(|value| !value.is_finite()) {
        return Err(EnvError::InvalidDataset(
            "account-state-v2 coordinates must be finite",
        ));
    }
    Ok(values)
}

fn mode_one_hot(has: bool, mode: SlMode) -> [f64; 3] {
    if !has {
        return [0.0; 3];
    }
    [
        f64::from(u8::from(mode == SlMode::Fixed)),
        f64::from(u8::from(mode == SlMode::Breakeven)),
        f64::from(u8::from(mode == SlMode::Trailing)),
    ]
}

pub fn account_vector(inputs: &AccountInputs) -> Result<[f64; ACCOUNT_WIDTH], EnvError> {
    if inputs.equity_cents <= 0 {
        return Err(EnvError::BreachNotModelled);
    }
    let equity = inputs.equity_cents as f64 / MONEY_UNITS_PER_USD as f64;
    let initial = inputs.initial_cents as f64 / MONEY_UNITS_PER_USD as f64;
    let flat = inputs.position_lots == 0;
    let open_pnl = if flat {
        0.0
    } else {
        inputs.open_pnl_cents as f64 / MONEY_UNITS_PER_USD as f64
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
    let peak = inputs.peak_cents as f64 / MONEY_UNITS_PER_USD as f64;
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
