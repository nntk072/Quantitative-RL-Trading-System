//! Explicit decision intents. Decoding a policy output into an intent is not this crate's job.

use qrl_domain::Side;

use crate::exits::{SlMode, TradeModes};
use crate::{fold, EnvError, FNV_OFFSET};

/// One decision, taken on the current bar and applied at the open of the next bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Action {
    /// Take no position change.
    Hold,
    /// Enter with a market order at the next open. `stop_ticks` and `target_ticks` are absolute
    /// price levels in ticks; `lots` is one target for the whole position.
    Enter {
        side: Side,
        lots: i64,
        stop_ticks: i64,
        target_ticks: i64,
    },
    /// Enter with lots resolved at the decision from the risk policy: the dollar budget is set by
    /// `risk_input` (risk fraction for dynamic, risk action for dollar band), and the lots fit it
    /// at the next bar's executable quote, as the Python environment sizes entries.
    EnterSized {
        side: Side,
        risk_input: f64,
        stop_ticks: i64,
        target_ticks: i64,
        /// The agent's explicit stop and take-profit modes for this trade (`None` defers to the default machine).
        modes: TradeModes,
    },
    /// A categorical policy action (`0..=19`) decoded at the decision: direction, risk fraction and
    /// reward-to-risk ratio from `intent::decode_discrete20` over the given ranges, the stop at the decision
    /// bar's swing less or plus `stop_buffer_ticks`, and the target at the fill (`rr` times the stop
    /// distance). Resolved to a sized entry, or to a hold.
    Decided {
        index: u8,
        stop_buffer_ticks: i64,
        risk_frac_low: f64,
        risk_frac_high: f64,
        rr_low: f64,
        rr_high: f64,
        /// The agent's explicit stop and take-profit modes for this trade (`None` defers to the default machine).
        modes: TradeModes,
    },
    /// A trade-setup policy action: the raw action vector of the trade-setup schema, decoded and placed on the
    /// decision bar by the decisioning crate (`trade_setup.rs`, D-71).
    TradeSetup { raw: TradeSetupVector },
    /// A strategy policy action: the direction and the stop and target fractions decoded by the caller, placed on
    /// the decision bar by `place_strategy_order` (`strategy_actions`, D-71). `risk_frac` sizes the entry.
    Strategy {
        direction: i8,
        sl_fraction: f64,
        tp_fraction: f64,
        ema_exit: bool,
        risk_frac: f64,
    },
}

/// The trade-setup action vector: at most 16 coordinates (the widest schema form has 14), held inline so the action
/// stays `Copy`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TradeSetupVector {
    values: [f32; TradeSetupVector::CAPACITY],
    width: u8,
}

impl TradeSetupVector {
    pub const CAPACITY: usize = 16;

    /// Copies a trade-setup action vector, which must hold between one and the capacity's coordinates.
    pub fn new(raw: &[f32]) -> Result<Self, EnvError> {
        if raw.is_empty() || raw.len() > Self::CAPACITY {
            return Err(EnvError::InvalidAction(
                "trade-setup action has an unsupported width",
            ));
        }
        let mut values = [0.0_f32; Self::CAPACITY];
        values[..raw.len()].copy_from_slice(raw);
        Ok(Self {
            values,
            width: raw.len() as u8,
        })
    }

    /// The coordinates of the action.
    pub fn as_slice(&self) -> &[f32] {
        &self.values[..usize::from(self.width)]
    }
}

impl Action {
    /// Checks the shape of the action. Lot constraints are not checked here: the engine records a
    /// lot-constraint rejection in the ledger, which is part of the replayable outcome.
    pub fn validate(&self) -> Result<(), EnvError> {
        match self {
            Action::Hold => Ok(()),
            Action::Strategy {
                sl_fraction,
                tp_fraction,
                risk_frac,
                ..
            } => {
                if ![sl_fraction, tp_fraction, risk_frac]
                    .iter()
                    .all(|value| value.is_finite())
                {
                    return Err(EnvError::InvalidAction("strategy fractions must be finite"));
                }
                Ok(())
            }
            Action::TradeSetup { raw } => {
                if raw.as_slice().iter().any(|value| !value.is_finite()) {
                    return Err(EnvError::InvalidAction("trade-setup action must be finite"));
                }
                Ok(())
            }
            Action::Enter {
                stop_ticks,
                target_ticks,
                ..
            } => {
                if *stop_ticks <= 0 || *target_ticks <= 0 {
                    return Err(EnvError::InvalidAction(
                        "stop and target levels must be positive tick prices",
                    ));
                }
                Ok(())
            }
            Action::Decided {
                index,
                stop_buffer_ticks,
                risk_frac_low,
                risk_frac_high,
                rr_low,
                rr_high,
                ..
            } => {
                if *index > 19 {
                    return Err(EnvError::InvalidAction("categorical action outside 0..=19"));
                }
                if *stop_buffer_ticks < 0 {
                    return Err(EnvError::InvalidAction("stop buffer must be non-negative"));
                }
                let ranges = [risk_frac_low, risk_frac_high, rr_low, rr_high];
                if ranges.iter().any(|value| !value.is_finite())
                    || risk_frac_low > risk_frac_high
                    || rr_low > rr_high
                {
                    return Err(EnvError::InvalidAction(
                        "decision ranges must be finite and ordered",
                    ));
                }
                Ok(())
            }
            Action::EnterSized {
                risk_input,
                stop_ticks,
                target_ticks,
                ..
            } => {
                if !risk_input.is_finite() {
                    return Err(EnvError::InvalidAction("risk input must be finite"));
                }
                if *stop_ticks <= 0 || *target_ticks <= 0 {
                    return Err(EnvError::InvalidAction(
                        "stop and target levels must be positive tick prices",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Folds the action into a replay digest.
    pub(crate) fn digest(&self) -> u64 {
        match self {
            Action::Hold => fold(FNV_OFFSET, 0),
            Action::Strategy {
                direction,
                sl_fraction,
                tp_fraction,
                ema_exit,
                risk_frac,
            } => {
                let hash = fold(FNV_OFFSET, 6);
                let hash = fold(hash, *direction as u64);
                let hash = fold(hash, sl_fraction.to_bits());
                let hash = fold(hash, tp_fraction.to_bits());
                let hash = fold(hash, u64::from(*ema_exit));
                fold(hash, risk_frac.to_bits())
            }
            Action::TradeSetup { raw } => raw
                .as_slice()
                .iter()
                .fold(fold(FNV_OFFSET, 5), |hash, value| {
                    fold(hash, u64::from(value.to_bits()))
                }),
            Action::Enter {
                side,
                lots,
                stop_ticks,
                target_ticks,
            } => {
                let side_word = match side {
                    Side::Buy => 1,
                    Side::Sell => 2,
                };
                let hash = fold(FNV_OFFSET, side_word);
                let hash = fold(hash, *lots as u64);
                let hash = fold(hash, *stop_ticks as u64);
                fold(hash, *target_ticks as u64)
            }
            Action::EnterSized {
                side,
                risk_input,
                stop_ticks,
                target_ticks,
                modes,
            } => {
                let side_word = match side {
                    Side::Buy => 1,
                    Side::Sell => 2,
                };
                let hash = fold(FNV_OFFSET, 3);
                let hash = fold(hash, side_word);
                let hash = fold(hash, risk_input.to_bits());
                let hash = fold(hash, *stop_ticks as u64);
                let hash = fold(hash, *target_ticks as u64);
                fold_modes(hash, *modes)
            }
            Action::Decided {
                index,
                stop_buffer_ticks,
                risk_frac_low,
                risk_frac_high,
                rr_low,
                rr_high,
                modes,
            } => {
                let mut hash = fold(FNV_OFFSET, 4);
                hash = fold(hash, u64::from(*index));
                hash = fold(hash, *stop_buffer_ticks as u64);
                for value in [risk_frac_low, risk_frac_high, rr_low, rr_high] {
                    hash = fold(hash, value.to_bits());
                }
                fold_modes(hash, *modes)
            }
        }
    }
}

/// Folds the explicit trade modes into a digest. Deferred modes (the default) add nothing, so digests of
/// actions that predate the modes are unchanged.
fn fold_modes(hash: u64, modes: TradeModes) -> u64 {
    if modes == TradeModes::default() {
        return hash;
    }
    let ema = u64::from(modes.ema_exit);
    let word = |mode: Option<SlMode>| match mode {
        None => 0,
        Some(SlMode::Fixed) => 1,
        Some(SlMode::Breakeven) => 2,
        Some(SlMode::Trailing) => 3,
    };
    let hash = fold(hash, word(modes.sl));
    let hash = fold(hash, word(modes.tp));
    fold(hash, ema)
}
