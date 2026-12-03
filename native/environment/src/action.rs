//! Explicit decision intents. Decoding a policy output into an intent is not this crate's job.

use qrl_domain::Side;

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
    },
}

impl Action {
    /// Checks the shape of the action. Lot constraints are not checked here: the engine records a
    /// lot-constraint rejection in the ledger, which is part of the replayable outcome.
    pub fn validate(&self) -> Result<(), EnvError> {
        match self {
            Action::Hold => Ok(()),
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
            } => {
                let side_word = match side {
                    Side::Buy => 1,
                    Side::Sell => 2,
                };
                let hash = fold(FNV_OFFSET, 3);
                let hash = fold(hash, side_word);
                let hash = fold(hash, risk_input.to_bits());
                let hash = fold(hash, *stop_ticks as u64);
                fold(hash, *target_ticks as u64)
            }
        }
    }
}
