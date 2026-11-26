//! Validated environment specification. Every value is explicit; nothing is defaulted here.

use qrl_execution::{ExecutionConfig, ExecutionMode};

use crate::{fold, EnvError, FNV_OFFSET};

/// Largest observation window the kernel accepts.
pub const MAX_OBS_WINDOW: usize = 4096;
/// Largest feature width the kernel accepts.
pub const MAX_FEATURE_WIDTH: usize = 256;

/// The reward formula of the transition. Both match the Python reward classes in
/// `simulation/environment/rewards.py`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RewardSpec {
    /// `scale * (ln(equity_after) - ln(equity_before))`, in account currency.
    EquityLogGrowth { scale: f64 },
    /// `(equity_after - equity_before) / fixed_risk_usd`, in account currency.
    EquityDeltaR { fixed_risk_usd: f64 },
}

/// Full environment specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvSpec {
    /// Execution model, ambiguity mode, costs and lot rule. Its starting cash is the initial balance.
    pub execution: ExecutionConfig,
    /// Number of feature rows in the sequence window.
    pub obs_window: usize,
    /// Number of feature channels per row.
    pub feature_width: usize,
    /// Price units per tick. Must match `cents_per_tick_per_lot` for a point value of one.
    pub tick_size_price: f64,
    pub reward: RewardSpec,
}

impl EnvSpec {
    /// Checks every field. Returns the first violated rule.
    pub fn validate(&self) -> Result<(), EnvError> {
        self.execution
            .validate()
            .map_err(|_| EnvError::InvalidSpec("execution configuration is invalid"))?;
        if self.execution.mode == ExecutionMode::QuoteReplay {
            return Err(EnvError::InvalidSpec(
                "quote replay needs quote data; the environment consumes bars",
            ));
        }
        if self.execution.starting_cash_cents <= 0 {
            return Err(EnvError::InvalidSpec("initial balance must be positive"));
        }
        if self.obs_window == 0 || self.obs_window > MAX_OBS_WINDOW {
            return Err(EnvError::InvalidSpec("observation window out of range"));
        }
        if self.feature_width == 0 || self.feature_width > MAX_FEATURE_WIDTH {
            return Err(EnvError::InvalidSpec("feature width out of range"));
        }
        if !self.tick_size_price.is_finite() || self.tick_size_price <= 0.0 {
            return Err(EnvError::InvalidSpec(
                "tick size must be finite and positive",
            ));
        }
        let scaled = self.tick_size_price * 100.0;
        if !scaled.is_finite()
            || scaled.round() as i64 != self.execution.cents_per_tick_per_lot
            || (scaled - scaled.round()).abs() > 1e-9
        {
            return Err(EnvError::InvalidSpec(
                "tick size must equal cents_per_tick_per_lot / 100 (point value one)",
            ));
        }
        match self.reward {
            RewardSpec::EquityLogGrowth { scale } => {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(EnvError::InvalidSpec(
                        "log-growth scale must be finite and positive",
                    ));
                }
            }
            RewardSpec::EquityDeltaR { fixed_risk_usd } => {
                if !fixed_risk_usd.is_finite() || fixed_risk_usd <= 0.0 {
                    return Err(EnvError::InvalidSpec(
                        "fixed risk must be finite and positive",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Initial balance in account currency.
    pub fn initial_balance(&self) -> f64 {
        self.execution.starting_cash_cents as f64 / 100.0
    }

    /// Identity digest of the spec, recorded in snapshots. Built from the `Debug` rendering, which
    /// is deterministic for these field types.
    pub fn digest(&self) -> u64 {
        let text = format!("{self:?}");
        let mut hash = FNV_OFFSET;
        for byte in text.as_bytes() {
            hash = fold(hash, u64::from(*byte));
        }
        hash
    }
}
