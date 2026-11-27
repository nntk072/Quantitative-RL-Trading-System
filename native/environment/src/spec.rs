//! Validated environment specification. Every value is explicit; nothing is defaulted here.

use qrl_execution::{ExecutionConfig, ExecutionMode};

use crate::{fold, EnvError, FNV_OFFSET};

/// Largest observation window the kernel accepts.
pub const MAX_OBS_WINDOW: usize = 4096;
/// Largest feature width the kernel accepts.
pub const MAX_FEATURE_WIDTH: usize = 256;

/// The reward formula of the transition. The first two match the Python reward classes in
/// `simulation/environment/rewards.py`; `Dsr` matches `DSRReward` without its daily-loss band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RewardSpec {
    /// `scale * (ln(equity_after) - ln(equity_before))`, in account currency.
    EquityLogGrowth { scale: f64 },
    /// `(equity_after - equity_before) / fixed_risk_usd`, in account currency.
    EquityDeltaR { fixed_risk_usd: f64 },
    /// Online differential Sharpe ratio with once-per-band soft penalties (`DSRReward`).
    Dsr(DsrSpec),
}

/// Parameters of the differential Sharpe reward. Thresholds are in account currency or as a
/// fraction of the initial balance, as in the Python reward. The daily-loss soft band is not
/// ported: it needs the day-boundary account state, which this kernel does not model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DsrSpec {
    /// EMA damping of the first and second moments of the normalised return, in `(0, 1]`.
    pub eta: f64,
    /// Start of the soft total-loss ramp in account currency. None or zero disables it.
    pub soft_max_loss_usd: Option<f64>,
    /// Hard total-loss threshold in account currency that closes the soft ramp.
    pub max_loss_usd: f64,
    /// Start of the soft trailing-drawdown ramp as a fraction. None or zero disables it.
    pub soft_trailing_dd: Option<f64>,
    /// Hard trailing-drawdown threshold as a fraction. Zero disables the ramp.
    pub trailing_dd_limit: f64,
}

/// Static breach latch of the environment (the hard guardrail floors).
///
/// A breach is checked on the equity mark after each transition, in the order of the Python
/// `TradingGuardrails.breach_reason`: trailing drawdown, then the static equity floor, then a
/// non-positive equity. A breach force-closes the position through the engine's terminal path,
/// sets `terminated`, and returns `breach_penalty` as the reward. The episode then refuses steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreachSpec {
    /// Breach when `peak - equity >= fraction * initial`. Zero disables the check.
    pub trailing_dd_fraction: f64,
    /// Breach when `equity < floor` in cents. None disables the check.
    pub max_loss_floor_cents: Option<i64>,
    /// Reward of the breach transition. Must be finite and negative.
    pub breach_penalty: f64,
}

/// Full environment specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvSpec {
    /// Execution model, ambiguity mode, costs and lot rule. Its starting cash is the initial balance.
    pub execution: ExecutionConfig,
    /// Number of feature rows in the sequence window.
    pub obs_window: usize,
    /// Number of feature channels per row, as stored in the dataset.
    pub feature_width: usize,
    /// Append one finite-value indicator per channel after the values, as
    /// `prepare_observation_feature_channels(include_validity=True)` does. Non-finite values are
    /// sanitised to zero in both cases.
    pub feature_validity_channels: bool,
    /// Price units per tick. Must match `cents_per_tick_per_lot` for a point value of one.
    pub tick_size_price: f64,
    pub reward: RewardSpec,
    /// Hard breach latch. None keeps the fail-closed behaviour: equity at or below zero is an
    /// error and the environment closes.
    pub breach: Option<BreachSpec>,
}

impl EnvSpec {
    /// Channels per observation row: the feature width, doubled with validity channels.
    pub fn observed_width(&self) -> usize {
        if self.feature_validity_channels {
            2 * self.feature_width
        } else {
            self.feature_width
        }
    }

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
            RewardSpec::Dsr(dsr) => dsr.validate()?,
        }
        if let Some(breach) = &self.breach {
            breach.validate(self.execution.starting_cash_cents)?;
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

impl DsrSpec {
    fn validate(&self) -> Result<(), EnvError> {
        if !self.eta.is_finite() || self.eta <= 0.0 || self.eta > 1.0 {
            return Err(EnvError::InvalidSpec("DSR eta must be in (0, 1]"));
        }
        if let Some(soft) = self.soft_max_loss_usd {
            if !soft.is_finite() || soft < 0.0 {
                return Err(EnvError::InvalidSpec(
                    "DSR soft loss must be finite and >= 0",
                ));
            }
        }
        if !self.max_loss_usd.is_finite() || self.max_loss_usd < 0.0 {
            return Err(EnvError::InvalidSpec(
                "DSR max loss must be finite and >= 0",
            ));
        }
        if let Some(soft) = self.soft_trailing_dd {
            if !soft.is_finite() || soft < 0.0 {
                return Err(EnvError::InvalidSpec(
                    "DSR soft trailing drawdown must be finite and >= 0",
                ));
            }
        }
        if !self.trailing_dd_limit.is_finite() || self.trailing_dd_limit < 0.0 {
            return Err(EnvError::InvalidSpec(
                "DSR trailing drawdown limit must be finite and >= 0",
            ));
        }
        Ok(())
    }
}

impl BreachSpec {
    fn validate(&self, starting_cash_cents: i64) -> Result<(), EnvError> {
        if !self.trailing_dd_fraction.is_finite() || self.trailing_dd_fraction < 0.0 {
            return Err(EnvError::InvalidSpec(
                "trailing drawdown fraction must be finite and >= 0",
            ));
        }
        if let Some(floor) = self.max_loss_floor_cents {
            if floor < 0 || floor > starting_cash_cents {
                return Err(EnvError::InvalidSpec(
                    "max-loss floor must lie in [0, initial balance]",
                ));
            }
        }
        if !self.breach_penalty.is_finite() || self.breach_penalty >= 0.0 {
            return Err(EnvError::InvalidSpec(
                "breach penalty must be finite and negative",
            ));
        }
        Ok(())
    }
}
