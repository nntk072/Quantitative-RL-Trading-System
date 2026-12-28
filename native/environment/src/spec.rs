//! Validated environment specification. Every value is explicit; nothing is defaulted here.

use qrl_domain::MONEY_UNITS_PER_USD;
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
    /// Log equity growth with incremental drawdown, loss-room, entry-friction, and realized-R shaping
    /// (`EquityLogGrowthDrawdownReward`, `reward_mode = "equity_log_growth_drawdown"`).
    EquityLogGrowthDrawdown(EquityLogGrowthDrawdownSpec),
    /// `(equity_after - equity_before) / fixed_risk_usd`, in account currency.
    EquityDeltaR { fixed_risk_usd: f64 },
    /// Online differential Sharpe ratio with once-per-band soft penalties (`DSRReward`).
    Dsr(DsrSpec),
    /// Net realized close P&L over the initial balance with the same three band penalties at a
    /// lighter weight (`PnLReward`, `reward_mode = "pnl"`). The breach penalty is the breach spec's.
    Pnl(PnlSpec),
    /// Survival (`SurvivalReward`): a hard breach is -1, completing the data split is +1, and every other
    /// transition is 0. Completion is terminal, not a truncation (`reward_mode = "survival"`).
    Survival,
    /// Realized R-multiples with the realized-PnL band penalties (`RMultipleReward`, `reward_mode = "rr"`): the
    /// close P&L over the trade's planned risk, with the same band parameters as [`RewardSpec::Pnl`].
    RMultiple(PnlSpec),
    /// The sweep-confirmation composite (`CompositeReward` with `SweepConfirmationReward`, no strategy term):
    /// `dsr_weight * base + sweep_weight * sweep`, where the sweep term includes the step P&L.
    Sweep(SweepComposite),
}

/// The base reward of the sweep composite: the differential Sharpe reward or the realized-PnL reward.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SweepBase {
    Dsr(DsrSpec),
    Pnl(PnlSpec),
}

/// Parameters of the sweep composite. `decay_horizon_min` is the saturation of the time decay (Python defaults it
/// to `alpha / beta`, or zero without a positive beta; the binding passes the resolved value).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepComposite {
    pub base: SweepBase,
    pub dsr_weight: f64,
    pub sweep_weight: f64,
    pub alpha: f64,
    pub beta: f64,
    pub hold_bars: u32,
    pub decay_grace_min: f64,
    pub decay_horizon_min: f64,
}

/// Parameters of the realized-PnL reward. Thresholds follow [`DsrSpec`]; the daily soft start falls
/// back to `soft_loss_frac * equity` where the Python reward does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PnlSpec {
    /// Daily soft start as a fraction of equity when no soft daily limit is given. Non-negative.
    pub soft_loss_frac: f64,
    /// Weight of each band penalty, `PnLReward.soft_band_weight`. Non-negative and finite.
    pub soft_band_weight: f64,
    /// Start of the soft total-loss ramp in account currency. None or zero disables it.
    pub soft_max_loss_usd: Option<f64>,
    /// Hard total-loss threshold in account currency that closes the soft ramp.
    pub max_loss_usd: f64,
    /// Start of the soft trailing-drawdown ramp as a fraction. None or zero disables it.
    pub soft_trailing_dd: Option<f64>,
    /// Hard trailing-drawdown threshold as a fraction. Zero disables the ramp.
    pub trailing_dd_limit: f64,
}

/// Parameters of `EquityLogGrowthDrawdownReward` (`reward_mode = "equity_log_growth_drawdown"`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquityLogGrowthDrawdownSpec {
    pub scale: f64,
    pub peak_drawdown_weight: f64,
    pub daily_drawdown_weight: f64,
    pub breach_penalty: f64,
    pub daily_room_weight: f64,
    pub max_loss_room_weight: f64,
    pub daily_room_start: f64,
    pub daily_room_end: f64,
    pub max_loss_room_start: f64,
    pub max_loss_room_end: f64,
    pub entry_friction_weight: f64,
    pub entry_friction_free: usize,
    pub realized_r_weight: f64,
}

impl EquityLogGrowthDrawdownSpec {
    /// Validates parameters against the exact rules of `EquityLogGrowthDrawdownReward`.
    pub fn validate(&self) -> Result<(), EnvError> {
        let values = [
            self.scale,
            self.peak_drawdown_weight,
            self.daily_drawdown_weight,
            self.breach_penalty,
            self.daily_room_weight,
            self.max_loss_room_weight,
            self.daily_room_start,
            self.daily_room_end,
            self.max_loss_room_start,
            self.max_loss_room_end,
            self.entry_friction_weight,
            self.realized_r_weight,
        ];
        if values.iter().any(|v| !v.is_finite()) {
            return Err(EnvError::InvalidSpec(
                "equity_log_growth_drawdown parameters must be finite",
            ));
        }
        if self.scale <= 0.0
            || self.peak_drawdown_weight < 0.0
            || self.daily_drawdown_weight < 0.0
            || self.daily_room_weight < 0.0
            || self.max_loss_room_weight < 0.0
            || self.entry_friction_weight < 0.0
            || self.realized_r_weight < 0.0
        {
            return Err(EnvError::InvalidSpec(
                "equity_log_growth_drawdown scale must be positive and weights non-negative",
            ));
        }
        if self.breach_penalty >= 0.0 {
            return Err(EnvError::InvalidSpec(
                "equity_log_growth_drawdown breach_penalty must be negative",
            ));
        }
        if !(0.0 <= self.daily_room_start
            && self.daily_room_start < self.daily_room_end
            && self.daily_room_end <= 1.0)
            || !(0.0 <= self.max_loss_room_start
                && self.max_loss_room_start < self.max_loss_room_end
                && self.max_loss_room_end <= 1.0)
        {
            return Err(EnvError::InvalidSpec(
                "equity_log_growth_drawdown room start/end must satisfy 0 <= start < end <= 1",
            ));
        }
        Ok(())
    }
}

/// Parameters of the differential Sharpe reward. Thresholds are in account currency or as a
/// fraction of the initial balance, as in the Python reward. The daily-loss soft band is driven by
/// [`DayAccounting`]; without it the band is inert, as the Python reward is with its default zero
/// daily loss.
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

/// Breach latch of the environment (the hard guardrail floors).
///
/// A breach is checked on the equity mark after each transition, in the order of the Python
/// `TradingGuardrails.breach_reason`: trailing drawdown, the maximum-loss floor, the daily loss
/// (when [`DayAccounting`] sets a limit), then a non-positive equity. A breach force-closes the
/// position through the engine's terminal path, sets `terminated`, and returns `breach_penalty` as
/// the reward. The episode then refuses steps. Survival mode (a non-terminating breach) is not
/// modelled: every breach terminates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreachSpec {
    /// Breach when `peak - equity >= fraction * initial`. Zero disables the check.
    pub trailing_dd_fraction: f64,
    /// Breach when `equity < floor` in cents. None disables the check. Used by `Static` only.
    pub max_loss_floor_cents: Option<i64>,
    /// What the maximum-loss floor is anchored to.
    pub drawdown_anchor: DrawdownAnchor,
    /// Maximum-loss allowance in cents below the anchor. Required by the ratchets and refused by
    /// `Static`. The floor is `min(initial, max(initial - allowance, anchor - allowance))`, as in
    /// Python `FTMOGuardrails.max_loss_floor_for`, with `anchor` the running high of the mode.
    pub max_loss_allowance_cents: Option<i64>,
    /// Reward of the breach transition. Must be finite and negative.
    pub breach_penalty: f64,
    /// True (Python `episodic`): a breach ends the episode. False: a breach flattens the account and latches the
    /// year, refusing entries, and the episode runs to its horizon.
    pub episodic: bool,
}

/// The repeated-payout policy (Python `repeated_payout` mode). A flat account whose balance reaches the profit
/// target withdraws the amount above the operating balance, scaled by the payout fraction (1 when the drawdown is
/// static, 1/2 otherwise), and then resets its anchors. It needs the breach latch. Its entries are sized on the
/// repeated-payout budget: the agent's fraction of equity capped by the policy fraction and by the daily and account
/// capacity, less the execution reserve, and with no per-trade loss cap (Python `_risk_budget_usd`,
/// `approve_dynamic_risk`, `_compute_lots_for`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PayoutSpec {
    /// Balance retained after a payout, in cents. Must be positive.
    pub operating_balance_cents: i64,
    /// Balance that makes a payout due, in cents. Must not be below the operating balance.
    pub profit_target_cents: i64,
    /// Policy cap on the agent's fraction of equity (Python `max_agent_risk_frac`). Finite and non-negative.
    pub max_agent_risk_frac: f64,
    /// Dollars reserved for modeled costs and taken off the policy cap (Python `execution_reserve_usd`). Finite and
    /// non-negative.
    pub execution_reserve_usd: f64,
}

/// The high the maximum-loss floor of the breach latch ratchets from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawdownAnchor {
    /// Fixed floor: `max_loss_floor_cents` when given.
    Static,
    /// Ratchets with the highest equity at completed sessions (Python `eod`).
    EndOfDay,
    /// Ratchets with the running equity high (Python `intraday_trailing`).
    IntradayTrailing,
}

/// Equity anchor of the daily loss (Python `daily_pnl_basis`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DailyBasis {
    /// Equity minus the equity at the start of the day (`session_net_equity`).
    SessionEquity,
    /// Equity minus the balance at the start of the day (`ftmo_midnight_balance`).
    MidnightBalance,
}

/// Day-boundary account state: the daily-loss guardrail and the DSR daily-loss band.
///
/// A day starts at a bar whose day identifier differs from the previous bar's; the end of a day is
/// the bar before such a change, and the last bar. The caller chooses the identifier rule (for
/// example FTMO Prague midnight or the session change, Python `daily_loss_reset_source`); the
/// kernel only applies it. The anchors of a new day are taken from the account before the new
/// bar's fills and mark, as `AccountState.reset_daily` runs before the mark in the Python step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DayAccounting {
    /// Equity anchor of the daily loss.
    pub basis: DailyBasis,
    /// Hard daily loss in cents: a breach when `daily_pnl < -limit` (strict). None disables the
    /// guardrail. Requires the breach latch.
    pub daily_loss_limit_cents: Option<i64>,
    /// Start of the DSR soft daily-loss ramp in cents. None or zero uses `0.8 * hard limit`, as
    /// `DSRReward` does. Ignored without a hard limit.
    pub soft_daily_loss_limit_cents: Option<i64>,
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
    /// Price units per tick. Independent of `cents_per_tick_per_lot`: the point value is the cents per tick divided by
    /// this price tick (`sizing` and the reward read it that way), so a multiplier other than one is exact.
    pub tick_size_price: f64,
    pub reward: RewardSpec,
    /// Hard breach latch. None keeps the fail-closed behaviour: equity at or below zero is an
    /// error and the environment closes.
    pub breach: Option<BreachSpec>,
    /// Day-boundary account state. None keeps the anchors at the initial balance for the whole
    /// episode and runs no daily-loss guardrail or daily DSR band.
    pub day_accounting: Option<DayAccounting>,
    /// Repeated-payout policy. None keeps the episode free of withdrawals.
    pub repeated_payout: Option<PayoutSpec>,
    /// The account-state-v2 observation. None keeps the account-state-v1 vector.
    pub account_v2: Option<AccountV2Spec>,
    /// Margin of one tick of one native lot step, in cents (`tick * lot_step * contract_size * margin_pct * 100`): an entry
    /// from flat is refused when the equity is below its margin. None models no margin requirement.
    pub margin_cents_per_tick_per_lot: Option<f64>,
}

impl EnvSpec {
    /// Width of the account observation vector, including optional entry-state one-hot tail.
    pub const fn account_width(&self, entry_state_visibility: bool) -> usize {
        let base = if self.account_v2.is_some() {
            crate::observation::ACCOUNT_V2_WIDTH
        } else {
            crate::observation::ACCOUNT_WIDTH
        };
        if entry_state_visibility {
            base + 4
        } else {
            base
        }
    }
}

/// The limits and scales of the account-state-v2 observation (`account_state_v2`), in account currency and fractions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccountV2Spec {
    /// Position-age scale in bars (`observation_age_scale_bars`).
    pub age_scale_bars: f64,
    /// Minutes per bar, to turn the fill-to-decision time into bars (the environment's `_minutes_per_step`).
    pub minutes_per_step: f64,
    /// Hard per-trade risk limit in account currency (`risk_per_trade_limit_for`, fixed mode).
    pub risk_per_trade_usd: f64,
    /// Per-trade risk as a fraction of the current equity (`risk_per_trade_limit_for`, percent-of-equity mode). When
    /// set, the limit at each decision is `max(equity, 0) * risk_per_trade_pct` and `risk_per_trade_usd` is unused.
    pub risk_per_trade_pct: Option<f64>,
    /// Hard daily-loss limit in account currency (`daily_limit_for`).
    pub daily_loss_limit_usd: f64,
    /// Maximum-loss allowance in account currency (`max_loss_limit_for`).
    pub max_loss_limit_usd: f64,
    /// Trailing drawdown limit as a fraction of the peak (`trailing_dd_limit`).
    pub trailing_dd_limit: f64,
}

impl AccountV2Spec {
    /// Every scale is positive and every limit non-negative and finite.
    pub fn validate(&self) -> Result<(), EnvError> {
        let finite = [
            self.age_scale_bars,
            self.minutes_per_step,
            self.risk_per_trade_usd,
            self.daily_loss_limit_usd,
            self.max_loss_limit_usd,
            self.trailing_dd_limit,
        ]
        .iter()
        .all(|value| value.is_finite());
        if !finite {
            return Err(EnvError::InvalidSpec(
                "account-state-v2 limits must be finite",
            ));
        }
        if self.age_scale_bars <= 0.0 || self.minutes_per_step <= 0.0 {
            return Err(EnvError::InvalidSpec(
                "account-state-v2 age scale and bar minutes must be positive",
            ));
        }
        if self
            .risk_per_trade_pct
            .is_some_and(|pct| !pct.is_finite() || pct < 0.0)
        {
            return Err(EnvError::InvalidSpec(
                "account-state-v2 percent risk limit must be finite and non-negative",
            ));
        }
        if self.risk_per_trade_usd < 0.0
            || self.daily_loss_limit_usd < 0.0
            || self.max_loss_limit_usd < 0.0
            || self.trailing_dd_limit < 0.0
        {
            return Err(EnvError::InvalidSpec(
                "account-state-v2 limits must be non-negative",
            ));
        }
        Ok(())
    }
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
        if let Some(account) = self.account_v2 {
            account.validate()?;
        }
        if self
            .margin_cents_per_tick_per_lot
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(EnvError::InvalidSpec(
                "the margin per tick per lot must be finite and non-negative",
            ));
        }
        if let Some(payout) = self.repeated_payout {
            if self.breach.is_none() {
                return Err(EnvError::InvalidSpec(
                    "repeated payout needs the breach latch",
                ));
            }
            if payout.operating_balance_cents <= 0
                || payout.profit_target_cents < payout.operating_balance_cents
            {
                return Err(EnvError::InvalidSpec(
                    "repeated payout needs a positive operating balance not above the profit target",
                ));
            }
            if !payout.max_agent_risk_frac.is_finite()
                || payout.max_agent_risk_frac < 0.0
                || !payout.execution_reserve_usd.is_finite()
                || payout.execution_reserve_usd < 0.0
            {
                return Err(EnvError::InvalidSpec(
                    "repeated payout risk cap and execution reserve must be finite and non-negative",
                ));
            }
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
        match self.reward {
            RewardSpec::EquityLogGrowth { scale } => {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(EnvError::InvalidSpec(
                        "log-growth scale must be finite and positive",
                    ));
                }
            }
            RewardSpec::EquityLogGrowthDrawdown(spec) => spec.validate()?,
            RewardSpec::EquityDeltaR { fixed_risk_usd } => {
                if !fixed_risk_usd.is_finite() || fixed_risk_usd <= 0.0 {
                    return Err(EnvError::InvalidSpec(
                        "fixed risk must be finite and positive",
                    ));
                }
            }
            RewardSpec::Dsr(dsr) => dsr.validate()?,
            RewardSpec::Pnl(pnl) => pnl.validate()?,
            RewardSpec::RMultiple(pnl) => pnl.validate()?,
            RewardSpec::Sweep(sweep) => {
                let finite = [
                    sweep.dsr_weight,
                    sweep.sweep_weight,
                    sweep.alpha,
                    sweep.beta,
                    sweep.decay_grace_min,
                    sweep.decay_horizon_min,
                ];
                if finite.iter().any(|value| !value.is_finite())
                    || sweep.decay_grace_min < 0.0
                    || sweep.decay_horizon_min < 0.0
                    || sweep.hold_bars == 0
                {
                    return Err(EnvError::InvalidSpec(
                        "sweep reward parameters must be finite and in range",
                    ));
                }
                match sweep.base {
                    SweepBase::Dsr(dsr) => dsr.validate()?,
                    SweepBase::Pnl(pnl) => pnl.validate()?,
                }
            }
            RewardSpec::Survival => {}
        }
        if let Some(breach) = &self.breach {
            breach.validate(self.execution.starting_cash_cents)?;
        }
        if let Some(day) = &self.day_accounting {
            day.validate()?;
            if day.daily_loss_limit_cents.is_some() && self.breach.is_none() {
                return Err(EnvError::InvalidSpec(
                    "the daily-loss guardrail needs the breach latch",
                ));
            }
        }
        Ok(())
    }

    /// Initial balance in account currency.
    pub fn initial_balance(&self) -> f64 {
        self.execution.starting_cash_cents as f64 / MONEY_UNITS_PER_USD as f64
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

impl PnlSpec {
    fn validate(&self) -> Result<(), EnvError> {
        if !self.soft_loss_frac.is_finite() || self.soft_loss_frac < 0.0 {
            return Err(EnvError::InvalidSpec(
                "PnL soft loss fraction must be finite and >= 0",
            ));
        }
        if !self.soft_band_weight.is_finite() || self.soft_band_weight < 0.0 {
            return Err(EnvError::InvalidSpec(
                "PnL soft band weight must be finite and >= 0",
            ));
        }
        DsrSpec {
            eta: 1.0,
            soft_max_loss_usd: self.soft_max_loss_usd,
            max_loss_usd: self.max_loss_usd,
            soft_trailing_dd: self.soft_trailing_dd,
            trailing_dd_limit: self.trailing_dd_limit,
        }
        .validate()
    }
}

impl DayAccounting {
    fn validate(&self) -> Result<(), EnvError> {
        if let Some(limit) = self.daily_loss_limit_cents {
            if limit <= 0 {
                return Err(EnvError::InvalidSpec(
                    "daily-loss limit must be positive in cents",
                ));
            }
        }
        if let Some(soft) = self.soft_daily_loss_limit_cents {
            if soft < 0 {
                return Err(EnvError::InvalidSpec(
                    "soft daily-loss limit must be >= 0 in cents",
                ));
            }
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
        match (self.drawdown_anchor, self.max_loss_allowance_cents) {
            (DrawdownAnchor::Static, Some(_)) => {
                return Err(EnvError::InvalidSpec("a static floor takes no allowance"));
            }
            (DrawdownAnchor::Static, None) => {}
            (_, Some(allowance)) => {
                if self.max_loss_floor_cents.is_some() {
                    return Err(EnvError::InvalidSpec(
                        "a ratcheting floor takes an allowance, not a static floor",
                    ));
                }
                if allowance < 0 || allowance > starting_cash_cents {
                    return Err(EnvError::InvalidSpec(
                        "max-loss allowance must lie in [0, initial balance]",
                    ));
                }
            }
            (_, None) => {
                return Err(EnvError::InvalidSpec(
                    "a ratcheting floor needs a max-loss allowance",
                ));
            }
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
