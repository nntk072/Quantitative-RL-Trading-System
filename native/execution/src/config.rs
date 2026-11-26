//! Execution configuration. Every value is explicit: nothing is defaulted inside the engine.
//!
//! Units: prices and spreads are integer ticks; cash, fees and PnL are integer cents; quantities
//! are integer lot steps. `cents_per_tick_per_lot` is the tick value of one lot step.

use crate::{ExecError, EXECUTION_SEMANTICS_VERSION};

/// Which market data representation the engine is run on, and how ambiguity is reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Bar data with the Python backtest's fixed convention: the stop is checked before the
    /// targets on every bar. Ambiguous bars are resolved silently by that convention.
    BarReference,
    /// Observed bid/ask quotes. Fills and triggers use the observed executable side.
    QuoteReplay,
    /// Bar data where a bar touching both the stop and a target is ambiguous. The adverse
    /// outcome (the stop) is booked, the ambiguity is flagged, and the alternative
    /// target-first outcome is reported as a bound.
    ConservativeInterval,
}

/// What happens to an open position when the data ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalPolicy {
    /// Close at the final valuation quote with market slippage, as the Python backtest does.
    Liquidate,
    /// Leave the position open and report no terminal fill.
    LeaveOpen,
}

/// Lot constraints in lot steps. An order outside the rule is rejected, never rounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LotRule {
    pub min_lots: i64,
    pub max_lots: i64,
    pub step_lots: i64,
}

impl LotRule {
    /// Whether `lots` lies in `[min, max]` and is a whole number of steps.
    pub const fn admits(&self, lots: i64) -> bool {
        lots >= self.min_lots && lots <= self.max_lots && lots % self.step_lots == 0
    }
}

/// Full execution configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionConfig {
    pub mode: ExecutionMode,
    /// Tick value of one lot step, in cents.
    pub cents_per_tick_per_lot: i64,
    /// Commission per lot step, charged on every fill, in cents.
    pub commission_cents_per_lot: i64,
    pub lot_rule: LotRule,
    /// Spread used for a bar that records none.
    pub default_spread_ticks: i64,
    /// Adverse slippage applied to protective (stop and target) fills, in ticks.
    pub protective_slippage_ticks: i64,
    /// Adverse slippage applied to forced and terminal market exits, in ticks.
    pub market_slippage_ticks: i64,
    /// Optional cap on the lot steps an entry fills per event. `None` fills in full.
    pub liquidity_cap_lots: Option<i64>,
    pub terminal: TerminalPolicy,
    pub starting_cash_cents: i64,
}

impl ExecutionConfig {
    /// Refuses a configuration that cannot describe an executable model.
    pub fn validate(&self) -> Result<(), ExecError> {
        if self.cents_per_tick_per_lot <= 0 {
            return Err(ExecError::InvalidConfig(
                "tick value must be a positive number of cents",
            ));
        }
        if self.commission_cents_per_lot < 0 {
            return Err(ExecError::InvalidConfig("commission must not be negative"));
        }
        if self.lot_rule.step_lots < 1 || self.lot_rule.min_lots < 1 {
            return Err(ExecError::InvalidConfig(
                "lot steps and minimum lots must be positive",
            ));
        }
        if self.lot_rule.max_lots < self.lot_rule.min_lots {
            return Err(ExecError::InvalidConfig("maximum lots below minimum lots"));
        }
        if self.default_spread_ticks < 0
            || self.protective_slippage_ticks < 0
            || self.market_slippage_ticks < 0
        {
            return Err(ExecError::InvalidConfig(
                "spread and slippage must not be negative",
            ));
        }
        if matches!(self.liquidity_cap_lots, Some(cap) if cap < 1) {
            return Err(ExecError::InvalidConfig(
                "liquidity cap must be at least one lot step",
            ));
        }
        if self.starting_cash_cents < 0 {
            return Err(ExecError::InvalidConfig(
                "starting cash must not be negative",
            ));
        }
        Ok(())
    }
}

/// The execution assumptions of one run, in the form a run manifest records them.
///
/// Every field names a convention, not an estimate: the manifest says how a fill or a mark was
/// derived, so a report can state which assumptions it depends on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionManifest {
    pub semantics_version: &'static str,
    pub mode: &'static str,
    /// Where the spread of a fill comes from: the bar's recorded spread, else the default.
    pub spread_source: &'static str,
    pub default_spread_ticks: i64,
    /// Order of protective checks on an open position within one event.
    pub stop_priority: &'static str,
    /// What happens when one event touches both a stop and a target.
    pub ambiguity: &'static str,
    /// How a market entry is priced.
    pub entry_fill: &'static str,
    pub protective_slippage_ticks: i64,
    pub market_slippage_ticks: i64,
    pub commission_cents_per_lot: i64,
    /// Latency is not modelled: a decision executes at the next event, with no delay.
    pub latency: &'static str,
    pub mark_convention: &'static str,
    pub expiry: &'static str,
    pub terminal: &'static str,
    pub liquidity_cap_lots: Option<i64>,
}

impl ExecutionConfig {
    /// The manifest of this configuration.
    pub fn manifest(&self) -> ExecutionManifest {
        let (spread_source, ambiguity) = match self.mode {
            ExecutionMode::BarReference => {
                ("bar_recorded_else_default", "fixed_stop_first_without_flag")
            }
            ExecutionMode::ConservativeInterval => (
                "bar_recorded_else_default",
                "stop_booked_flagged_with_target_first_bound",
            ),
            ExecutionMode::QuoteReplay => ("observed_quote", "not_applicable_point_quotes"),
        };
        ExecutionManifest {
            semantics_version: EXECUTION_SEMANTICS_VERSION,
            mode: match self.mode {
                ExecutionMode::BarReference => "bar_reference",
                ExecutionMode::QuoteReplay => "quote_replay",
                ExecutionMode::ConservativeInterval => "conservative_interval",
            },
            spread_source,
            default_spread_ticks: self.default_spread_ticks,
            stop_priority: "stop_before_targets_no_targets_after_stop",
            ambiguity,
            entry_fill: "executable_side_of_open_quote_no_slippage",
            protective_slippage_ticks: self.protective_slippage_ticks,
            market_slippage_ticks: self.market_slippage_ticks,
            commission_cents_per_lot: self.commission_cents_per_lot,
            latency: "none_modelled_next_event",
            mark_convention: "long_at_bid_short_at_ask_of_close_quote",
            expiry: "cancel_when_event_time_is_after_expiry",
            terminal: match self.terminal {
                TerminalPolicy::Liquidate => "liquidate_at_last_close_quote_with_market_slippage",
                TerminalPolicy::LeaveOpen => "leave_open_no_terminal_fill",
            },
            liquidity_cap_lots: self.liquidity_cap_lots,
        }
    }
}
