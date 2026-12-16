//! Deterministic event-driven execution core (NATIVE-EXECUTION, offline part).
//!
//! The engine consumes market events in clock order and applies pending entries, protective
//! stops and targets, forced exits and terminal liquidation. Its price conventions are those of the
//! Python execution primitives (`trading/execution/`) and of the bar path in
//! `simulation/backtest/protective_events.py`. The differential oracle in
//! `tests/unit/native_execution/` mirrors that sequencing for the fixture tapes. It is not the full
//! event-driven backtester, which `simulation/backtest/event_driven_backtest.py` still is.
//!
//! The engine adds an explicit quote-replay mode and a conservative interval mode for bars whose
//! intrabar order is unknown.
//!
//! Scope and limits:
//! - No broker, network, database or learning dependency. Fills are model outputs, not broker
//!   evidence; reports must not describe them as broker-equivalent.
//! - Accounting, positions and the order state machine come from `qrl-domain` unchanged.
//! - Single instrument, single position, no pyramiding, no reversal through zero.
//! - Margin (`margin_cents_per_tick_per_lot`) is enforced when configured; trade-risk guardrails and daily-loss breach latches live in `qrl-environment`.

pub mod clock;
pub mod config;
pub mod engine;
pub mod ledger;
pub mod market;
pub mod model;
pub mod tape;
pub mod tick_book;

pub use clock::{check_decision_clock, EventClock, EventKey, FeatureAvailability};
pub use config::{ExecutionConfig, ExecutionManifest, ExecutionMode, LotRule, TerminalPolicy};
pub use engine::{EntryRequest, ExecutionEngine, Protection, Target};
pub use ledger::{EntryKind, LedgerEntry, Reason};
pub use market::{BarEvent, MarketEvent, MarketEventSource, QuoteEvent, SliceSource};
pub use model::{ExecutionModel, Quote};
pub use tick_book::{TickBook, TickQuote};

use qrl_domain::DomainError;

/// Version of the execution semantics. Bump it when a fill price, trigger, order of events or
/// ledger meaning changes; the fixture and every run manifest carry it.
pub const EXECUTION_SEMANTICS_VERSION: &str = "native-execution.v1";

/// Failure of an execution operation.
///
/// An error raised before the clock admits an item leaves the engine unchanged. An error raised
/// after admission faults the engine, which then refuses further calls; see [`ExecutionEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecError {
    /// A checked domain operation failed.
    Domain(DomainError),
    /// An item was keyed at or before the last admitted key.
    NonMonotonicClock { last: EventKey, next: EventKey },
    /// A market event or a bar or quote field is malformed.
    InvalidEvent(&'static str),
    /// The configuration cannot describe an executable model.
    InvalidConfig(&'static str),
    /// A submission is malformed or the engine state does not admit it.
    InvalidSubmission(&'static str),
    /// A decision does not follow the availability of the feature row it uses, or the fill does
    /// not follow the decision on the clock.
    FeatureClock(&'static str),
}

impl From<DomainError> for ExecError {
    fn from(error: DomainError) -> Self {
        ExecError::Domain(error)
    }
}

impl std::fmt::Display for ExecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExecError::Domain(error) => write!(f, "domain error: {error}"),
            ExecError::NonMonotonicClock { last, next } => write!(
                f,
                "item {next:?} is not after the last admitted key {last:?}"
            ),
            ExecError::InvalidEvent(reason) => write!(f, "invalid market event: {reason}"),
            ExecError::InvalidConfig(reason) => write!(f, "invalid execution config: {reason}"),
            ExecError::InvalidSubmission(reason) => write!(f, "invalid submission: {reason}"),
            ExecError::FeatureClock(reason) => write!(f, "feature clock violation: {reason}"),
        }
    }
}

impl std::error::Error for ExecError {}

/// Adds two tick or cent quantities, failing instead of wrapping.
pub(crate) fn checked_add(lhs: i64, rhs: i64) -> Result<i64, ExecError> {
    lhs.checked_add(rhs)
        .ok_or(ExecError::Domain(DomainError::Overflow))
}
