//! Deterministic single-instrument trading environment kernel (NATIVE-ENVIRONMENT, offline part).
//!
//! One decision per bar: [`TradingEnvironment::step`] receives an explicit [`Action`] decided on
//! bar `t` (features and close of `t` are known) and applies it at the open of bar `t + 1`. The
//! execution engine then processes bar `t + 1` in its fixed order (expiry, pending fill, protective
//! levels, forced exit, mark). The observation and reward of the transition are taken after that
//! mark. A position opened by the action therefore never sees price movement before its fill.
//!
//! Semantics, version [`ENVIRONMENT_SEMANTICS_VERSION`]:
//! - Units follow `qrl-execution`: prices and spreads in integer ticks, cash, fees and PnL in
//!   integer cents, quantities in lot steps. The price of one tick is declared by the spec.
//! - Equity is the execution engine's mark at the close of the current bar. Balance is the initial
//!   cash plus realized gross PnL minus fees over the ledger; open PnL is equity minus balance.
//! - `truncated` is set when the transition reaches the last bar. Decisions are taken only on bars
//!   `0 .. n - 1`, so the last bar is never a decision bar. The end-of-data behavior is the
//!   engine's terminal policy. With `EnvSpec::breach` configured, a breach sets `terminated` and
//!   closes the environment; without it, equity at or below zero is refused as an error.
//! - The sequence window contains the feature rows strictly before the current bar, clipped to the
//!   current session when session identifiers are supplied, and left-padded with a mask. This is
//!   the window of the Python `TradingEnv._get_observation`.
//!
//! Optional, opt-in behaviour (the default spec keeps the fail-closed behaviour of version one):
//! - `EnvSpec::feature_validity_channels` sanitises non-finite feature values to zero and appends
//!   one validity indicator per channel, as `prepare_observation_feature_channels` does.
//! - `RewardSpec::Dsr` is the differential Sharpe reward of `DSRReward`, without its daily-loss band.
//! - `EnvSpec::breach` is the breach latch: trailing drawdown, the maximum-loss floor (static, or
//!   ratcheted from the running high or the completed-day high), the daily loss when
//!   `EnvSpec::day_accounting` sets a limit, and non-positive equity. A breach force-closes the
//!   position through the terminal policy, pays the breach penalty and sets `terminated`. Survival
//!   mode is not modelled.
//! - `EnvSpec::day_accounting` and the dataset's day identifiers give the day-boundary account
//!   state: the daily-loss anchor and the DSR daily soft band. The identifier rule is the caller's.
//! - [`Diagnostics`] sets the per-transition evidence level; the ledger is always retained.
//!
//! Scope and limits (see the ledger entry for the open items): `intent` decodes the Discrete(20)
//! categorical action, builds structural stop and target levels, and sizes lots (with the modeled
//! execution reserve and the per-trade guardrail ceilings) as pure functions. The step does not call
//! them: the step still takes explicit lots and levels, because the unit model (fractional lots and
//! prices against integer lot steps and ticks) is an owner decision. No entry state machine or
//! entry-state one-hot (the kernel receives no entry evidence), no survival mode, no end-of-day
//! peak-to-drawdown lock, no multi-position or reversal. Snapshots are replay recipes: a snapshot is
//! restored by replaying its actions and checking the trajectory digest.

pub mod action;
pub mod baseline_evidence;
pub mod batch;
pub mod dataset;
pub mod distribution;
pub mod entry_gate;
pub mod env;
mod env_observation;
mod env_risk;
pub mod exits;
pub mod intent;
pub mod observation;
pub mod po3_direction;
pub mod reward;
pub mod rng;
pub mod sizing;
pub mod spec;
pub mod structure_reads;
pub mod trade_setup;

pub use action::Action;
pub use batch::{BatchEnvironment, StepOutcome};
pub use dataset::Dataset;
pub use env::{BreachReason, Diagnostics, Snapshot, TradingEnvironment, Transition};
pub use intent::{
    approved_risk_budget_usd, compute_lots, compute_sl_tp_from_structure, decode_discrete20,
    entry_lots, lots_with_execution_reserve, modeled_execution_reserve_usd, resolve_tp_target,
    DiscreteDecision, EntrySizing, IntentError, ReserveSizing, RiskPerTradeLimit, SizingInput,
    StructureLevels, TargetMode,
};
pub use observation::{Observation, ACCOUNT_V2_WIDTH, ACCOUNT_WIDTH};
pub use reward::Parts;
pub use rng::Stream;
pub use spec::{
    AccountV2Spec, BreachSpec, DailyBasis, DayAccounting, DrawdownAnchor, DsrSpec, EnvSpec,
    EquityLogGrowthDrawdownSpec, PayoutSpec, PnlSpec, RewardSpec, SweepBase, SweepComposite,
    MAX_FEATURE_WIDTH, MAX_OBS_WINDOW,
};

use qrl_execution::ExecError;

/// Version of the environment semantics. Bump it when an observation coordinate, reward formula,
/// clock order or snapshot meaning changes; the fixture and every snapshot carry it.
pub const ENVIRONMENT_SEMANTICS_VERSION: &str = "native-environment.v1";

/// Failure of an environment operation.
///
/// A refused call leaves the environment unchanged. A failure after the execution engine admitted
/// an event closes the environment, which then refuses further calls.
#[derive(Debug, Clone, PartialEq)]
pub enum EnvError {
    /// The execution engine refused an operation.
    Exec(ExecError),
    /// The environment specification is invalid.
    InvalidSpec(&'static str),
    /// The dataset is malformed.
    InvalidDataset(&'static str),
    /// The action is malformed or does not apply in the current state.
    InvalidAction(&'static str),
    /// The environment is not reset, or was closed or failed.
    NotReady(&'static str),
    /// Tick execution is on but no executable tick exists in the window (the Python `TickExecutionUnavailable`).
    TickUnavailable(&'static str),
    /// The episode has reached its last bar; reset before stepping again.
    Truncated,
    /// Equity at or below zero without the breach latch: the breach path is not modelled.
    BreachNotModelled,
    /// The breach latch terminated the episode; reset before stepping again.
    Terminated,
    /// A snapshot does not match the spec, the dataset or its own replay.
    SnapshotMismatch(&'static str),
    /// A batch call is malformed: lengths disagree, an index is out of range or repeated, an
    /// action value is not finite or not an exact integer, an intent code is out of range, or a
    /// batch size or thread count is out of bounds. Nothing in the batch changed.
    InvalidBatch(&'static str),
    /// A worker panicked while running the named operation on this environment. The panic was
    /// caught: the batch row is failed (and closed when it was stepping or resetting), and the
    /// other rows of the batch are unaffected.
    WorkerPanicked(&'static str),
}

impl From<ExecError> for EnvError {
    fn from(error: ExecError) -> Self {
        EnvError::Exec(error)
    }
}

impl std::fmt::Display for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EnvError::Exec(error) => write!(f, "execution error: {error}"),
            EnvError::InvalidSpec(reason) => write!(f, "invalid environment spec: {reason}"),
            EnvError::InvalidDataset(reason) => write!(f, "invalid dataset: {reason}"),
            EnvError::InvalidAction(reason) => write!(f, "invalid action: {reason}"),
            EnvError::NotReady(reason) => write!(f, "environment not ready: {reason}"),
            EnvError::TickUnavailable(reason) => write!(f, "tick execution unavailable: {reason}"),
            EnvError::Truncated => write!(f, "episode truncated at the last bar; reset first"),
            EnvError::BreachNotModelled => {
                write!(
                    f,
                    "equity at or below zero; the breach path is not modelled"
                )
            }
            EnvError::Terminated => write!(f, "episode terminated by a breach; reset first"),
            EnvError::SnapshotMismatch(reason) => write!(f, "snapshot mismatch: {reason}"),
            EnvError::InvalidBatch(reason) => write!(f, "invalid batch: {reason}"),
            EnvError::WorkerPanicked(operation) => {
                write!(f, "worker panicked during {operation}")
            }
        }
    }
}

impl std::error::Error for EnvError {}

/// The FNV-1a offset basis, the starting value of [`fold`].
pub(crate) const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Folds one 64-bit word into a running FNV-1a digest. Used for replay and identity digests, not
/// for security.
pub(crate) fn fold(hash: u64, word: u64) -> u64 {
    let mut hash = hash;
    for byte in word.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
