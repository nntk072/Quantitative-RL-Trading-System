//! The trading environment: reset, step, snapshot, restore and close.

use std::sync::Arc;

use qrl_execution::{
    EntryKind, EntryRequest, EventKey, ExecutionEngine, LedgerEntry, MarketEvent, Protection,
    Target,
};

use crate::action::Action;
use crate::dataset::Dataset;
use crate::observation::{account_vector, sequence_window, AccountInputs, Observation};
use crate::reward::{breach_reward, transition_reward, Parts, RewardInputs, RewardState};
use crate::spec::EnvSpec;
use crate::{fold, EnvError, ENVIRONMENT_SEMANTICS_VERSION, FNV_OFFSET};

/// Evidence policy of the diagnostics a transition returns. The ledger itself is always retained
/// inside the environment: a ledger or breach event is never dropped by a diagnostics level.
///
/// - `Full`: reward components and the ledger entries of the transition.
/// - `Standard`: reward components only.
/// - `Benchmark`: no per-transition diagnostics. Throughput measured at this level is an engineering
///   measurement and cannot be cited as scientific evidence or compared with `Full` as a speed
///   claim on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Diagnostics {
    Full,
    Standard,
    Benchmark,
}

impl Diagnostics {
    /// Stable name of the level, as the Python binding spells it.
    pub fn name(self) -> &'static str {
        match self {
            Diagnostics::Full => "full",
            Diagnostics::Standard => "standard",
            Diagnostics::Benchmark => "benchmark",
        }
    }

    /// Parses a stable level name.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "full" => Some(Diagnostics::Full),
            "standard" => Some(Diagnostics::Standard),
            "benchmark" => Some(Diagnostics::Benchmark),
            _ => None,
        }
    }
}

/// Which guardrail latched the breach of a transition, in the order the Python guardrails check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreachReason {
    /// `peak - equity >= fraction * initial`.
    TrailingDd,
    /// `equity < static floor`.
    MaxDrawdown,
    /// Equity at or below zero with the breach latch enabled.
    EquityNonPositive,
}

impl BreachReason {
    /// Stable name of the reason.
    pub fn name(self) -> &'static str {
        match self {
            BreachReason::TrailingDd => "trailing_dd",
            BreachReason::MaxDrawdown => "max_drawdown",
            BreachReason::EquityNonPositive => "equity_non_positive",
        }
    }

    fn code(self) -> u64 {
        match self {
            BreachReason::TrailingDd => 1,
            BreachReason::MaxDrawdown => 2,
            BreachReason::EquityNonPositive => 3,
        }
    }
}

/// Result of one transition.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    /// Observation at the decision bar reached by the transition.
    pub observation: Observation,
    pub reward: f64,
    /// True when the breach latch fired on this transition. The episode then refuses steps.
    pub terminated: bool,
    /// True when the transition reached the last bar.
    pub truncated: bool,
    /// Equity mark after the transition (after any forced close), in cents.
    pub equity_cents: i64,
    pub decision_index: usize,
    /// The guardrail that latched the breach, when `terminated` is set.
    pub breach: Option<BreachReason>,
    /// Named reward components; empty at `Diagnostics::Benchmark`.
    pub reward_parts: Parts,
    /// Ledger entries added by this transition, in clock order; filled at `Diagnostics::Full` only.
    pub ledger_delta: Vec<LedgerEntry>,
}

/// A replay recipe: the spec, dataset and seed identities, the action tape and the digest of the
/// trajectory it produced. Restoring replays the tape and checks the digest.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    pub semantics_version: &'static str,
    pub spec_digest: u64,
    pub dataset_digest: u64,
    pub seed: u64,
    pub actions: Vec<Action>,
    pub decision_index: usize,
    pub trajectory_digest: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Unstarted,
    Ready,
    Truncated,
    Terminated,
    Closed,
}

/// One episode over an immutable dataset.
#[derive(Debug)]
pub struct TradingEnvironment {
    spec: EnvSpec,
    dataset: Arc<Dataset>,
    spec_digest: u64,
    dataset_digest: u64,
    seed: u64,
    phase: Phase,
    engine: ExecutionEngine,
    current: usize,
    actions: Vec<Action>,
    peak_cents: i64,
    fees_cents: i64,
    equity_cents: i64,
    ledger_cursor: usize,
    pending_stop: Option<i64>,
    active_stop: Option<i64>,
    trajectory: u64,
    reward_state: RewardState,
    breach: Option<BreachReason>,
    diagnostics: Diagnostics,
}

impl TradingEnvironment {
    /// Validates the spec against the dataset. The environment must be reset before stepping.
    pub fn new(spec: EnvSpec, dataset: Arc<Dataset>) -> Result<Self, EnvError> {
        spec.validate()?;
        if dataset.width() != spec.feature_width {
            return Err(EnvError::InvalidSpec(
                "feature width does not match the dataset",
            ));
        }
        let engine = ExecutionEngine::new(spec.execution)?;
        Ok(Self {
            spec,
            spec_digest: spec.digest(),
            dataset_digest: dataset.digest(),
            dataset,
            seed: 0,
            phase: Phase::Unstarted,
            engine,
            current: 0,
            actions: Vec::new(),
            peak_cents: spec.execution.starting_cash_cents,
            fees_cents: 0,
            equity_cents: spec.execution.starting_cash_cents,
            ledger_cursor: 0,
            pending_stop: None,
            active_stop: None,
            trajectory: FNV_OFFSET,
            reward_state: RewardState::default(),
            breach: None,
            diagnostics: Diagnostics::Full,
        })
    }

    /// Sets the diagnostics level of the following transitions. The trajectory, the ledger and the
    /// snapshot do not depend on it.
    pub fn set_diagnostics(&mut self, level: Diagnostics) {
        self.diagnostics = level;
    }

    /// The diagnostics level in force.
    pub fn diagnostics(&self) -> Diagnostics {
        self.diagnostics
    }

    /// Starts an episode at bar 0 with the given episode seed. Discards any previous episode.
    pub fn reset(&mut self, seed: u64) -> Result<Observation, EnvError> {
        if self.phase == Phase::Closed {
            return Err(EnvError::NotReady("environment is closed"));
        }
        self.engine = ExecutionEngine::new(self.spec.execution)?;
        self.seed = seed;
        self.phase = Phase::Ready;
        self.current = 0;
        self.actions.clear();
        let initial = self.spec.execution.starting_cash_cents;
        self.peak_cents = initial;
        self.fees_cents = 0;
        self.equity_cents = initial;
        self.ledger_cursor = 0;
        self.pending_stop = None;
        self.active_stop = None;
        self.trajectory = FNV_OFFSET;
        self.reward_state = RewardState::default();
        self.breach = None;
        self.observation()
    }

    /// Applies one decision on the current bar and advances to the next bar.
    ///
    /// A refused call (not ready, truncated or terminated, malformed action, open position for an
    /// entry) leaves the environment unchanged. A failure after the engine admitted the next bar
    /// closes it.
    pub fn step(&mut self, action: Action) -> Result<Transition, EnvError> {
        match self.phase {
            Phase::Unstarted => return Err(EnvError::NotReady("reset has not been called")),
            Phase::Closed => return Err(EnvError::NotReady("environment is closed")),
            Phase::Truncated => return Err(EnvError::Truncated),
            Phase::Terminated => return Err(EnvError::Terminated),
            Phase::Ready => {}
        }
        action.validate()?;
        if matches!(action, Action::Enter { .. }) && self.engine.account().position().lots() != 0 {
            return Err(EnvError::InvalidAction("a position is already open"));
        }
        match self.apply(action) {
            Ok(transition) => Ok(transition),
            Err(error) => {
                self.phase = Phase::Closed;
                Err(error)
            }
        }
    }

    fn apply(&mut self, action: Action) -> Result<Transition, EnvError> {
        let before = self.equity_cents;
        let current = self.current;
        let next = current + 1;
        let ledger_start = self.engine.ledger().len();
        if let Action::Enter {
            side,
            lots,
            stop_ticks,
            target_ticks,
        } = action
        {
            let decision_bar = *self.dataset.bar(current);
            let seq = decision_bar
                .key
                .seq
                .checked_add(1)
                .ok_or(EnvError::InvalidDataset("event sequence overflow"))?;
            let request = EntryRequest {
                key: EventKey {
                    time_ns: decision_bar.key.time_ns,
                    seq,
                },
                side,
                lots,
                expires_at_ns: None,
                protection: Protection {
                    stop_ticks: Some(stop_ticks),
                    targets: vec![Target {
                        ticks: target_ticks,
                        lots,
                    }],
                    forced_exit_at_ns: None,
                },
            };
            self.engine.submit(request)?;
            self.pending_stop = Some(stop_ticks);
        }

        self.engine
            .process(MarketEvent::Bar(*self.dataset.bar(next)))?;
        let last = next + 1 == self.dataset.len();
        if last {
            self.engine.finish()?;
        }
        self.absorb_ledger()?;

        if self.spec.breach.is_none() && self.equity_cents <= 0 {
            return Err(EnvError::BreachNotModelled);
        }
        // The breach is judged on the mark of the bar. A breach closes the position through the
        // engine's terminal policy, as the Python guardrail force-closes it, and the transition
        // then pays the breach penalty.
        let breached = self.breach_reason();
        if breached.is_some() {
            if !self.engine.is_finished() {
                self.engine.finish()?;
            }
            self.absorb_ledger()?;
        }

        let flat = self.engine.account().position().lots() == 0;
        let stop = self.pending_stop.take();
        self.active_stop = if flat {
            None
        } else {
            stop.or(self.active_stop)
        };
        self.actions.push(action);
        self.current = next;
        self.breach = breached.or(self.breach);

        let after = self.equity_cents;
        let (reward, reward_parts) = match breached {
            Some(_) => {
                let penalty = self.spec.breach.map_or(0.0, |breach| breach.breach_penalty);
                breach_reward(penalty)
            }
            None => {
                let inputs = self.reward_inputs(before, after);
                transition_reward(&self.spec.reward, &mut self.reward_state, &inputs)
            }
        };
        self.phase = if breached.is_some() {
            Phase::Terminated
        } else if last {
            Phase::Truncated
        } else {
            Phase::Ready
        };

        let mut digest = fold(self.trajectory, action.digest());
        digest = fold(digest, next as u64);
        digest = fold(digest, after as u64);
        digest = fold(digest, reward.to_bits());
        digest = fold(digest, u64::from(last));
        digest = fold(digest, breached.map_or(0, BreachReason::code));
        self.trajectory = digest;

        let ledger_delta = if self.diagnostics == Diagnostics::Full {
            self.engine.ledger()[ledger_start..].to_vec()
        } else {
            Vec::new()
        };
        let reward_parts = if self.diagnostics == Diagnostics::Benchmark {
            Vec::new()
        } else {
            reward_parts
        };

        Ok(Transition {
            observation: self.observation()?,
            reward,
            terminated: breached.is_some(),
            truncated: last,
            equity_cents: after,
            decision_index: next,
            breach: breached,
            reward_parts,
            ledger_delta,
        })
    }

    /// Reward inputs of a transition that did not breach, in account currency and fractions.
    fn reward_inputs(&self, before_cents: i64, after_cents: i64) -> RewardInputs {
        let initial = self.spec.initial_balance();
        let equity = after_cents as f64 / 100.0;
        let peak = self.peak_cents as f64 / 100.0;
        RewardInputs {
            step_pnl: (after_cents - before_cents) as f64 / 100.0,
            before: before_cents as f64 / 100.0,
            after: equity,
            initial,
            loss_from_initial: (initial - equity).max(0.0),
            trailing_dd: if peak <= 0.0 {
                0.0
            } else {
                ((peak - equity) / peak).max(0.0)
            },
        }
    }

    /// The first guardrail the current mark breaches, when the breach latch is enabled.
    fn breach_reason(&self) -> Option<BreachReason> {
        let breach = self.spec.breach?;
        let equity = self.equity_cents;
        if breach.trailing_dd_fraction > 0.0 {
            let drawdown = (self.peak_cents - equity) as f64;
            let cap = breach.trailing_dd_fraction * self.spec.execution.starting_cash_cents as f64;
            if drawdown >= cap {
                return Some(BreachReason::TrailingDd);
            }
        }
        if let Some(floor) = breach.max_loss_floor_cents {
            if equity < floor {
                return Some(BreachReason::MaxDrawdown);
            }
        }
        if equity <= 0 {
            return Some(BreachReason::EquityNonPositive);
        }
        None
    }

    /// Folds ledger entries added since the last call into fees, equity and peak. Equity is the
    /// latest mark; the ledger's mark entries are the only source of equity.
    fn absorb_ledger(&mut self) -> Result<(), EnvError> {
        let length = self.engine.ledger().len();
        for index in self.ledger_cursor..length {
            let entry: LedgerEntry = self.engine.ledger()[index];
            self.fees_cents = self
                .fees_cents
                .checked_add(entry.fee_cents)
                .ok_or(EnvError::InvalidDataset("fee overflow"))?;
            if entry.kind == EntryKind::Mark {
                if let Some(equity) = entry.equity_cents {
                    self.equity_cents = equity;
                    self.peak_cents = self.peak_cents.max(equity);
                }
            }
        }
        self.ledger_cursor = length;
        Ok(())
    }

    /// Balance in cents: initial cash plus gross realized PnL minus fees. Equals the domain
    /// identity `equity = balance + unrealized` at every mark.
    pub fn balance_cents(&self) -> i64 {
        self.spec.execution.starting_cash_cents
            + self.engine.account().position().realized_pnl_cents()
            - self.fees_cents
    }

    fn observation(&self) -> Result<Observation, EnvError> {
        let (seq, seq_mask) = sequence_window(
            &self.dataset,
            self.current,
            self.spec.obs_window,
            self.spec.feature_validity_channels,
        );
        let position = self.engine.account().position();
        let inputs = AccountInputs {
            equity_cents: self.equity_cents,
            initial_cents: self.spec.execution.starting_cash_cents,
            position_lots: position.lots(),
            open_pnl_cents: if position.lots() == 0 {
                0
            } else {
                self.equity_cents - self.balance_cents()
            },
            entry_ticks: position.average_entry_ticks(),
            stop_ticks: self.active_stop,
            peak_cents: self.peak_cents,
            close_ticks: self.dataset.bar(self.current).close,
            tick_size_price: self.spec.tick_size_price,
        };
        Ok(Observation {
            decision_index: self.current,
            seq,
            seq_mask,
            account: account_vector(&inputs)?,
        })
    }

    /// Captures a replay recipe of the episode so far.
    pub fn snapshot(&self) -> Result<Snapshot, EnvError> {
        match self.phase {
            Phase::Unstarted | Phase::Closed => Err(EnvError::NotReady("nothing to snapshot")),
            Phase::Ready | Phase::Truncated | Phase::Terminated => Ok(Snapshot {
                semantics_version: ENVIRONMENT_SEMANTICS_VERSION,
                spec_digest: self.spec_digest,
                dataset_digest: self.dataset_digest,
                seed: self.seed,
                actions: self.actions.clone(),
                decision_index: self.current,
                trajectory_digest: self.trajectory,
            }),
        }
    }

    /// Rebuilds an episode from a snapshot by replaying its actions. Fails if the spec, dataset,
    /// semantics version or replayed trajectory differs from the snapshot.
    pub fn restore(
        spec: EnvSpec,
        dataset: Arc<Dataset>,
        snapshot: &Snapshot,
    ) -> Result<Self, EnvError> {
        if snapshot.semantics_version != ENVIRONMENT_SEMANTICS_VERSION {
            return Err(EnvError::SnapshotMismatch("semantics version differs"));
        }
        if snapshot.spec_digest != spec.digest() {
            return Err(EnvError::SnapshotMismatch("spec digest differs"));
        }
        if snapshot.dataset_digest != dataset.digest() {
            return Err(EnvError::SnapshotMismatch("dataset digest differs"));
        }
        let mut env = Self::new(spec, dataset)?;
        env.reset(snapshot.seed)?;
        for action in &snapshot.actions {
            env.step(*action)
                .map_err(|_| EnvError::SnapshotMismatch("replay refused an action"))?;
        }
        if env.current != snapshot.decision_index || env.trajectory != snapshot.trajectory_digest {
            return Err(EnvError::SnapshotMismatch("replayed trajectory differs"));
        }
        Ok(env)
    }

    /// Ends the environment. Further calls other than `snapshot` are refused.
    pub fn close(&mut self) {
        self.phase = Phase::Closed;
    }

    /// Whether the environment is closed, explicitly or by a failed transition.
    pub fn is_closed(&self) -> bool {
        self.phase == Phase::Closed
    }

    /// Whether the breach latch has terminated the episode.
    pub fn is_terminated(&self) -> bool {
        self.phase == Phase::Terminated
    }

    /// The guardrail that latched the breach of the current episode, if any.
    pub fn breach(&self) -> Option<BreachReason> {
        self.breach
    }

    /// The execution ledger of the episode in clock order.
    pub fn ledger(&self) -> &[LedgerEntry] {
        self.engine.ledger()
    }

    /// Actions applied so far in this episode.
    pub fn actions(&self) -> &[Action] {
        &self.actions
    }

    /// Current decision index.
    pub fn decision_index(&self) -> usize {
        self.current
    }

    /// Current equity mark in cents.
    pub fn equity_cents(&self) -> i64 {
        self.equity_cents
    }

    /// Signed lot steps of the open position; zero when flat.
    pub fn position_lots(&self) -> i64 {
        self.engine.account().position().lots()
    }

    /// The spec the environment was built with.
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }
}
