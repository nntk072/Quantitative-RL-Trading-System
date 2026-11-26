//! The trading environment: reset, step, snapshot, restore and close.

use std::sync::Arc;

use qrl_execution::{
    EntryKind, EntryRequest, EventKey, ExecutionEngine, LedgerEntry, MarketEvent, Protection,
    Target,
};

use crate::action::Action;
use crate::dataset::Dataset;
use crate::observation::{account_vector, sequence_window, AccountInputs, Observation};
use crate::spec::{EnvSpec, RewardSpec};
use crate::{fold, EnvError, ENVIRONMENT_SEMANTICS_VERSION, FNV_OFFSET};

/// Result of one transition.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    /// Observation at the decision bar reached by the transition.
    pub observation: Observation,
    pub reward: f64,
    /// Always false in this version; see the crate documentation.
    pub terminated: bool,
    /// True when the transition reached the last bar.
    pub truncated: bool,
    /// Equity mark after the transition, in cents.
    pub equity_cents: i64,
    pub decision_index: usize,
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
        })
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
        self.observation()
    }

    /// Applies one decision on the current bar and advances to the next bar.
    ///
    /// A refused call (not ready, truncated, malformed action, open position for an entry) leaves
    /// the environment unchanged. A failure after the engine admitted the next bar closes it.
    pub fn step(&mut self, action: Action) -> Result<Transition, EnvError> {
        match self.phase {
            Phase::Unstarted => return Err(EnvError::NotReady("reset has not been called")),
            Phase::Closed => return Err(EnvError::NotReady("environment is closed")),
            Phase::Truncated => return Err(EnvError::Truncated),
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

        let flat = self.engine.account().position().lots() == 0;
        let stop = self.pending_stop.take();
        self.active_stop = if flat {
            None
        } else {
            stop.or(self.active_stop)
        };
        self.actions.push(action);
        self.current = next;

        if self.equity_cents <= 0 {
            return Err(EnvError::BreachNotModelled);
        }
        let after = self.equity_cents;
        let reward = reward(self.spec.reward, before, after);
        self.phase = if last { Phase::Truncated } else { Phase::Ready };

        let mut digest = fold(self.trajectory, action.digest());
        digest = fold(digest, next as u64);
        digest = fold(digest, after as u64);
        digest = fold(digest, reward.to_bits());
        digest = fold(digest, u64::from(last));
        self.trajectory = digest;

        Ok(Transition {
            observation: self.observation()?,
            reward,
            terminated: false,
            truncated: last,
            equity_cents: after,
            decision_index: next,
        })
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
        let (seq, seq_mask) = sequence_window(&self.dataset, self.current, self.spec.obs_window);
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
            Phase::Ready | Phase::Truncated => Ok(Snapshot {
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

    /// The spec the environment was built with.
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }
}

fn reward(spec: RewardSpec, before_cents: i64, after_cents: i64) -> f64 {
    match spec {
        RewardSpec::EquityLogGrowth { scale } => {
            let before = before_cents as f64 / 100.0;
            let after = after_cents as f64 / 100.0;
            scale * (after.ln() - before.ln())
        }
        RewardSpec::EquityDeltaR { fixed_risk_usd } => {
            let step_pnl = (after_cents - before_cents) as f64 / 100.0;
            step_pnl / fixed_risk_usd
        }
    }
}
