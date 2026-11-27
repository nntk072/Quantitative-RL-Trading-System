//! Batched environments (BATCHED-ENVIRONMENT, offline core).
//!
//! A batch owns `count` independent [`TradingEnvironment`]s over one shared, immutable
//! [`Dataset`] and one [`EnvSpec`]. Row `i` of every input and output is environment `i`, the
//! stable identifier. Each environment keeps its own state, seed, ledger and snapshot; no
//! environment reads another environment's state. A row's results therefore do not depend on the
//! batch size, on the other rows or on the thread that computed them.
//!
//! Validation happens before any environment changes. A malformed batch (lengths that disagree, an
//! index out of range or repeated, a non-finite value, an intent code out of range, a snapshot that
//! does not replay) is refused as a whole and leaves every environment unchanged. A row-level
//! refusal or failure is reported per row with the single-environment meaning: a refused row is
//! unchanged, and a failed row is closed.
//!
//! Actions are rows of [`ACTION_WIDTH`] values, `[intent, lots, stop_ticks, target_ticks]`. Intent
//! `0` is hold, and its other three values must be zero. Intent `1` is a buy entry and `2` a sell
//! entry. Integer fields must be exact integers with magnitude at most 2^53.
//!
//! Threads: stepping and resetting run on a Rayon pool owned by the batch, with an explicit thread
//! count between 1 and [`MAX_THREADS`]. Each row writes only its own output slot, so the results do
//! not depend on the thread count or on scheduling. The GIL is not involved here; the caller
//! decides whether to release it.
//!
//! Event delivery: [`BatchEnvironment::drain_events`] returns every ledger entry not yet drained, in
//! a fixed order: entries archived by earlier resets and restores in call order, then the pending
//! entries of each environment in row order. Reset and restore never discard an undrained entry.

use std::sync::Arc;

use qrl_domain::Side;
use qrl_execution::LedgerEntry;
use rayon::prelude::*;
use rayon::ThreadPool;

use crate::action::Action;
use crate::dataset::Dataset;
use crate::env::{Diagnostics, Snapshot, TradingEnvironment, Transition};
use crate::observation::Observation;
use crate::spec::EnvSpec;
use crate::EnvError;

/// Largest number of environments in one batch.
pub const MAX_BATCH_ENVIRONMENTS: usize = 65_536;
/// Largest explicit thread count of a batch pool.
pub const MAX_THREADS: usize = 64;
/// Values per action row: intent, lots, stop ticks, target ticks.
pub const ACTION_WIDTH: usize = 4;

/// Largest magnitude for which every integer is exactly representable as `f64`.
const EXACT_INTEGER_LIMIT: f64 = 9_007_199_254_740_992.0;

/// Outcome of one row of a batch step.
#[derive(Debug, Clone, PartialEq)]
pub enum StepOutcome {
    /// The row was not selected by the active mask; its environment is unchanged.
    Idle,
    /// The action was applied and the transition is returned.
    Stepped(Transition),
    /// The action was refused, for example on a truncated or closed environment. The environment
    /// is unchanged.
    Refused(EnvError),
    /// The environment failed while applying the action and is now closed.
    Failed(EnvError),
}

/// Stable status codes of a row, as seen by the Python binding.
pub const STATUS_IDLE: u8 = 0;
pub const STATUS_STEPPED: u8 = 1;
pub const STATUS_REFUSED: u8 = 2;
pub const STATUS_FAILED: u8 = 3;

impl StepOutcome {
    /// The stable status code of the outcome.
    pub fn status_code(&self) -> u8 {
        match self {
            StepOutcome::Idle => STATUS_IDLE,
            StepOutcome::Stepped(_) => STATUS_STEPPED,
            StepOutcome::Refused(_) => STATUS_REFUSED,
            StepOutcome::Failed(_) => STATUS_FAILED,
        }
    }
}

/// Stable reason codes of an [`EnvError`]: 0 none, 1 not ready or closed, 2 truncated, 3 invalid
/// action, 4 breach not modelled, 5 execution error, 6 any other error, 7 terminated by a breach.
pub fn reason_code(error: &EnvError) -> u8 {
    match error {
        EnvError::NotReady(_) => 1,
        EnvError::Truncated => 2,
        EnvError::InvalidAction(_) => 3,
        EnvError::BreachNotModelled => 4,
        EnvError::Exec(_) => 5,
        EnvError::Terminated => 7,
        _ => 6,
    }
}

/// Decodes one action row into an [`Action`]. Rejects a wrong width, any non-finite value, an
/// intent code outside `{0, 1, 2}`, a non-zero payload on hold and a non-integral integer field.
pub fn decode_action(row: &[f64]) -> Result<Action, EnvError> {
    if row.len() != ACTION_WIDTH {
        return Err(EnvError::InvalidBatch("action row must hold four values"));
    }
    if row.iter().any(|value| !value.is_finite()) {
        return Err(EnvError::InvalidBatch("action values must be finite"));
    }
    let side = if row[0] == 0.0 {
        if row[1..].iter().any(|value| *value != 0.0) {
            return Err(EnvError::InvalidBatch("hold carries no lots or levels"));
        }
        return Ok(Action::Hold);
    } else if row[0] == 1.0 {
        Side::Buy
    } else if row[0] == 2.0 {
        Side::Sell
    } else {
        return Err(EnvError::InvalidBatch("intent code is out of range"));
    };
    Ok(Action::Enter {
        side,
        lots: exact_integer(row[1])?,
        stop_ticks: exact_integer(row[2])?,
        target_ticks: exact_integer(row[3])?,
    })
}

fn exact_integer(value: f64) -> Result<i64, EnvError> {
    if value.fract() != 0.0 || value.abs() > EXACT_INTEGER_LIMIT {
        return Err(EnvError::InvalidBatch(
            "action integer fields must be exact integers",
        ));
    }
    Ok(value as i64)
}

/// Applies one action to one environment and classifies the outcome. A failure is an error that
/// closed the environment; any other error left it unchanged.
fn step_one(env: &mut TradingEnvironment, action: Action) -> StepOutcome {
    let was_closed = env.is_closed();
    match env.step(action) {
        Ok(transition) => StepOutcome::Stepped(transition),
        Err(error) if !was_closed && env.is_closed() => StepOutcome::Failed(error),
        Err(error) => StepOutcome::Refused(error),
    }
}

/// A batch of independent environments over one shared dataset, stepped on a bounded pool.
pub struct BatchEnvironment {
    spec: EnvSpec,
    dataset: Arc<Dataset>,
    envs: Vec<TradingEnvironment>,
    diagnostics: Diagnostics,
    /// Ledger entries of each environment already handed out or deliberately skipped.
    drained: Vec<usize>,
    /// Undrained entries of episodes that a reset or restore replaced, in call order.
    archived: Vec<(usize, LedgerEntry)>,
    pool: ThreadPool,
}

impl BatchEnvironment {
    /// Builds `count` environments in the reset-required state over `dataset`, with a pool of
    /// `threads` workers. Both counts are bounded; the spec and dataset are validated once per
    /// environment.
    pub fn new(
        spec: EnvSpec,
        dataset: Arc<Dataset>,
        count: usize,
        threads: usize,
    ) -> Result<Self, EnvError> {
        if count == 0 || count > MAX_BATCH_ENVIRONMENTS {
            return Err(EnvError::InvalidBatch(
                "batch size must be between 1 and MAX_BATCH_ENVIRONMENTS",
            ));
        }
        if threads == 0 || threads > MAX_THREADS {
            return Err(EnvError::InvalidBatch(
                "thread count must be between 1 and MAX_THREADS",
            ));
        }
        let mut envs = Vec::with_capacity(count);
        for _ in 0..count {
            envs.push(TradingEnvironment::new(spec, Arc::clone(&dataset))?);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("qrl-batch-{index}"))
            .build()
            .map_err(|_| EnvError::InvalidBatch("thread pool could not be built"))?;
        Ok(Self {
            spec,
            dataset,
            envs,
            diagnostics: Diagnostics::Full,
            drained: vec![0; count],
            archived: Vec::new(),
            pool,
        })
    }

    /// Number of environments (rows).
    pub fn len(&self) -> usize {
        self.envs.len()
    }

    /// Whether the batch holds no environment. Always false for a constructed batch.
    pub fn is_empty(&self) -> bool {
        self.envs.is_empty()
    }

    /// Number of worker threads of the batch pool.
    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// The spec every environment was built with.
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    /// Sets the diagnostics level of every environment, including those a later restore rebuilds.
    pub fn set_diagnostics(&mut self, level: Diagnostics) {
        self.diagnostics = level;
        for env in &mut self.envs {
            env.set_diagnostics(level);
        }
    }

    /// The environment at `index`, for inspection.
    pub fn environment(&self, index: usize) -> Option<&TradingEnvironment> {
        self.envs.get(index)
    }

    fn check_indices(&self, indices: &[usize]) -> Result<(), EnvError> {
        let mut seen = vec![false; self.envs.len()];
        for &index in indices {
            if index >= self.envs.len() {
                return Err(EnvError::InvalidBatch("environment index out of range"));
            }
            if std::mem::replace(&mut seen[index], true) {
                return Err(EnvError::InvalidBatch("environment index repeated"));
            }
        }
        Ok(())
    }

    /// Runs `operation` on every row with a work item, on the batch pool. Row `i` writes only its
    /// own slot; rows without work return `None`.
    fn run<W, T, F>(&mut self, work: &[Option<W>], operation: F) -> Vec<Option<T>>
    where
        W: Sync,
        T: Send,
        F: Fn(&mut TradingEnvironment, &W) -> T + Sync,
    {
        let envs = &mut self.envs;
        self.pool.install(|| {
            envs.par_iter_mut()
                .zip(work.par_iter())
                .map(|(env, slot)| slot.as_ref().map(|item| operation(env, item)))
                .collect::<Vec<Option<T>>>()
        })
    }

    /// Moves the undrained ledger entries of one environment to the archive. The caller replaces
    /// the episode next, so the drain cursor restarts at zero for the new ledger.
    fn archive_undrained(&mut self, index: usize) {
        let ledger = self.envs[index].ledger();
        for entry in &ledger[self.drained[index]..] {
            self.archived.push((index, *entry));
        }
        self.drained[index] = 0;
    }

    /// Starts an episode in each selected environment with its seed. `indices` and `seeds` pair up
    /// by position; the result is in the order of `indices`. A closed environment yields an error
    /// for its row and is otherwise unchanged. The undrained entries of a replaced episode are
    /// archived first.
    pub fn reset(
        &mut self,
        indices: &[usize],
        seeds: &[u64],
    ) -> Result<Vec<Result<Observation, EnvError>>, EnvError> {
        if indices.len() != seeds.len() {
            return Err(EnvError::InvalidBatch("indices and seeds differ in length"));
        }
        self.check_indices(indices)?;
        let mut work: Vec<Option<u64>> = vec![None; self.envs.len()];
        for (&index, &seed) in indices.iter().zip(seeds) {
            work[index] = Some(seed);
        }
        for &index in indices {
            if !self.envs[index].is_closed() {
                self.archive_undrained(index);
            }
        }
        let mut outcomes = self.run(&work, |env, seed| env.reset(*seed));
        Ok(indices
            .iter()
            .map(|&index| {
                outcomes[index]
                    .take()
                    .expect("every selected row has an outcome")
            })
            .collect())
    }

    /// Applies one action per row. `actions` is a row-major matrix of `len() x ACTION_WIDTH`
    /// values and `active` selects the rows to step. Every row of the matrix is validated, active
    /// or not, before any environment changes.
    pub fn step(&mut self, actions: &[f64], active: &[bool]) -> Result<Vec<StepOutcome>, EnvError> {
        let count = self.envs.len();
        if actions.len() != count * ACTION_WIDTH {
            return Err(EnvError::InvalidBatch(
                "action matrix must hold one row of four values per environment",
            ));
        }
        if active.len() != count {
            return Err(EnvError::InvalidBatch(
                "active mask must hold one entry per environment",
            ));
        }
        let mut work: Vec<Option<Action>> = Vec::with_capacity(count);
        let (rows, _) = actions.as_chunks::<ACTION_WIDTH>();
        for (row, &on) in rows.iter().zip(active) {
            let action = decode_action(row)?;
            work.push(on.then_some(action));
        }
        let outcomes = self.run(&work, |env, action| step_one(env, *action));
        Ok(outcomes
            .into_iter()
            .map(|outcome| outcome.unwrap_or(StepOutcome::Idle))
            .collect())
    }

    /// Captures a replay recipe of each selected environment, in the order of `indices`. Fails as
    /// a whole if any selected environment has nothing to snapshot.
    pub fn snapshot(&self, indices: &[usize]) -> Result<Vec<Snapshot>, EnvError> {
        self.check_indices(indices)?;
        indices
            .iter()
            .map(|&index| self.envs[index].snapshot())
            .collect()
    }

    /// Replaces the selected environments by replaying their snapshots. The replay runs on the pool
    /// and the batch changes only when every snapshot replays. The ledger of a restored episode is
    /// not reported as new events.
    pub fn restore(&mut self, indices: &[usize], snapshots: &[Snapshot]) -> Result<(), EnvError> {
        if indices.len() != snapshots.len() {
            return Err(EnvError::InvalidBatch(
                "indices and snapshots differ in length",
            ));
        }
        self.check_indices(indices)?;
        let spec = self.spec;
        let dataset = Arc::clone(&self.dataset);
        let rebuilt = self.pool.install(|| {
            snapshots
                .par_iter()
                .map(|snapshot| TradingEnvironment::restore(spec, Arc::clone(&dataset), snapshot))
                .collect::<Result<Vec<TradingEnvironment>, EnvError>>()
        })?;
        for (&index, mut env) in indices.iter().zip(rebuilt) {
            env.set_diagnostics(self.diagnostics);
            self.archive_undrained(index);
            self.drained[index] = env.ledger().len();
            self.envs[index] = env;
        }
        Ok(())
    }

    /// Ends every environment. Further resets, steps, snapshots and restores of the environments
    /// are refused, as in the single environment; drained events remain available.
    pub fn close(&mut self) {
        for env in &mut self.envs {
            env.close();
        }
    }

    /// Returns the ledger entries not yet drained, each with its environment index. The order is
    /// fixed: archived entries in the order their episodes were replaced, then the pending entries
    /// of each environment in row order and clock order.
    pub fn drain_events(&mut self) -> Vec<(usize, LedgerEntry)> {
        let mut events = std::mem::take(&mut self.archived);
        for (index, env) in self.envs.iter().enumerate() {
            let ledger = env.ledger();
            events.extend(
                ledger[self.drained[index]..]
                    .iter()
                    .map(|entry| (index, *entry)),
            );
            self.drained[index] = ledger.len();
        }
        events
    }
}
