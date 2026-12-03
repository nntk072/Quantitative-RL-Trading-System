//! The trading environment: reset, step, snapshot, restore and close.

use std::sync::Arc;

use qrl_domain::Side;

use qrl_execution::{
    EntryKind, EntryRequest, EventKey, ExecutionEngine, LedgerEntry, MarketEvent, Protection,
    Target,
};

use crate::action::Action;
use crate::dataset::Dataset;
use crate::observation::{account_vector, sequence_window, AccountInputs, Observation};
use crate::reward::{breach_reward, transition_reward, Parts, RewardInputs, RewardState};
use crate::spec::EnvSpec;
use crate::spec::{BreachSpec, DailyBasis, DayAccounting, DrawdownAnchor};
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
    /// `equity < maximum-loss floor` (static or ratcheted).
    MaxDrawdown,
    /// `daily_pnl < -daily loss limit`, on the basis of [`DayAccounting`].
    DailyLoss,
    /// Equity at or below zero with the breach latch enabled.
    EquityNonPositive,
}

impl BreachReason {
    /// Stable name of the reason.
    pub fn name(self) -> &'static str {
        match self {
            BreachReason::TrailingDd => "trailing_dd",
            BreachReason::MaxDrawdown => "max_drawdown",
            BreachReason::DailyLoss => "daily_loss",
            BreachReason::EquityNonPositive => "equity_non_positive",
        }
    }

    fn code(self) -> u64 {
        match self {
            BreachReason::TrailingDd => 1,
            BreachReason::MaxDrawdown => 2,
            BreachReason::EquityNonPositive => 3,
            BreachReason::DailyLoss => 4,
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
    /// Risk policy for sized entries. Not part of the snapshot: restore needs it again.
    risk_policy: Option<crate::sizing::RiskPolicy>,
    dataset: Arc<Dataset>,
    spec_digest: u64,
    dataset_digest: u64,
    seed: u64,
    phase: Phase,
    engine: ExecutionEngine,
    current: usize,
    actions: Vec<Action>,
    peak_cents: i64,
    /// Highest equity at a completed day (end-of-day anchor of the `EndOfDay` floor).
    peak_eod_cents: i64,
    /// Equity and balance at the start of the current day (the daily-loss anchors).
    session_start_equity_cents: i64,
    session_start_balance_cents: i64,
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
        let ratchets_on_days = matches!(
            spec.breach,
            Some(breach) if breach.drawdown_anchor == DrawdownAnchor::EndOfDay
        );
        if (spec.day_accounting.is_some() || ratchets_on_days) && !dataset.has_days() {
            return Err(EnvError::InvalidSpec(
                "day-boundary state needs day identifiers in the dataset",
            ));
        }
        let engine = ExecutionEngine::new(spec.execution)?;
        let initial = spec.execution.starting_cash_cents;
        Ok(Self {
            spec,
            risk_policy: None,
            spec_digest: spec.digest(),
            dataset_digest: dataset.digest(),
            dataset,
            seed: 0,
            phase: Phase::Unstarted,
            engine,
            current: 0,
            actions: Vec::new(),
            peak_cents: initial,
            peak_eod_cents: initial,
            session_start_equity_cents: initial,
            session_start_balance_cents: initial,
            fees_cents: 0,
            equity_cents: initial,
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
        self.peak_eod_cents = initial;
        self.session_start_equity_cents = initial;
        self.session_start_balance_cents = initial;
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
        if matches!(action, Action::Enter { .. } | Action::EnterSized { .. })
            && self.engine.account().position().lots() != 0
        {
            return Err(EnvError::InvalidAction("a position is already open"));
        }
        // A sized entry is resolved to ordinary lots before anything is applied, so a refused
        // sizing changes nothing.
        let action = match action {
            Action::EnterSized { .. } => self.resolve_sized(action)?,
            other => other,
        };
        match self.apply(action) {
            Ok(transition) => Ok(transition),
            Err(error) => {
                self.phase = Phase::Closed;
                Err(error)
            }
        }
    }

    /// Sets the risk policy that sized entries use. Validated once; not part of the snapshot.
    pub fn set_risk_policy(&mut self, policy: crate::sizing::RiskPolicy) -> Result<(), EnvError> {
        let finite = [
            policy.fixed_risk_usd,
            policy.risk_band_max_usd,
            policy.risk_frac_low,
            policy.risk_frac_high,
            policy.max_loss_per_trade_usd,
            policy.guardrail_per_trade_limit_usd,
        ];
        if finite.iter().any(|value| !value.is_finite()) {
            return Err(EnvError::InvalidSpec("risk policy values must be finite"));
        }
        self.risk_policy = Some(policy);
        Ok(())
    }

    /// Resolves a sized entry to lots at the decision: the risk budget, then the lots that fit it
    /// at the next bar's executable quote (ask for a long, bid for a short), as the Python
    /// environment sizes entries. Zero lots is refused as an invalid action.
    fn resolve_sized(&self, action: Action) -> Result<Action, EnvError> {
        let Action::EnterSized {
            side,
            risk_input,
            stop_ticks,
            target_ticks,
        } = action
        else {
            return Ok(action);
        };
        let policy = self
            .risk_policy
            .ok_or(EnvError::InvalidAction("a sized entry needs a risk policy"))?;
        let next = self.current + 1;
        if next >= self.dataset.len() {
            return Err(EnvError::InvalidAction("no next bar to fill a sized entry"));
        }
        let bar = *self.dataset.bar(next);
        let execution = self.spec.execution;
        let tick = self.spec.tick_size_price;
        let spread = bar.spread_ticks.unwrap_or(execution.default_spread_ticks);
        let entry_ticks = match side {
            Side::Buy => bar.open + spread,
            Side::Sell => bar.open,
        };
        let entry_price = entry_ticks as f64 * tick;
        let sl_price = stop_ticks as f64 * tick;
        let point_value = (execution.cents_per_tick_per_lot as f64 / 100.0) / tick;
        let budget = crate::sizing::risk_budget_usd(crate::sizing::RiskBudgetInput {
            mode: policy.mode,
            risk_frac: risk_input,
            equity: self.equity_cents as f64 / 100.0,
            fixed_risk_usd: policy.fixed_risk_usd,
            risk_band_max_usd: policy.risk_band_max_usd,
            risk_frac_low: policy.risk_frac_low,
            risk_frac_high: policy.risk_frac_high,
            max_loss_per_trade_usd: policy.max_loss_per_trade_usd,
            guardrail_per_trade_limit_usd: policy.guardrail_per_trade_limit_usd,
        })
        .map_err(EnvError::InvalidAction)?;
        let reserve_per_lot = crate::sizing::modeled_execution_reserve_usd(
            1.0,
            execution.protective_slippage_ticks as f64 * tick,
            execution.commission_cents_per_lot as f64 / 100.0,
            1.0,
            point_value,
        );
        let lot_rule = execution.lot_rule;
        let lots = crate::sizing::compute_lots_with_execution_reserve(crate::sizing::EntrySizing {
            total_risk_budget_usd: budget,
            entry_price,
            sl_price,
            contract_size: 1.0,
            execution_reserve_per_lot: reserve_per_lot,
            min_lot: lot_rule.min_lots as f64,
            max_lot: lot_rule.max_lots as f64,
            point_value,
            lot_step: lot_rule.step_lots as f64,
        })
        .map_err(EnvError::InvalidAction)?;
        let whole = lots.round();
        if (lots - whole).abs() > 1e-9 || whole < 1.0 {
            return Err(EnvError::InvalidAction(
                "sized lots are below the minimum lot",
            ));
        }
        Ok(Action::Enter {
            side,
            lots: whole as i64,
            stop_ticks,
            target_ticks,
        })
    }

    fn apply(&mut self, action: Action) -> Result<Transition, EnvError> {
        let before = self.equity_cents;
        let balance_before = self.balance_cents();
        let current = self.current;
        let next = current + 1;
        let ledger_start = self.engine.ledger().len();
        // A new day anchors the daily loss at the account before the day's first fill and mark.
        if self.spec.day_accounting.is_some() && self.dataset.starts_day(next) {
            self.session_start_equity_cents = before;
            self.session_start_balance_cents = balance_before;
        }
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
        // The end-of-day anchor records the equity after the check and any forced close, so the
        // floor of this bar still reads the previous completed days (as Python does).
        if self.dataset.ends_day(next) {
            self.peak_eod_cents = self.peak_eod_cents.max(self.equity_cents);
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
        let day = self.spec.day_accounting;
        let anchor = self.daily_anchor_cents(day);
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
            daily_loss: ((anchor - after_cents) as f64 / 100.0).max(0.0),
            daily_loss_limit: day
                .and_then(|day| day.daily_loss_limit_cents)
                .map(|cents| cents as f64 / 100.0),
            soft_daily_loss_limit: day
                .and_then(|day| day.soft_daily_loss_limit_cents)
                .map(|cents| cents as f64 / 100.0),
        }
    }

    /// The daily-loss anchor in cents for the basis of `day`; the session equity when there is no
    /// day accounting (the anchor is then the initial balance for the whole episode).
    fn daily_anchor_cents(&self, day: Option<DayAccounting>) -> i64 {
        match day.map(|day| day.basis) {
            Some(DailyBasis::MidnightBalance) => self.session_start_balance_cents,
            Some(DailyBasis::SessionEquity) | None => self.session_start_equity_cents,
        }
    }

    /// The maximum-loss floor of the breach latch in cents, when one is configured. The ratchets
    /// read the running equity high or the completed-day high; the result is capped at the initial
    /// balance (Python `FTMOGuardrails.max_loss_floor_for`, payout floor absent).
    fn max_loss_floor_cents(&self, breach: &BreachSpec) -> Option<i64> {
        let initial = self.spec.execution.starting_cash_cents;
        let anchor = match breach.drawdown_anchor {
            DrawdownAnchor::Static => return breach.max_loss_floor_cents,
            DrawdownAnchor::EndOfDay => self.peak_eod_cents,
            DrawdownAnchor::IntradayTrailing => self.peak_cents,
        };
        let allowance = breach.max_loss_allowance_cents.unwrap_or(0);
        let floor = (initial - allowance).max(anchor - allowance);
        Some(floor.min(initial))
    }

    /// The first guardrail the current mark breaches, when the breach latch is enabled. The order
    /// is the Python `TradingGuardrails.breach_reason` order, then the fail-closed equity check.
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
        if let Some(floor) = self.max_loss_floor_cents(&breach) {
            if equity < floor {
                return Some(BreachReason::MaxDrawdown);
            }
        }
        if let Some(limit) = self
            .spec
            .day_accounting
            .and_then(|day| day.daily_loss_limit_cents)
        {
            // Python: `daily_pnl < -daily_loss_limit`, strict.
            let daily_pnl = equity - self.daily_anchor_cents(self.spec.day_accounting);
            if daily_pnl < -limit {
                return Some(BreachReason::DailyLoss);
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
