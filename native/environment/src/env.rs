//! The trading environment: reset, step, snapshot, restore and close.

use qrl_domain::MONEY_UNITS_PER_USD;
use std::sync::Arc;

use qrl_domain::numpy_random::NumpyGenerator;
use qrl_domain::Side;

use qrl_execution::engine::LimitEntry;
use qrl_execution::model::{executable, Quote};
use qrl_execution::{
    EntryKind, EntryRequest, EventKey, ExecutionEngine, LedgerEntry, MarketEvent, Protection,
    Reason, Target,
};

use crate::action::Action;
use crate::dataset::TickSeries;

/// Candidate lifetime of the entry-state machine, the production default (`candidate_max_age_bars`).
const DEFAULT_CANDIDATE_MAX_AGE_BARS: i64 = 5;
use crate::dataset::Dataset;
use crate::exits::{ExitLayer, TradeState};
use crate::observation::{
    account_vector, account_vector_v2, sequence_window, AccountInputs, AccountV2Inputs, Observation,
};
use crate::reward::{
    breach_reward, sweep_breach_reward, transition_reward, Parts, RewardInputs, RewardState,
};
use crate::spec::EnvSpec;
use crate::spec::PayoutSpec;
use crate::spec::{
    AccountV2Spec, BreachSpec, DailyBasis, DayAccounting, DrawdownAnchor, RewardSpec,
};
use crate::{fold, EnvError, ENVIRONMENT_SEMANTICS_VERSION, FNV_OFFSET};

/// The executable tick of a market entry ordered at `order`: the first tick at or after its keyed arrival (Python
/// `bar_fill:{order}` latency), within the quote wait; otherwise the nearest tick at or after the order. Returns the
/// tick's index and time.
fn entry_tick(
    series: &TickSeries,
    order: i64,
    seed: i64,
    latency_bound_ns: i64,
    wait_ns: i64,
) -> Result<(usize, i64), EnvError> {
    let key_text = format!("bar_fill:{order}");
    let latency =
        qrl_domain::sha256::keyed_latency(seed, &key_text, latency_bound_ns as u64) as i64;
    let arrival = order + latency;
    let timed = series.ts_ns.partition_point(|&ts| ts < arrival);
    // The first tick at or after arrival, within the wait; otherwise the nearest tick at or after the order.
    let (lo, base) = match series.ts_ns.get(timed) {
        Some(&tick) if tick - arrival <= wait_ns => (timed, arrival),
        _ => (series.ts_ns.partition_point(|&ts| ts < order), order),
    };
    let Some(&tick_ns) = series.ts_ns.get(lo) else {
        return Err(EnvError::TickUnavailable(
            "no quote tick after the entry order",
        ));
    };
    if tick_ns - base > wait_ns {
        return Err(EnvError::TickUnavailable(
            "no executable quote within the tick quote wait",
        ));
    }
    Ok((lo, tick_ns))
}

/// The target of a deferred tick-mode entry: an absolute tick, or a reward-to-risk multiple of the distance from the
/// fill to the stop (Python `compute_sl_tp_from_structure`).
#[derive(Debug, Clone, Copy, PartialEq)]
enum DeferredTarget {
    Ticks(i64),
    Rr(f64),
}

/// A tick-mode market entry. Python sizes an entry at its fill quote (`_try_enter_position`), so the lots and the target
/// are resolved at the executable tick, not at the decision.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DeferredEntry {
    side: Side,
    /// Explicit lots, or `None` to size from `risk_input` at the fill.
    lots: Option<i64>,
    risk_input: f64,
    stop_ticks: i64,
    target: DeferredTarget,
    /// The share of the entry an EMA runner keeps (no explicit target covers it).
    runner_fraction: f64,
    /// The order time: the open of the first bar that sees the entry pending.
    order_ns: Option<i64>,
}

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
    /// Cents withdrawn by the repeated payout of this transition; zero when none was due.
    pub payout_cents: i64,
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
    exit_layer: Option<crate::exits::ExitLayer>,
    trade_state: Option<crate::exits::TradeState>,
    /// A guard exit requested on the previous bar in tick mode. It fills at the first quote tick of the next bar
    /// (`close_guard_from_ticks`), not at that bar's open.
    pending_close: Option<Reason>,
    /// Tick mode: the entry time of a fill made on the bar the last step processed, which the next step's protective
    /// search starts from (`protect_decision_bar`).
    entry_on_decision_bar: Option<i64>,
    /// The equity, balance and ledger length at the start of the step, read before its decision-bar protection.
    step_start: Option<(i64, i64, usize)>,
    pending_reference_ticks: Option<i64>,
    /// The agent's explicit trade modes of the entry being filled (set on each entry, taken when the trade opens).
    pending_modes: Option<crate::exits::TradeModes>,
    /// Trade-setup inputs (decoding and placement), attached before reset.
    trade_setup: Option<crate::trade_setup::TradeSetupInputs>,
    /// The ladder of the entry being submitted: its legs, and its limit when the entry rests.
    pending_ladder: Option<PendingLadder>,
    /// The submission time of the resting limit, which opens its fill window.
    limit_submit_ns: i64,
    /// A resting limit whose geometry was refused at its decision: it blocks new entries and is refused at its fill
    /// tick (production `entry_rejected_at_limit_fill`), without an engine order.
    refused_limit: Option<RefusedLimit>,
    /// Longest wait for an executable tick quote after an order, in ns (`max_tick_quote_wait_ms`). Used by the
    /// tick market entry fill.
    tick_quote_wait_ns: i64,
    /// Randomized fill latency bound in ns (`randomized_fill_latency_ms`); zero draws nothing.
    randomized_latency_ns: i64,
    /// The order time of the pending tick market entry: the open of the first bar that saw it pending.
    pending_entry_order_ns: Option<i64>,
    /// A tick-mode market entry, sized and placed at its executable tick (`fill_deferred_entry`).
    deferred_entry: Option<DeferredEntry>,
    /// The placed ladder legs of the deferred trade-setup entry (absolute legs); `None` for a single target.
    deferred_ladder: Option<Vec<(i64, f64)>>,
    /// The three TP slots `(tp1, tp2, tp3)` in ticks for the deferred trade-setup entry.
    deferred_tp_slots: Option<[Option<i64>; 3]>,
    /// The three TP slots `(tp1, tp2, tp3)` in ticks for the currently open position.
    open_tp_slots: [Option<i64>; 3],
    /// The reward-to-risk ratio of the decided entry resolved on this step (its tick-mode target is set at the fill).
    pending_rr: Option<f64>,
    /// The shared random stream of the episode (Python's `np_random`): consumed by the unkeyed tick quotes only.
    shared_rng: Option<NumpyGenerator>,
    entry_machine: Option<qrl_decisioning::EntryStateMachine>,
    po3_require_price_retest: bool,
    po3_mode: crate::po3_direction::Po3Mode,
    distribution_config: Option<crate::distribution::DistributionConfig>,
    dataset: Arc<Dataset>,
    spec_digest: u64,
    dataset_digest: u64,
    seed: u64,
    phase: Phase,
    engine: ExecutionEngine,
    current: usize,
    /// The first decision bar of an episode (Python `step_idx` at reset: the first NY bar from the observation window).
    start_index: usize,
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
    /// The NY decision bar indices (sorted). Unset: every bar is a decision bar. Set: the agent decides only on these
    /// bars, and an overnight gap is replayed when the position is held across it (`block_overnight=False`).
    ny_indices: Option<Vec<usize>>,
    /// The peak drawdown rules (`set_peak_dd`); off when `None`.
    peak_dd: Option<PeakDd>,
    /// Entries are refused on the decision bar (Python `peak_dd_block`).
    peak_dd_blocked: bool,
    /// The end-of-day dollar limit has locked entries until a later end-of-day high (`_peak_eod_dd_locked`).
    peak_eod_locked: bool,
    /// A non-episodic breach has latched the year: entries are refused and no further breach is judged (Python
    /// `_year_failed`).
    year_failed: bool,
    /// The breach judged on the decision bar's mark before the decision and the guard exits (bar mode, D-111).
    pre_breach: Option<BreachReason>,
    /// The bar on which a resting limit filled. Production books that fill after the bar's protective check, so the
    /// bar is not protected by the position it opened (D-112).
    limit_fill_bar: Option<usize>,
    /// Cents withdrawn by repeated payouts. Equity is the engine's mark less this withdrawal.
    withdrawn_cents: i64,
    /// The payout floor of a dynamic drawdown, set by a payout (Python `payout_drawdown_floor`).
    payout_floor_cents: Option<i64>,
    /// The open trade's planned risk in account currency, captured on its first bar and cleared when flat.
    planned_risk_usd: Option<f64>,
    /// Sign of the position when `planned_risk_usd` was captured; a reversal releases the planned risk.
    planned_sign: Option<i64>,
    /// The per-bar sweep inputs (`set_sweep_inputs`), for the sweep composite.
    sweep_inputs: Option<Vec<crate::reward::SweepBar>>,
    /// Per-bar weighted strategy-reward bonuses `(long_bonus, short_bonus)` applied on entry.
    strategy_reward_inputs: Option<Vec<(f64, f64)>>,
    /// Append the 4-element entry-state one-hot to the account observation vector.
    entry_state_visibility: bool,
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
        let mut engine = ExecutionEngine::new(spec.execution)?;
        engine.set_margin_cents_per_tick_per_lot(spec.margin_cents_per_tick_per_lot);
        let initial = spec.execution.starting_cash_cents;
        Ok(Self {
            spec,
            risk_policy: None,
            exit_layer: None,
            trade_state: None,
            pending_close: None,
            entry_on_decision_bar: None,
            step_start: None,
            pending_reference_ticks: None,
            pending_modes: None,
            trade_setup: None,
            pending_ladder: None,
            limit_submit_ns: 0,
            refused_limit: None,
            tick_quote_wait_ns: 60_000_000_000,
            randomized_latency_ns: 0,
            pending_entry_order_ns: None,
            deferred_entry: None,
            deferred_ladder: None,
            deferred_tp_slots: None,
            open_tp_slots: [None; 3],
            pending_rr: None,
            shared_rng: None,
            entry_machine: None,
            po3_require_price_retest: false,
            po3_mode: crate::po3_direction::Po3Mode::Legacy,
            distribution_config: None,
            spec_digest: spec.digest(),
            dataset_digest: dataset.digest(),
            dataset,
            seed: 0,
            phase: Phase::Unstarted,
            engine,
            current: 0,
            start_index: 0,
            actions: Vec::new(),
            peak_cents: initial,
            peak_eod_cents: initial,
            session_start_equity_cents: initial,
            session_start_balance_cents: initial,
            fees_cents: 0,
            equity_cents: initial,
            ledger_cursor: 0,
            pending_stop: None,
            ny_indices: None,
            peak_dd: None,
            peak_dd_blocked: false,
            peak_eod_locked: false,
            year_failed: false,
            pre_breach: None,
            limit_fill_bar: None,
            withdrawn_cents: 0,
            payout_floor_cents: None,
            planned_risk_usd: None,
            planned_sign: None,
            sweep_inputs: None,
            strategy_reward_inputs: None,
            entry_state_visibility: false,
            active_stop: None,
            trajectory: FNV_OFFSET,
            reward_state: RewardState::default(),
            breach: None,
            diagnostics: Diagnostics::Full,
        })
    }

    /// Sets whether the 4-element entry-state one-hot is appended to the account vector.
    pub fn set_entry_state_visibility(&mut self, visible: bool) {
        self.entry_state_visibility = visible;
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
        let mut engine = ExecutionEngine::new(self.spec.execution)?;
        engine.set_margin_cents_per_tick_per_lot(self.spec.margin_cents_per_tick_per_lot);
        self.engine = engine;
        self.shared_rng = Some(NumpyGenerator::from_entropy(u128::from(seed)));
        if self.exit_layer.is_some_and(|layer| layer.tick_exits) {
            // Tick execution: market entries fill at the first quote tick, not at the bar open (`fill_market_entry_from_ticks`).
            self.engine.set_external_market_fills(true)?;
        }
        self.seed = seed;
        self.phase = Phase::Ready;
        self.current = self.start_index;
        self.actions.clear();
        let initial = self.spec.execution.starting_cash_cents;
        self.peak_cents = initial;
        self.peak_eod_cents = initial;
        self.peak_dd_blocked = false;
        self.peak_eod_locked = false;
        self.year_failed = false;
        self.pre_breach = None;
        self.limit_fill_bar = None;
        self.withdrawn_cents = 0;
        self.payout_floor_cents = None;
        self.planned_risk_usd = None;
        self.planned_sign = None;
        self.session_start_equity_cents = initial;
        self.session_start_balance_cents = initial;
        self.fees_cents = 0;
        self.equity_cents = initial;
        self.ledger_cursor = 0;
        self.pending_stop = None;
        self.trade_state = None;
        self.pending_close = None;
        self.entry_on_decision_bar = None;
        self.step_start = None;
        self.deferred_entry = None;
        self.deferred_ladder = None;
        self.deferred_tp_slots = None;
        self.open_tp_slots = [None; 3];
        self.pending_rr = None;
        self.pending_reference_ticks = None;
        self.pending_modes = None;
        self.pending_ladder = None;
        self.limit_submit_ns = 0;
        self.refused_limit = None;
        self.entry_machine = if self.dataset.has_entry_evidence() {
            let mut machine =
                qrl_decisioning::EntryStateMachine::new(DEFAULT_CANDIDATE_MAX_AGE_BARS, false)
                    .map_err(|_| EnvError::InvalidSpec("entry machine parameters"))?;
            machine.reset();
            Some(machine)
        } else {
            None
        };
        if !self.entry_state_visibility {
            self.observe_entry_evidence(0)?;
        }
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
        // The decision bar's protective exits run first, as Python checks the stop and target of the bar it marks
        // before the guards, the decision and its sizing (`_progress_market`, `_check_sl_tp`). The step's start (for
        // its reward and ledger) is read before them.
        self.step_start = Some((
            self.equity_cents,
            self.balance_cents(),
            self.engine.ledger().len(),
        ));
        let had_position_at_start = self.engine.account().position().lots() != 0;
        let entry_ns_on_bar = self.entry_on_decision_bar;
        if let Err(error) = self.protect_decision_bar(self.current) {
            self.phase = Phase::Closed;
            return Err(error);
        }
        // A resting limit whose expiry is reached by this bar's close is cancelled before the decision, so the
        // decision can enter at market in the same step (production `limit_ttl_expired` precedes the action).
        if let Err(error) = self.expire_limit_on_decision_bar(self.current) {
            self.phase = Phase::Closed;
            return Err(error);
        }
        // The breach of the decision bar's mark decides the step first: a breach cancels the decision (its close is not
        // booked), so the decision becomes a hold.
        self.pre_breach = match self.pre_fill_breach(entry_ns_on_bar) {
            Ok(reason) => reason,
            Err(error) => {
                self.phase = Phase::Closed;
                return Err(error);
            }
        };
        let action = if self.pre_breach.is_some() {
            Action::Hold
        } else {
            action
        };
        match self.step_after_protection(action, had_position_at_start) {
            Ok(transition) => Ok(transition),
            Err(error) => {
                self.phase = Phase::Closed;
                Err(error)
            }
        }
    }

    fn step_after_protection(
        &mut self,
        action: Action,
        had_position_at_start: bool,
    ) -> Result<Transition, EnvError> {
        // A decided policy action resolves to a sized entry (or a hold) before the entry checks.
        self.pending_rr = None;
        let action = self.resolve_decided(action)?;
        action.validate()?;
        // A trade-setup action is decoded and placed into an entry (or a hold); the placed modes travel with it.
        // Python captures `_offered_trade_setup_mask` before the bar's protective exits: if a position was open at
        // step start, only NO_TRADE_ID was offered, so no same-bar re-entry can open after an intrabar exit.
        let (action, setup_modes) = match action {
            Action::TradeSetup { raw } => {
                if had_position_at_start {
                    (Action::Hold, None)
                } else {
                    self.resolve_trade_setup(raw.as_slice())?
                }
            }
            Action::Strategy {
                direction,
                sl_fraction,
                tp_fraction,
                ema_exit,
                risk_frac,
            } => self.resolve_strategy(direction, sl_fraction, tp_fraction, ema_exit, risk_frac)?,
            other => (other, None),
        };
        // A peak drawdown block refuses a new entry on this decision bar (Python `peak_dd_block`); its pending ladder
        // goes with it.
        let action = if (self.peak_dd_blocked || self.year_failed)
            && matches!(action, Action::Enter { .. } | Action::EnterSized { .. })
        {
            self.pending_ladder = None;
            Action::Hold
        } else {
            action
        };
        // An entry decided while a position is open, or while a resting limit owns the pending-entry slot, is not an
        // error: production rejects it (`entry_rejected_at_market_fill`, `entry_pending`) with no fill and no change to
        // the position. The bar is held.
        let entry_blocked = (self.engine.account().position().lots() != 0
            && self.pending_close.is_none())
            || self.engine.pending_limit().is_some()
            || self.refused_limit.is_some();
        // A refused limit reached at its fill tick is booked now, after this step's gate (see `RefusedLimit::reached`).
        if self.refused_limit.is_some_and(|refused| refused.reached) {
            self.refused_limit = None;
        }
        let action = if matches!(action, Action::Enter { .. } | Action::EnterSized { .. })
            && entry_blocked
        {
            self.pending_ladder = None;
            Action::Hold
        } else {
            action
        };
        // A sized entry is resolved to ordinary lots before anything is applied, so a refused
        // sizing changes nothing.
        let entry_modes = match action {
            Action::EnterSized { modes, .. } => Some(modes),
            Action::Enter { .. } => Some(setup_modes.unwrap_or_default()),
            _ => None,
        };
        // Tick mode sizes a market entry at its executable tick, so it is deferred rather than sized here.
        let tick_mode = self.exit_layer.is_some_and(|layer| layer.tick_exits);
        let action = match action {
            Action::EnterSized { .. } if !tick_mode => self.resolve_sized(action)?,
            other => other,
        };
        // Zero lots (the budget cannot afford one lot) enter nothing: production refuses the entry (`risk_capacity`)
        // with no order, so the bar is held and any ladder the decision set up is dropped.
        let action = match action {
            Action::Enter { lots: 0, .. } => {
                self.pending_ladder = None;
                Action::Hold
            }
            other => other,
        };
        if let Some(modes) = entry_modes {
            self.pending_modes = Some(modes);
        }
        let action = if tick_mode
            && self
                .pending_ladder
                .as_ref()
                .is_none_or(|ladder| ladder.limit.is_none())
            && matches!(action, Action::Enter { .. } | Action::EnterSized { .. })
        {
            self.defer_market_entry(action)?;
            Action::Hold
        } else {
            action
        };
        self.apply(action)
    }

    /// Whether the episode has not started (no reset yet).
    pub fn is_unstarted(&self) -> bool {
        matches!(self.phase, Phase::Unstarted)
    }

    /// Attaches the per-bar entry evidence (the strategy's predicates, supplied by the caller). Only before the
    /// first reset. With evidence, a decided entry is gated by the entry-state machine.
    pub fn set_entry_evidence(
        &mut self,
        flags: Vec<crate::dataset::EntryFlags>,
    ) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the entry evidence must be attached before reset",
            ));
        }
        let dataset = (*self.dataset).clone().with_entry_evidence(flags)?;
        self.dataset = Arc::new(dataset);
        Ok(())
    }

    /// Attaches the feature column names (one per column). Only before the first reset. With names, the
    /// per-side idea result of the baseline evidence comes from the native entry-idea context.
    pub fn set_feature_names(&mut self, names: Vec<String>) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the feature names must be attached before reset",
            ));
        }
        let dataset = (*self.dataset).clone().with_feature_names(names)?;
        self.dataset = Arc::new(dataset);
        Ok(())
    }

    /// Whether the entry-idea context of a side has any idea (the native port, `entry_idea_context`).
    fn idea_active(
        row: &qrl_decisioning::event_identity::FeatureRow,
        direction: i64,
    ) -> Result<bool, EnvError> {
        qrl_decisioning::entry_ideas::entry_idea_context(row, direction)
            .map(|context| !context.ideas.is_empty())
            .map_err(|_| EnvError::InvalidDataset("entry idea context refused"))
    }

    /// Attaches the structural levels (the strategies' stop references and targets). Only before the first reset.
    pub fn set_structure_levels(
        &mut self,
        levels: Vec<crate::dataset::StructureLevels>,
    ) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the structure levels must be attached before reset",
            ));
        }
        let dataset = (*self.dataset).clone().with_structure_levels(levels)?;
        self.dataset = Arc::new(dataset);
        Ok(())
    }

    /// Selects the distribution strategy's evidence: attaches the per-bar resolved rows and the strategy settings.
    /// Only before the first reset.
    pub fn set_distribution_strategy(
        &mut self,
        rows: Vec<crate::distribution::DistributionRow>,
        config: crate::distribution::DistributionConfig,
    ) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the distribution strategy must be selected before reset",
            ));
        }
        let dataset = (*self.dataset).clone().with_distribution_rows(rows)?;
        self.dataset = Arc::new(dataset);
        self.distribution_config = Some(config);
        Ok(())
    }

    /// Selects the PO3/IFVG evidence: attaches the per-bar PO3 flags and the price-retest setting. Only before the
    /// first reset.
    pub fn set_po3_strategy(
        &mut self,
        flags: Vec<crate::po3_direction::Po3Flags>,
        require_price_retest: bool,
    ) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the PO3 strategy must be selected before reset",
            ));
        }
        let dataset = (*self.dataset).clone().with_po3_flags(flags)?;
        self.dataset = Arc::new(dataset);
        self.po3_require_price_retest = require_price_retest;
        Ok(())
    }

    /// Selects the PO3/IFVG entry mode. A non-legacy mode needs the per-bar mode inputs (one per bar), and the
    /// PO3 flags attached first. The legacy mode ignores the inputs. Only before the first reset.
    pub fn set_po3_mode(
        &mut self,
        mode: crate::po3_direction::Po3Mode,
        inputs: Vec<crate::po3_direction::Po3ModeInputs>,
    ) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the PO3 mode must be selected before reset",
            ));
        }
        if mode != crate::po3_direction::Po3Mode::Legacy {
            let dataset = (*self.dataset).clone().with_po3_mode_inputs(inputs)?;
            self.dataset = Arc::new(dataset);
        }
        self.po3_mode = mode;
        Ok(())
    }

    /// Attaches the baseline evidence inputs (the named feature flags, one set per bar). Only before the first
    /// reset. The machine then derives the baseline evidence natively, with its live candidate.
    pub fn set_baseline_inputs(
        &mut self,
        inputs: Vec<crate::baseline_evidence::BaselineInputs>,
    ) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the baseline inputs must be attached before reset",
            ));
        }
        let dataset = (*self.dataset).clone().with_baseline_inputs(inputs)?;
        self.dataset = Arc::new(dataset);
        Ok(())
    }

    /// Feeds the entry-state machine the evidence of bar `index`, when evidence is attached.
    fn observe_entry_evidence(&mut self, index: usize) -> Result<(), EnvError> {
        let Some(machine) = self.entry_machine.as_mut() else {
            return Ok(());
        };
        let candidate = machine.candidate().map(|live| live.direction() as i8);
        let flags = if let (Some(config), Some(row)) = (
            self.distribution_config,
            self.dataset.distribution_row(index),
        ) {
            // The distribution strategy's evidence, derived natively, with the caller's baseline inputs and the
            // native entry-idea result when names are attached.
            let mut inputs = self.dataset.baseline_inputs(index).unwrap_or_default();
            if let Some(feature_row) = self.dataset.feature_map(index) {
                inputs.ideas_active_long = Self::idea_active(&feature_row, 1)?;
                inputs.ideas_active_short = Self::idea_active(&feature_row, -1)?;
            }
            crate::distribution::distribution_evidence(&row, config, inputs, candidate)
        } else if let Some(po3) = self.dataset.po3_flags(index) {
            // The PO3/IFVG evidence, derived natively, with the caller's baseline inputs (retest, sweep, swing,
            // idea counts) and the native entry-idea result when names are attached.
            let mut inputs = self.dataset.baseline_inputs(index).unwrap_or_default();
            if let Some(row) = self.dataset.feature_map(index) {
                inputs.ideas_active_long = Self::idea_active(&row, 1)?;
                inputs.ideas_active_short = Self::idea_active(&row, -1)?;
            }
            let mode_inputs = self.dataset.po3_mode_inputs(index).unwrap_or_default();
            crate::po3_direction::po3_evidence(
                po3,
                self.po3_mode,
                mode_inputs,
                inputs,
                self.po3_require_price_retest,
                candidate,
            )
        } else if let Some(mut inputs) = self.dataset.baseline_inputs(index) {
            // With feature names, the per-side idea result comes from the native entry-idea context.
            if let Some(row) = self.dataset.feature_map(index) {
                inputs.ideas_active_long = Self::idea_active(&row, 1)?;
                inputs.ideas_active_short = Self::idea_active(&row, -1)?;
            }
            // The baseline evidence is derived natively, with the machine's live candidate.
            crate::baseline_evidence::baseline_flags(inputs, true, candidate)
        } else {
            match self.dataset.entry_evidence(index) {
                Some(flags) => flags,
                None => return Ok(()),
            }
        };
        let evidence = qrl_decisioning::EntryEvidence {
            bar: index as i64,
            evidence_detected: flags.evidence_detected,
            invalidated: flags.invalidated,
            arm_condition: flags.arm_condition,
            retest_confirmed: flags.retest_confirmed,
            direction: flags.direction,
            setup_types: Vec::new(),
            setup_levels: Vec::new(),
        };
        machine
            .observe(&evidence)
            .map(|_| ())
            .map_err(|_| EnvError::InvalidDataset("entry evidence refused by the machine"))
    }

    /// Sets the first decision bar of every episode, before the first reset. The bars before it are history only.
    pub fn set_start_index(&mut self, index: usize) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the start index must be set before reset",
            ));
        }
        if index >= self.dataset.len() {
            return Err(EnvError::InvalidSpec(
                "the start index is outside the dataset",
            ));
        }
        self.start_index = index;
        Ok(())
    }

    /// Sets the randomized fill latency bound in ns (`randomized_fill_latency_ms` times 1e6), before the first reset.
    pub fn set_randomized_latency_ns(&mut self, bound_ns: i64) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the randomized latency must be set before reset",
            ));
        }
        if bound_ns < 0 {
            return Err(EnvError::InvalidSpec(
                "the randomized latency must not be negative",
            ));
        }
        self.randomized_latency_ns = bound_ns;
        Ok(())
    }

    /// Sets the longest wait for an executable tick quote after an order (`max_tick_quote_wait_ms`), in ns.
    /// Only before the first reset.
    pub fn set_tick_quote_wait_ns(&mut self, wait_ns: i64) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the tick quote wait must be set before reset",
            ));
        }
        if wait_ns < 0 {
            return Err(EnvError::InvalidSpec(
                "the tick quote wait must not be negative",
            ));
        }
        self.tick_quote_wait_ns = wait_ns;
        Ok(())
    }

    /// Defers a tick-mode market entry to its executable tick (Python sizes it at the fill quote). The entry is placed
    /// in the next bar's step, after that bar's pending close.
    fn defer_market_entry(&mut self, action: Action) -> Result<(), EnvError> {
        // A trade-setup market entry defers with its placed ladder: it is sized at the fill, and its legs are absolute.
        let ladder = self.pending_ladder.take();
        let runner_fraction = match (
            self.pending_modes,
            self.exit_layer.and_then(|layer| layer.ema),
        ) {
            (Some(modes), Some(rule)) if modes.ema_exit => rule.runner_fraction,
            _ => 0.0,
        };
        let entry = match action {
            Action::Enter {
                side,
                lots,
                stop_ticks,
                target_ticks,
            } => DeferredEntry {
                side,
                lots: Some(lots),
                risk_input: 0.0,
                stop_ticks,
                target: DeferredTarget::Ticks(target_ticks),
                runner_fraction,
                order_ns: None,
            },
            Action::EnterSized {
                side,
                risk_input,
                stop_ticks,
                target_ticks,
                ..
            } => DeferredEntry {
                side,
                lots: None,
                risk_input,
                stop_ticks,
                target: match self.pending_rr {
                    Some(rr) => DeferredTarget::Rr(rr),
                    None => DeferredTarget::Ticks(target_ticks),
                },
                runner_fraction,
                order_ns: None,
            },
            _ => return Ok(()),
        };
        let entry = match ladder {
            Some(ladder) => {
                self.deferred_ladder = Some(ladder.legs);
                self.deferred_tp_slots = Some(ladder.tp_slots);
                DeferredEntry {
                    lots: None,
                    risk_input: ladder.risk_frac,
                    ..entry
                }
            }
            None => {
                self.deferred_ladder = None;
                self.deferred_tp_slots = None;
                entry
            }
        };
        self.deferred_entry = Some(entry);
        self.pending_stop = Some(entry.stop_ticks);
        Ok(())
    }

    /// Places the deferred entry at its executable tick in `bar`: the quote is the first tick at or after the order
    /// (latency keyed as a bar fill), the stop must still lie on the adverse side of the fill, the lots are sized at the
    /// fill, and the target is set from the fill. Returns the tick time once the entry has been resolved (placed or
    /// refused), `None` while it waits for a later bar's tick.
    fn fill_deferred_entry(
        &mut self,
        bar: &qrl_execution::BarEvent,
    ) -> Result<Option<i64>, EnvError> {
        let Some(mut entry) = self.deferred_entry else {
            return Ok(None);
        };
        let dataset = Arc::clone(&self.dataset);
        let series = dataset.ticks().ok_or(EnvError::InvalidDataset(
            "tick market entries need the tick series",
        ))?;
        let order = *entry.order_ns.get_or_insert(bar.key.time_ns);
        let (lo, tick_ns) = entry_tick(
            series,
            order,
            self.seed as i64,
            self.randomized_latency_ns,
            self.tick_quote_wait_ns,
        )?;
        if tick_ns >= bar.close_time_ns {
            self.deferred_entry = Some(entry);
            return Ok(None);
        }
        self.deferred_entry = None;
        let mut quote = Quote {
            bid: series.bid[lo].round() as i64,
            ask: series.ask[lo].round() as i64,
        };
        let long = entry.side == Side::Buy;
        let cap = self.spec.execution.market_slippage_ticks;
        if cap > 0 {
            let open_ref = bar.open;
            let spread_in = if long { quote.ask - quote.bid } else { 0 };
            let adverse_in = if long {
                quote.bid - open_ref
            } else {
                open_ref - quote.bid
            }
            .max(0);
            if spread_in + adverse_in > cap {
                self.pending_stop = None;
                self.deferred_ladder = None;
                return Ok(Some(tick_ns));
            }
            let slip = adverse_in.min(cap);
            if long {
                quote.ask += slip;
            } else {
                quote.bid -= slip;
            }
        }
        let entry_ticks = executable(entry.side, quote);
        let stop = entry.stop_ticks;
        // Production tests `sl_already_hit` against the untransacted side: a long compares the stop with the bid, a short
        // with the ask (`fill_bid <= sl_price` / `fill_ask >= sl_price`). The fill itself pays the ask / receives the bid.
        let sl_side = if long { quote.bid } else { quote.ask };
        let adverse = if long { stop < sl_side } else { stop > sl_side };
        let distance = (entry_ticks - stop).abs();
        if !adverse || distance == 0 {
            // A stop at or through the fill opens nothing (Python `_open_entry_position`, `sl_already_hit`).
            self.pending_stop = None;
            return Ok(Some(tick_ns));
        }
        let lots = match entry.lots {
            Some(lots) => lots,
            None => self.size_lots(entry.risk_input, stop, entry_ticks)?,
        };
        if lots <= 0 {
            self.pending_stop = None;
            return Ok(Some(tick_ns));
        }
        let target = match entry.target {
            DeferredTarget::Ticks(ticks) => ticks,
            DeferredTarget::Rr(rr) => {
                // The builder refuses reward-to-risk levels that are not whole, so the target is a whole tick.
                let reach = (rr * distance as f64).round() as i64;
                if long {
                    entry_ticks + reach
                } else {
                    entry_ticks - reach
                }
            }
        };
        let runner_lots = (lots as f64 * entry.runner_fraction).floor() as i64;
        let mut key = EventKey {
            time_ns: tick_ns,
            seq: bar.key.seq + 1,
        };
        // Sorts after an earlier close at the same tick (an opposing entry's close).
        if let Some(last) = self.engine.last_key() {
            if key <= last {
                key.seq = last
                    .seq
                    .checked_add(1)
                    .ok_or(EnvError::InvalidDataset("event sequence overflow"))?;
            }
        }
        let targets = match self.deferred_ladder.clone() {
            Some(legs) => ladder_targets(&legs, lots, lots - runner_lots)?,
            None => vec![Target {
                ticks: target,
                lots: lots - runner_lots,
            }],
        };
        self.open_tp_slots = self.deferred_tp_slots.unwrap_or([None, None, Some(target)]);
        let request = EntryRequest {
            key,
            side: entry.side,
            lots,
            expires_at_ns: None,
            protection: Protection {
                stop_ticks: Some(stop),
                targets,
                forced_exit_at_ns: None,
                rr_target: None,
            },
            limit: None,
        };
        self.engine.submit(request)?;
        let fill_key = EventKey {
            time_ns: tick_ns,
            seq: key.seq + 1,
        };
        self.engine.fill_market_entry_at(fill_key, quote)?;
        self.pending_stop = Some(stop);
        Ok(Some(tick_ns))
    }

    /// Fills the pending market entry at the first quote tick at or after the bar open, inside the bar window and
    /// within the quote wait (`_resolve_randomized_tick_quote` at zero latency). Returns the fill's tick time.
    /// shortcut: a first tick after the bar window, which the Python path would fill, is refused by name, because
    /// the engine cannot admit a fill after the next bar event.
    fn fill_market_entry_from_ticks(
        &mut self,
        bar: &qrl_execution::BarEvent,
    ) -> Result<Option<i64>, EnvError> {
        let dataset = Arc::clone(&self.dataset);
        let series = dataset.ticks().ok_or(EnvError::InvalidDataset(
            "tick market entries need the tick series",
        ))?;
        // The order time is the open of the first bar that sees the entry pending (Python's `bar_fill:{order}` key).
        let order = *self.pending_entry_order_ns.get_or_insert(bar.key.time_ns);
        let (lo, tick_ns) = entry_tick(
            series,
            order,
            self.seed as i64,
            self.randomized_latency_ns,
            self.tick_quote_wait_ns,
        )?;
        if tick_ns >= bar.close_time_ns {
            // The executable tick lies in a later bar: the entry stays pending and fills in that bar's step.
            return Ok(None);
        }
        let quote = Quote {
            bid: series.bid[lo].round() as i64,
            ask: series.ask[lo].round() as i64,
        };
        let mut key = qrl_execution::EventKey {
            time_ns: tick_ns,
            seq: bar.key.seq + 1,
        };
        // A close requested at this same tick (an opposing entry's close) sorts first; the entry takes the next key.
        if let Some(last) = self.engine.last_key() {
            if key <= last {
                key.seq = last
                    .seq
                    .checked_add(1)
                    .ok_or(EnvError::InvalidDataset("event sequence overflow"))?;
            }
        }
        self.engine.fill_market_entry_at(key, quote)?;
        self.pending_entry_order_ns = None;
        Ok(Some(tick_ns))
    }

    /// Attaches the news and spike guard mask. Only before the first reset, like the tick series.
    pub fn set_news_mask(&mut self, mask: Vec<bool>) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the news mask must be attached before reset",
            ));
        }
        let dataset = (*self.dataset).clone().with_news_mask(mask)?;
        self.dataset = Arc::new(dataset);
        Ok(())
    }

    /// Normalizes raw quote prices onto the environment's integer tick grid.
    pub(crate) fn normalize_tick_series(
        &self,
        mut ticks: crate::dataset::TickSeries,
    ) -> Result<crate::dataset::TickSeries, EnvError> {
        let tick = self.spec.tick_size_price;
        for price in ticks.bid.iter_mut().chain(ticks.ask.iter_mut()) {
            let units = *price / tick;
            let rounded = units.round();
            if (units - rounded).abs() > 1e-9 {
                return Err(EnvError::InvalidDataset(
                    "tick quote off the environment tick grid (integer-tick fills cannot represent it)",
                ));
            }
            *price = rounded;
        }
        Ok(ticks)
    }

    /// Replaces the shared dataset before the first reset (used by `BatchEnvironment`).
    pub(crate) fn set_shared_dataset(&mut self, dataset: Arc<Dataset>) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the tick series must be attached before reset",
            ));
        }
        self.dataset = dataset;
        Ok(())
    }

    /// Attaches the quote ticks. Only before the first reset, because the dataset is shared with the
    /// episode that the reset starts.
    pub fn set_tick_series(&mut self, ticks: crate::dataset::TickSeries) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the tick series must be attached before reset",
            ));
        }
        // The engine fills at integer ticks of `tick_size_price`. A quote off that grid has no exact integer value,
        // so it is refused here rather than rounded at the fill; valid quotes are normalized to tick units once.
        let normalized = self.normalize_tick_series(ticks)?;
        let dataset = (*self.dataset).clone().with_ticks(normalized)?;
        self.dataset = Arc::new(dataset);
        Ok(())
    }

    /// Closes the open position at the boundary bar's own window `[bar start, bar end)`, at its first tick, as the
    /// Python overnight block does (`eod_deadline = bar_time + step`, the close runs before the protective checks).
    /// Without a tick series the close is at the bar's close quote. With a series and no executable tick in the
    /// window the close is refused (`TickUnavailable`), as the Python path raises `TickExecutionUnavailable`.
    /// shortcut: a first tick exactly at the bar end is refused, since the engine cannot admit it before the next bar.
    fn close_session_end_in_bar(
        &mut self,
        bar: &qrl_execution::BarEvent,
        reason: Reason,
    ) -> Result<(), EnvError> {
        match self.dataset.ticks() {
            Some(_) => self.close_at_tick_quote(bar, reason, false)?,
            None => {
                let quote = qrl_execution::model::Quote {
                    bid: bar.close,
                    ask: bar.close,
                };
                let key = qrl_execution::EventKey {
                    time_ns: bar.key.time_ns,
                    seq: bar.key.seq + 1,
                };
                self.engine.close_at_quote_at(key, quote, reason)?;
            }
        }
        Ok(())
    }

    /// The executable tick quote of an unkeyed order at `order_ns` (`_resolve_randomized_tick_quote` without an
    /// event key): the latency is drawn from the shared stream when the bound is positive, the first tick at or after
    /// arrival is taken within the wait, and the nearest tick at or after the order is the fallback. An uncapped wait
    /// (forced liquidation) takes no fallback. The tick must lie before `window_end_ns`, so the clock admits it.
    fn tick_quote_at(
        &mut self,
        order_ns: i64,
        window_end_ns: i64,
        uncapped: bool,
    ) -> Result<(i64, qrl_execution::model::Quote), EnvError> {
        let dataset = Arc::clone(&self.dataset);
        let series = dataset.ticks().ok_or(EnvError::InvalidDataset(
            "tick execution needs the tick series",
        ))?;
        let bound = self.randomized_latency_ns;
        let latency = if bound > 0 {
            let rng = self.shared_rng.as_mut().ok_or(EnvError::NotReady(
                "the shared random stream is set at reset",
            ))?;
            rng.integers_below(bound as u64) as i64
        } else {
            0
        };
        let wait = self.tick_quote_wait_ns;
        let arrival = order_ns + latency;
        let timed = series.ts_ns.partition_point(|&ts| ts < arrival);
        let index = match series.ts_ns.get(timed) {
            Some(&tick) if uncapped || tick - arrival <= wait => Some(timed),
            _ if uncapped => None,
            _ => {
                let nearest = series.ts_ns.partition_point(|&ts| ts < order_ns);
                match series.ts_ns.get(nearest) {
                    Some(&tick) if tick - order_ns <= wait => Some(nearest),
                    _ => None,
                }
            }
        };
        let index = index.ok_or(EnvError::TickUnavailable(
            "no executable quote within the tick quote wait",
        ))?;
        let tick_ns = series.ts_ns[index];
        if tick_ns >= window_end_ns {
            return Err(EnvError::TickUnavailable(
                "the executable tick lies beyond the event window (not ported)",
            ));
        }
        let quote = qrl_execution::model::Quote {
            bid: series.bid[index].round() as i64,
            ask: series.ask[index].round() as i64,
        };
        Ok((tick_ns, quote))
    }

    /// Adverse tick slippage in ticks for a market exit against `reference_ticks`, capped at `market_slippage_ticks`.
    /// Mirrors `trading.execution.quotes.adverse_points_vs_reference` (closing) + per-fill cap.
    fn tick_exit_slippage(&self, quote: Quote, reference_ticks: i64) -> i64 {
        let cap = self.spec.execution.market_slippage_ticks;
        if cap <= 0 {
            return 0;
        }
        let lots = self.engine.account().position().lots();
        let adverse = if lots > 0 {
            reference_ticks - quote.bid
        } else {
            quote.ask - reference_ticks
        };
        adverse.max(0).min(cap)
    }

    /// Closes the open position at the executable tick quote of `bar` (order at its open, inside its window).
    fn close_at_tick_quote(
        &mut self,
        bar: &qrl_execution::BarEvent,
        reason: Reason,
        uncapped: bool,
    ) -> Result<(), EnvError> {
        let (time_ns, quote) = self.tick_quote_at(bar.key.time_ns, bar.close_time_ns, uncapped)?;
        // The close sorts after every admitted key: a breach close follows the bar's own fills in the same step.
        let key = self.after_last_key(qrl_execution::EventKey {
            time_ns,
            seq: bar.key.seq + 1,
        })?;
        let slippage = self.tick_exit_slippage(quote, bar.close);
        self.engine
            .close_at_quote_with_slippage_at(key, quote, reason, slippage)?;
        Ok(())
    }

    /// Whether bar `index` is the last bar of its session: the last bar of the data, or the bar before a
    /// change of session id. False without session identifiers.
    fn is_session_boundary(&self, index: usize) -> bool {
        if !self.dataset.has_sessions() {
            return false;
        }
        if index + 1 >= self.dataset.len() {
            return true;
        }
        self.dataset.session_id(index) != self.dataset.session_id(index + 1)
    }

    /// Sets the stop reference level of the next entry (Python `entry_sl_ref_price`), in ticks. It is
    /// consumed when that entry fills. `None` leaves the entry without a reference.
    pub fn set_entry_reference(&mut self, reference_ticks: Option<i64>) {
        self.pending_reference_ticks = reference_ticks;
    }

    /// Sets the exit layer. Validated once; not part of the snapshot.
    pub fn set_exit_layer(&mut self, layer: crate::exits::ExitLayer) -> Result<(), EnvError> {
        layer.validate()?;
        if layer.tick_exits && self.dataset.ticks().is_none() {
            return Err(EnvError::InvalidSpec(
                "tick exits need the dataset's tick series",
            ));
        }
        if let Some(columns) = layer.swing {
            let columns_in_width = [Some(columns.high), Some(columns.low), columns.close]
                .into_iter()
                .flatten()
                .all(|column| column < self.spec.feature_width);
            if !columns_in_width {
                return Err(EnvError::InvalidSpec(
                    "swing columns must lie inside the feature width",
                ));
            }
        }
        self.exit_layer = Some(layer);
        Ok(())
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
        if let Some(fraction) = policy.guardrail_per_trade_fraction {
            if !fraction.is_finite() || fraction < 0.0 {
                return Err(EnvError::InvalidSpec(
                    "per-trade fraction must be finite and non-negative",
                ));
            }
        }
        if !policy.max_room_risk_frac.is_finite()
            || policy.max_room_risk_frac < 0.0
            || policy.max_room_risk_frac > 1.0
        {
            return Err(EnvError::InvalidSpec(
                "max_room_risk_frac must be in [0, 1]",
            ));
        }
        self.risk_policy = Some(policy);
        Ok(())
    }

    /// Resolves a sized entry to lots at the decision: the risk budget, then the lots that fit it
    /// at the next bar's executable quote (ask for a long, bid for a short), as the Python
    /// environment sizes entries. Zero lots is refused as an invalid action.
    /// Resolves a decided policy action: the categorical index gives the direction, the risk fraction and the
    /// reward-to-risk ratio; the stop is the decision bar's swing less or plus the buffer; the target is the
    /// fill's entry plus `rr` times the stop distance, as `compute_sl_tp_from_structure` sets it. Anything
    /// that does not give a valid stop (no swing, or a stop not on the adverse side) is a hold.
    fn resolve_decided(&mut self, action: Action) -> Result<Action, EnvError> {
        let Action::Decided {
            index,
            stop_buffer_ticks,
            risk_frac_low,
            risk_frac_high,
            rr_low,
            rr_high,
            modes,
        } = action
        else {
            return Ok(action);
        };
        if modes.tp.is_some()
            && self
                .exit_layer
                .and_then(|layer| layer.take_profit)
                .is_none()
        {
            return Err(EnvError::InvalidAction(
                "an explicit take-profit mode needs the take-profit rule",
            ));
        }
        if modes.ema_exit && self.exit_layer.and_then(|layer| layer.ema).is_none() {
            return Err(EnvError::InvalidAction("an EMA exit needs the EMA rule"));
        }
        let decision = crate::intent::decode_discrete20(
            index,
            (risk_frac_low, risk_frac_high),
            (rr_low, rr_high),
        )
        .map_err(|_| EnvError::InvalidAction("categorical action outside 0..=19"))?;
        let open_lots = self.engine.account().position().lots();
        if decision.direction == 0 {
            // The exit action (index 19) closes an open position at the next bar's quote and enters nothing.
            if index == 19 && open_lots != 0 {
                self.request_close_next(self.current)?;
            }
            return Ok(Action::Hold);
        }
        // The scalar entry gates (`entry_gate::gate_discrete_action`) decide whether the decided direction may
        // enter. The native step has no entry state machine, strategy or pending order, so those inputs are
        // off; the session boundary and the overnight block are on.
        let overnight_block = self.exit_layer.is_some_and(|layer| layer.session_end);
        let boundary = self.is_session_boundary(self.current);
        let news_blocked = self.dataset.news_blocked(self.current);
        let machine_state = self
            .entry_machine
            .as_ref()
            .map(|machine| gate_state(machine.state()));
        let dataset_len = self.dataset.len() as i64;
        let machine = self.entry_machine.as_mut();
        let gate = crate::entry_gate::gate_discrete_action(
            crate::entry_gate::GateInput {
                direction: decision.direction,
                risk_frac: decision.risk_frac,
                strategy_actions: false,
                trade_setup_actions: false,
                block_overnight: overnight_block,
                machine: machine_state,
                action_requested: true,
                pending: false,
                boundary,
                open_blackout: false,
                session_cap_reached: false,
                cooldown_active: false,
                manipulation_locked: false,
                fill: crate::entry_gate::FillCheck {
                    fill_idx: dataset_len,
                    n_bars: dataset_len,
                    ny_indices: &[],
                    session_ids: None,
                    session_id: 0,
                },
                strategy_refusal: None,
                news_blocked,
            },
            // A candidate armed by the machine fixes the direction (Python `request_trigger`).
            || {
                machine
                    .and_then(|machine| machine.request_trigger())
                    .map(|candidate| candidate.direction() as i8)
            },
        );
        if gate.direction == 0 {
            return Ok(Action::Hold);
        }
        // An open position in the decided direction is not added to (Python `_open_entry_position` returns with a
        // position open). An opposing one is closed at the entry's quote, before the entry (`_close_opposing_position`).
        if open_lots != 0 {
            if (open_lots > 0) == (gate.direction > 0) {
                return Ok(Action::Hold);
            }
            self.request_close_next(self.current)?;
        }
        let columns =
            self.exit_layer
                .and_then(|layer| layer.swing)
                .ok_or(EnvError::InvalidAction(
                    "a decided entry needs the swing columns",
                ))?;
        let next = self.current + 1;
        if next >= self.dataset.len() {
            return Err(EnvError::InvalidAction(
                "no next bar to fill a decided entry",
            ));
        }
        let long = gate.direction > 0;
        let tick = self.spec.tick_size_price;
        // The strategy's stop reference (distribution sweep, or PO3 manipulation) when its levels are attached.
        let strategy_stop = self
            .dataset
            .structure_levels(self.current)
            .and_then(|levels| {
                let side = if long { 1 } else { -1 };
                if self.distribution_config.is_some() {
                    crate::structure_reads::distribution_sl_reference(
                        side,
                        levels.sweep_low_level,
                        levels.sweep_high_level,
                    )
                } else if self.dataset.po3_flags(self.current).is_some() {
                    crate::structure_reads::po3_sl_reference(
                        side,
                        levels.po3_manipulation_low,
                        levels.po3_manipulation_high,
                    )
                } else {
                    None
                }
            });
        let bar = *self.dataset.bar(next);
        let spread = bar
            .spread_ticks
            .unwrap_or(self.spec.execution.default_spread_ticks);
        let entry_ticks = if long { bar.open + spread } else { bar.open };
        // Production (`_build_entry_levels`) requires the raw swing beyond the entry (`last_swing_low < entry` long,
        // `last_swing_high > entry` short) before the buffer, and the buffered stop to be beyond it; a swing that
        // is not beyond the entry is no entry, the opposing close still happens.
        let mut levels_valid = true;
        let stop_ticks = if let Some(reference) = strategy_stop {
            (reference / tick).round() as i64
        } else {
            let row = self.dataset.feature_row(self.current);
            let swing = if long {
                row.get(columns.low)
            } else {
                row.get(columns.high)
            }
            .copied()
            .filter(|value| value.is_finite());
            let Some(swing) = swing else {
                return Ok(Action::Hold);
            };
            let swing_ticks = (swing / tick).round() as i64;
            levels_valid = if long {
                swing_ticks < entry_ticks
            } else {
                swing_ticks > entry_ticks
            };
            if long {
                swing_ticks - stop_buffer_ticks
            } else {
                swing_ticks + stop_buffer_ticks
            }
        };
        let adverse = if long {
            stop_ticks < entry_ticks
        } else {
            stop_ticks > entry_ticks
        };
        let distance = (entry_ticks - stop_ticks).abs();
        if !levels_valid || !adverse || distance == 0 {
            return Ok(Action::Hold);
        }
        let reach = (decision.rr_ratio * distance as f64).round() as i64;
        let target_ticks = if long {
            entry_ticks + reach
        } else {
            entry_ticks - reach
        };
        // The entry is submitted: an armed candidate is now in position (Python `mark_position_opened`).
        if let Some(machine) = self.entry_machine.as_mut() {
            machine
                .mark_position_opened()
                .map_err(|_| EnvError::InvalidAction("entry machine refused the open"))?;
        }
        self.pending_rr = Some(decision.rr_ratio);
        Ok(Action::EnterSized {
            side: if long { Side::Buy } else { Side::Sell },
            risk_input: decision.risk_frac,
            stop_ticks,
            target_ticks,
            modes,
        })
    }

    /// Lots of a sized entry at `entry_ticks` for the stop: the risk budget of the policy, fitted to the stop
    /// distance with the modelled execution reserve (`compute_lots_with_execution_reserve`).
    fn size_lots(
        &self,
        risk_input: f64,
        stop_ticks: i64,
        entry_ticks: i64,
    ) -> Result<i64, EnvError> {
        let policy = self
            .risk_policy
            .ok_or(EnvError::InvalidAction("a sized entry needs a risk policy"))?;
        let execution = self.spec.execution;
        let tick = self.spec.tick_size_price;
        let entry_price = entry_ticks as f64 * tick;
        let sl_price = stop_ticks as f64 * tick;
        let point_value =
            (execution.cents_per_tick_per_lot as f64 / MONEY_UNITS_PER_USD as f64) / tick;
        let equity = self.equity_cents as f64 / MONEY_UNITS_PER_USD as f64;
        let mut budget = match self.spec.repeated_payout {
            Some(payout) => self.repeated_payout_budget_usd(payout, &policy, risk_input, equity)?,
            None => {
                let guardrail_limit = self.guardrail_per_trade_limit_usd(&policy, equity);
                crate::sizing::risk_budget_usd(crate::sizing::RiskBudgetInput {
                    mode: policy.mode,
                    risk_frac: risk_input,
                    equity,
                    fixed_risk_usd: policy.fixed_risk_usd,
                    risk_band_max_usd: policy.risk_band_max_usd,
                    risk_frac_low: policy.risk_frac_low,
                    risk_frac_high: policy.risk_frac_high,
                    max_loss_per_trade_usd: policy.max_loss_per_trade_usd,
                    guardrail_per_trade_limit_usd: guardrail_limit,
                })
                .map_err(EnvError::InvalidAction)?
            }
        };
        if self.spec.repeated_payout.is_some() && policy.max_room_risk_frac > 0.0 {
            budget = budget.min(self.guardrail_per_trade_limit_usd(&policy, equity));
        }
        let reserve_per_lot = crate::sizing::modeled_execution_reserve_usd(
            1.0,
            execution.protective_slippage_ticks as f64 * tick,
            execution.commission_cents_per_lot as f64 / MONEY_UNITS_PER_USD as f64,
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
        // Zero: the budget cannot afford the minimum lot (the sizing returns exactly 0.0 for that).
        if lots == 0.0 {
            return Ok(0);
        }
        let whole = lots.round();
        if (lots - whole).abs() > 1e-9 || whole < 1.0 {
            return Err(EnvError::InvalidAction(
                "sized lots are below the minimum lot",
            ));
        }
        Ok(whole as i64)
    }

    fn guardrail_per_trade_limit_usd(
        &self,
        policy: &crate::sizing::RiskPolicy,
        equity: f64,
    ) -> f64 {
        let base_limit = match policy.guardrail_per_trade_fraction {
            Some(fraction) => equity.max(0.0) * fraction,
            None => policy.guardrail_per_trade_limit_usd,
        };
        if policy.max_room_risk_frac <= 0.0 {
            return base_limit;
        }
        let day = self.spec.day_accounting;
        let daily_limit = day.and_then(|d| d.daily_loss_limit_cents).unwrap_or(0) as f64
            / MONEY_UNITS_PER_USD as f64;
        let daily_anchor = self.daily_anchor_cents(day) as f64 / MONEY_UNITS_PER_USD as f64;
        let daily_capacity = (equity - (daily_anchor - daily_limit)).max(0.0);
        let room = match self
            .spec
            .breach
            .and_then(|breach| self.max_loss_floor_cents(&breach))
        {
            Some(floor) => {
                let account_capacity =
                    (equity - floor as f64 / MONEY_UNITS_PER_USD as f64).max(0.0);
                daily_capacity.min(account_capacity)
            }
            None => daily_capacity,
        };
        base_limit.min(policy.max_room_risk_frac * room)
    }

    /// Dollar risk of a sized entry under the repeated-payout policy (Python `_risk_budget_usd` on the repeated branch,
    /// then `_compute_lots_for`, which applies neither the per-trade loss cap nor the guardrail): the agent's fraction
    /// of equity, approved against the policy cap, the daily capacity, the account capacity and the execution reserve
    /// (`approve_dynamic_risk`). The dollar band is refused at build time, so it is not handled here.
    fn repeated_payout_budget_usd(
        &self,
        payout: PayoutSpec,
        policy: &crate::sizing::RiskPolicy,
        risk_input: f64,
        equity: f64,
    ) -> Result<f64, EnvError> {
        if policy.mode == crate::sizing::RiskMode::DollarBand {
            return Err(EnvError::InvalidAction(
                "repeated payout with the dollar-band risk mode is not ported",
            ));
        }
        let breach = self.spec.breach.ok_or(EnvError::InvalidSpec(
            "repeated payout needs the breach latch",
        ))?;
        let day = self.spec.day_accounting;
        // Python `remaining_daily_capacity`: the limit is zero when the daily guard is disabled.
        let daily_limit = day.and_then(|day| day.daily_loss_limit_cents).unwrap_or(0) as f64
            / MONEY_UNITS_PER_USD as f64;
        let daily_anchor = self.daily_anchor_cents(day) as f64 / MONEY_UNITS_PER_USD as f64;
        let daily_capacity = (equity - (daily_anchor - daily_limit)).max(0.0);
        let floor = self
            .max_loss_floor_cents(&breach)
            .ok_or(EnvError::InvalidSpec(
                "repeated payout needs a maximum-loss floor",
            ))? as f64
            / MONEY_UNITS_PER_USD as f64;
        let account_capacity = (equity - floor).max(0.0);
        let requested = (equity * risk_input).max(0.0);
        let policy_cap = (equity * payout.max_agent_risk_frac)
            .max(0.0)
            .min(daily_capacity)
            .min(account_capacity);
        let reserve = payout.execution_reserve_usd.max(0.0);
        Ok(requested.min((policy_cap - reserve).max(0.0)).max(0.0))
    }

    fn resolve_sized(&self, action: Action) -> Result<Action, EnvError> {
        let Action::EnterSized {
            side,
            risk_input,
            stop_ticks,
            target_ticks,
            ..
        } = action
        else {
            return Ok(action);
        };
        let next = self.current + 1;
        if next >= self.dataset.len() {
            return Err(EnvError::InvalidAction("no next bar to fill a sized entry"));
        }
        let bar = *self.dataset.bar(next);
        let spread = bar
            .spread_ticks
            .unwrap_or(self.spec.execution.default_spread_ticks);
        let entry_ticks = match side {
            Side::Buy => bar.open + spread,
            Side::Sell => bar.open,
        };
        let lots = self.size_lots(risk_input, stop_ticks, entry_ticks)?;
        Ok(Action::Enter {
            side,
            lots,
            stop_ticks,
            target_ticks,
        })
    }

    /// Decodes and places a trade-setup action on the current bar (`trade_setup`). A market entry is priced at the
    /// next open quote; a limit entry at its limit, resting from the decision bar's close. Returns the entry as an
    /// `Enter` (sized at its entry price), with the placed modes, or a hold.
    fn resolve_trade_setup(
        &mut self,
        raw: &[f32],
    ) -> Result<(Action, Option<crate::exits::TradeModes>), EnvError> {
        let tick = self.spec.tick_size_price;
        let current = self.current;
        let next = current + 1;
        if next >= self.dataset.len() {
            return Err(EnvError::InvalidAction(
                "no next bar to fill a trade-setup entry",
            ));
        }
        let next_bar = *self.dataset.bar(next);
        let decision_bar = *self.dataset.bar(current);
        let spread = next_bar
            .spread_ticks
            .unwrap_or(self.spec.execution.default_spread_ticks);
        let ask = (next_bar.open + spread) as f64 * tick;
        let bid = next_bar.open as f64 * tick;
        let close = decision_bar.close as f64 * tick;
        let inputs = self.trade_setup.as_ref().ok_or(EnvError::InvalidAction(
            "a trade-setup action needs the trade-setup inputs",
        ))?;
        let placed = match crate::trade_setup::resolve(inputs, current, raw, ask, bid, close)? {
            crate::trade_setup::Resolution::Hold => return Ok((Action::Hold, None)),
            crate::trade_setup::Resolution::RefusedLimit { long, limit } => {
                self.rest_refused_limit(long, limit)?;
                return Ok((Action::Hold, None));
            }
            crate::trade_setup::Resolution::Entry(placed) => *placed,
        };
        let side = if placed.long { Side::Buy } else { Side::Sell };
        let stop_ticks = (placed.stop_price / tick).round() as i64;
        let limit_ticks = placed.limit.map(|plan| (plan.price / tick).round() as i64);
        let entry_ticks = limit_ticks.unwrap_or(if placed.long {
            next_bar.open + spread
        } else {
            next_bar.open
        });
        let adverse = if placed.long {
            stop_ticks < entry_ticks
        } else {
            stop_ticks > entry_ticks
        };
        if !adverse || stop_ticks == entry_ticks {
            // A limit whose stop is not on the adverse side is refused at its fill, so it still rests.
            if let Some(plan) = placed.limit {
                self.rest_refused_limit(placed.long, plan)?;
            }
            return Ok((Action::Hold, None));
        }
        let legs: Vec<(i64, f64)> = placed
            .legs
            .iter()
            .map(|leg| ((leg.price / tick).round() as i64, leg.fraction))
            .collect();
        let Some(&(first_target, _)) = legs.first() else {
            return Err(EnvError::InvalidAction("the placed order has no target"));
        };
        let lots = self.size_lots(placed.risk_frac, stop_ticks, entry_ticks)?;
        let (submit_ns, expires_ns) = match placed.limit {
            Some(plan) => {
                if self.dataset.ticks().is_none() {
                    return Err(EnvError::InvalidAction(
                        "a limit entry needs the tick series",
                    ));
                }
                let submit = decision_bar.close_time_ns;
                let duration = decision_bar.close_time_ns - decision_bar.key.time_ns;
                (submit, Some(submit + plan.ttl_bars * duration))
            }
            None => (0, None),
        };
        // The entry's stop reference (Python `entry_sl_ref_price`), read when the trade opens (`run_guard`).
        self.pending_reference_ticks = placed
            .entry_reference
            .map(|price| (price / tick).round() as i64);
        let tp_slots = placed
            .tp_slots
            .map(|p| p.map(|price| (price / tick).round() as i64));
        self.pending_ladder = Some(PendingLadder {
            legs,
            tp_slots,
            limit: limit_ticks.map(|price_ticks| LadderLimit { price_ticks }),
            expires_ns,
            submit_ns,
            risk_frac: placed.risk_frac,
        });
        Ok((
            Action::Enter {
                side,
                lots,
                stop_ticks,
                target_ticks: first_target,
            },
            Some(placed.modes),
        ))
    }

    /// Rests a limit whose geometry is refused, on the submission window of a placed limit (the decision bar's close,
    /// for its time to live). No engine order is booked: the limit only blocks new entries until its fill tick, where
    /// it is refused (production `entry_rejected_at_limit_fill`).
    fn rest_refused_limit(
        &mut self,
        long: bool,
        plan: crate::trade_setup::LimitPlan,
    ) -> Result<(), EnvError> {
        if self.dataset.ticks().is_none() {
            return Err(EnvError::InvalidAction(
                "a limit entry needs the tick series",
            ));
        }
        // The entry gate of `apply` decides whether a request reaches the account: a resting limit (production's
        // `entry_pending`) or an open position blocks it, and a blocked request submits nothing.
        let gate_blocked = (self.engine.account().position().lots() != 0
            && self.pending_close.is_none())
            || self.engine.pending_limit().is_some()
            || self.refused_limit.is_some();
        if gate_blocked {
            return Ok(());
        }
        let decision_bar = *self.dataset.bar(self.current);
        let tick = self.spec.tick_size_price;
        let submit = decision_bar.close_time_ns;
        let duration = decision_bar.close_time_ns - decision_bar.key.time_ns;
        self.limit_submit_ns = submit;
        self.pending_ladder = None;
        self.refused_limit = Some(RefusedLimit {
            price_ticks: (plan.price / tick).round() as i64,
            expires_ns: Some(submit + plan.ttl_bars * duration),
            side: if long { Side::Buy } else { Side::Sell },
            reached: false,
        });
        Ok(())
    }

    /// Fills or cancels the resting limit of a trade-setup entry on bar `next`, from the quotes of the bar's window
    /// (zero latency, `resolve_tick_limit_execution`): the first quote in the window that reaches the limit fills at
    /// its executable side, after the bar itself. At a session boundary (`block_overnight`) the limit is cancelled
    /// first. A limit still unfilled at its expiry is cancelled.
    fn scan_limit(&mut self, next: usize) -> Result<(), EnvError> {
        let (price_ticks, expires_ns, side, refused) = match self.engine.pending_limit() {
            Some((limit, expires, side)) => (limit.price_ticks, expires, side, false),
            None => match self.refused_limit {
                Some(refused) => (refused.price_ticks, refused.expires_ns, refused.side, true),
                None => return Ok(()),
            },
        };
        let bar = *self.dataset.bar(next);
        let seq = bar
            .key
            .seq
            .checked_add(2)
            .ok_or(EnvError::InvalidDataset("event sequence overflow"))?;
        if self.exit_layer.is_some_and(|layer| layer.session_end) && self.is_session_boundary(next)
        {
            if refused {
                // Production cancels the pending limit at the boundary; a refused limit has no engine order.
                self.refused_limit = None;
                return Ok(());
            }
            let after = EventKey {
                time_ns: bar.key.time_ns,
                seq: bar.key.seq + 1,
            };
            self.engine
                .cancel_pending_at(after, Reason::SessionEndBeforeFill)?;
            return Ok(());
        }
        let through = self
            .trade_setup
            .as_ref()
            .is_some_and(|inputs| inputs.placement.require_trade_through);
        let start = self.limit_submit_ns.max(bar.key.time_ns);
        let mut end = bar.close_time_ns;
        if let Some(expiry) = expires_ns {
            end = end.min(expiry.saturating_add(1));
        }
        if let Some(series) = self.dataset.ticks() {
            let lo = series.ts_ns.partition_point(|&ts| ts < start);
            let hi = series.ts_ns.partition_point(|&ts| ts < end);
            for index in lo..hi {
                let bid = series.bid[index].round() as i64;
                let ask = series.ask[index].round() as i64;
                let reached = match (side, through) {
                    (Side::Buy, false) => ask <= price_ticks,
                    (Side::Buy, true) => ask < price_ticks,
                    (Side::Sell, false) => bid >= price_ticks,
                    (Side::Sell, true) => bid > price_ticks,
                };
                if reached {
                    if refused {
                        // Refused at this tick (production `entry_rejected_at_limit_fill`): nothing enters the account.
                        if let Some(refused_limit) = self.refused_limit.as_mut() {
                            refused_limit.reached = true;
                        }
                        return Ok(());
                    }
                    let key = EventKey {
                        time_ns: series.ts_ns[index],
                        seq,
                    };
                    self.engine
                        .fill_limit_at(key, qrl_execution::model::Quote { bid, ask })?;
                    if self.engine.account().position().lots() == 0 {
                        // Refused at its fill (protection side): production's pending limit still blocks the request
                        // of the next step, and is refused there (`entry_rejected_at_limit_fill`).
                        self.refused_limit = Some(RefusedLimit {
                            price_ticks,
                            expires_ns: None,
                            side,
                            reached: true,
                        });
                    } else {
                        self.limit_fill_bar = Some(next);
                    }
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Cancels the resting limit when its inclusive expiry is at or before the close of bar `index` (production
    /// `expiry <= bar_time + 1 min`), at the expiry's time. The cancel runs at the start of the decision on that bar.
    fn expire_limit_on_decision_bar(&mut self, index: usize) -> Result<(), EnvError> {
        let Some((_, Some(expiry), _)) = self.engine.pending_limit() else {
            // A refused limit has no engine order: at its expiry it only stops blocking new entries. One already
            // reached its fill tick is refused by the gate of the step that follows, so it is not expired here.
            if self
                .refused_limit
                .as_ref()
                .filter(|refused| !refused.reached)
                .and_then(|refused| refused.expires_ns)
                .is_some_and(|expiry| expiry <= self.dataset.bar(index).close_time_ns)
            {
                self.refused_limit = None;
            }
            return Ok(());
        };
        let bar = *self.dataset.bar(index);
        if expiry > bar.close_time_ns {
            return Ok(());
        }
        let seq = bar
            .key
            .seq
            .checked_add(2)
            .ok_or(EnvError::InvalidDataset("event sequence overflow"))?;
        // Keyed at the decision bar's time, after its own events: the expiry can equal the next bar's start, whose
        // own event must still follow the cancel.
        let key = self.after_last_key(EventKey {
            time_ns: bar.key.time_ns,
            seq,
        })?;
        self.engine.cancel_pending_at(key, Reason::Expired)?;
        Ok(())
    }

    /// `key` if it is after the last admitted event, else the first key after it at the same or a later time. A
    /// cancellation on a bar can follow a protection or fill already admitted at that bar's timestamp.
    fn after_last_key(&self, key: EventKey) -> Result<EventKey, EnvError> {
        let Some(last) = self.engine.last_key() else {
            return Ok(key);
        };
        if key.time_ns > last.time_ns || (key.time_ns == last.time_ns && key.seq > last.seq) {
            return Ok(key);
        }
        let seq = last
            .seq
            .checked_add(1)
            .ok_or(EnvError::InvalidDataset("event sequence overflow"))?;
        Ok(EventKey {
            time_ns: key.time_ns.max(last.time_ns),
            seq,
        })
    }

    /// Places a strategy entry on the current bar (`strategy_actions`): the caller's direction and fractions go to
    /// `place_strategy_order`; the entry is priced at the next open quote and sized by the decision's risk fraction.
    fn resolve_strategy(
        &mut self,
        direction: i8,
        sl_fraction: f64,
        tp_fraction: f64,
        ema_exit: bool,
        risk_frac: f64,
    ) -> Result<(Action, Option<crate::exits::TradeModes>), EnvError> {
        let tick = self.spec.tick_size_price;
        let current = self.current;
        let next = current + 1;
        if next >= self.dataset.len() {
            return Err(EnvError::InvalidAction(
                "no next bar to fill a strategy entry",
            ));
        }
        let next_bar = *self.dataset.bar(next);
        let spread = next_bar
            .spread_ticks
            .unwrap_or(self.spec.execution.default_spread_ticks);
        let ask = (next_bar.open + spread) as f64 * tick;
        let bid = next_bar.open as f64 * tick;
        // An open position in the decided direction is not added to. An opposing one is closed at the next open before
        // the entry is placed, whether or not the entry then places (Python `_close_opposing_position` runs before the
        // geometry in `_try_enter_position`).
        let open_lots = self.engine.account().position().lots();
        if open_lots != 0 {
            if (open_lots > 0) == (direction > 0) {
                return Ok((Action::Hold, None));
            }
            self.request_close_next(current)?;
        }
        let inputs = self.trade_setup.as_ref().ok_or(EnvError::InvalidAction(
            "a strategy action needs the placement inputs",
        ))?;
        let placed = match crate::trade_setup::resolve_strategy(
            inputs,
            current,
            i64::from(direction),
            sl_fraction,
            tp_fraction,
            ema_exit,
            ask,
            bid,
        )? {
            // Strategy-path resolutions never refuse a limit: that refusal belongs to the trade-setup path.
            crate::trade_setup::Resolution::Hold
            | crate::trade_setup::Resolution::RefusedLimit { .. } => {
                return Ok((Action::Hold, None))
            }
            crate::trade_setup::Resolution::Entry(placed) => *placed,
        };
        let side = if placed.long { Side::Buy } else { Side::Sell };
        let stop_ticks = (placed.stop_price / tick).round() as i64;
        let entry_ticks = if placed.long {
            next_bar.open + spread
        } else {
            next_bar.open
        };
        let adverse = if placed.long {
            stop_ticks < entry_ticks
        } else {
            stop_ticks > entry_ticks
        };
        if !adverse || stop_ticks == entry_ticks {
            return Ok((Action::Hold, None));
        }
        let legs: Vec<(i64, f64)> = placed
            .legs
            .iter()
            .map(|leg| ((leg.price / tick).round() as i64, leg.fraction))
            .collect();
        let Some(&(first_target, _)) = legs.first() else {
            return Err(EnvError::InvalidAction("the placed order has no target"));
        };
        let lots = self.size_lots(risk_frac, stop_ticks, entry_ticks)?;
        // The entry's stop reference (Python `entry_sl_ref_price`), read when the trade opens (`run_guard`).
        self.pending_reference_ticks = placed
            .entry_reference
            .map(|price| (price / tick).round() as i64);
        let tp_slots = placed
            .tp_slots
            .map(|p| p.map(|price| (price / tick).round() as i64));
        self.pending_ladder = Some(PendingLadder {
            legs,
            tp_slots,
            limit: None,
            expires_ns: None,
            submit_ns: 0,
            risk_frac,
        });
        Ok((
            Action::Enter {
                side,
                lots,
                stop_ticks,
                target_ticks: first_target,
            },
            Some(placed.modes),
        ))
    }

    /// Attaches the trade-setup inputs (decoding and placement) for every decision bar. Before the first reset.
    /// Attaches the NY decision bar indices, strictly increasing and inside the dataset. Only before the first reset.
    /// Without them every bar is a decision bar.
    pub fn set_ny_indices(&mut self, indices: Vec<usize>) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the NY indices must be attached before reset",
            ));
        }
        if indices.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(EnvError::InvalidDataset(
                "NY indices must be strictly increasing",
            ));
        }
        if indices
            .last()
            .is_some_and(|&last| last >= self.dataset.len())
        {
            return Err(EnvError::InvalidDataset(
                "an NY index is outside the dataset",
            ));
        }
        self.ny_indices = Some(indices);
        Ok(())
    }

    /// Attaches the per-bar sweep inputs (one per dataset bar), for the sweep composite. Only before the first reset.
    pub fn set_sweep_inputs(&mut self, bars: Vec<crate::reward::SweepBar>) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the sweep inputs must be attached before reset",
            ));
        }
        if bars.len() != self.dataset.len() {
            return Err(EnvError::InvalidDataset(
                "sweep inputs must hold one row per bar",
            ));
        }
        self.sweep_inputs = Some(bars);
        Ok(())
    }

    /// Attaches the per-bar weighted strategy-reward bonuses `(long_bonus, short_bonus)` before the first reset.
    pub fn set_strategy_reward_inputs(&mut self, rows: Vec<(f64, f64)>) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "strategy reward inputs must be attached before reset",
            ));
        }
        if rows.len() != self.dataset.len() {
            return Err(EnvError::InvalidDataset(
                "strategy reward inputs length does not match dataset length",
            ));
        }
        if rows
            .iter()
            .any(|(long_b, short_b)| !long_b.is_finite() || !short_b.is_finite())
        {
            return Err(EnvError::InvalidDataset(
                "strategy reward inputs must be finite",
            ));
        }
        self.strategy_reward_inputs = Some(rows);
        Ok(())
    }

    /// Attaches the peak drawdown rules: the intraday fraction of the account peak (zero disables) and the
    /// end-of-day dollar limit (zero disables). Only before the first reset.
    pub fn set_peak_dd(&mut self, intraday_fraction: f64, eod_usd: f64) -> Result<(), EnvError> {
        if !matches!(self.phase, Phase::Unstarted) {
            return Err(EnvError::NotReady(
                "the peak drawdown rules must be attached before reset",
            ));
        }
        if !intraday_fraction.is_finite()
            || intraday_fraction < 0.0
            || !eod_usd.is_finite()
            || eod_usd < 0.0
        {
            return Err(EnvError::InvalidAction(
                "peak drawdown limits must be finite and non-negative",
            ));
        }
        self.peak_dd = Some(PeakDd {
            intraday_fraction,
            eod_usd,
        });
        Ok(())
    }

    /// The first NY decision bar after `after`, when the NY indices are attached.
    fn next_decision(&self, after: usize) -> Option<usize> {
        let indices = self.ny_indices.as_ref()?;
        indices
            .get(indices.partition_point(|&index| index <= after))
            .copied()
    }

    pub fn set_trade_setup(
        &mut self,
        inputs: crate::trade_setup::TradeSetupInputs,
    ) -> Result<(), EnvError> {
        if !self.is_unstarted() {
            return Err(EnvError::NotReady(
                "trade-setup inputs must be attached before reset",
            ));
        }
        if inputs.bars.len() != self.dataset.len() {
            return Err(EnvError::InvalidSpec(
                "one placement row is needed for every bar",
            ));
        }
        self.trade_setup = Some(inputs);
        Ok(())
    }

    /// The breach judged on the decision bar's mark, before the decision and the guard exits fill (Python
    /// `_enforce_step_constraints` precedes `_execute_step_action`). A breach cancels the decision. An open position
    /// closes at the next bar's open in bar mode, and in the step's tail at the next bar's first tick in tick mode
    /// (D-97).
    fn pre_fill_breach(
        &mut self,
        entry_ns_on_bar: Option<i64>,
    ) -> Result<Option<BreachReason>, EnvError> {
        let tick_mode = self.exit_layer.is_some_and(|layer| layer.tick_exits);
        let current = self.current;
        let bar = *self.dataset.bar(current);
        let decision_quote = self.engine.close_quote_of(&MarketEvent::Bar(bar))?;
        // Python marks the open position at the decision bar's close before any decision or guard exit fills, so the
        // peak sees that mark even when the decision then closes the position at the next open. The mark is not a
        // ledger entry: the ledger holds the fills and the marks of the next bar, as before.
        let mark = self.engine.equity_at_quote(decision_quote)? - self.withdrawn_cents;
        let lots = self.engine.account().position().lots();
        if lots != 0 {
            self.peak_cents = self.peak_cents.max(mark);
        }
        if self.year_failed {
            return Ok(None);
        }
        // Match Python's risk_account: check both OHLC extremes when the position was open for the
        // full bar (`entry_timestamp <= bar_time`), without mutating the persistent peak_cents.
        let full_bar_open = entry_ns_on_bar.is_none_or(|entry_ns| entry_ns <= bar.key.time_ns);
        let reason = if lots != 0 && full_bar_open {
            let spread = bar
                .spread_ticks
                .unwrap_or(self.spec.execution.default_spread_ticks);
            let (fav_bid, adv_bid) = if lots > 0 {
                (bar.high, bar.low)
            } else {
                (bar.low, bar.high)
            };
            let fav_quote = Quote {
                bid: fav_bid,
                ask: fav_bid + spread,
            };
            let adv_quote = Quote {
                bid: adv_bid,
                ask: adv_bid + spread,
            };
            let fav_eq = self.engine.equity_at_quote(fav_quote)? - self.withdrawn_cents;
            let adv_eq = self.engine.equity_at_quote(adv_quote)? - self.withdrawn_cents;
            let risk_peak = self.peak_cents.max(fav_eq).max(adv_eq);
            self.breach_reason_at(adv_eq, risk_peak)
        } else {
            self.breach_reason_at(mark, self.peak_cents.max(mark))
        };
        if reason.is_some() {
            // Tick mode: an open position's forced close fills at the next bar's first tick, in the tail of this step.
            if self.engine.account().position().lots() != 0 && !tick_mode {
                let next = *self.dataset.bar(current + 1);
                self.engine
                    .close_at_next_open(MarketEvent::Bar(next), Reason::ForcedExit)?;
            }
            let key = self.after_last_key(EventKey {
                time_ns: self.dataset.bar(current).key.time_ns,
                seq: 0,
            })?;
            self.engine
                .cancel_pending_at(key, Reason::SessionBlockedBeforeFill)?;
        }
        Ok(reason)
    }

    /// Requests a manual close of the open position at the next bar's executable quote: the next bar's open in
    /// bar mode (applied now), the next bar's first quote tick in tick mode (applied in that bar's step, before
    /// any entry fill). The last bar closes at its last quote.
    fn request_close_next(&mut self, index: usize) -> Result<(), EnvError> {
        if index + 1 < self.dataset.len() && self.exit_layer.is_some_and(|layer| layer.tick_exits) {
            self.pending_close = Some(Reason::ManualClose);
        } else if index + 1 < self.dataset.len() {
            let following = MarketEvent::Bar(*self.dataset.bar(index + 1));
            self.engine
                .close_at_next_open(following, Reason::ManualClose)?;
        } else {
            self.engine.close_at_last_quote(Reason::ManualClose)?;
        }
        Ok(())
    }

    /// The protective exits of the decision bar, in the step that decides on it (Python `_check_sl_tp`). Bar mode
    /// checks the bar's range. Tick mode searches the bar's quote ticks, from the entry's fill when the entry filled on
    /// this bar, and books the first crossing tick at its own quote.
    fn protect_decision_bar(&mut self, current: usize) -> Result<(), EnvError> {
        // A limit that filled on this bar is not protected by it: the fill is booked after the bar's check.
        if self.limit_fill_bar.take() == Some(current) {
            self.entry_on_decision_bar = None;
            return Ok(());
        }
        let entry_ns = self.entry_on_decision_bar.take();
        if self.engine.account().position().lots() == 0 {
            return Ok(());
        }
        let bar = *self.dataset.bar(current);
        if !self.exit_layer.is_some_and(|layer| layer.tick_exits) {
            self.engine.protect_at(MarketEvent::Bar(bar))?;
            return Ok(());
        }
        let mut range_only = false;
        if let Some(series) = self.dataset.ticks() {
            let lots = self.engine.account().position().lots();
            let direction: i8 = if lots > 0 { 1 } else { -1 };
            let stop = self.engine.active_stop_ticks();
            let target = self.engine.active_target_ticks();
            // A stop or target is searched from the entry's own fill time when the entry filled on this bar.
            let search_bar = match entry_ns {
                Some(entry) => qrl_execution::BarEvent {
                    key: qrl_execution::EventKey {
                        time_ns: bar.key.time_ns.max(entry),
                        ..bar.key
                    },
                    ..bar
                },
                None => bar,
            };
            let hit = crate::exits::resolve_tick_exit_latency(
                series,
                &search_bar,
                direction,
                stop,
                target,
                self.seed as i64,
                self.randomized_latency_ns,
                Some(self.tick_quote_wait_ns),
            )?;
            if let Some(hit) = hit {
                // The engine prices in whole ticks: a sub-tick quote is rounded to the nearest tick
                // (shortcut: the fractional part of the tick quote is lost).
                let quote = qrl_execution::model::Quote {
                    bid: series.bid[hit.quote_index].round() as i64,
                    ask: series.ask[hit.quote_index].round() as i64,
                };
                // Ordered after this bar's own events (seq + 2), so a same-tick entry and exit keep the clock order.
                let key = qrl_execution::EventKey {
                    time_ns: hit.time_ns,
                    seq: bar.key.seq + 2,
                };
                let slippage = match hit.reason {
                    Reason::TakeProfit => 0,
                    Reason::StopLoss => stop
                        .map(|level| self.tick_exit_slippage(quote, level))
                        .unwrap_or(0),
                    _ => self.tick_exit_slippage(quote, bar.close),
                };
                self.engine
                    .close_at_quote_with_slippage_at(key, quote, hit.reason, slippage)?;
            } else {
                range_only = true;
            }
        }
        if range_only {
            // No tick reaches the level, but the bar's range can (production `_check_sl_tp` falls back to the OHLC
            // touch and fills at `_untriggered_level_quote`).
            let direction: i8 = if self.engine.account().position().lots() > 0 {
                1
            } else {
                -1
            };
            self.protect_bar_range(&bar, direction, entry_ns)?;
        }
        Ok(())
    }

    /// The bar's range touches the stop or the target with no crossing tick. The fill is the window's tick nearest
    /// the level (`nearest_exit_tick`), unless that tick is better than the level, which then fills at the level. A
    /// stop wins when both levels are touched.
    fn protect_bar_range(
        &mut self,
        bar: &qrl_execution::BarEvent,
        direction: i8,
        entry_ns: Option<i64>,
    ) -> Result<(), EnvError> {
        let Some(series) = self.dataset.ticks() else {
            self.engine.protect_bar_after_last(*bar)?;
            return Ok(());
        };
        let stop = self.engine.active_stop_ticks();
        let target = self.engine.active_target_ticks();
        let stop_touched = stop.is_some_and(|level| {
            if direction > 0 {
                bar.low <= level
            } else {
                bar.high >= level
            }
        });
        let target_touched = target.is_some_and(|level| {
            if direction > 0 {
                bar.high >= level
            } else {
                bar.low <= level
            }
        });
        let touch = match (stop, target) {
            (Some(level), _) if stop_touched => Some((level, Reason::StopLoss)),
            (_, Some(level)) if target_touched => Some((level, Reason::TakeProfit)),
            _ => None,
        };
        if let Some((level, reason)) = touch {
            if let Some(index) =
                crate::exits::nearest_exit_tick(series, bar, direction, level, entry_ns, None)
            {
                let quote = qrl_execution::model::Quote {
                    bid: series.bid[index].round() as i64,
                    ask: series.ask[index].round() as i64,
                };
                // Python `_untriggered_level_execution` fills at the selected post-window tick
                // quote even when it improves on the protective level (with 0 slippage on TP or
                // favorable SL). Key at `bar.key.time_ns` so the monotonic clock admits the next bar.
                let key = self.after_last_key(EventKey {
                    time_ns: bar.key.time_ns,
                    seq: bar.key.seq + 2,
                })?;
                let slippage = match reason {
                    Reason::TakeProfit => 0,
                    Reason::StopLoss => self.tick_exit_slippage(quote, level),
                    _ => self.tick_exit_slippage(quote, bar.close),
                };
                self.engine
                    .close_at_quote_with_slippage_at(key, quote, reason, slippage)?;
                return Ok(());
            }
            // No tick in the window is worse than the level: fill at the level with zero adverse
            // slippage (mirrors Python `_check_sl_tp` when `_untriggered_level_execution` is None).
            let key = self.after_last_key(EventKey {
                time_ns: bar.key.time_ns,
                seq: bar.key.seq + 2,
            })?;
            let quote = qrl_execution::model::Quote {
                bid: level,
                ask: level,
            };
            self.engine
                .close_at_quote_with_slippage_at(key, quote, reason, 0)?;
            return Ok(());
        }
        self.engine.protect_bar_after_last(*bar)?;
        Ok(())
    }

    fn apply(&mut self, action: Action) -> Result<Transition, EnvError> {
        // The step's start is read before the decision bar's protection (see `step`), so its exits are in this step.
        let (before, balance_before, ledger_start) = self.step_start.take().unwrap_or((
            self.equity_cents,
            self.balance_cents(),
            self.engine.ledger().len(),
        ));
        let current = self.current;
        let mut next = current + 1;
        // A new day anchors the daily loss at the account before the day's first fill and mark.
        // The day's anchor is read on the decision bar (Python resets the account before that bar's mark).
        if self.spec.day_accounting.is_some() && self.dataset.starts_day(current) {
            self.session_start_equity_cents = before;
            self.session_start_balance_cents = balance_before;
        }
        let bar_next = *self.dataset.bar(next);
        let tick_mode = self.exit_layer.is_some_and(|layer| layer.tick_exits);
        // Python marks the decision bar's close before the next bar's fills (`_progress_market`), so the mark on the
        // next bar uses the decision bar's close quote; an entry fill marks at its own fill quote instead.
        let decision_quote = self
            .engine
            .close_quote_of(&MarketEvent::Bar(*self.dataset.bar(current)))?;
        if let Action::Enter {
            side,
            lots,
            stop_ticks,
            target_ticks,
        } = action
        {
            let decision_bar = *self.dataset.bar(current);
            let mut seq = decision_bar
                .key
                .seq
                .checked_add(1)
                .ok_or(EnvError::InvalidDataset("event sequence overflow"))?;
            // A close made on this decision bar (an opposing entry bar-closed at the next open) takes the key
            // after the bar; the entry sorts after it.
            // The order is submitted after every event already admitted: a tick fill of this bar (tick mode) sorts after
            // the bar's start, so the entry takes the last key's time and the next sequence.
            let mut entry_time_ns = decision_bar.key.time_ns;
            if let Some(last) = self.engine.last_key() {
                if last.time_ns > entry_time_ns {
                    entry_time_ns = last.time_ns;
                    seq = last
                        .seq
                        .checked_add(1)
                        .ok_or(EnvError::InvalidDataset("event sequence overflow"))?;
                } else if last.time_ns == entry_time_ns && last.seq >= seq {
                    seq = last
                        .seq
                        .checked_add(1)
                        .ok_or(EnvError::InvalidDataset("event sequence overflow"))?;
                }
            }
            // An EMA trade reserves its runner share at the entry: the target covers the rest, and the EMA exit
            // manages the runner once the target has filled (`ema_runner_fraction`, `orders.py`).
            let runner_fraction = match (
                self.pending_modes,
                self.exit_layer.and_then(|layer| layer.ema),
            ) {
                (Some(modes), Some(rule)) if modes.ema_exit => rule.runner_fraction,
                _ => 0.0,
            };
            let runner_lots = (lots as f64 * runner_fraction).floor() as i64;
            let key = EventKey {
                time_ns: entry_time_ns,
                seq,
            };
            // A trade-setup ladder carries its legs; otherwise the single target covers the entry size.
            let ladder = self.pending_ladder.take();
            self.open_tp_slots = ladder
                .as_ref()
                .map_or([None, None, Some(target_ticks)], |ladder| ladder.tp_slots);
            let legs: Vec<Target> = match &ladder {
                Some(ladder) => ladder_targets(&ladder.legs, lots, lots - runner_lots)?,
                None => vec![Target {
                    ticks: target_ticks,
                    lots: lots - runner_lots,
                }],
            };
            let request = match ladder.as_ref().and_then(|ladder| ladder.limit) {
                Some(limit) => {
                    self.limit_submit_ns = ladder.as_ref().map_or(0, |ladder| ladder.submit_ns);
                    EntryRequest {
                        key,
                        side,
                        lots,
                        expires_at_ns: ladder.as_ref().and_then(|ladder| ladder.expires_ns),
                        protection: Protection {
                            stop_ticks: Some(stop_ticks),
                            targets: legs,
                            forced_exit_at_ns: None,
                            rr_target: None,
                        },
                        limit: Some(LimitEntry {
                            price_ticks: limit.price_ticks,
                            require_trade_through: self
                                .trade_setup
                                .as_ref()
                                .is_some_and(|inputs| inputs.placement.require_trade_through),
                        }),
                    }
                }
                None => EntryRequest {
                    key,
                    side,
                    lots,
                    expires_at_ns: None,
                    protection: Protection {
                        stop_ticks: Some(stop_ticks),
                        targets: legs,
                        forced_exit_at_ns: None,
                        rr_target: None,
                    },
                    limit: None,
                },
            };
            self.engine.submit(request)?;
            self.pending_stop = Some(stop_ticks);
        }

        // The guards read the decision bar (Python's step bar) and book their exit at the next bar's open, so they run
        // before the next bar's events: a trigger on the decision bar fills at `bar_next`'s open in this step.
        self.run_guard(current, false)?;
        self.engine.set_decision_quote(Some(decision_quote));
        if tick_mode {
            // Tick execution: the bar path does not protect the position. The stop and the target of a bar are
            // resolved on its quote ticks in the step that decides on that bar (`protect_decision_bar`).
            self.engine
                .process_unprotected(MarketEvent::Bar(bar_next))?;
            // A requested close (an exit action or an opposing entry) fills before the entry it precedes (Python
            // `_close_opposing_position` runs before `_open_entry_position`).
            if let Some(reason) = self.pending_close.take() {
                if self.engine.account().position().lots() != 0 {
                    self.close_session_end_in_bar(&bar_next, reason)?;
                }
            }
            let entry_ns = if self.deferred_entry.is_some() {
                self.fill_deferred_entry(&bar_next)?
            } else if self.engine.has_pending_market() {
                self.fill_market_entry_from_ticks(&bar_next)?
            } else {
                self.pending_entry_order_ns = None;
                None
            };
            self.entry_on_decision_bar = entry_ns;
            // The overnight block closes on the boundary bar, before the protective checks (the Python
            // `_progress_market` order), at the first tick of that bar's window.
            if self.exit_layer.is_some_and(|layer| layer.session_end)
                && self.engine.account().position().lots() != 0
                && self.is_session_boundary(next)
            {
                self.close_session_end_in_bar(&bar_next, Reason::ForcedExit)?;
            }
        } else {
            self.engine
                .process_unprotected(MarketEvent::Bar(bar_next))?;
        }
        // A resting trade-setup limit fills (or cancels) from the quotes of this bar, after the bar itself.
        self.scan_limit(next)?;
        // Overnight block: the last bar of a session closes an open position at this bar's close quote. Production
        // books this close at the boundary bar's own quote (its fill is labelled with the next bar, D-65); the guard
        // exits are the ones that fill at the next bar. In tick mode the boundary close already ran on this bar's
        // first tick (above).
        if self.exit_layer.is_some_and(|layer| layer.session_end)
            && self.engine.account().position().lots() != 0
            && self.is_session_boundary(next)
        {
            self.engine.close_at_last_quote(Reason::ForcedExit)?;
        }
        // Overnight replay (`block_overnight=False` with NY decision indices): the bars between this decision bar and
        // the next NY decision bar are replayed, not decided on (`_advance_ny_step`, `_replay_skipped_bars`). The
        // end-of-day guard runs on the decision bar first, as the Python order does.
        if let Some(decision) = self
            .next_decision(current)
            .filter(|&decision| decision > next)
        {
            if self.exit_layer.is_some_and(|layer| layer.tick_exits) {
                return Err(EnvError::InvalidAction(
                    "overnight replay with tick exits is not ported",
                ));
            }
            // The first replayed bar is guarded here: the guard of a bar is read in the step that decides on it, and the
            // replayed bars are not decided on.
            if self.engine.account().position().lots() != 0 {
                self.engine
                    .protect_at(MarketEvent::Bar(*self.dataset.bar(next)))?;
            }
            self.run_guard(next, false)?;
            let replay = !self.exit_layer.is_some_and(|layer| layer.session_end);
            if replay && self.engine.account().position().lots() != 0 {
                self.run_guard(current, true)?;
            }
            for index in next + 1..=decision {
                self.engine
                    .process(MarketEvent::Bar(*self.dataset.bar(index)))?;
                self.scan_limit(index)?;
                self.run_guard(index, false)?;
            }
            next = decision;
        }

        let last = next + 1 == self.dataset.len();
        if last {
            self.engine.finish()?;
        }
        self.absorb_ledger()?;
        // The peak drawdown rules run on this decision bar after its ledger, before the end-of-day peak is updated
        // (Python compares the previous end-of-day peak, then records the close).
        let (peak_blocked, peak_penalty) = self.apply_peak_dd(next)?;
        self.peak_dd_blocked = peak_blocked;

        if self.spec.breach.is_none() && self.equity_cents <= 0 {
            return Err(EnvError::BreachNotModelled);
        }
        // The breach is judged on the mark of the bar. A breach closes the position through the
        // engine's terminal policy, as the Python guardrail force-closes it, and the transition
        // then pays the breach penalty.
        let breached = if self.year_failed {
            None
        } else {
            self.pre_breach.take()
        };
        let ends_episode = breached.is_some_and(|reason| self.breach_ends_episode(reason));
        if breached.is_some() {
            if ends_episode {
                // Tick mode: the forced liquidation fills at the executable tick of this bar (uncapped wait), not at
                // the terminal close quote.
                if self.exit_layer.is_some_and(|layer| layer.tick_exits)
                    && self.engine.account().position().lots() != 0
                {
                    let bar = *self.dataset.bar(next);
                    self.close_at_tick_quote(&bar, Reason::ForcedExit, true)?;
                }
                if !self.engine.is_finished() {
                    self.engine.finish()?;
                }
            } else {
                self.latch_year(next)?;
            }
            self.absorb_ledger()?;
        }
        // The end-of-day anchor records the equity after the check and any forced close, so the
        // floor of this bar still reads the previous completed days (as Python does).
        if self.dataset.ends_day(current) {
            self.peak_eod_cents = self.peak_eod_cents.max(self.equity_cents);
        }

        let flat = self.engine.account().position().lots() == 0;
        let stop = self.pending_stop.take();
        self.active_stop = if flat {
            None
        } else {
            stop.or(self.active_stop)
        };
        // The planned risk of the open trade is captured on the first bar that holds it (see `capture_planned_risk`).
        self.capture_planned_risk();
        self.actions.push(action);
        // The entry-state machine transitions to InPosition on fill and returns to Flat when closed,
        // then observes the bar's evidence.
        if let Some(machine) = self.entry_machine.as_mut() {
            let opened_this_step = self.engine.account().position().lots() != 0
                && self.engine.ledger()[ledger_start..]
                    .iter()
                    .any(|row| row.kind == EntryKind::Fill && row.reason == Reason::EntryFill);
            if opened_this_step && machine.state() != qrl_decisioning::EntryState::InPosition {
                let _ = machine.mark_position_opened();
            }
            if flat && machine.state() == qrl_decisioning::EntryState::InPosition {
                machine
                    .mark_closed()
                    .map_err(|_| EnvError::InvalidAction("entry machine refused the close"))?;
            }
        }
        let evidence_idx = if self.entry_state_visibility {
            current
        } else {
            next
        };
        self.observe_entry_evidence(evidence_idx)?;
        if self.entry_state_visibility && flat {
            if let Some(machine) = self.entry_machine.as_mut() {
                if machine.state() == qrl_decisioning::EntryState::InPosition {
                    let _ = machine.mark_closed();
                }
            }
        }
        self.current = next;
        self.breach = breached.or(self.breach);

        // The reward reads the pre-payout mark: Python adds a payout back to the step PnL.
        let after = self.equity_cents;
        let payout_cents = self.repeated_payout_step(flat)?;
        let payout_terminal =
            payout_cents > 0 && self.spec.breach.is_none_or(|breach| breach.episodic);
        let survival = matches!(self.spec.reward, RewardSpec::Survival);
        // Production passes the breach flag only when the breach ends the episode (`done and not truncated`): a
        // non-episodic breach latches the year or the session and the step pays the ordinary reward.
        let terminal_breach = breached.filter(|reason| self.breach_ends_episode(*reason));
        // A terminal repeated payout ends the episode, so production's `done and not truncated` flags it as a breach for
        // the PnL reward (the survival reward reads only the breach log).
        let payout_breach = payout_terminal && !last;
        let (mut reward, mut reward_parts) = match terminal_breach {
            Some(_) if survival => (-1.0, vec![("survival", -1.0)]),
            None if survival => {
                let outcome = if last { 1.0 } else { 0.0 };
                (outcome, vec![("survival", outcome)])
            }
            Some(_) => {
                let penalty = self.spec.breach.map_or(0.0, |breach| breach.breach_penalty);
                if let RewardSpec::Sweep(composite) = self.spec.reward {
                    if self.sweep_inputs.is_some() {
                        let inputs = self.reward_inputs(before, after, None, current);
                        sweep_breach_reward(&composite, &mut self.reward_state, &inputs, penalty)
                    } else {
                        breach_reward(penalty)
                    }
                } else {
                    breach_reward(penalty)
                }
            }
            None if payout_breach => {
                let penalty = self.spec.breach.map_or(0.0, |breach| breach.breach_penalty);
                if let RewardSpec::Sweep(composite) = self.spec.reward {
                    if self.sweep_inputs.is_some() {
                        let inputs = self.reward_inputs(before, after, None, current);
                        sweep_breach_reward(&composite, &mut self.reward_state, &inputs, penalty)
                    } else {
                        breach_reward(penalty)
                    }
                } else {
                    breach_reward(penalty)
                }
            }
            None => {
                if self.planned_risk_usd.is_none() {
                    if let Some(risk) = self.same_step_planned_risk(ledger_start, stop) {
                        self.planned_risk_usd = Some(risk);
                        self.planned_sign = Some(self.engine.account().position().lots().signum());
                    }
                }
                let realized = self.realized_close_cents(ledger_start)?;
                let inputs = self.reward_inputs(before, after, realized, current);
                let (mut r, mut p) =
                    transition_reward(&self.spec.reward, &mut self.reward_state, &inputs);
                if let Some(strategy_rows) = self.strategy_reward_inputs.as_ref() {
                    let pos_lots = self.engine.account().position().lots();
                    let opened_this_step = pos_lots != 0
                        && self.engine.ledger()[ledger_start..].iter().any(|row| {
                            row.kind == EntryKind::Fill && row.reason == Reason::EntryFill
                        });
                    if opened_this_step {
                        let (long_bonus, short_bonus) = strategy_rows[current];
                        let shaped = if pos_lots > 0 {
                            long_bonus
                        } else {
                            short_bonus
                        };
                        r += shaped;
                        match p.iter_mut().find(|(name, _)| *name == "strategy") {
                            Some(entry) => entry.1 += shaped,
                            None => p.push(("strategy", shaped)),
                        }
                    }
                }
                (r, p)
            }
        };
        // The planned risk is read by the reward above and belongs to one trade. It is released when the account is
        // flat, when the position was flat at some fill during this step (the trade ended, possibly followed by a
        // new trade of the same or opposite side in the same step), or when the sign differs from the capture. A
        // partial exit keeps the position open and keeps the planned risk.
        if self.planned_risk_usd.is_some() {
            let sign = self.engine.account().position().lots().signum();
            let ended = self
                .engine
                .ledger()
                .iter()
                .skip(ledger_start)
                .any(|row| row.kind == EntryKind::Fill && row.position_lots == 0);
            if flat || ended || Some(sign) != self.planned_sign {
                self.planned_risk_usd = None;
                self.planned_sign = None;
            }
        }
        // A trade opened this step is held at the next step's start, but it may close inside that step before the
        // start-of-step read; capturing here keeps its planned risk for that close.
        self.capture_planned_risk();
        // The peak drawdown penalty of an active bar (Python `_calculate_reward` wrapper): -1 under the part name.
        if let (Some(part), None) = (peak_penalty, breached) {
            reward -= 1.0;
            match reward_parts.iter_mut().find(|(name, _)| *name == part) {
                Some(entry) => entry.1 -= 1.0,
                None => reward_parts.push((part, -1.0)),
            }
        }
        self.phase = if ends_episode || payout_terminal || (survival && last) {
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
            terminated: ends_episode || payout_terminal || (survival && last),
            payout_cents,
            truncated: last && !survival,
            equity_cents: self.equity_cents,
            decision_index: next,
            breach: breached,
            reward_parts,
            ledger_delta,
        })
    }

    /// The peak drawdown rules at decision bar `index`, after its ledger. The intraday fraction closes an open trade and
    /// blocks entries while the drawdown from the account peak holds; the end-of-day dollar limit locks entries after
    /// an end-of-day breach, until a later end-of-day high. A close is booked at the next open. Returns whether
    /// entries are blocked and the penalty part of a bar that fired.
    fn apply_peak_dd(&mut self, index: usize) -> Result<(bool, Option<&'static str>), EnvError> {
        let Some(rule) = self.peak_dd else {
            return Ok((false, None));
        };
        let mut blocked = false;
        let mut closing = false;
        let mut intraday_active = false;
        if rule.intraday_fraction > 0.0 && self.peak_cents > 0 {
            let drawdown = (self.peak_cents - self.equity_cents) as f64 / self.peak_cents as f64;
            if drawdown >= rule.intraday_fraction {
                intraday_active = true;
                blocked = true;
                closing = true;
            }
        }
        let mut eod_bar_locked = false;
        if rule.eod_usd > 0.0 {
            // `index` is the bar after the decision bar; the end-of-day check reads the decision bar (`index - 1`).
            if self.dataset.ends_day(index.saturating_sub(1)) {
                let drawdown_usd = (self.peak_eod_cents - self.equity_cents).max(0) as f64
                    / MONEY_UNITS_PER_USD as f64;
                self.peak_eod_locked = drawdown_usd >= rule.eod_usd;
                eod_bar_locked = self.peak_eod_locked;
                if eod_bar_locked {
                    closing = true;
                }
            }
            blocked |= self.peak_eod_locked;
        }
        if closing && self.engine.account().position().lots() != 0 {
            self.request_close_next(index)?;
        }
        // Python fires the penalty on an intraday active bar, and on an end-of-day bar that locks.
        let fired = intraday_active || eod_bar_locked;
        let penalty = if !fired {
            None
        } else if self.peak_eod_locked {
            Some("peak_eod_dd")
        } else {
            Some("peak_dd")
        };
        Ok((blocked, penalty))
    }

    /// Runs the exit layer's guards on processed bar `index` (`eod` on an end-of-day bar): the trade state is
    /// opened from the decision row or read back, the guard closes at the next bar's open, and a flat account
    /// clears the state.
    fn run_guard(&mut self, index: usize, eod: bool) -> Result<(), EnvError> {
        if let Some(layer) = self.exit_layer {
            if self.engine.account().position().lots() == 0 {
                self.trade_state = None;
            } else {
                let mut state = match self.trade_state {
                    Some(state) => state,
                    None => {
                        let decision_row = self.dataset.feature_row(index.saturating_sub(1));
                        let reference = self.pending_reference_ticks.take();
                        let modes = self.pending_modes.take().unwrap_or_default();
                        layer.open_state(
                            &self.engine,
                            reference,
                            modes,
                            decision_row,
                            self.spec.tick_size_price,
                        )
                    }
                };
                if let Some(reason) = layer.guard_bar(
                    &mut self.engine,
                    &mut state,
                    self.dataset.bar(index),
                    self.dataset.feature_row(index),
                    self.spec.tick_size_price,
                    eod,
                )? {
                    // The guard fills at the index bar's open and is booked on this bar, as production books it (D-67).
                    // shortcut: a trigger on the final bar has no index open and stays open for the terminal policy; in
                    // tick mode the exit fills at that bar's open, not its first tick. Upgrade with the tick guard path.
                    if index + 1 < self.dataset.len() {
                        if self.exit_layer.is_some_and(|layer| layer.tick_exits) {
                            // Tick mode: the exit fills at the next bar's first quote tick, in that bar's step.
                            self.pending_close = Some(reason);
                        } else {
                            let following = MarketEvent::Bar(*self.dataset.bar(index + 1));
                            self.engine.close_at_next_open(following, reason)?;
                        }
                    }
                }
                self.trade_state = if self.engine.account().position().lots() == 0 {
                    None
                } else {
                    Some(state)
                };
            }
        }
        Ok(())
    }

    /// Reward inputs of a transition that did not breach, in account currency and fractions.
    fn reward_inputs(
        &self,
        before_cents: i64,
        after_cents: i64,
        realized_close_cents: Option<i64>,
        index: usize,
    ) -> RewardInputs {
        let initial = self.spec.initial_balance();
        let equity = after_cents as f64 / MONEY_UNITS_PER_USD as f64;
        let peak = self.peak_cents as f64 / MONEY_UNITS_PER_USD as f64;
        let day = self.spec.day_accounting;
        let anchor = self.daily_anchor_cents(day);
        RewardInputs {
            sweep: self
                .sweep_inputs
                .as_ref()
                .and_then(|bars| bars.get(index).copied()),
            planned_risk_usd: self.planned_risk_usd,
            realized_close_pnl: realized_close_cents
                .map(|cents| cents as f64 / MONEY_UNITS_PER_USD as f64),
            step_pnl: (after_cents - before_cents) as f64 / MONEY_UNITS_PER_USD as f64,
            before: before_cents as f64 / MONEY_UNITS_PER_USD as f64,
            after: equity,
            initial,
            loss_from_initial: (initial - equity).max(0.0),
            trailing_dd: if peak <= 0.0 {
                0.0
            } else {
                ((peak - equity) / peak).max(0.0)
            },
            daily_loss: ((anchor - after_cents) as f64 / MONEY_UNITS_PER_USD as f64).max(0.0),
            daily_loss_limit: day
                .and_then(|day| day.daily_loss_limit_cents)
                .map(|cents| cents as f64 / MONEY_UNITS_PER_USD as f64),
            soft_daily_loss_limit: day
                .and_then(|day| day.soft_daily_loss_limit_cents)
                .map(|cents| cents as f64 / MONEY_UNITS_PER_USD as f64),
        }
    }

    /// The planned risk of the open trade: its entry-to-initial-stop distance in account currency, as
    /// `stop_loss_risk_usd` sizes it. Captured once per position, while the position is open and not yet captured.
    fn capture_planned_risk(&mut self) {
        if self.planned_risk_usd.is_some() || self.engine.account().position().lots() == 0 {
            return;
        }
        if let (Some(trade), Some(stop)) = (ExitLayer::open_trade(&self.engine), self.active_stop) {
            let usd_per_tick =
                self.engine.config().cents_per_tick_per_lot as f64 / MONEY_UNITS_PER_USD as f64;
            self.planned_risk_usd = Some(
                (trade.entry_price_ticks - stop).abs() as f64
                    * usd_per_tick
                    * trade.entry_lots as f64,
            );
            self.planned_sign = Some(self.engine.account().position().lots().signum());
        }
    }

    /// Planned risk of a trade that opened and closed inside this step, from its entry fills in the ledger since
    /// `ledger_start` and the stop it was placed with. A trade held at a step start is captured there; this one is
    /// never held at a step start, so the start-of-step capture does not see it.
    fn same_step_planned_risk(&self, ledger_start: usize, stop: Option<i64>) -> Option<f64> {
        let mut entry: Option<i64> = None;
        let mut lots = 0_i64;
        for row in self.engine.ledger().iter().skip(ledger_start) {
            if row.kind == EntryKind::Fill && row.reason == Reason::EntryFill {
                entry = entry.or(row.price_ticks);
                lots += row.lots.abs();
            }
        }
        let (entry, stop) = (entry?, stop?);
        if lots == 0 {
            return None;
        }
        let usd_per_tick =
            self.engine.config().cents_per_tick_per_lot as f64 / MONEY_UNITS_PER_USD as f64;
        Some((entry - stop).abs() as f64 * usd_per_tick * lots as f64)
    }

    /// Net realized P&L of the position closes filled from `ledger_start`, in cents, or None when
    /// no close filled. Each exit books its gross realized change less its own fee and the entry fee
    /// of the lots it closes, pro rata. This is the Python `net_pnl` of `_stamp_exit`.
    fn realized_close_cents(&self, ledger_start: usize) -> Result<Option<i64>, EnvError> {
        let ledger = self.engine.ledger();
        let mut total: Option<i64> = None;
        for index in ledger_start..ledger.len() {
            let exit = &ledger[index];
            let is_exit = exit.kind == EntryKind::Fill
                && matches!(
                    exit.reason,
                    Reason::StopLoss
                        | Reason::TakeProfit
                        | Reason::ForcedExit
                        | Reason::ManualClose
                        | Reason::TerminalClose
                        | Reason::EmaExit
                );
            if !is_exit {
                continue;
            }
            let previous_gross = index
                .checked_sub(1)
                .map_or(0, |i| ledger[i].realized_gross_cents);
            let gross = exit.realized_gross_cents - previous_gross;
            let entry = ledger[..index]
                .iter()
                .rev()
                .find(|e| e.kind == EntryKind::Fill && e.reason == Reason::EntryFill);
            // An exit always follows its entry fill; a missing entry is a ledger error, not a zero.
            let entry = entry.ok_or(EnvError::InvalidDataset("exit fill without an entry fill"))?;
            let closed = exit.lots.abs();
            let entry_fee = entry.fee_cents * closed / entry.lots.abs().max(1);
            total = Some(total.unwrap_or(0) + gross - exit.fee_cents - entry_fee);
        }
        Ok(total)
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
        let mut floor = (initial - allowance).max(anchor - allowance);
        if let Some(payout_floor) = self.payout_floor_cents {
            floor = floor.max(payout_floor);
        }
        Some(floor.min(initial))
    }

    /// The first guardrail the current mark breaches, when the breach latch is enabled. The order
    /// is the Python `TradingGuardrails.breach_reason` order, then the fail-closed equity check.
    /// Whether a breach ends the episode: an episodic breach, repeated payouts, survival, and equity at or below
    /// zero do (Python `done = episodic or repeated_payout or survival`; equity at or below zero stays fail-closed).
    fn breach_ends_episode(&self, reason: BreachReason) -> bool {
        let episodic = self.spec.breach.is_none_or(|breach| breach.episodic);
        episodic
            || self.spec.repeated_payout.is_some()
            || matches!(reason, BreachReason::EquityNonPositive)
            || matches!(self.spec.reward, RewardSpec::Survival)
    }

    /// Withdraws the repeated payout of a flat account whose balance reached the target (Python
    /// `_handle_repeated_payout`): equity drops by the payout, the peak and the day anchors reset to the remaining
    /// balance, and a dynamic drawdown floors at the initial balance. Returns the payout in cents, zero when none is due.
    fn repeated_payout_step(&mut self, flat: bool) -> Result<i64, EnvError> {
        let Some(policy) = self.spec.repeated_payout else {
            return Ok(0);
        };
        if !flat || self.balance_cents() < policy.profit_target_cents {
            return Ok(0);
        }
        let balance = self.balance_cents();
        let (fraction, floor) = match self.spec.breach.map(|breach| breach.drawdown_anchor) {
            Some(DrawdownAnchor::Static) => (1.0, None),
            _ => (0.5, Some(self.spec.execution.starting_cash_cents)),
        };
        // Shortcut: the payout is rounded to whole cents; Python keeps the fractional cent of a 1/2 fraction.
        let profit = (balance - policy.operating_balance_cents).max(0) as f64;
        let payout = (profit * fraction).round() as i64;
        if payout <= 0 {
            return Ok(0);
        }
        self.withdrawn_cents = self
            .withdrawn_cents
            .checked_add(payout)
            .ok_or(EnvError::InvalidDataset("withdrawal overflow"))?;
        self.equity_cents -= payout;
        self.peak_cents = self.peak_cents.max(self.equity_cents);
        self.session_start_equity_cents = self.equity_cents;
        self.session_start_balance_cents = self.balance_cents();
        self.payout_floor_cents = floor;
        Ok(payout)
    }

    /// Latches the year after a non-episodic breach on processed bar `index`: the open position is closed at the
    /// bar's quote, a resting entry is cancelled, and entries are refused from then on (Python `_year_failed`).
    fn latch_year(&mut self, index: usize) -> Result<(), EnvError> {
        self.year_failed = true;
        // A last bar has already finished the engine, which liquidated the position and cancelled the entry.
        if self.engine.is_finished() {
            return Ok(());
        }
        let key = self.dataset.bar(index).key;
        self.engine.close_at_last_quote(Reason::ManualClose)?;
        let after = EventKey {
            time_ns: key.time_ns,
            seq: key
                .seq
                .checked_add(2)
                .ok_or(EnvError::InvalidDataset("event sequence overflow"))?,
        };
        self.engine
            .cancel_pending_at(after, Reason::SessionBlockedBeforeFill)?;
        Ok(())
    }

    /// The breach of an account at `equity` with the account peak `peak` (see `breach_reason`).
    fn breach_reason_at(&self, equity: i64, peak: i64) -> Option<BreachReason> {
        let breach = self.spec.breach?;
        if breach.trailing_dd_fraction > 0.0 {
            let drawdown = (peak - equity) as f64;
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
                    self.equity_cents = equity - self.withdrawn_cents;
                    self.peak_cents = self.peak_cents.max(self.equity_cents);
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
            - self.withdrawn_cents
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
            // The engine's stop: the exit guard moves it (breakeven, trailing) and `self.active_stop` lags those moves.
            stop_ticks: self.engine.active_stop_ticks(),
            peak_cents: self.peak_cents,
            close_ticks: self.dataset.bar(self.current).close,
            tick_size_price: self.spec.tick_size_price,
        };
        let mut account = match self.spec.account_v2 {
            None => account_vector(&inputs)?.to_vec(),
            Some(limits) => self.account_v2_vector(&inputs, limits)?,
        };
        if self.entry_state_visibility {
            let state = self
                .entry_machine
                .as_ref()
                .map_or(qrl_decisioning::EntryState::Flat, |machine| machine.state());
            let idx = match state {
                qrl_decisioning::EntryState::Flat => 0,
                qrl_decisioning::EntryState::Candidate => 1,
                qrl_decisioning::EntryState::Armed => 2,
                qrl_decisioning::EntryState::InPosition => 3,
            };
            let mut tail = [0.0; 4];
            tail[idx] = 1.0;
            account.extend_from_slice(&tail);
        }
        Ok(Observation {
            decision_index: self.current,
            seq,
            seq_mask,
            account,
        })
    }

    /// The account-state-v2 coordinates at the decision bar (`account_state_v2`): the account ratios from the reward's
    /// day and loss inputs, the open position with the trade state, and the bar time from the fill.
    fn account_v2_vector(
        &self,
        inputs: &AccountInputs,
        limits: AccountV2Spec,
    ) -> Result<Vec<f64>, EnvError> {
        let position = self.engine.account().position();
        let has = position.lots() != 0;
        // The guard opens the trade state on a later step, so at the fill step the state is derived as the guard would open
        // it, from the pending reference and modes (read, not taken, so the guard still consumes them).
        let trade = match (self.trade_state, self.exit_layer) {
            (Some(state), _) => state,
            (None, Some(layer)) if has => layer.open_state(
                &self.engine,
                self.pending_reference_ticks,
                self.pending_modes.unwrap_or_default(),
                self.dataset.feature_row(self.current),
                self.spec.tick_size_price,
            ),
            _ => TradeState {
                initial_stop_ticks: self.engine.active_stop_ticks(),
                target_ticks: self.engine.active_target_ticks(),
                ..TradeState::default()
            },
        };
        let open = ExitLayer::open_trade(&self.engine);
        let anchor = self.daily_anchor_cents(self.spec.day_accounting);
        // Production divides the fill-to-decision time by at least one minute per bar (`max(_minutes_per_step, 1.0)`).
        let minutes = limits.minutes_per_step.max(1.0);
        let now = self.dataset.bar(self.current).key.time_ns;
        let position_age_bars = match (has, open) {
            (true, Some(trade_open)) => {
                ((now - trade_open.time_ns) as f64 / 1e9 / 60.0 / minutes).max(0.0)
            }
            _ => 0.0,
        };
        let (tp_ticks, tp_hit_mask) = if has {
            let targets = self.engine.active_targets();
            if self.open_tp_slots.iter().any(|slot| slot.is_some()) && !targets.is_empty() {
                let mut ticks = [None; 3];
                let mut mask = 0_u8;
                let mut iter = targets.iter();
                for (slot_idx, slot) in self.open_tp_slots.iter().enumerate() {
                    if slot.is_some() {
                        if let Some(target) = iter.next() {
                            if target.lots == 0 {
                                mask |= 1 << slot_idx;
                            } else {
                                ticks[slot_idx] = Some(target.ticks);
                            }
                        }
                    }
                }
                (ticks, mask)
            } else {
                ([None, None, trade.target_ticks], 0)
            }
        } else {
            ([None; 3], 0)
        };
        let account = AccountV2Inputs {
            equity_cents: inputs.equity_cents,
            initial_cents: inputs.initial_cents,
            position_lots: inputs.position_lots,
            open_pnl_cents: inputs.open_pnl_cents,
            planned_risk_usd: self.planned_risk_usd.unwrap_or(0.0),
            peak_cents: inputs.peak_cents,
            daily_loss_cents: (anchor - self.equity_cents).max(0),
            loss_from_initial_cents: (inputs.initial_cents - self.equity_cents).max(0),
            entry_ticks: inputs.entry_ticks,
            initial_stop_ticks: trade.initial_stop_ticks,
            active_stop_ticks: self.engine.active_stop_ticks(),
            tp_ticks,
            tp_hit_mask,
            remaining_lots: position.lots().abs(),
            initial_lots: open.map_or(0, |trade_open| trade_open.entry_lots),
            position_age_bars,
            close_ticks: inputs.close_ticks,
            tick_size_price: inputs.tick_size_price,
            sl_mode: trade.mode,
            tp_mode: trade.tp_mode,
            ema_exit: trade.ema_exit,
            limits,
        };
        account_vector_v2(&account)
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
    /// The dataset the episode reads.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }
}

/// The entry-state machine's state as the entry gate sees it.
fn gate_state(state: qrl_decisioning::EntryState) -> crate::entry_gate::GateState {
    use qrl_decisioning::EntryState;
    match state {
        EntryState::Flat => crate::entry_gate::GateState::Flat,
        EntryState::Candidate => crate::entry_gate::GateState::Candidate,
        EntryState::Armed => crate::entry_gate::GateState::Armed,
        EntryState::InPosition => crate::entry_gate::GateState::InPosition,
    }
}

/// A resting limit whose geometry was refused at its decision (see `rest_refused_limit`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct RefusedLimit {
    price_ticks: i64,
    expires_ns: Option<i64>,
    side: Side,
    /// Its fill tick has been reached. Production books the refusal on the next step, so the limit still blocks
    /// the entry request of that step (`entry_pending`) and is cleared after the gate.
    reached: bool,
}

/// The fields of a trade-setup entry that the submission needs after the decision: the legs `(ticks, fraction)`,
/// the limit when the entry rests, the limit's expiry, and the submission time that opens the fill window.
#[derive(Debug, Clone, PartialEq)]
struct PendingLadder {
    legs: Vec<(i64, f64)>,
    tp_slots: [Option<i64>; 3],
    limit: Option<LadderLimit>,
    expires_ns: Option<i64>,
    submit_ns: i64,
    /// The risk fraction the entry is sized with (a tick-mode market entry sizes at its fill).
    risk_frac: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct LadderLimit {
    price_ticks: i64,
}

/// The ladder's legs as targets. A leg's lots are its fraction of the entry lots; the last leg takes the rest of the
/// target lots, so the legs fill exactly the target lots (the runner is not a target).
fn ladder_targets(
    legs: &[(i64, f64)],
    entry_lots: i64,
    target_lots: i64,
) -> Result<Vec<Target>, EnvError> {
    let mut targets = Vec::with_capacity(legs.len());
    let mut assigned = 0_i64;
    for (index, &(ticks, fraction)) in legs.iter().enumerate() {
        let lots = if index + 1 == legs.len() {
            target_lots - assigned
        } else {
            (entry_lots as f64 * fraction).round() as i64
        };
        if lots < 1 {
            return Err(EnvError::InvalidAction("a ladder leg has no lots"));
        }
        assigned += lots;
        targets.push(Target { ticks, lots });
    }
    Ok(targets)
}

/// The peak drawdown rules: the intraday fraction of the account peak and the end-of-day dollar limit. Each is off
/// at zero (`_apply_peak_trailing_dd`, `_apply_peak_eod_trailing_dd`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakDd {
    pub intraday_fraction: f64,
    pub eod_usd: f64,
}
