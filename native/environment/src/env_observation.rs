//! Observations, snapshots, restore, and read accessors for [`TradingEnvironment`].

use std::sync::Arc;

use qrl_execution::LedgerEntry;

use crate::action::Action;
use crate::dataset::Dataset;
use crate::env::{BreachReason, Phase, Snapshot, TradingEnvironment};
use crate::exits::{ExitLayer, TradeState};
use crate::observation::{
    account_vector, account_vector_v2, sequence_window, AccountInputs, AccountV2Inputs, Observation,
};
use crate::spec::{AccountV2Spec, EnvSpec};
use crate::{EnvError, ENVIRONMENT_SEMANTICS_VERSION};

impl TradingEnvironment {
    /// Balance in cents: initial cash plus gross realized PnL minus fees.
    pub fn balance_cents(&self) -> i64 {
        self.spec.execution.starting_cash_cents
            + self.engine.account().position().realized_pnl_cents()
            - self.fees_cents
            - self.withdrawn_cents
    }

    pub(crate) fn observation(&self) -> Result<Observation, EnvError> {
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

    /// Account-state-v2 coordinates at the current decision bar.
    pub(crate) fn account_v2_vector(
        &self,
        inputs: &AccountInputs,
        limits: AccountV2Spec,
    ) -> Result<Vec<f64>, EnvError> {
        let position = self.engine.account().position();
        let has = position.lots() != 0;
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

    /// The dataset the episode reads.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// The spec the environment was built with.
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }
}
