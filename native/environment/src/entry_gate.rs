//! Scalar entry gates of `ActionIntentRuntimeMixin._prepare_action_intent`
//! (simulation/environment/entries/action_intent.py), in the Python call order.
//!
//! Ported: the entry state-machine gate (FLAT/CANDIDATE refuse, IN_POSITION holds, ARMED triggers),
//! the pending-order block, the overnight boundary, the open blackout, the session cap, the entry
//! cooldown, the fill-bar overnight check, and the rejection reasons in call order, with the
//! trigger-refusal count of the state machine.
//!
//! Caller inputs (strategy-specific, evaluated by the caller in the same Python order): the
//! entry-action request (`_entry_action_requested`, an intensity threshold), the NY session boundary
//! (`_is_ny_session_boundary`), the open-blackout, cap and cooldown predicates, the manipulation lock
//! (`_lock_unconfirmed_side`), and the strategy refusal (`validate_entry` and its reason). The state
//! machine trigger is a closure, called exactly when Python calls `request_trigger`, because it has
//! a side effect (it counts the request).
//!
//! The pending-order setup-validity check (`trade_setup_event_is_current`) is also a caller input:
//! the caller passes `pending` after that check.

/// State of the entry state machine as seen by the gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateState {
    Flat,
    Candidate,
    Armed,
    InPosition,
}

/// Rejection reasons, the closed set of `_REJECTION_COUNTERS` in `entry_diagnostics.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reject {
    OvernightBoundary,
    OpenBlackout,
    SessionCap,
    EntryCooldown,
    ManipulationUnconfirmed,
    EntryGate,
    PremiumBlock,
    DiscountBlock,
    MissingPreviousSession,
    SoftBrick,
    EntryStateNotArmed,
    NoValidSl,
    NoValidTp,
    NoEmaExit,
    SlAlreadyHit,
    TerminalNoFillBar,
    EntryPending,
    InsufficientMargin,
    LimitEntrySourceIdentityUnavailable,
    LimitEntrySourceSetupUnavailable,
    LimitEntryRequiresFlatAccount,
    TradeSetupInactive,
    NoExecutableTickWithinWait,
    NewsSpikeBlocked,
}

impl Reject {
    /// The Python reason string of this rejection.
    pub fn name(self) -> &'static str {
        match self {
            Reject::OvernightBoundary => "overnight_boundary",
            Reject::OpenBlackout => "open_blackout",
            Reject::SessionCap => "session_cap",
            Reject::EntryCooldown => "entry_cooldown",
            Reject::ManipulationUnconfirmed => "manipulation_unconfirmed",
            Reject::EntryGate => "entry_gate",
            Reject::PremiumBlock => "premium_block",
            Reject::DiscountBlock => "discount_block",
            Reject::MissingPreviousSession => "missing_previous_session",
            Reject::SoftBrick => "soft_brick",
            Reject::EntryStateNotArmed => "entry_state_not_armed",
            Reject::NoValidSl => "no_valid_sl",
            Reject::NoValidTp => "no_valid_tp",
            Reject::NoEmaExit => "no_ema_exit",
            Reject::SlAlreadyHit => "sl_already_hit",
            Reject::TerminalNoFillBar => "terminal_no_fill_bar",
            Reject::EntryPending => "entry_pending",
            Reject::InsufficientMargin => "insufficient_margin",
            Reject::LimitEntrySourceIdentityUnavailable => {
                "limit_entry_source_identity_unavailable"
            }
            Reject::LimitEntrySourceSetupUnavailable => "limit_entry_source_setup_unavailable",
            Reject::LimitEntryRequiresFlatAccount => "limit_entry_requires_flat_account",
            Reject::TradeSetupInactive => "trade_setup_inactive",
            Reject::NoExecutableTickWithinWait => "no_executable_tick_within_wait",
            Reject::NewsSpikeBlocked => "news_spike_blocked",
        }
    }
}

/// The fill-bar overnight check (`_prepare_action_intent`, the overnight block after the lock).
///
/// `ny_indices` are the sorted NY-session bar indices; `session_ids` is the per-bar session id (or
/// `None`, in which case the decision session id stands for every bar).
#[derive(Debug, Clone, Copy)]
pub struct FillCheck<'a> {
    pub fill_idx: i64,
    pub n_bars: i64,
    pub ny_indices: &'a [i64],
    pub session_ids: Option<&'a [i64]>,
    pub session_id: i64,
}

impl FillCheck<'_> {
    /// True when the fill bar is outside the decision session or has no NY follow-up in it.
    /// Not applicable (false) when the fill bar lies beyond the data.
    pub fn blocked(&self) -> bool {
        if self.fill_idx >= self.n_bars {
            return false;
        }
        let pos = self.ny_indices.partition_point(|&idx| idx < self.fill_idx);
        let has_ny_fill = pos < self.ny_indices.len() && self.ny_indices[pos] == self.fill_idx;
        let mut has_followup = false;
        let mut fill_session = self.session_id;
        if has_ny_fill && pos + 1 < self.ny_indices.len() {
            let next_idx = self.ny_indices[pos + 1];
            fill_session = match self.session_ids {
                Some(ids) => ids[self.fill_idx as usize],
                None => self.session_id,
            };
            let next_session = match self.session_ids {
                Some(ids) => ids[next_idx as usize],
                None => fill_session,
            };
            has_followup = fill_session == next_session;
        }
        !has_ny_fill || !has_followup || fill_session != self.session_id
    }
}

/// Inputs of one gate evaluation, in the caller's terms.
#[derive(Debug, Clone, Copy)]
pub struct GateInput<'a> {
    /// The decoded direction (`+1`, `-1` or `0`) and risk fraction, before any gate.
    pub direction: i8,
    pub risk_frac: f64,
    pub strategy_actions: bool,
    pub trade_setup_actions: bool,
    pub block_overnight: bool,
    /// The state the state-machine gate sees. `None` when the machine does not gate this action
    /// (no machine, or trade-setup actions).
    pub machine: Option<GateState>,
    /// Whether the entry-action request holds (`_entry_action_requested`).
    pub action_requested: bool,
    /// The pending order blocks a new entry (after the caller's setup-validity check).
    pub pending: bool,
    /// The bar is the last NY bar of a session (`_is_ny_session_boundary`).
    pub boundary: bool,
    pub open_blackout: bool,
    pub session_cap_reached: bool,
    pub cooldown_active: bool,
    /// The manipulation lock (`_lock_unconfirmed_side`) refuses the side.
    pub manipulation_locked: bool,
    pub fill: FillCheck<'a>,
    /// The strategy refusal, or `None` when the strategy gate passes (or is not applied).
    pub strategy_refusal: Option<Reject>,
    /// The news and spike guard blocks new entries on this bar (`_news_spike_blocked`).
    pub news_blocked: bool,
}

/// Result of one gate evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct GateOutcome {
    pub direction: i8,
    pub risk_frac: f64,
    /// The trigger direction taken from the state machine, cleared by a pending block.
    pub candidate: Option<i8>,
    /// Whether the state machine trigger was requested this step.
    pub trigger_requested: bool,
    /// Every rejection, in the order Python records it.
    pub rejects: Vec<Reject>,
    /// Rejections after a trigger request: the state machine's `trigger_refused` increments.
    pub trigger_refused: u32,
}

struct Recorder {
    rejects: Vec<Reject>,
    trigger_requested: bool,
    trigger_refused: u32,
}

impl Recorder {
    fn reject(&mut self, reason: Reject) {
        self.rejects.push(reason);
        if self.trigger_requested {
            self.trigger_refused += 1;
        }
    }
}

/// Evaluates the scalar entry gates. `request_trigger` is called exactly when the Python code calls
/// `EntryStateMachine.request_trigger`: the machine is ARMED and an entry was requested.
pub fn gate_discrete_action(
    input: GateInput<'_>,
    request_trigger: impl FnOnce() -> Option<i8>,
) -> GateOutcome {
    let mut direction = input.direction;
    let mut risk = input.risk_frac;
    let mut candidate: Option<i8> = None;
    let mut rec = Recorder {
        rejects: Vec::new(),
        trigger_requested: false,
        trigger_refused: 0,
    };

    // 1. Entry state machine.
    if let Some(state) = input.machine {
        match state {
            GateState::Flat | GateState::Candidate => {
                if input.action_requested {
                    rec.reject(Reject::EntryStateNotArmed);
                }
                direction = 0;
                risk = 0.0;
            }
            GateState::InPosition => {
                direction = 0;
                risk = 0.0;
            }
            GateState::Armed => {
                if input.action_requested {
                    match request_trigger() {
                        Some(trigger) => {
                            candidate = Some(trigger);
                            rec.trigger_requested = true;
                            direction = trigger;
                        }
                        None => {
                            direction = 0;
                            risk = 0.0;
                        }
                    }
                } else {
                    direction = 0;
                    risk = 0.0;
                }
            }
        }
    }

    // 2. A pending order blocks a new entry.
    if input.pending {
        if direction != 0 {
            rec.reject(Reject::EntryPending);
        }
        direction = 0;
        risk = 0.0;
        candidate = None;
    }

    // 3. Overnight boundary: the entry is dropped, the risk fraction is kept (as in Python).
    if input.block_overnight && input.boundary && direction != 0 {
        direction = 0;
        if input.strategy_actions {
            rec.reject(Reject::OvernightBoundary);
        }
    }

    // 4. Open blackout, session cap, cooldown (strategy actions only).
    if input.strategy_actions && direction != 0 {
        if input.open_blackout {
            direction = 0;
            risk = 0.0;
            rec.reject(Reject::OpenBlackout);
        } else if input.session_cap_reached {
            direction = 0;
            risk = 0.0;
            rec.reject(Reject::SessionCap);
        } else if input.cooldown_active {
            direction = 0;
            risk = 0.0;
            rec.reject(Reject::EntryCooldown);
        }
    }

    // 5. Manipulation lock, for strategy actions outside trade-setup mode.
    if input.strategy_actions
        && !input.trade_setup_actions
        && direction != 0
        && input.manipulation_locked
    {
        rec.reject(Reject::ManipulationUnconfirmed);
        direction = 0;
        risk = 0.0;
    }

    // 6. Fill-bar overnight check.
    if input.block_overnight && direction != 0 && input.fill.blocked() {
        direction = 0;
        risk = 0.0;
        if input.strategy_actions {
            rec.reject(Reject::OvernightBoundary);
        }
    }

    // 7. Strategy gate.
    if direction != 0 {
        if let Some(reason) = input.strategy_refusal {
            direction = 0;
            risk = 0.0;
            if input.strategy_actions {
                rec.reject(reason);
            }
        }
    }

    // 8. News and spike guard: a new entry is refused on a blocked bar (`news_spike_blocked`).
    if direction != 0 && input.news_blocked {
        direction = 0;
        risk = 0.0;
        rec.reject(Reject::NewsSpikeBlocked);
    }

    GateOutcome {
        direction,
        risk_frac: risk,
        candidate,
        trigger_requested: rec.trigger_requested,
        rejects: rec.rejects,
        trigger_refused: rec.trigger_refused,
    }
}
