//! Entry lifecycle of `simulation/entry_state.py`: FLAT, CANDIDATE, ARMED and IN_POSITION.
//!
//! The reference is a pure function of its configuration and the sequence of evidence and
//! lifecycle calls. It reads no environment state, so the whole machine ports here. Transitions,
//! counters and visit counts follow the reference's order of checks exactly. Two refusals are
//! fail-closed: evidence whose bar precedes a live candidate's origin is refused before any state
//! changes, and a lifecycle call made in the wrong state is refused the same way.

use crate::input_resolution::finite_levels;
use crate::{DecisioningError, ENTRY_STATE_COUNT};

/// Lifecycle state, in the reference's ``ENTRY_STATES`` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryState {
    Flat,
    Candidate,
    Armed,
    InPosition,
}

impl EntryState {
    /// Name of the state as the reference spells it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Flat => "FLAT",
            Self::Candidate => "CANDIDATE",
            Self::Armed => "ARMED",
            Self::InPosition => "IN_POSITION",
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Flat => 0,
            Self::Candidate => 1,
            Self::Armed => 2,
            Self::InPosition => 3,
        }
    }
}

/// One bar of market interpretation supplied to the machine.
#[derive(Debug, Clone, PartialEq)]
pub struct EntryEvidence {
    pub bar: i64,
    pub evidence_detected: bool,
    pub invalidated: bool,
    pub arm_condition: bool,
    pub retest_confirmed: bool,
    pub direction: i64,
    pub setup_types: Vec<String>,
    pub setup_levels: Vec<(String, f64)>,
}

/// An opportunity captured on its origin bar. Its levels are finite and sorted by key then value.
#[derive(Debug, Clone, PartialEq)]
pub struct EntryCandidate {
    direction: i64,
    setup_types: Vec<String>,
    origin_bar: i64,
    setup_levels: Vec<(String, f64)>,
}

impl EntryCandidate {
    /// Builds a candidate. Only directions `-1` and `1` exist; other values are refused.
    pub fn new(
        direction: i64,
        setup_types: Vec<String>,
        origin_bar: i64,
        setup_levels: &[(String, f64)],
    ) -> Result<Self, DecisioningError> {
        if direction != 1 && direction != -1 {
            return Err(DecisioningError::InvalidCandidate(
                "candidate direction must be -1 or 1",
            ));
        }
        Ok(Self {
            direction,
            setup_types,
            origin_bar,
            setup_levels: finite_levels(setup_levels),
        })
    }

    pub fn direction(&self) -> i64 {
        self.direction
    }

    pub fn origin_bar(&self) -> i64 {
        self.origin_bar
    }

    pub fn setup_types(&self) -> &[String] {
        &self.setup_types
    }

    pub fn setup_levels(&self) -> &[(String, f64)] {
        &self.setup_levels
    }
}

/// Lifecycle counters, in the reference's attribute names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EntryCounters {
    pub candidate_created: u64,
    pub candidate_expired: u64,
    pub candidate_invalidated: u64,
    pub trigger_requested: u64,
    pub trigger_refused: u64,
    pub entered: u64,
    pub closed: u64,
    pub armed_bars: u64,
}

/// The candidate, armed and in-position lifecycle of one opportunity at a time.
#[derive(Debug, Clone, PartialEq)]
pub struct EntryStateMachine {
    candidate_max_age_bars: i64,
    arm_requires_retest: bool,
    state: EntryState,
    candidate: Option<EntryCandidate>,
    visits: [u64; ENTRY_STATE_COUNT],
    counters: EntryCounters,
}

impl EntryStateMachine {
    /// A machine in FLAT. A negative candidate lifetime is refused.
    pub fn new(
        candidate_max_age_bars: i64,
        arm_requires_retest: bool,
    ) -> Result<Self, DecisioningError> {
        if candidate_max_age_bars < 0 {
            return Err(DecisioningError::InvalidParameter(
                "candidate_max_age_bars must be non-negative",
            ));
        }
        Ok(Self {
            candidate_max_age_bars,
            arm_requires_retest,
            state: EntryState::Flat,
            candidate: None,
            visits: [0; ENTRY_STATE_COUNT],
            counters: EntryCounters::default(),
        })
    }

    /// Returns to FLAT at an episode boundary, clearing every counter.
    pub fn reset(&mut self) {
        self.state = EntryState::Flat;
        self.candidate = None;
        self.visits = [0; ENTRY_STATE_COUNT];
        self.counters = EntryCounters::default();
    }

    /// Applies one bar of evidence and returns the resulting state. Executed trades are untouched.
    ///
    /// A bar that precedes a live candidate's origin is refused with no state change.
    pub fn observe(&mut self, evidence: &EntryEvidence) -> Result<EntryState, DecisioningError> {
        match self.state {
            EntryState::InPosition => return Ok(self.state),
            EntryState::Flat => {
                if evidence.evidence_detected
                    && !evidence.invalidated
                    && (evidence.direction == 1 || evidence.direction == -1)
                {
                    self.candidate = Some(EntryCandidate::new(
                        evidence.direction,
                        evidence.setup_types.clone(),
                        evidence.bar,
                        &evidence.setup_levels,
                    )?);
                    self.counters.candidate_created += 1;
                    self.enter(EntryState::Candidate);
                }
                return Ok(self.state);
            }
            EntryState::Candidate | EntryState::Armed => {}
        }

        let Some((origin_bar, direction)) = self
            .candidate
            .as_ref()
            .map(|candidate| (candidate.origin_bar, candidate.direction))
        else {
            self.clear();
            return Ok(self.state);
        };
        if evidence.bar < origin_bar {
            return Err(DecisioningError::EvidenceOutOfOrder);
        }
        if evidence.bar - origin_bar > self.candidate_max_age_bars {
            self.counters.candidate_expired += 1;
            self.clear();
            return Ok(self.state);
        }

        let opposing = evidence.direction == -direction
            && (evidence.evidence_detected || evidence.retest_confirmed);
        if evidence.invalidated || opposing {
            self.counters.candidate_invalidated += 1;
            self.clear();
            return Ok(self.state);
        }

        if self.state == EntryState::Candidate
            && evidence.arm_condition
            && (!self.arm_requires_retest
                || (evidence.retest_confirmed && evidence.direction == direction))
        {
            self.enter(EntryState::Armed);
        }
        Ok(self.state)
    }

    /// Returns the armed candidate for an execution attempt without consuming it.
    pub fn request_trigger(&mut self) -> Option<EntryCandidate> {
        if self.state != EntryState::Armed {
            return None;
        }
        self.counters.trigger_requested += 1;
        self.candidate.clone()
    }

    /// Records a successful position creation for the armed candidate.
    pub fn mark_entered(&mut self) -> Result<(), DecisioningError> {
        if self.state != EntryState::Armed || self.candidate.is_none() {
            return Err(DecisioningError::InvalidTransition(
                "only an armed candidate can enter a position",
            ));
        }
        self.counters.entered += 1;
        self.enter(EntryState::InPosition);
        Ok(())
    }

    /// Tracks a position opened by an action contract that bypasses the armed gate.
    pub fn mark_external_entry(&mut self) -> Result<(), DecisioningError> {
        if self.state == EntryState::InPosition {
            return Err(DecisioningError::InvalidTransition(
                "cannot record a second entry while already in position",
            ));
        }
        self.counters.entered += 1;
        self.enter(EntryState::InPosition);
        Ok(())
    }

    /// Records an actual open, whether or not an armed candidate caused it.
    pub fn mark_position_opened(&mut self) -> Result<(), DecisioningError> {
        if self.state == EntryState::Armed && self.candidate.is_some() {
            self.mark_entered()
        } else {
            self.mark_external_entry()
        }
    }

    /// Clears the lifecycle after the position closes.
    pub fn mark_closed(&mut self) -> Result<(), DecisioningError> {
        if self.state != EntryState::InPosition {
            return Err(DecisioningError::InvalidTransition(
                "only an open position can be marked closed",
            ));
        }
        self.counters.closed += 1;
        self.clear();
        Ok(())
    }

    /// Clears an unexecuted opportunity. Other states are unchanged.
    pub fn invalidate(&mut self) {
        if matches!(self.state, EntryState::Candidate | EntryState::Armed) {
            self.counters.candidate_invalidated += 1;
            self.clear();
        }
    }

    pub fn is_armed(&self) -> bool {
        self.state == EntryState::Armed
    }

    pub fn is_candidate(&self) -> bool {
        self.state == EntryState::Candidate
    }

    pub fn state(&self) -> EntryState {
        self.state
    }

    pub fn candidate(&self) -> Option<&EntryCandidate> {
        self.candidate.as_ref()
    }

    /// Visits per state, indexed in the order FLAT, CANDIDATE, ARMED, IN_POSITION.
    pub fn visits(&self) -> [u64; ENTRY_STATE_COUNT] {
        self.visits
    }

    pub fn counters(&self) -> EntryCounters {
        self.counters
    }

    fn clear(&mut self) {
        self.state = EntryState::Flat;
        self.candidate = None;
    }

    fn enter(&mut self, state: EntryState) {
        if self.state == EntryState::Armed {
            self.counters.armed_bars += 1;
        }
        self.state = state;
        self.visits[state.index()] += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evidence(bar: i64, direction: i64) -> EntryEvidence {
        EntryEvidence {
            bar,
            evidence_detected: false,
            invalidated: false,
            arm_condition: false,
            retest_confirmed: false,
            direction,
            setup_types: Vec::new(),
            setup_levels: Vec::new(),
        }
    }

    fn detected(bar: i64, direction: i64) -> EntryEvidence {
        EntryEvidence {
            evidence_detected: true,
            ..evidence(bar, direction)
        }
    }

    #[test]
    fn a_detected_signal_opens_a_candidate_then_arms_and_enters() {
        let mut fsm = EntryStateMachine::new(3, false).expect("valid lifetime");
        assert_eq!(fsm.observe(&detected(0, 1)), Ok(EntryState::Candidate));
        let armed = EntryEvidence {
            arm_condition: true,
            ..evidence(1, 1)
        };
        assert_eq!(fsm.observe(&armed), Ok(EntryState::Armed));
        assert!(fsm.is_armed());
        let trigger = fsm.request_trigger().expect("armed candidate");
        assert_eq!(trigger.origin_bar(), 0);
        fsm.mark_position_opened().expect("armed open");
        assert_eq!(fsm.state(), EntryState::InPosition);
        fsm.mark_closed().expect("open position closes");
        assert_eq!(fsm.state(), EntryState::Flat);
        let counters = fsm.counters();
        assert_eq!(counters.candidate_created, 1);
        assert_eq!(counters.trigger_requested, 1);
        assert_eq!(counters.entered, 1);
        assert_eq!(counters.closed, 1);
        assert_eq!(counters.armed_bars, 1);
        assert_eq!(fsm.visits(), [0, 1, 1, 1]);
    }

    #[test]
    fn retest_is_required_when_configured() {
        let mut fsm = EntryStateMachine::new(3, true).expect("valid lifetime");
        fsm.observe(&detected(0, 1)).expect("candidate");
        let armed_without_retest = EntryEvidence {
            arm_condition: true,
            ..evidence(1, 1)
        };
        assert_eq!(
            fsm.observe(&armed_without_retest),
            Ok(EntryState::Candidate)
        );
        let retest_same_side = EntryEvidence {
            arm_condition: true,
            retest_confirmed: true,
            ..evidence(2, 1)
        };
        assert_eq!(fsm.observe(&retest_same_side), Ok(EntryState::Armed));
    }

    #[test]
    fn age_beyond_the_lifetime_expires_and_an_opposing_signal_invalidates() {
        let mut fsm = EntryStateMachine::new(1, false).expect("valid lifetime");
        fsm.observe(&detected(0, 1)).expect("candidate");
        assert_eq!(fsm.observe(&evidence(2, 0)), Ok(EntryState::Flat));
        assert_eq!(fsm.counters().candidate_expired, 1);

        fsm.observe(&detected(3, 1)).expect("candidate");
        let opposing = EntryEvidence {
            evidence_detected: true,
            ..evidence(4, -1)
        };
        assert_eq!(fsm.observe(&opposing), Ok(EntryState::Flat));
        assert_eq!(fsm.counters().candidate_invalidated, 1);
    }

    #[test]
    fn evidence_before_the_origin_is_refused_without_a_state_change() {
        let mut fsm = EntryStateMachine::new(5, false).expect("valid lifetime");
        fsm.observe(&detected(4, 1)).expect("candidate");
        let before = fsm.clone();
        assert_eq!(
            fsm.observe(&evidence(3, 0)),
            Err(DecisioningError::EvidenceOutOfOrder)
        );
        assert_eq!(fsm, before);
    }

    #[test]
    fn lifecycle_calls_in_the_wrong_state_are_refused() {
        let mut fsm = EntryStateMachine::new(0, false).expect("valid lifetime");
        assert!(fsm.mark_entered().is_err());
        assert!(fsm.mark_closed().is_err());
        assert!(fsm.request_trigger().is_none());
        fsm.mark_external_entry()
            .expect("flat accepts an external entry");
        assert!(fsm.mark_external_entry().is_err());
        assert!(fsm.mark_entered().is_err());
    }

    #[test]
    fn invalid_configuration_and_direction_are_refused() {
        assert!(EntryStateMachine::new(-1, false).is_err());
        assert!(EntryCandidate::new(0, Vec::new(), 0, &[]).is_err());
        assert!(EntryCandidate::new(2, Vec::new(), 0, &[]).is_err());
    }

    #[test]
    fn candidate_levels_are_finite_and_sorted() {
        let levels = [
            ("sweep".to_owned(), 2.0),
            ("asian".to_owned(), f64::NAN),
            ("asian".to_owned(), 1.0),
        ];
        let candidate = EntryCandidate::new(1, Vec::new(), 0, &levels).expect("valid");
        assert_eq!(
            candidate.setup_levels(),
            &[("asian".to_owned(), 1.0), ("sweep".to_owned(), 2.0)]
        );
    }

    #[test]
    fn reset_clears_state_visits_and_counters() {
        let mut fsm = EntryStateMachine::new(2, false).expect("valid lifetime");
        fsm.observe(&detected(0, 1)).expect("candidate");
        fsm.reset();
        assert_eq!(
            fsm,
            EntryStateMachine::new(2, false).expect("valid lifetime")
        );
    }
}
