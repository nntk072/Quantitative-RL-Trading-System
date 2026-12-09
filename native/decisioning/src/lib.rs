//! Pure decoding for the decisioning action contracts.
//!
//! This crate mirrors the coordinate contracts of `decisioning/actions.py` and
//! `decisioning/trade_setup.py` and the coordinate arithmetic of the environment's action
//! runtime. It has no Python, I/O, broker or learning dependency: it never evaluates a policy
//! and never fits feature state. Each decoder reproduces the reference's order of operations
//! and precision, so the fixture in `fixtures/` pins agreement exactly.
//!
//! Failure policy: a wrong width, a non-finite value, a malformed mask or an unknown category
//! is an error. Out-of-range finite values on the environment path are clipped to `[-1, 1]`
//! first, as the reference does; the strict decoders refuse them instead.
//!
//! Boundary policy: observation windows cross the Python boundary only as validated
//! `qrl_domain::abi` payloads, and their schema identity is the ABI's [`SchemaId`]. Action and
//! eligibility buffers are typed `f32` slices because ABI version 1 defines no payload for them.
//! Checkpoints are accepted only with an exact action identity; any migration is refused here.

pub mod candidate_geometry;
pub mod candidate_observation;
pub mod candidate_resolution;
pub mod checkpoint;
pub mod coordinates;
pub mod discrete;
pub mod entry_idea_zones;
pub mod entry_ideas;
pub mod entry_levels;
pub mod entry_state;
pub mod event_identity;
pub mod input_resolution;
pub mod observation;
pub mod overlay;
pub mod protective_menus;
pub mod session_clock;
pub mod session_clock_table;
pub mod session_remaining;
pub mod session_remaining_cases;
pub mod setup_currency;
pub mod trade_setup;

pub use candidate_geometry::{CandidateGeometryFrame, CandidateInputs};
pub use checkpoint::{verify_action_identity, ActionIdentity, CheckpointRecord};
pub use coordinates::{ExitMode, ManagementMode, TpMode};
pub use discrete::DiscreteSchema;
pub use entry_state::{EntryCandidate, EntryEvidence, EntryState, EntryStateMachine};
pub use overlay::{
    gate_direction, DirectionGate, GateInput, GateOutcome, GateReason, OverlayChoice, OverlayFlags,
    OverlayParams, OverlaySchema,
};
pub use trade_setup::{
    EntryChoice, EntryType, GeometryChoice, SetupStatus, TradeSetupChoice, TradeSetupFlags,
    TradeSetupParams, TradeSetupSchema,
};

/// Number of categorical trade-setup choices, including no-trade at index zero.
pub const TRADE_SETUP_CATEGORY_COUNT: usize = 109;
/// Stable identifier of the no-trade choice.
pub const NO_TRADE_ID: usize = 0;
/// Number of candidate-geometry slots: no-trade plus every setup and entry hypothesis.
pub const CANDIDATE_SLOT_COUNT: usize = 217;
/// Number of entry-lifecycle states: FLAT, CANDIDATE, ARMED and IN_POSITION.
pub const ENTRY_STATE_COUNT: usize = 4;

/// Identity algorithm for schema canonical text. This is an integrity check against silent
/// schema drift, not a cryptographic digest.
pub const FINGERPRINT_ALGORITHM: &str = "fnv1a-64";

/// FNV-1a 64-bit hash of `bytes`.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Failure of a decoding or validation step. Every variant is a refusal, never a repair.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisioningError {
    /// The action vector length differs from the schema width.
    WidthMismatch { expected: usize, found: usize },
    /// A value is NaN or infinite.
    NonFiniteAction { index: usize },
    /// A strict decoder received a value outside its declared unit range.
    OutOfRange { index: usize },
    /// The flag combination is not a valid schema (simplex without multi-target).
    UnsupportedFlags(&'static str),
    /// A caller-supplied parameter is invalid.
    InvalidParameter(&'static str),
    /// Entry-execution coordinates were requested on a schema without them.
    NoEntryExecution,
    /// A categorical trade-setup index is outside the catalog.
    UnknownCategory(i64),
    /// A candidate slot is outside the candidate-geometry layout.
    UnknownSlot(i64),
    /// A discrete action index is outside the categorical menu.
    UnknownDiscreteAction(i64),
    /// An eligibility mask is not a binary vector of the catalog length, or no-trade is masked.
    InvalidMask(&'static str),
    /// Canonical schema text does not match the expected fingerprint.
    FingerprintMismatch { expected: u64, found: u64 },
    /// A setup identity (idea, timeframe, direction) is not in the catalog.
    UnknownSemantics,
    /// A checkpoint's recorded action identity differs from the expected layout.
    CheckpointRefused(&'static str),
    /// A checkpoint needs a schema migration, which this boundary never performs.
    MigrationRefused(&'static str),
    /// An observation schema identity is not an account-state schema of this crate.
    UnsupportedObservationSchema(&'static str),
    /// A candidate-geometry input is outside its physical domain (non-positive scale, bad cost).
    InvalidCandidate(&'static str),
    /// Entry evidence arrived with a bar earlier than the live candidate's origin.
    EvidenceOutOfOrder,
    /// A lifecycle call was made in a state that does not allow it.
    InvalidTransition(&'static str),
}

impl std::fmt::Display for DecisioningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WidthMismatch { expected, found } => {
                write!(
                    f,
                    "action width {found} disagrees with schema width {expected}"
                )
            }
            Self::NonFiniteAction { index } => {
                write!(f, "action value at index {index} is not finite")
            }
            Self::OutOfRange { index } => {
                write!(f, "action value at index {index} is outside its unit range")
            }
            Self::UnsupportedFlags(reason) => write!(f, "unsupported schema flags: {reason}"),
            Self::InvalidParameter(name) => write!(f, "invalid parameter: {name}"),
            Self::NoEntryExecution => {
                write!(
                    f,
                    "entry execution coordinates are not enabled in this schema"
                )
            }
            Self::UnknownCategory(id) => write!(f, "trade setup category {id} is out of range"),
            Self::UnknownSlot(slot) => write!(f, "candidate slot {slot} is out of range"),
            Self::UnknownDiscreteAction(index) => {
                write!(f, "discrete action {index} is out of range")
            }
            Self::InvalidMask(reason) => write!(f, "invalid eligibility mask: {reason}"),
            Self::FingerprintMismatch { expected, found } => {
                write!(
                    f,
                    "schema fingerprint {found:016x} differs from expected {expected:016x}"
                )
            }
            Self::UnknownSemantics => write!(f, "unknown trade setup semantics"),
            Self::CheckpointRefused(reason) => write!(f, "checkpoint refused: {reason}"),
            Self::MigrationRefused(reason) => write!(f, "migration refused: {reason}"),
            Self::UnsupportedObservationSchema(schema) => {
                write!(
                    f,
                    "observation schema {schema} is not an account-state schema"
                )
            }
            Self::InvalidCandidate(reason) => write!(f, "invalid candidate input: {reason}"),
            Self::EvidenceOutOfOrder => {
                write!(
                    f,
                    "entry evidence bars must be monotonic while a candidate is live"
                )
            }
            Self::InvalidTransition(reason) => write!(f, "invalid entry transition: {reason}"),
        }
    }
}

impl std::error::Error for DecisioningError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_matches_the_published_empty_and_abc_vectors() {
        // Reference values for FNV-1a 64: empty input and "a".
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn category_and_slot_counts_match_the_catalog_arithmetic() {
        assert_eq!(TRADE_SETUP_CATEGORY_COUNT, 1 + 2 * 6 * 9);
        assert_eq!(
            CANDIDATE_SLOT_COUNT,
            1 + (TRADE_SETUP_CATEGORY_COUNT - 1) * 2
        );
    }
}
