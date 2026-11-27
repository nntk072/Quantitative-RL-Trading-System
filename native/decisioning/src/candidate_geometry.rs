//! Candidate-geometry arithmetic of `simulation/environment/candidate_geometry_observation.py`.
//!
//! The reference gathers each slot from environment state: source zones from entry-idea
//! context, quotes from the tick book, ATR from feature rows, session clock from the session
//! calendar and protective distances from `place_strategy_order`. Those resolutions stay in
//! Python. This module ports the arithmetic that turns resolved scalars into a slot: the feature
//! vector in schema order, the round-trip cost, the time fractions, the passive-limit and
//! distance-bound admissibility rules, and the fixed-width frame with its mask. Each formula keeps
//! the reference's operation order so float64 results and their float32 storage agree exactly.
//!
//! A slot is admitted only when every feature is finite. Otherwise the candidate is absent from
//! the mask, which is the reference's behaviour and its fail-closed choice.

use crate::trade_setup::{candidate_slot, slot_semantics, EntryType};
use crate::{DecisioningError, CANDIDATE_SLOT_COUNT, NO_TRADE_ID, TRADE_SETUP_CATEGORY_COUNT};

/// Width of one candidate feature vector (`CANDIDATE_GEOMETRY_FEATURE_NAMES`).
pub const CANDIDATE_FEATURE_WIDTH: usize = 16;

/// Resolved scalars of one admitted slot. Distances are in ATR units, times are fractions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateInputs {
    /// Signed direction of the setup: `1` long, `-1` short.
    pub direction: i64,
    pub entry: EntryType,
    pub entry_price: f64,
    /// Causal market price for relative offsets: the decision bar's close.
    pub reference_price: f64,
    pub zone_low: f64,
    pub zone_high: f64,
    /// Positive average true range.
    pub atr: f64,
    pub spread: f64,
    pub round_trip_cost: f64,
    /// `[min stop, max stop, min target, max target]` in ATR units.
    pub distances: [f64; 4],
    pub ttl_fraction: f64,
    pub age_fraction: f64,
    pub session_fraction: f64,
    /// Source-zone width divided by ATR.
    pub source_zone_width_atr: f64,
}

/// Builds the feature vector in `CANDIDATE_GEOMETRY_FEATURE_NAMES` order.
///
/// Refuses a direction other than `1` or `-1` and a non-positive or non-finite ATR or reference
/// price, since the divisions below would otherwise be undefined. Non-finite results are
/// returned as they are; [`CandidateGeometryFrame::admit`] decides their fate.
pub fn feature_vector(
    inputs: &CandidateInputs,
) -> Result<[f32; CANDIDATE_FEATURE_WIDTH], DecisioningError> {
    if inputs.direction != 1 && inputs.direction != -1 {
        return Err(DecisioningError::InvalidCandidate(
            "direction must be 1 or -1",
        ));
    }
    if !(inputs.atr.is_finite() && inputs.atr > 0.0) {
        return Err(DecisioningError::InvalidCandidate(
            "atr must be finite and positive",
        ));
    }
    if !(inputs.reference_price.is_finite() && inputs.reference_price > 0.0) {
        return Err(DecisioningError::InvalidCandidate(
            "reference price must be finite and positive",
        ));
    }
    let atr = inputs.atr;
    let reference = inputs.reference_price;
    let [min_stop, max_stop, min_target, max_target] = inputs.distances;
    let values: [f64; CANDIDATE_FEATURE_WIDTH] = [
        inputs.direction as f64,
        if inputs.entry == EntryType::Limit {
            1.0
        } else {
            0.0
        },
        (inputs.entry_price - reference) / atr,
        (inputs.zone_low - reference) / atr,
        (inputs.zone_high - reference) / atr,
        atr / reference,
        inputs.spread / atr,
        inputs.round_trip_cost / atr,
        min_stop,
        max_stop,
        min_target,
        max_target,
        inputs.ttl_fraction,
        inputs.age_fraction,
        inputs.session_fraction,
        inputs.source_zone_width_atr,
    ];
    let mut out = [0.0_f32; CANDIDATE_FEATURE_WIDTH];
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = value as f32;
    }
    Ok(out)
}

/// Remaining bars and session fraction at the decision time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SessionClock {
    pub bars_remaining: i64,
    /// Seconds to close over the session length, clipped to `[0, 1]`.
    pub fraction: f64,
}

/// Session clock from the seconds to close and the session length (both measured from the
/// decision time). Returns `None` when the session has closed or its length is not positive,
/// which the reference treats as an unavailable slot.
pub fn session_clock(
    seconds_remaining: f64,
    session_duration: f64,
    minutes_per_step: f64,
) -> Option<SessionClock> {
    if !(seconds_remaining.is_finite() && session_duration.is_finite()) {
        return None;
    }
    if session_duration <= 0.0 || seconds_remaining <= 0.0 {
        return None;
    }
    let minutes = minutes_per_step.max(1e-9);
    let bars = (seconds_remaining / (60.0 * minutes)).ceil().max(1.0);
    Some(SessionClock {
        bars_remaining: bars as i64,
        fraction: (seconds_remaining / session_duration).clamp(0.0, 1.0),
    })
}

/// Limit lifetime in bars and as a fraction of the configured maximum.
///
/// The maximum is floored at one bar. The lifetime is the remaining bars capped at the maximum
/// and floored at one, as the reference computes it.
pub fn ttl_fraction(remaining_bars: i64, max_ttl_bars: i64) -> (i64, f64) {
    let max_ttl = max_ttl_bars.max(1);
    let remaining = if remaining_bars > 0 {
        remaining_bars
    } else {
        1
    };
    let ttl_bars = max_ttl.min(remaining).max(1);
    (ttl_bars, ttl_bars as f64 / max_ttl as f64)
}

/// Candidate age in bars from its latest source event, measured at the decision time.
///
/// `decision_ns` and `source_ns` are UTC nanoseconds; the bar length is floored at one
/// nanosecond, as the reference does.
pub fn age_in_bars(decision_ns: i64, source_ns: i64, minutes_per_step: f64) -> f64 {
    let bar_ns = minutes_per_step * 60.0 * 1_000_000_000.0;
    (decision_ns - source_ns) as f64 / bar_ns.max(1.0)
}

/// Candidate age as a fraction of the configured maximum. Ages outside `[0, max]` are absent.
pub fn candidate_age_fraction(age_bars: f64, max_age_bars: i64) -> Option<f64> {
    let max_age = max_age_bars.max(1) as f64;
    if !age_bars.is_finite() || age_bars < 0.0 || age_bars > max_age {
        return None;
    }
    Some((age_bars / max_age).clamp(0.0, 1.0))
}

/// Round-trip execution cost in price units: spread, two slippage legs and two commissions
/// converted through the contract size and point value.
///
/// Refuses a negative spread or commission, negative slippage, and a non-positive contract size
/// or point value, as the reference refuses to build the slot.
pub fn round_trip_cost(
    spread: f64,
    slippage: f64,
    commission: f64,
    contract_size: f64,
    point_value: f64,
) -> Result<f64, DecisioningError> {
    let finite = [spread, slippage, commission, contract_size, point_value]
        .iter()
        .all(|value| value.is_finite());
    if !finite {
        return Err(DecisioningError::InvalidCandidate(
            "cost inputs must be finite",
        ));
    }
    if spread < 0.0 || slippage < 0.0 || commission < 0.0 {
        return Err(DecisioningError::InvalidCandidate(
            "spread, slippage and commission must be non-negative",
        ));
    }
    if contract_size <= 0.0 || point_value <= 0.0 {
        return Err(DecisioningError::InvalidCandidate(
            "contract size and point value must be positive",
        ));
    }
    Ok(spread + 2.0 * slippage + 2.0 * commission / (contract_size * point_value))
}

/// Passive-limit offset in ATR units, when it lies in `(0, max_offset_atr]`.
pub fn passive_offset(
    direction: i64,
    reference: f64,
    zone_midpoint: f64,
    atr: f64,
    max_offset_atr: f64,
) -> Option<f64> {
    let offset = (direction as f64) * (reference - zone_midpoint) / atr;
    if offset.is_finite() && offset > 0.0 && offset <= max_offset_atr {
        Some(offset)
    } else {
        None
    }
}

/// Whether a limit price is passive against the quote and inside the source zone.
///
/// A long limit must lie strictly below the ask, a short limit strictly above the bid, and both
/// must sit within the zone bounds inclusively.
pub fn limit_entry_admissible(
    direction: i64,
    limit: f64,
    bid: f64,
    ask: f64,
    zone_low: f64,
    zone_high: f64,
) -> bool {
    let passive = if direction == 1 {
        limit < ask
    } else {
        limit > bid
    };
    passive && zone_low <= limit && limit <= zone_high
}

/// Stop and target distance bounds in ATR units from the protective menus.
///
/// `stop_prices` and `target_prices` are the menu prices of `place_strategy_order`. Returns
/// `None` when either menu is empty or any bound is not finite and positive.
pub fn distance_bounds(
    entry: f64,
    atr: f64,
    stop_prices: &[f64],
    target_prices: &[f64],
) -> Option<[f64; 4]> {
    if stop_prices.is_empty() || target_prices.is_empty() {
        return None;
    }
    let stops: Vec<f64> = stop_prices
        .iter()
        .map(|price| (entry - price).abs() / atr)
        .collect();
    let targets: Vec<f64> = target_prices
        .iter()
        .map(|price| (price - entry).abs() / atr)
        .collect();
    let fold = |values: &[f64], pick_min: bool| {
        values.iter().copied().fold(
            if pick_min {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            },
            |acc, value| {
                if pick_min {
                    acc.min(value)
                } else {
                    acc.max(value)
                }
            },
        )
    };
    let bounds = [
        fold(&stops, true),
        fold(&stops, false),
        fold(&targets, true),
        fold(&targets, false),
    ];
    bounds
        .iter()
        .all(|value| value.is_finite() && *value > 0.0)
        .then_some(bounds)
}

/// The fixed-width candidate frame: ids, features and eligibility mask over every slot.
///
/// Index zero (no-trade) is always eligible, even when candidate geometry is disabled, as in the
/// reference. Slots of setups outside the active set carry the no-trade identifier.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateGeometryFrame {
    candidate_ids: Vec<i64>,
    features: Vec<[f32; CANDIDATE_FEATURE_WIDTH]>,
    mask: Vec<bool>,
}

impl CandidateGeometryFrame {
    /// An empty frame. `setup_ids`, when given, restricts the candidate identifiers; any other
    /// identifier is replaced by no-trade. Identifiers outside the catalog are refused.
    pub fn new(setup_ids: Option<&[usize]>) -> Result<Self, DecisioningError> {
        if let Some(bad) = setup_ids.and_then(|ids| {
            ids.iter()
                .find(|id| **id >= TRADE_SETUP_CATEGORY_COUNT)
                .copied()
        }) {
            return Err(DecisioningError::UnknownCategory(bad as i64));
        }
        let mut candidate_ids = Vec::with_capacity(CANDIDATE_SLOT_COUNT);
        for slot in 0..CANDIDATE_SLOT_COUNT {
            let (id, _) = slot_semantics(slot as i64)?;
            let keep = match setup_ids {
                None => true,
                Some(ids) => id == NO_TRADE_ID || ids.contains(&id),
            };
            candidate_ids.push(if keep { id as i64 } else { NO_TRADE_ID as i64 });
        }
        let mut mask = vec![false; CANDIDATE_SLOT_COUNT];
        mask[NO_TRADE_ID] = true;
        Ok(Self {
            candidate_ids,
            features: vec![[0.0; CANDIDATE_FEATURE_WIDTH]; CANDIDATE_SLOT_COUNT],
            mask,
        })
    }

    /// Candidate identifier of every slot.
    pub fn candidate_ids(&self) -> &[i64] {
        &self.candidate_ids
    }

    /// Feature vector of every slot; zero where the slot is not admitted.
    pub fn features(&self) -> &[[f32; CANDIDATE_FEATURE_WIDTH]] {
        &self.features
    }

    /// Eligibility of every slot.
    pub fn mask(&self) -> &[bool] {
        &self.mask
    }

    /// Admits a slot with its feature vector. Returns `true` when the slot became eligible.
    ///
    /// A non-finite feature leaves the slot ineligible and its storage zero, which is the
    /// reference's behaviour. The no-trade identifier has no slot and is refused.
    pub fn admit(
        &mut self,
        candidate_id: usize,
        entry: EntryType,
        values: [f32; CANDIDATE_FEATURE_WIDTH],
    ) -> Result<bool, DecisioningError> {
        let slot = candidate_slot(candidate_id, entry)?;
        if values.iter().any(|value| !value.is_finite()) {
            return Ok(false);
        }
        self.features[slot] = values;
        self.mask[slot] = true;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observation::CANDIDATE_GEOMETRY_FEATURE_NAMES;

    fn inputs(entry: EntryType, direction: i64) -> CandidateInputs {
        CandidateInputs {
            direction,
            entry,
            entry_price: 101.0,
            reference_price: 100.0,
            zone_low: 99.0,
            zone_high: 100.5,
            atr: 2.0,
            spread: 0.5,
            round_trip_cost: 1.5,
            distances: [0.5, 2.0, 1.0, 4.0],
            ttl_fraction: 0.4,
            age_fraction: 0.25,
            session_fraction: 0.75,
            source_zone_width_atr: 0.75,
        }
    }

    #[test]
    fn feature_vector_follows_the_documented_order_and_formulas() {
        let values = feature_vector(&inputs(EntryType::Limit, -1)).unwrap();
        assert_eq!(values.len(), CANDIDATE_GEOMETRY_FEATURE_NAMES.len());
        let named = |name: &str| {
            let index = CANDIDATE_GEOMETRY_FEATURE_NAMES
                .iter()
                .position(|candidate| *candidate == name)
                .unwrap();
            values[index]
        };
        assert_eq!(named("direction"), -1.0);
        assert_eq!(named("entry_type_limit"), 1.0);
        assert_eq!(named("entry_price_offset_atr"), 0.5);
        assert_eq!(named("source_zone_low_offset_atr"), -0.5);
        assert_eq!(named("source_zone_high_offset_atr"), 0.25);
        assert_eq!(named("atr_over_reference_price"), 0.02);
        assert_eq!(named("maximum_target_distance_atr"), 4.0);
        assert_eq!(named("session_close_time_fraction"), 0.75);
        assert_eq!(named("source_zone_width_atr"), 0.75);
        let market = feature_vector(&inputs(EntryType::Market, 1)).unwrap();
        assert_eq!(market[1], 0.0);
    }

    #[test]
    fn feature_vector_refuses_invalid_scales_and_direction() {
        let mut bad = inputs(EntryType::Market, 1);
        bad.direction = 0;
        assert!(feature_vector(&bad).is_err());
        bad = inputs(EntryType::Market, 1);
        bad.atr = 0.0;
        assert!(feature_vector(&bad).is_err());
        bad = inputs(EntryType::Market, 1);
        bad.reference_price = f64::NAN;
        assert!(feature_vector(&bad).is_err());
    }

    #[test]
    fn session_and_ttl_fractions_clip_and_floor() {
        assert_eq!(session_clock(0.0, 3600.0, 1.0), None);
        assert_eq!(session_clock(60.0, 0.0, 1.0), None);
        let clock = session_clock(61.0, 120.0, 1.0).unwrap();
        assert_eq!(clock.bars_remaining, 2);
        assert_eq!(clock.fraction, 61.0 / 120.0);
        assert_eq!(session_clock(500.0, 100.0, 1.0).unwrap().fraction, 1.0);
        assert_eq!(ttl_fraction(0, 5), (1, 0.2));
        assert_eq!(ttl_fraction(9, 5), (5, 1.0));
        assert_eq!(ttl_fraction(2, 0), (1, 1.0));
    }

    #[test]
    fn ages_outside_the_window_are_absent() {
        assert_eq!(age_in_bars(120_000_000_000, 60_000_000_000, 1.0), 1.0);
        assert_eq!(candidate_age_fraction(1.0, 4), Some(0.25));
        assert_eq!(candidate_age_fraction(-0.5, 4), None);
        assert_eq!(candidate_age_fraction(4.5, 4), None);
        assert_eq!(candidate_age_fraction(f64::NAN, 4), None);
    }

    #[test]
    fn round_trip_cost_and_its_refusals() {
        let cost = round_trip_cost(0.5, 0.25, 3.5, 100.0, 2.0).unwrap();
        assert_eq!(cost, 0.5 + 2.0 * 0.25 + 2.0 * 3.5 / (100.0 * 2.0));
        assert!(round_trip_cost(-0.1, 0.0, 0.0, 1.0, 1.0).is_err());
        assert!(round_trip_cost(0.0, -0.1, 0.0, 1.0, 1.0).is_err());
        assert!(round_trip_cost(0.0, 0.0, 0.0, 0.0, 1.0).is_err());
        assert!(round_trip_cost(0.0, 0.0, f64::INFINITY, 1.0, 1.0).is_err());
    }

    #[test]
    fn passive_limits_and_distance_bounds_follow_the_reference_rules() {
        assert_eq!(passive_offset(1, 100.0, 99.0, 2.0, 1.0), Some(0.5));
        assert_eq!(passive_offset(1, 100.0, 101.0, 2.0, 1.0), None);
        assert_eq!(passive_offset(-1, 100.0, 101.0, 2.0, 1.0), Some(0.5));
        assert_eq!(passive_offset(1, 100.0, 97.0, 2.0, 1.0), None);
        assert!(limit_entry_admissible(1, 99.5, 99.0, 100.0, 99.0, 100.0));
        assert!(!limit_entry_admissible(1, 100.0, 99.0, 100.0, 99.0, 101.0));
        assert!(limit_entry_admissible(
            -1, 100.5, 100.0, 101.0, 100.0, 101.0
        ));
        assert!(!limit_entry_admissible(
            -1, 100.0, 100.0, 101.0, 99.0, 101.0
        ));
        assert_eq!(
            distance_bounds(100.0, 2.0, &[99.0, 98.0], &[103.0, 106.0]),
            Some([0.5, 1.0, 1.5, 3.0])
        );
        assert_eq!(distance_bounds(100.0, 2.0, &[], &[103.0]), None);
        assert_eq!(distance_bounds(100.0, 2.0, &[100.0], &[103.0]), None);
    }

    #[test]
    fn frame_masks_no_trade_and_admits_only_finite_slots() {
        let mut frame = CandidateGeometryFrame::new(None).unwrap();
        assert_eq!(frame.candidate_ids().len(), CANDIDATE_SLOT_COUNT);
        assert_eq!(frame.mask().iter().filter(|value| **value).count(), 1);
        let values = feature_vector(&inputs(EntryType::Market, 1)).unwrap();
        assert!(frame.admit(1, EntryType::Market, values).unwrap());
        assert!(frame.mask()[1]);
        assert_eq!(frame.features()[1], values);
        let mut poisoned = values;
        poisoned[3] = f32::NAN;
        assert!(!frame.admit(2, EntryType::Limit, poisoned).unwrap());
        assert!(!frame.mask()[4]);
        assert_eq!(frame.features()[4], [0.0; CANDIDATE_FEATURE_WIDTH]);
        assert!(frame.admit(NO_TRADE_ID, EntryType::Market, values).is_err());
    }

    #[test]
    fn setup_restriction_replaces_inactive_ids_with_no_trade() {
        let frame = CandidateGeometryFrame::new(Some(&[1])).unwrap();
        assert_eq!(frame.candidate_ids()[1], 1);
        assert_eq!(frame.candidate_ids()[2], 1);
        assert_eq!(frame.candidate_ids()[3], 0);
        assert!(CandidateGeometryFrame::new(Some(&[TRADE_SETUP_CATEGORY_COUNT])).is_err());
    }
}
