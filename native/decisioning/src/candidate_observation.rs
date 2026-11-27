//! Tick-book quote lookup and per-slot assembly of `build_candidate_geometry_observation`
//! (`simulation/environment/candidate_geometry_observation.py`).
//!
//! Ported here: the tick-book window and last-quote selection (`TickBook::bar_quotes` is the
//! reference's `TickBook.bar_quotes` over the half-open decision bar), the reference quote and its
//! bar-price fallback (`_reference_quote`, `_select_reference_quote`, `quote_from_bar_price`), the
//! passive limit price (`trading/orders/entry_execution.py::limit_price_from_atr_offset`), and the
//! assembly loop that admits the market and limit slots in the reference's order.
//!
//! Recorded, not ported: the resolutions the reference takes from the environment. The source zone
//! (`_source_zone`), the candidate age (`_candidate_age_fraction`), the signal quality (the row's
//! `entry_idea_*` value), the protective distance bounds (`_geometry_distances`, which runs
//! `place_strategy_order` on the strategy), the session clock (`_session_remaining`, which needs the
//! session calendar and its time zones: DATA) and the environment constants enter as
//! [`CandidateRecord`] and [`ObservationInputs`]. Each recorded distance is keyed by the exact entry
//! price it was measured at, so a price the reference did not measure has no bounds here.
//!
//! Failure policy: the reference returns a no-trade-only frame, rather than raising, whenever an
//! observation input is absent or invalid (no quote, no ATR, closed session, an invalid cost input).
//! This module does the same. A recorded input that an active candidate needs and that is missing is
//! refused, because the reference would have read it.

use crate::candidate_geometry::{
    feature_vector, limit_entry_admissible, passive_offset, round_trip_cost, ttl_fraction,
    CandidateGeometryFrame, CandidateInputs,
};
use crate::trade_setup::EntryType;
use crate::DecisioningError;

/// Nanoseconds per minute, as `pd.Timedelta(minutes=1).value`.
const NANOS_PER_MINUTE: i64 = 60_000_000_000;

/// A sorted bid/ask tick book, the reference's `TickBook` over its arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct TickBook {
    ts_ns: Vec<i64>,
    bid: Vec<f64>,
    ask: Vec<f64>,
}

impl TickBook {
    /// Builds a tick book. The three arrays must match in length and the timestamps must be
    /// non-decreasing, as the reference's `searchsorted` requires.
    pub fn new(ts_ns: Vec<i64>, bid: Vec<f64>, ask: Vec<f64>) -> Result<Self, DecisioningError> {
        if ts_ns.len() != bid.len() || ts_ns.len() != ask.len() {
            return Err(DecisioningError::InvalidCandidate(
                "tick book arrays differ in length",
            ));
        }
        if ts_ns.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(DecisioningError::InvalidCandidate(
                "tick book timestamps must be non-decreasing",
            ));
        }
        Ok(Self { ts_ns, bid, ask })
    }

    /// Quotes with `bar_start <= ts < bar_start + bar_minutes`, in stored order.
    pub fn bar_quotes(&self, bar_start_ns: i64, bar_minutes: i64) -> Vec<(i64, f64, f64)> {
        let end_ns = bar_start_ns + bar_minutes * NANOS_PER_MINUTE;
        let lo = self.ts_ns.partition_point(|ts| *ts < bar_start_ns);
        let hi = self.ts_ns.partition_point(|ts| *ts < end_ns);
        (lo..hi)
            .map(|index| (self.ts_ns[index], self.bid[index], self.ask[index]))
            .collect()
    }

    /// Bid and ask of the last tick in the decision bar, when the bar has one.
    pub fn last_quote(&self, bar_start_ns: i64, bar_minutes: i64) -> Option<(f64, f64)> {
        self.bar_quotes(bar_start_ns, bar_minutes)
            .last()
            .map(|(_, bid, ask)| (*bid, *ask))
    }
}

/// Bid and ask from the decision bar's close and raw spread, as `CostModel.bar_quote` over
/// `quote_from_bar_price`: the raw spread is in points and is converted by the point size; a
/// missing or non-finite raw spread uses the cost model's default spread.
pub fn bar_quote(
    close: f64,
    raw_spread_points: Option<f64>,
    point_size: f64,
    default_spread_points: f64,
) -> (f64, f64) {
    let spread = raw_spread_points
        .filter(|points| points.is_finite())
        .map(|points| points * point_size);
    let spacing = spread.unwrap_or(default_spread_points);
    (close, close + spacing)
}

/// The reference's `_select_reference_quote`: the last causal tick when a tick book is present;
/// otherwise the bar quote, when it is finite and `0 < bid <= ask`. Without a tick in the bar, the
/// bar quote is used only when ticks are optional.
pub fn select_reference_quote(
    tickbook_present: bool,
    last_quote: Option<(f64, f64)>,
    tick_execution_required: bool,
    bar_quote: (f64, f64),
) -> Option<(f64, f64)> {
    if tickbook_present {
        if let Some(quote) = last_quote {
            return Some(quote);
        }
        if tick_execution_required {
            return None;
        }
    }
    let (bid, ask) = bar_quote;
    (bid.is_finite() && ask.is_finite() && 0.0 < bid && bid <= ask).then_some((bid, ask))
}

/// The reference's `_reference_quote` for one decision bar.
pub fn reference_quote(
    book: Option<&TickBook>,
    bar_time_ns: i64,
    tick_bar_minutes: i64,
    tick_execution_required: bool,
    bar_quote: (f64, f64),
) -> Option<(f64, f64)> {
    let last = book.and_then(|book| book.last_quote(bar_time_ns, tick_bar_minutes));
    select_reference_quote(book.is_some(), last, tick_execution_required, bar_quote)
}

/// `limit_price_from_atr_offset`: a passive limit placed `offset_atr` ATR from the reference price,
/// rounded to the price grid toward the trade side (down for a long, up for a short). Returns `None`
/// where the reference raises ValueError (a non-finite input, a non-positive price, ATR or point
/// size, a negative offset, or a non-positive raw price), or for an unknown direction.
pub fn limit_price_from_atr_offset(
    direction: i64,
    reference_price: f64,
    atr: f64,
    offset_atr: f64,
    point_size: f64,
) -> Option<f64> {
    if direction != 1 && direction != -1 {
        return None;
    }
    let values = [reference_price, atr, offset_atr, point_size];
    if !values.iter().all(|value| value.is_finite()) {
        return None;
    }
    if reference_price <= 0.0 || atr <= 0.0 || offset_atr < 0.0 || point_size <= 0.0 {
        return None;
    }
    let raw_price = reference_price - (direction as f64) * atr * offset_atr;
    if raw_price <= 0.0 {
        return None;
    }
    let ticks = raw_price / point_size;
    let rounded = if direction == 1 {
        (ticks + 1e-12).floor()
    } else {
        (ticks - 1e-12).ceil()
    };
    Some(rounded * point_size)
}

/// Recorded resolutions of one candidate at one decision step.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateRecord {
    /// Trade-setup candidate identifier.
    pub candidate_id: usize,
    /// Signed direction of the setup: `1` long, `-1` short.
    pub direction: i64,
    /// Source zone bounds, or `None` when the zone is unavailable.
    pub zone: Option<(f64, f64)>,
    /// Candidate age as a fraction of its lifetime, or `None` when unavailable.
    pub age_fraction: Option<f64>,
    /// The row's signal value for the setup, or `None` when it is not finite.
    pub raw_quality: Option<f64>,
    /// Protective distance bounds (`[min stop, max stop, min target, max target]` in ATR units),
    /// keyed by the exact entry price they were measured at. `None` means the reference found no
    /// bounds at that price.
    pub distances: Vec<(f64, Option<[f64; 4]>)>,
}

impl CandidateRecord {
    /// The bounds measured at `entry_price`: `None` when no measurement exists at that price,
    /// `Some(None)` when the measurement is unavailable.
    fn bounds_at(&self, entry_price: f64) -> Option<Option<[f64; 4]>> {
        self.distances
            .iter()
            .find(|(price, _)| *price == entry_price)
            .map(|(_, bounds)| *bounds)
    }
}

/// Environment constants the observation reads.
#[derive(Debug, Clone, PartialEq)]
pub struct Constants {
    pub point_size: f64,
    pub default_spread_points: f64,
    pub commission_per_lot: f64,
    pub point_value: f64,
    pub contract_size: f64,
    pub tick_fill_slippage_points: f64,
    pub limit_order_max_ttl_bars: i64,
    pub limit_order_max_offset_atr: f64,
}

/// The recorded inputs of one observation.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationInputs {
    /// `candidate_geometry_actions`: when off, the frame is no-trade only.
    pub enabled: bool,
    /// Whether the decision index lies inside the episode.
    pub in_range: bool,
    /// Setup identifiers that keep their slots; `None` keeps every slot.
    pub setup_ids: Option<Vec<usize>>,
    pub bar_time_ns: i64,
    /// Tick-book window length in minutes (`max(1, round(minutes_per_step))`).
    pub tick_bar_minutes: i64,
    pub tick_execution_required: bool,
    /// The decision bar's close, the causal reference price.
    pub bar_close: f64,
    /// The decision bar's raw spread in points, when recorded.
    pub bar_spread_points: Option<f64>,
    /// The decision ATR, or `None` when it is absent or invalid.
    pub atr: Option<f64>,
    /// Remaining bars and the session fraction from the session clock, or `None` when closed.
    pub session: Option<(i64, f64)>,
    /// Trade-setup mask of the step, indexed by candidate identifier (index zero is no-trade).
    pub trade_setup_mask: Vec<f64>,
    /// Recorded resolutions of the candidates.
    pub candidates: Vec<CandidateRecord>,
    pub constants: Constants,
}

/// One observation: the reference quote and the candidate frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub reference_quote: Option<(f64, f64)>,
    pub frame: CandidateGeometryFrame,
}

/// Assembles one observation, as `build_candidate_geometry_observation` does per slot.
///
/// The market slot of a candidate is admitted first. The limit slot follows: its passive offset
/// must lie in `(0, max_offset_atr]`, its limit price must be valid, passive against the quote and
/// inside the zone, and have recorded bounds. A slot is written only when all its features are
/// finite.
pub fn assemble_observation(
    book: Option<&TickBook>,
    input: &ObservationInputs,
) -> Result<Observation, DecisioningError> {
    let constants = &input.constants;
    let bar_quote = bar_quote(
        input.bar_close,
        input.bar_spread_points,
        constants.point_size,
        constants.default_spread_points,
    );
    let quote = reference_quote(
        book,
        input.bar_time_ns,
        input.tick_bar_minutes,
        input.tick_execution_required,
        bar_quote,
    );
    let frame = admit_slots(input, quote)?;
    Ok(Observation {
        reference_quote: quote,
        frame,
    })
}

fn admit_slots(
    input: &ObservationInputs,
    quote: Option<(f64, f64)>,
) -> Result<CandidateGeometryFrame, DecisioningError> {
    let mut frame = CandidateGeometryFrame::new(input.setup_ids.as_deref())?;
    if !input.enabled || !input.in_range {
        return Ok(frame);
    }
    let Some((bid, ask)) = quote else {
        return Ok(frame);
    };
    let reference = input.bar_close;
    let Some(atr) = input.atr else {
        return Ok(frame);
    };
    if reference <= 0.0 {
        return Ok(frame);
    }
    let constants = &input.constants;
    let spread = ask - bid;
    let Ok(cost) = round_trip_cost(
        spread,
        constants.tick_fill_slippage_points,
        constants.commission_per_lot,
        constants.contract_size,
        constants.point_value,
    ) else {
        return Ok(frame);
    };
    let Some((remaining_bars, session_fraction)) = input.session else {
        return Ok(frame);
    };
    let max_ttl = constants.limit_order_max_ttl_bars.max(1);
    let (_, ttl) = ttl_fraction(remaining_bars, max_ttl);

    for (candidate_id, mask) in input.trade_setup_mask.iter().enumerate().skip(1) {
        if mask.is_nan() || *mask <= 0.0 {
            continue;
        }
        let record = input
            .candidates
            .iter()
            .find(|record| record.candidate_id == candidate_id)
            .ok_or(DecisioningError::InvalidCandidate(
                "an active candidate has no recorded inputs",
            ))?;
        let (Some(zone), Some(age)) = (record.zone, record.age_fraction) else {
            continue;
        };
        if !record.raw_quality.is_some_and(|value| value > 0.0) {
            continue;
        }
        let direction = record.direction;
        let width = (zone.1 - zone.0) / atr;

        let market_entry = if direction == 1 { ask } else { bid };
        if let Some(Some(distances)) = record.bounds_at(market_entry) {
            let values = feature_vector(&CandidateInputs {
                direction,
                entry: EntryType::Market,
                entry_price: market_entry,
                reference_price: reference,
                zone_low: zone.0,
                zone_high: zone.1,
                atr,
                spread,
                round_trip_cost: cost,
                distances,
                ttl_fraction: 0.0,
                age_fraction: age,
                session_fraction,
                source_zone_width_atr: width,
            })?;
            frame.admit(candidate_id, EntryType::Market, values)?;
        }

        let midpoint = 0.5 * (zone.0 + zone.1);
        let Some(offset) = passive_offset(
            direction,
            reference,
            midpoint,
            atr,
            constants.limit_order_max_offset_atr,
        ) else {
            continue;
        };
        let Some(limit) =
            limit_price_from_atr_offset(direction, reference, atr, offset, constants.point_size)
        else {
            continue;
        };
        if !limit_entry_admissible(direction, limit, bid, ask, zone.0, zone.1) {
            continue;
        }
        let Some(Some(distances)) = record.bounds_at(limit) else {
            continue;
        };
        let values = feature_vector(&CandidateInputs {
            direction,
            entry: EntryType::Limit,
            entry_price: limit,
            reference_price: reference,
            zone_low: zone.0,
            zone_high: zone.1,
            atr,
            spread,
            round_trip_cost: cost,
            distances,
            ttl_fraction: ttl,
            age_fraction: age,
            session_fraction,
            source_zone_width_atr: width,
        })?;
        frame.admit(candidate_id, EntryType::Limit, values)?;
    }
    Ok(frame)
}
