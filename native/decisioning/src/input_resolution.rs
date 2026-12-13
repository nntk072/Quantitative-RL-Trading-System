//! Input resolution of the candidate-geometry slot (`simulation/environment/candidate_geometry_observation.py`).
//!
//! Each function here is a pure step of the reference's slot construction: the decision ATR, the
//! reference quote, the source-zone choice, the standard-deviation band, the candidate age, the
//! protective distance bounds and the ATR-offset limit price. Every step takes its inputs as
//! values, so a fixture can pin it. Steps that read the environment itself stay in Python: the
//! strategy's protective menu (`place_strategy_order`), the session calendar, the tick book
//! lookup, the entry-idea context built from a feature row, and the candidate event identities.
//! The per-slot assembly that combines these steps is not ported in this module.
//!
//! Refusal is fail-closed throughout: an absent, non-finite or out-of-domain input yields `None`
//! or an error, never a substitute value.

use crate::candidate_geometry::{age_in_bars, candidate_age_fraction};
use crate::DecisioningError;

/// The decision ATR: `atr_5` when the row carries it (even as NaN), otherwise `atr`.
///
/// `None` marks an absent key. The result is `None` unless the value is finite and positive, as
/// the reference refuses a slot whose ATR is missing, non-finite or not positive.
pub fn resolve_atr(atr_5: Option<f64>, atr: Option<f64>) -> Option<f64> {
    let raw = atr_5.or(atr).unwrap_or(f64::NAN);
    (raw.is_finite() && raw > 0.0).then_some(raw)
}

/// The quote that prices a decision: the last tick of the bar when a tick book exists, else the
/// bar-price quote.
///
/// With a tick book and no tick in the bar, a required tick quote is absent and the decision is
/// refused; an optional one falls back to the bar quote. A tick quote is returned as recorded.
/// The bar quote must be finite with `0 < bid <= ask`.
pub fn reference_quote(
    tickbook_present: bool,
    last_quote: Option<(f64, f64)>,
    tick_execution_required: bool,
    bar_quote: (f64, f64),
) -> Option<(f64, f64)> {
    if tickbook_present {
        if last_quote.is_some() {
            return last_quote;
        }
        if tick_execution_required {
            return None;
        }
    }
    let (bid, ask) = bar_quote;
    (bid.is_finite() && ask.is_finite() && 0.0 < bid && bid <= ask).then_some((bid, ask))
}

/// One entry-idea zone of a decision row, as the context builder reports it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoneRecord<'a> {
    pub idea: &'a str,
    pub timeframe: &'a str,
    pub family: &'a str,
    /// Zone start in UTC nanoseconds; an absent start is recorded as zero, as the reference does.
    pub start_time_ns: i64,
    pub low: f64,
    pub high: f64,
}

/// The source zone of a setup: the latest matching zone, preferring IFVG zones for PO3 setups.
///
/// "Latest" is the largest start time, then the largest low, then the largest high. The zone is
/// returned only when its bounds are finite and ordered. A matching zone with a non-finite bound
/// makes the choice unavailable: the reference's order over such keys is undefined, so the port
/// refuses to choose rather than pick one.
pub fn select_zone(zones: &[ZoneRecord<'_>], idea: &str, timeframe: &str) -> Option<(f64, f64)> {
    let mut matching: Vec<&ZoneRecord<'_>> = zones
        .iter()
        .filter(|zone| zone.idea == idea && zone.timeframe.eq_ignore_ascii_case(timeframe))
        .collect();
    if idea == "po3" {
        let ifvg: Vec<&ZoneRecord<'_>> = matching
            .iter()
            .copied()
            .filter(|zone| zone.family.eq_ignore_ascii_case("ifvg"))
            .collect();
        if !ifvg.is_empty() {
            matching = ifvg;
        }
    }
    if matching.is_empty()
        || matching
            .iter()
            .any(|zone| !(zone.low.is_finite() && zone.high.is_finite()))
    {
        return None;
    }
    let latest = matching.into_iter().max_by(|a, b| {
        a.start_time_ns
            .cmp(&b.start_time_ns)
            .then(a.low.total_cmp(&b.low))
            .then(a.high.total_cmp(&b.high))
    })?;
    (latest.low <= latest.high).then_some((latest.low, latest.high))
}

/// The standard-deviation band as a source zone: both edges present, finite and ordered.
pub fn standard_deviation_zone(low: Option<f64>, high: Option<f64>) -> Option<(f64, f64)> {
    match (low, high) {
        (Some(low), Some(high)) if low.is_finite() && high.is_finite() && low <= high => {
            Some((low, high))
        }
        _ => None,
    }
}

/// Candidate age as a fraction of its lifetime, measured from the latest source event.
///
/// `decision_ns` is the decision time in UTC nanoseconds, one bar after the completed bar. No
/// source event gives no age.
pub fn age_fraction_from_sources(
    decision_ns: i64,
    source_ns: &[i64],
    minutes_per_step: f64,
    max_age_bars: i64,
) -> Option<f64> {
    let latest = source_ns.iter().copied().max()?;
    candidate_age_fraction(
        age_in_bars(decision_ns, latest, minutes_per_step),
        max_age_bars,
    )
}

/// Limit price at a passive ATR offset from the reference, rounded toward the passive side.
///
/// A long limit is rounded down to the price grid and a short limit up, after a `1e-12` tick
/// tolerance on each side. Inputs must be finite, the reference, ATR and point size positive and
/// the offset non-negative. A raw price that is not positive is refused.
pub fn limit_price_from_atr_offset(
    direction: i64,
    reference_price: f64,
    atr: f64,
    offset_atr: f64,
    point_size: f64,
) -> Result<f64, DecisioningError> {
    if direction != 1 && direction != -1 {
        return Err(DecisioningError::InvalidParameter(
            "direction must be -1 or +1",
        ));
    }
    if ![reference_price, atr, offset_atr, point_size]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(DecisioningError::InvalidParameter(
            "limit price inputs must be finite",
        ));
    }
    if reference_price <= 0.0 || atr <= 0.0 || offset_atr < 0.0 || point_size <= 0.0 {
        return Err(DecisioningError::InvalidParameter(
            "reference price, ATR, and point size must be positive; offset nonnegative",
        ));
    }
    let raw_price = reference_price - (direction as f64) * atr * offset_atr;
    if raw_price <= 0.0 {
        return Err(DecisioningError::InvalidParameter(
            "limit price must remain positive",
        ));
    }
    let ticks = raw_price / point_size;
    let rounded_ticks = if direction == 1 {
        (ticks + 1e-12).floor()
    } else {
        (ticks - 1e-12).ceil()
    };
    Ok(rounded_ticks * point_size)
}

/// Finite levels copied in key-then-value order, as the reference's immutable setup levels.
pub(crate) fn finite_levels(levels: &[(String, f64)]) -> Vec<(String, f64)> {
    let mut copied: Vec<(String, f64)> = levels
        .iter()
        .filter(|(_, value)| value.is_finite())
        .cloned()
        .collect();
    copied.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    copied
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZONE_1: ZoneRecord<'static> = ZoneRecord {
        idea: "order_block",
        timeframe: "M5",
        family: "",
        start_time_ns: 10,
        low: 99.0,
        high: 100.0,
    };

    #[test]
    fn atr_prefers_atr_5_and_refuses_invalid_values() {
        assert_eq!(resolve_atr(Some(2.0), Some(3.0)), Some(2.0));
        assert_eq!(resolve_atr(None, Some(3.0)), Some(3.0));
        assert_eq!(
            resolve_atr(Some(f64::NAN), Some(3.0)),
            None,
            "present but NaN"
        );
        assert_eq!(resolve_atr(Some(0.0), Some(3.0)), None);
        assert_eq!(resolve_atr(None, None), None);
    }

    #[test]
    fn tick_quote_is_used_or_refused_before_the_bar_quote() {
        let bar = (99.0, 99.5);
        assert_eq!(
            reference_quote(true, Some((100.0, 100.1)), true, bar),
            Some((100.0, 100.1))
        );
        assert_eq!(reference_quote(true, None, true, bar), None);
        assert_eq!(reference_quote(true, None, false, bar), Some(bar));
        assert_eq!(reference_quote(false, None, true, bar), Some(bar));
        assert_eq!(reference_quote(false, None, false, (1.0, 0.5)), None);
        assert_eq!(reference_quote(false, None, false, (f64::NAN, 1.0)), None);
    }

    #[test]
    fn po3_prefers_ifvg_zones_and_the_latest_start_wins() {
        let zones = [
            ZoneRecord {
                idea: "po3",
                timeframe: "m5",
                family: "fvg",
                start_time_ns: 50,
                low: 90.0,
                high: 91.0,
            },
            ZoneRecord {
                idea: "po3",
                timeframe: "M5",
                family: "IFVG",
                start_time_ns: 20,
                low: 95.0,
                high: 96.0,
            },
            ZoneRecord {
                idea: "po3",
                timeframe: "M5",
                family: "ifvg",
                start_time_ns: 30,
                low: 97.0,
                high: 98.0,
            },
        ];
        assert_eq!(select_zone(&zones, "po3", "M5"), Some((97.0, 98.0)));
        assert_eq!(select_zone(&zones, "po3", "M15"), None);
    }

    #[test]
    fn zone_selection_refuses_inverted_and_non_finite_matches() {
        let inverted = ZoneRecord {
            low: 101.0,
            high: 100.0,
            ..ZONE_1
        };
        assert_eq!(select_zone(&[inverted], "order_block", "M5"), None);
        let non_finite = ZoneRecord {
            low: f64::NAN,
            ..ZONE_1
        };
        assert_eq!(
            select_zone(&[ZONE_1, non_finite], "order_block", "M5"),
            None
        );
        assert_eq!(
            select_zone(&[ZONE_1], "order_block", "M5"),
            Some((99.0, 100.0))
        );
    }

    #[test]
    fn standard_deviation_band_needs_both_edges_ordered() {
        assert_eq!(
            standard_deviation_zone(Some(1.0), Some(2.0)),
            Some((1.0, 2.0))
        );
        assert_eq!(standard_deviation_zone(Some(2.0), Some(1.0)), None);
        assert_eq!(standard_deviation_zone(None, Some(2.0)), None);
        assert_eq!(standard_deviation_zone(Some(f64::NAN), Some(2.0)), None);
    }

    #[test]
    fn age_uses_the_latest_source_and_respects_the_lifetime() {
        let minute_ns = 60_000_000_000_i64;
        let decision = 10 * minute_ns;
        assert_eq!(age_fraction_from_sources(decision, &[], 1.0, 4), None);
        assert_eq!(
            age_fraction_from_sources(decision, &[0, 8 * minute_ns], 1.0, 4),
            Some(0.5)
        );
        assert_eq!(
            age_fraction_from_sources(decision, &[11 * minute_ns], 1.0, 4),
            None
        );
        assert_eq!(
            age_fraction_from_sources(decision, &[0], 1.0, 4),
            None,
            "older than the lifetime"
        );
    }

    #[test]
    fn limit_price_rounds_toward_the_passive_side() {
        // Long: 100 - 1 * 0.5 * 2 = 99.0 exactly on the grid.
        assert_eq!(
            limit_price_from_atr_offset(1, 100.0, 2.0, 0.5, 0.25),
            Ok(99.0)
        );
        // Short: 100 + 0.3 * 1 = 100.3, rounded up to the 0.25 grid.
        assert_eq!(
            limit_price_from_atr_offset(-1, 100.0, 1.0, 0.3, 0.25),
            Ok(100.5)
        );
        // Long rounding down: 100 - 0.3 = 99.7, floored to 99.5.
        assert_eq!(
            limit_price_from_atr_offset(1, 100.0, 1.0, 0.3, 0.25),
            Ok(99.5)
        );
    }

    #[test]
    fn limit_price_refuses_out_of_domain_inputs() {
        assert!(limit_price_from_atr_offset(0, 100.0, 1.0, 0.0, 0.01).is_err());
        assert!(limit_price_from_atr_offset(1, f64::NAN, 1.0, 0.0, 0.01).is_err());
        assert!(limit_price_from_atr_offset(1, 100.0, 0.0, 0.0, 0.01).is_err());
        assert!(limit_price_from_atr_offset(1, 100.0, 1.0, -0.1, 0.01).is_err());
        assert!(limit_price_from_atr_offset(1, 100.0, 1.0, 0.0, 0.0).is_err());
        assert!(limit_price_from_atr_offset(1, 1.0, 1.0, 5.0, 0.01).is_err());
    }

    #[test]
    fn finite_levels_drop_non_finite_values_and_sort_by_key() {
        let levels = [
            ("b".to_owned(), 1.0),
            ("a".to_owned(), f64::INFINITY),
            ("a".to_owned(), 0.5),
        ];
        assert_eq!(
            finite_levels(&levels),
            vec![("a".to_owned(), 0.5), ("b".to_owned(), 1.0)]
        );
    }
}
