//! Event clock: one total order over market events and order submissions.
//!
//! Every item is keyed by `(time_ns, seq)`. The clock admits an item only if its key is strictly
//! greater than the last admitted key, so equal timestamps are ordered by the explicit sequence
//! number supplied by the source and a duplicate or regressing key is refused, never reordered.

use crate::ExecError;

/// Position of an item on the clock: UTC nanoseconds, then the source sequence number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EventKey {
    pub time_ns: i64,
    pub seq: u64,
}

/// Admits keys in strictly increasing order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EventClock {
    last: Option<EventKey>,
}

impl EventClock {
    /// A clock that has admitted nothing.
    pub const fn new() -> Self {
        Self { last: None }
    }

    /// The most recently admitted key.
    pub const fn last(&self) -> Option<EventKey> {
        self.last
    }

    /// Admits `key` if it is strictly after the last admitted key.
    pub fn admit(&mut self, key: EventKey) -> Result<(), ExecError> {
        if let Some(last) = self.last {
            if key <= last {
                return Err(ExecError::NonMonotonicClock { last, next: key });
            }
        }
        self.last = Some(key);
        Ok(())
    }
}

/// The timing of one feature row, in UTC nanoseconds.
///
/// A row describes the bar that opens at `event_time_ns` and closes at `close_time_ns`. It may be
/// used as an input only from `available_at_ns` on, and that instant may not precede the close.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureAvailability {
    pub event_time_ns: i64,
    pub close_time_ns: i64,
    pub available_at_ns: i64,
}

/// Checks the action/fill clock of one decision that uses `feature`.
///
/// The decision is keyed at the instant it is taken. It is valid only if the row describes a
/// completed bar (open before close), the row is available no earlier than its close, the decision
/// is taken at or after availability, and the fill event is keyed strictly after the decision. The
/// engine itself consumes no feature rows; callers run this check on each decision they submit.
pub fn check_decision_clock(
    feature: FeatureAvailability,
    decision: EventKey,
    fill: EventKey,
) -> Result<(), ExecError> {
    if feature.event_time_ns >= feature.close_time_ns {
        return Err(ExecError::FeatureClock(
            "feature row must describe a bar that closes after it opens",
        ));
    }
    if feature.available_at_ns < feature.close_time_ns {
        return Err(ExecError::FeatureClock(
            "feature row is available before its bar closes",
        ));
    }
    if decision.time_ns < feature.available_at_ns {
        return Err(ExecError::FeatureClock(
            "decision is taken before the feature row is available",
        ));
    }
    if fill <= decision {
        return Err(ExecError::FeatureClock(
            "fill event is not keyed strictly after the decision",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(time_ns: i64, seq: u64) -> EventKey {
        EventKey { time_ns, seq }
    }

    const OPEN: i64 = 1_000;
    const CLOSE: i64 = 2_000;

    fn row(available_at_ns: i64) -> FeatureAvailability {
        FeatureAvailability {
            event_time_ns: OPEN,
            close_time_ns: CLOSE,
            available_at_ns,
        }
    }

    #[test]
    fn decision_at_close_on_completed_bar_is_admitted() {
        assert_eq!(
            check_decision_clock(row(CLOSE), key(CLOSE, 2), key(CLOSE, 3)),
            Ok(())
        );
    }

    #[test]
    fn decision_before_availability_is_refused() {
        assert!(check_decision_clock(row(CLOSE), key(CLOSE - 1, 2), key(CLOSE, 3)).is_err());
    }

    #[test]
    fn row_available_before_its_close_is_refused() {
        assert!(check_decision_clock(row(CLOSE - 1), key(CLOSE, 2), key(CLOSE, 3)).is_err());
    }

    #[test]
    fn fill_not_strictly_after_decision_is_refused() {
        assert!(check_decision_clock(row(CLOSE), key(CLOSE, 2), key(CLOSE, 2)).is_err());
        assert!(check_decision_clock(row(CLOSE), key(CLOSE, 2), key(CLOSE, 1)).is_err());
    }

    #[test]
    fn degenerate_bar_is_refused() {
        let bad = FeatureAvailability {
            event_time_ns: CLOSE,
            close_time_ns: CLOSE,
            available_at_ns: CLOSE,
        };
        assert!(check_decision_clock(bad, key(CLOSE, 2), key(CLOSE, 3)).is_err());
    }

    #[test]
    fn equal_timestamps_are_ordered_by_sequence() {
        let mut clock = EventClock::new();
        clock.admit(key(10, 1)).unwrap();
        clock.admit(key(10, 2)).unwrap();
        assert_eq!(clock.last(), Some(key(10, 2)));
    }

    #[test]
    fn duplicate_key_is_refused_and_leaves_clock_unchanged() {
        let mut clock = EventClock::new();
        clock.admit(key(10, 1)).unwrap();
        assert_eq!(
            clock.admit(key(10, 1)),
            Err(ExecError::NonMonotonicClock {
                last: key(10, 1),
                next: key(10, 1)
            })
        );
        assert_eq!(clock.last(), Some(key(10, 1)));
    }

    #[test]
    fn lower_sequence_at_equal_time_is_refused() {
        let mut clock = EventClock::new();
        clock.admit(key(10, 5)).unwrap();
        assert!(clock.admit(key(10, 4)).is_err());
    }

    #[test]
    fn earlier_time_is_refused_even_with_higher_sequence() {
        let mut clock = EventClock::new();
        clock.admit(key(10, 1)).unwrap();
        assert!(clock.admit(key(9, 99)).is_err());
    }
}
