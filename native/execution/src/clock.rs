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

#[cfg(test)]
mod tests {
    use super::*;

    fn key(time_ns: i64, seq: u64) -> EventKey {
        EventKey { time_ns, seq }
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
