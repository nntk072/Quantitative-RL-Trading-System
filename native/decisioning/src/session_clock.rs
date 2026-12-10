//! Session clock: UTC to America/New_York offset from the recorded time-zone table.
//!
//! The table is generated from `tests/fixtures/parity/native/decisioning/ny_tz_transitions_v1.json` (decision 20) and
//! covers 2024 through 2027. Outside that range the lookup refuses (returns `None`); it never guesses.
//! This module ports the offset step of `_session_remaining`; the scheduled-close logic stays on the
//! Python reference until its own parity is written.

use crate::session_clock_table::NY_TRANSITIONS_UTC;

/// First instant covered by the table (2024-01-01T00:00:00Z), inclusive.
pub const RANGE_START_UTC: i64 = 1_704_067_200;
/// First instant after the table (2028-01-01T00:00:00Z), exclusive.
pub const RANGE_END_UTC: i64 = 1_830_297_600;
/// New York offset in force at `RANGE_START_UTC` (EST, -5h), before the first listed transition.
pub const RANGE_START_OFFSET_SECONDS: i32 = -18_000;

/// UTC offset in seconds (east positive) for New York at the given UTC instant, in seconds since the epoch.
///
/// Returns `None` outside `[RANGE_START_UTC, RANGE_END_UTC)`: the caller must fail closed.
pub fn ny_utc_offset_seconds(utc_seconds: i64) -> Option<i32> {
    if !(RANGE_START_UTC..RANGE_END_UTC).contains(&utc_seconds) {
        return None;
    }
    // The offset in force is the one set by the last transition at or before `utc_seconds`;
    // before the first listed transition it is the range-start offset.
    let index = NY_TRANSITIONS_UTC.partition_point(|(at, _)| *at <= utc_seconds);
    if index == 0 {
        return Some(RANGE_START_OFFSET_SECONDS);
    }
    NY_TRANSITIONS_UTC.get(index - 1).map(|(_, offset)| *offset)
}

/// New York wall-clock seconds (local epoch seconds) for a UTC instant, or `None` outside the table.
pub fn ny_local_seconds(utc_seconds: i64) -> Option<i64> {
    ny_utc_offset_seconds(utc_seconds).map(|offset| utc_seconds + i64::from(offset))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_clock_table::PARITY_SAMPLES;

    #[test]
    fn spring_forward_changes_offset_at_the_transition_instant() {
        // 2026-03-08 07:00:00 UTC is 03:00 EDT (-4h); one second earlier is still EST (-5h).
        assert_eq!(ny_utc_offset_seconds(1_772_953_200), Some(-14_400));
        assert_eq!(ny_utc_offset_seconds(1_772_953_199), Some(-18_000));
    }

    #[test]
    fn fall_back_changes_offset_at_the_transition_instant() {
        // 2026-11-01 06:00:00 UTC is 01:00 EST (-5h); one second earlier is still EDT (-4h).
        assert_eq!(ny_utc_offset_seconds(1_793_512_800), Some(-18_000));
        assert_eq!(ny_utc_offset_seconds(1_793_512_799), Some(-14_400));
    }

    #[test]
    fn matches_zoneinfo_on_every_sample() {
        for (utc, expected) in PARITY_SAMPLES {
            assert_eq!(ny_utc_offset_seconds(*utc), Some(*expected), "utc={utc}");
        }
    }

    #[test]
    fn refuses_instants_outside_the_table() {
        assert_eq!(ny_utc_offset_seconds(RANGE_START_UTC - 1), None);
        assert_eq!(ny_utc_offset_seconds(RANGE_END_UTC - 1), Some(-18_000));
        assert_eq!(ny_utc_offset_seconds(RANGE_END_UTC), None);
    }

    #[test]
    fn range_start_offset_is_est() {
        assert_eq!(ny_utc_offset_seconds(RANGE_START_UTC), Some(-18_000));
        assert_eq!(ny_utc_offset_seconds(1_710_054_000 - 1), Some(-18_000));
    }

    #[test]
    fn local_seconds_add_the_offset() {
        assert_eq!(
            ny_local_seconds(1_772_953_200),
            Some(1_772_953_200 - 14_400)
        );
    }
}
