//! The legacy source clocks (D-8): the wall-clock label of a bar converted to an instant.
//!
//! `europe_helsinki` localises the label to Europe/Helsinki (EU rule: UTC+2, UTC+3 from the last Sunday of
//! March to the last Sunday of October). `ftmo_mt5_us_dst` subtracts seven hours and localises the label to
//! America/New_York (US rule, the session clock's offsets). A label that falls in a daylight gap or overlap
//! has no unique instant and is refused, as `session_reference_index` does (`ambiguous="raise"`).

use qrl_decisioning::session_clock::ny_utc_offset_seconds;

use crate::ftmo_clock::prague_offset_seconds;
use crate::BrokerError;

/// The Helsinki UTC offset at an instant (seconds): the EU rule, one hour ahead of Prague.
fn helsinki_offset(utc_seconds: i64) -> i64 {
    prague_offset_seconds(utc_seconds) + 3_600
}

/// Localises a wall label to a unique instant under an offset function, or refuses.
fn localise(
    wall_seconds: i64,
    offset_of: impl Fn(i64) -> Option<i64>,
    candidates: &[i64],
) -> Result<i64, BrokerError> {
    let consistent: Vec<i64> = candidates
        .iter()
        .copied()
        .filter(|&offset| {
            let instant = wall_seconds - offset;
            offset_of(instant) == Some(offset)
        })
        .map(|offset| wall_seconds - offset)
        .collect();
    match consistent.as_slice() {
        [instant] => Ok(*instant),
        _ => Err(BrokerError::InvalidSession),
    }
}

/// The instant (seconds) of a Helsinki wall label.
pub fn helsinki_instant(wall_seconds: i64) -> Result<i64, BrokerError> {
    localise(wall_seconds, |t| Some(helsinki_offset(t)), &[7_200, 10_800])
}

/// The instant (seconds) of an FTMO legacy label: seven hours back, then New York local time.
pub fn ftmo_instant(label_seconds: i64) -> Result<i64, BrokerError> {
    let new_york_wall = label_seconds - 7 * 3_600;
    localise(
        new_york_wall,
        |t| ny_utc_offset_seconds(t).map(i64::from),
        &[-18_000, -14_400],
    )
}
