//! The NY session calendar of the environment (D-8): the bars inside the session window and the
//! boundary flag of the last bar of each run (`_resolve_ny_indices` and `_is_ny_session_boundary`).
//!
//! The session is 08:30 to 15:00 in America/Chicago with the native clock model, so the window is
//! Chicago local time. Chicago follows the same US daylight rule as New York, one hour behind it, so
//! the Chicago local time is the New York local time less one hour.

use qrl_decisioning::session_clock::ny_local_seconds;

use crate::BrokerError;

/// Seconds in a civil day.
const DAY_SECONDS: i64 = 86_400;
/// The Chicago offset from New York on the same DST rule.
const CHICAGO_BEHIND_NY_SECONDS: i64 = 3_600;

/// Chicago local time of day, in seconds, of a bar instant in nanoseconds (UTC).
pub fn chicago_time_of_day(bar_ns: i64) -> Result<i64, BrokerError> {
    let utc_seconds = bar_ns.div_euclid(1_000_000_000);
    let ny_local = ny_local_seconds(utc_seconds).ok_or(BrokerError::InvalidSession)?;
    Ok((ny_local - CHICAGO_BEHIND_NY_SECONDS).rem_euclid(DAY_SECONDS))
}

/// The indices of the bars whose Chicago time of day lies in `[start, end]` (both inclusive, in
/// seconds). `start` must not exceed `end`; a window across midnight is not used by the environment.
pub fn ny_session_indices(
    bar_ns: &[i64],
    start_seconds: i64,
    end_seconds: i64,
) -> Result<Vec<usize>, BrokerError> {
    if start_seconds > end_seconds {
        return Err(BrokerError::InvalidSession);
    }
    let mut indices = Vec::new();
    for (index, &instant) in bar_ns.iter().enumerate() {
        let time = chicago_time_of_day(instant)?;
        if time >= start_seconds && time <= end_seconds {
            indices.push(index);
        }
    }
    Ok(indices)
}

/// `_is_ny_session_boundary`: the current NY position is the last bar of its run. The last NY bar of
/// the list always is; otherwise the next NY bar must be more than one bar ahead.
pub fn is_session_boundary(ny_indices: &[usize], ny_position: usize, step_index: usize) -> bool {
    if ny_position + 1 >= ny_indices.len() {
        return !ny_indices.is_empty();
    }
    ny_indices[ny_position + 1] > step_index + 1
}
