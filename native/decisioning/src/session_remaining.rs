//! Session remaining (scheduled-close path): the Rust port of the New York native clock branch of
//! `candidate_geometry_observation._session_remaining`.
//!
//! Inputs are a UTC decision instant, a scheduled close and a session start as NY wall-clock `HH:MM`, and the
//! minutes per decision step. Local wall times are converted with the recorded NY table
//! (`session_clock`); a wall time that is nonexistent or ambiguous is refused, as `tz_localize` refuses it.
//! Output: remaining decision bars (at least 1) and the normalized session time in [0, 1], or `None` when the
//! session is closed or the window is invalid. Scope: the NY native model only; the other source-clock models
//! and the scheduled-close map stay on the Python reference.

use crate::session_clock::{ny_local_seconds, ny_utc_offset_seconds};

const DAY_SECONDS: i64 = 86_400;

/// UTC instant of a New York wall-clock time on the same local day as `local_seconds`, or `None` when the
/// wall time is nonexistent or ambiguous.
fn local_to_utc(local_seconds: i64) -> Option<i64> {
    let candidates: Vec<i64> = [-14_400_i32, -18_000]
        .into_iter()
        .filter_map(|offset| {
            let utc = local_seconds - i64::from(offset);
            (ny_utc_offset_seconds(utc)? == offset).then_some(utc)
        })
        .collect();
    match candidates.as_slice() {
        [only] => Some(*only),
        _ => None,
    }
}

/// Remaining decision bars and normalized session time for one decision, or `None` when closed or invalid.
pub fn session_remaining(
    now_utc_seconds: i64,
    close_hhmm: (u32, u32),
    start_hhmm: (u32, u32),
    minutes_per_step: f64,
) -> Option<(u32, f64)> {
    let now_local = ny_local_seconds(now_utc_seconds)?;
    let day_start = now_local.div_euclid(DAY_SECONDS) * DAY_SECONDS;
    let close_local = day_start + i64::from(close_hhmm.0) * 3600 + i64::from(close_hhmm.1) * 60;
    let start_local = day_start + i64::from(start_hhmm.0) * 3600 + i64::from(start_hhmm.1) * 60;
    let close = local_to_utc(close_local)?;
    let session_start = local_to_utc(start_local)?;
    let decision_time = now_utc_seconds + (minutes_per_step * 60.0).round() as i64;
    let session_duration = (close - session_start) as f64;
    let seconds_remaining = (close - decision_time) as f64;
    if session_duration <= 0.0 || seconds_remaining <= 0.0 {
        return None;
    }
    let minutes_per_step = minutes_per_step.max(1e-9);
    let bars_remaining = ((seconds_remaining / (60.0 * minutes_per_step)).ceil() as u32).max(1);
    let normalized = (seconds_remaining / session_duration).clamp(0.0, 1.0);
    Some((bars_remaining, normalized))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_remaining_cases::SESSION_REMAINING_CASES;

    #[test]
    fn matches_the_python_reference_on_every_case() {
        for (utc, close, start, mps, expected) in SESSION_REMAINING_CASES {
            let got = session_remaining(*utc, *close, *start, *mps);
            match (got, expected) {
                (None, None) => {}
                (Some((bars, frac)), Some((ebars, efrac))) => {
                    assert_eq!(bars, *ebars, "utc={utc} mps={mps}");
                    assert!(
                        (frac - efrac).abs() < 1e-9,
                        "utc={utc} frac={frac} expected={efrac}"
                    );
                }
                _ => panic!("utc={utc} mps={mps}: got {got:?}, expected {expected:?}"),
            }
        }
    }

    #[test]
    fn closed_after_the_close_and_before_the_start() {
        // 2026-03-09 18:00 NY (EDT) is after the 16:30 close.
        let utc = 1_773_093_600; // 2026-03-09T21:00:00Z
        assert_eq!(session_remaining(utc, (16, 30), (9, 30), 1.0), None);
    }

    #[test]
    fn refuses_a_wall_time_that_does_not_exist_on_a_dst_day() {
        // 2026-03-08 02:30 NY does not exist (spring forward): the close is refused.
        let utc = 1_772_955_600; // 2026-03-08T07:40:00Z, inside the table range
        assert_eq!(session_remaining(utc, (2, 30), (9, 30), 1.0), None);
    }
}
