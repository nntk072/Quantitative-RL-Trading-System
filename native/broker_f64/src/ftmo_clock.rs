//! The FTMO trading day (D-8): the Prague civil date of a UTC instant.
//!
//! Mirrors `trading/risk/ftmo_clock.py`. Prague follows the European rule: UTC+1 in standard time and
//! UTC+2 from 01:00 UTC on the last Sunday of March until 01:00 UTC on the last Sunday of October.

/// Seconds in a civil day.
const DAY_SECONDS: i64 = 86_400;

/// Days since 1970-01-01 of a proleptic Gregorian civil date (Howard Hinnant's algorithm).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Civil date (year, month, day) of a day count since 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Day of week with Sunday = 0 for a day count since 1970-01-01 (1970-01-01 was a Thursday).
fn weekday_sunday0(days: i64) -> i64 {
    (days + 4).rem_euclid(7)
}

/// Seconds since the epoch of 01:00 UTC on the last Sunday of `month` in `year`.
fn last_sunday_switch(year: i64, month: i64) -> i64 {
    // The last day of the month is the day before the first day of the next month.
    let (next_year, next_month) = if month == 12 {
        (year + 1, 1)
    } else {
        (year, month + 1)
    };
    let last_day = days_from_civil(next_year, next_month, 1) - 1;
    let back = weekday_sunday0(last_day);
    (last_day - back) * DAY_SECONDS + 3_600
}

/// The Prague UTC offset in seconds at a UTC instant.
pub fn prague_offset_seconds(utc_seconds: i64) -> i64 {
    let (year, _, _) = civil_from_days(utc_seconds.div_euclid(DAY_SECONDS));
    let start = last_sunday_switch(year, 3);
    let end = last_sunday_switch(year, 10);
    if utc_seconds >= start && utc_seconds < end {
        7_200
    } else {
        3_600
    }
}

/// The Prague civil date (year, month, day) of a UTC instant (`ftmo_trading_day`).
pub fn ftmo_trading_day(utc_seconds: i64) -> (i64, i64, i64) {
    let local = utc_seconds + prague_offset_seconds(utc_seconds);
    civil_from_days(local.div_euclid(DAY_SECONDS))
}
