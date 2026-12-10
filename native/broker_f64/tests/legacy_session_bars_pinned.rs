//! The session bars under the legacy clocks (`tests/fixtures/parity/native/broker_f64/legacy_session_bars_v1.json`): each wall label is
//! converted to an instant by its legacy model, then the Chicago time of day selects the bars inside the
//! 08:30 to 15:00 window. The selected indices must equal the environment's resolver.

use qrl_broker_f64::legacy_clock::{ftmo_instant, helsinki_instant};
use qrl_broker_f64::ny_calendar::chicago_time_of_day;
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/legacy_session_bars_v1.json");

#[test]
fn legacy_clock_session_bars_reproduce_the_environment_resolver() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let walls: Vec<i64> = document["wall_seconds"]
        .as_array()
        .expect("walls")
        .iter()
        .map(|v| v.as_i64().expect("wall"))
        .collect();
    let start = 8 * 3600 + 30 * 60;
    let end = 15 * 3600;
    for model in ["europe_helsinki", "ftmo_mt5_us_dst"] {
        let expected: Vec<usize> = document["models"][model]["indices"]
            .as_array()
            .expect("indices")
            .iter()
            .map(|v| v.as_u64().expect("index") as usize)
            .collect();
        let mut selected = Vec::new();
        for (index, &wall) in walls.iter().enumerate() {
            let instant = match model {
                "europe_helsinki" => helsinki_instant(wall),
                _ => ftmo_instant(wall),
            }
            .expect("the labels convert");
            let tod = chicago_time_of_day(instant * 1_000_000_000).expect("calendar");
            if tod >= start && tod <= end {
                selected.push(index);
            }
        }
        assert_eq!(selected, expected, "session bars under {model}");
    }
}
