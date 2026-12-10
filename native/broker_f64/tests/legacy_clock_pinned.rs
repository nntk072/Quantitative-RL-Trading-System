//! Replays the real legacy source clocks (`tests/fixtures/parity/native/broker_f64/legacy_clock_v1.json`): the instant of each wall label
//! under the Helsinki and the FTMO models, and the refusals in the daylight gaps and overlaps.

use qrl_broker_f64::legacy_clock::{ftmo_instant, helsinki_instant};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/legacy_clock_v1.json");

#[test]
fn legacy_clocks_reproduce_every_python_instant_and_refusal() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["cases"].as_array().expect("cases");
    let mut refused = 0usize;
    let mut converted = 0usize;
    for case in cases {
        let model = case["model"].as_str().expect("model");
        let wall = case["wall_seconds"].as_i64().expect("wall");
        let got = match model {
            "europe_helsinki" => helsinki_instant(wall),
            "ftmo_mt5_us_dst" => ftmo_instant(wall),
            other => panic!("unknown model {other}"),
        };
        let want = &case["expected"];
        if want["refused"].as_bool() == Some(true) {
            assert!(got.is_err(), "{model} {wall}: refused");
            refused += 1;
        } else {
            let instant = got.expect("converted");
            assert_eq!(
                instant * 1_000_000_000,
                want["instant_ns"].as_i64().expect("instant"),
                "{model} {wall}"
            );
            converted += 1;
        }
    }
    assert!(
        refused > 0 && converted > 0,
        "refused {refused}, converted {converted}"
    );
}
