//! NATIVE-BROKER-F64, zero-latency tick execution (D-50): every case of `tests/fixtures/parity/native/broker_f64/tick_execution_v1.json`, produced
//! by the real `_resolve_randomized_tick_quote` decision, must match `resolve_randomized_tick_quote`.

use qrl_broker_f64::tick_execution::resolve_randomized_tick_quote;
use qrl_broker_f64::tick_exit::TickBook;
use qrl_domain::numpy_random::NumpyGenerator;
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/broker_f64/tick_execution_v1.json");

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_f64().expect("float"))
        .collect()
}

#[test]
fn zero_latency_tick_quotes_match_the_python_resolution_on_every_case() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 288);
    let mut filled = 0usize;
    for (index, case) in cases.iter().enumerate() {
        let ts: Vec<i64> = case["book"]["ts_ns"]
            .as_array()
            .expect("ts")
            .iter()
            .map(|v| v.as_i64().expect("ns"))
            .collect();
        let book = TickBook::new(
            ts,
            floats(&case["book"]["bid"]),
            floats(&case["book"]["ask"]),
        )
        .expect("fixture book is valid");
        let order = case["order_ns"].as_i64().expect("order");
        let wait = case["max_wait_ns"].as_i64().expect("wait");
        let mut rng = NumpyGenerator::from_entropy(0);
        let got = resolve_randomized_tick_quote(&book, order, 0, wait, &mut rng)
            .expect("zero latency never fails");
        match (&case["expected"], got) {
            (Value::Null, None) => {}
            (expected, Some(quote)) => {
                assert_eq!(
                    quote.tick_ns,
                    expected["tick_ns"].as_i64().expect("tick"),
                    "case {index}: tick time"
                );
                assert_eq!(
                    quote.quote.bid,
                    expected["bid"].as_f64().expect("bid"),
                    "case {index}: bid"
                );
                assert_eq!(
                    quote.quote.ask,
                    expected["ask"].as_f64().expect("ask"),
                    "case {index}: ask"
                );
                assert_eq!(quote.latency_ns, 0, "case {index}: zero latency");
                filled += 1;
            }
            (expected, got) => panic!("case {index}: expected {expected:?}, got {got:?}"),
        }
    }
    assert!(filled > 50, "filled quotes are covered: {filled}");
}
