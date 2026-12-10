//! NATIVE-DOMAIN, numpy-compatible generator (D-50): every value of `tests/fixtures/parity/native/domain/numpy_random_v1.json`, recorded from
//! numpy by `tests/integration/parity/numpy_random_fixture.py`, must match `qrl_domain::numpy_random`.

use qrl_domain::numpy_random::{seed_sequence_words, NumpyGenerator};
use serde_json::Value;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/parity/native/domain/numpy_random_v1.json");

fn entropy(value: &Value) -> u128 {
    value
        .as_str()
        .expect("entropy string")
        .parse()
        .expect("u128")
}

fn decimal_u64(value: &Value) -> u64 {
    value
        .as_str()
        .expect("decimal string")
        .parse()
        .expect("u64")
}

fn decimal_u128(value: &Value) -> u128 {
    value
        .as_str()
        .expect("decimal string")
        .parse()
        .expect("u128")
}

#[test]
fn seed_sequence_words_and_seeded_pcg64_state_match_numpy() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let cases = document["seed_sequence"].as_array().expect("cases");
    assert_eq!(cases.len(), 18);
    for (index, case) in cases.iter().enumerate() {
        let source = entropy(&case["entropy"]);
        let words = seed_sequence_words(source);
        let want: Vec<u64> = case["words"]
            .as_array()
            .expect("words")
            .iter()
            .map(decimal_u64)
            .collect();
        assert_eq!(words.to_vec(), want, "case {index}: SeedSequence words");
        let generator = NumpyGenerator::from_entropy(source);
        let (state, inc) = generator.raw_state();
        assert_eq!(
            state,
            decimal_u128(&case["state"]),
            "case {index}: PCG64 state"
        );
        assert_eq!(
            inc,
            decimal_u128(&case["inc"]),
            "case {index}: PCG64 increment"
        );
    }
}

#[test]
fn mixed_bounded_integer_draws_match_numpy_on_every_path() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    let mut draws = 0usize;
    let mut wide = 0usize;
    for (index, case) in document["integers"]
        .as_array()
        .expect("cases")
        .iter()
        .enumerate()
    {
        let mut generator = NumpyGenerator::from_entropy(entropy(&case["entropy"]));
        for (position, pair) in case["draws"].as_array().expect("draws").iter().enumerate() {
            let bound = pair[0].as_u64().expect("bound");
            let want = pair[1].as_u64().expect("value");
            assert_eq!(
                generator.integers_below(bound),
                want,
                "sequence {index}, draw {position}, bound {bound}"
            );
            draws += 1;
            if bound > u64::from(u32::MAX) {
                wide += 1;
            }
        }
    }
    assert!(draws >= 1000, "the fixture covers the sequences: {draws}");
    assert!(wide > 0, "the 64-bit Lemire path is covered");
}

#[test]
fn event_keyed_latency_draws_match_numpy() {
    let document: Value = serde_json::from_str(FIXTURE).expect("fixture is JSON");
    for (index, case) in document["event_keyed"]
        .as_array()
        .expect("cases")
        .iter()
        .enumerate()
    {
        let mut generator = NumpyGenerator::from_entropy(entropy(&case["entropy"]));
        let latency = generator.integers_below(30_000_000);
        assert_eq!(
            latency,
            case["latency_ns"].as_u64().expect("latency"),
            "event {index}: latency"
        );
    }
}
