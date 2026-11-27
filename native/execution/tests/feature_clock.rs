//! Property tests for the action/fill clock against feature-row availability (NATIVE-EXECUTION).
//!
//! A fixed seed drives random bars, availability offsets and decision keys. The expected verdict
//! is written independently here from the stated rules, so a regression in `check_decision_clock`
//! that admits a decision made before a row is available, or a fill that is not strictly later,
//! fails the run.

use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestCaseError, TestRng, TestRunner};
use qrl_execution::{check_decision_clock, EventKey, FeatureAvailability};

const SEED: [u8; 32] = *b"qrl-execution-clock-seed-0000001";
const CASES: u32 = 512;
const MINUTE: i64 = 60_000_000_000;

fn fixed_runner() -> TestRunner {
    let rng = TestRng::from_seed(RngAlgorithm::ChaCha, &SEED);
    TestRunner::new_with_rng(
        Config {
            cases: CASES,
            failure_persistence: None,
            ..Config::default()
        },
        rng,
    )
}

/// The verdict the stated rules give, written without reference to the implementation.
fn expected_admitted(
    open: i64,
    close: i64,
    available: i64,
    decision: EventKey,
    fill: EventKey,
) -> bool {
    open < close
        && available >= close
        && decision.time_ns >= available
        && (fill.time_ns, fill.seq) > (decision.time_ns, decision.seq)
}

#[test]
fn verdict_matches_the_stated_rules_for_random_timings() {
    let mut runner = fixed_runner();
    let strategy = (
        0_i64..1_000_000,
        -2_i64..=2,
        -3_i64..=3,
        -3_i64..=3,
        0_u64..4,
        0_u64..4,
    );
    runner
        .run(
            &strategy,
            |(open_index, avail_offset, decision_offset, fill_offset, decision_seq, fill_seq)| {
                let open = open_index * MINUTE;
                let close = open + MINUTE;
                let available = close + avail_offset * (MINUTE / 2);
                let decision = EventKey {
                    time_ns: close + decision_offset * (MINUTE / 2),
                    seq: decision_seq,
                };
                let fill = EventKey {
                    time_ns: close + fill_offset * (MINUTE / 2),
                    seq: fill_seq,
                };
                let feature = FeatureAvailability {
                    event_time_ns: open,
                    close_time_ns: close,
                    available_at_ns: available,
                };
                let verdict = check_decision_clock(feature, decision, fill).is_ok();
                let expected = expected_admitted(open, close, available, decision, fill);
                prop_assert_eq!(verdict, expected);
                Ok::<(), TestCaseError>(())
            },
        )
        .expect("the clock verdict must match the stated rules");
}

#[test]
fn a_decision_at_availability_on_the_next_open_is_always_admitted() {
    let mut runner = fixed_runner();
    runner
        .run(&(0_i64..1_000_000, 0_u64..1_000), |(index, seq)| {
            let close = (index + 1) * MINUTE;
            let feature = FeatureAvailability {
                event_time_ns: index * MINUTE,
                close_time_ns: close,
                available_at_ns: close,
            };
            let decision = EventKey {
                time_ns: close,
                seq,
            };
            let fill = EventKey {
                time_ns: close,
                seq: seq + 1,
            };
            prop_assert!(check_decision_clock(feature, decision, fill).is_ok());
            Ok::<(), TestCaseError>(())
        })
        .expect("a decision at the close of its own bar must be admitted");
}
