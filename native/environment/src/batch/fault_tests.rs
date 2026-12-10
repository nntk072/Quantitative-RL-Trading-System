//! Fault-domain tests of the batch kernel (BATCHED-ENVIRONMENT).
//!
//! A deliberately panicking fixture is injected through the row operation of the batch. The
//! panicking row must fail alone, be closed, and leave every other row with the exact result of a
//! single environment. These tests live inside the crate because the injection points are private.

use std::sync::Arc;

use qrl_execution::config::LotRule;
use qrl_execution::{BarEvent, EventKey, ExecutionConfig, ExecutionMode, TerminalPolicy};

use super::{
    reason_code, reset_status_code, step_row, BatchEnvironment, StepOutcome, REASON_WORKER_PANIC,
    STATUS_FAILED,
};
use crate::action::Action;
use crate::dataset::Dataset;
use crate::env::TradingEnvironment;
use crate::observation::Observation;
use crate::spec::{EnvSpec, RewardSpec};
use crate::EnvError;

const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;
/// The lot count that makes the fixture operation panic. Ordinary rows never send it.
const PANIC_LOTS: i64 = 7;
/// The seed that makes the fixture reset panic.
const PANIC_SEED: u64 = 666;

fn spec() -> EnvSpec {
    EnvSpec {
        repeated_payout: None,
        account_v2: None,
        margin_cents_per_tick_per_lot: None,
        execution: ExecutionConfig {
            mode: ExecutionMode::BarReference,
            cents_per_tick_per_lot: 25,
            commission_cents_per_lot: 350,
            lot_rule: LotRule {
                min_lots: 1,
                max_lots: 10,
                step_lots: 1,
            },
            default_spread_ticks: 2,
            protective_slippage_ticks: 1,
            market_slippage_ticks: 1,
            liquidity_cap_lots: None,
            terminal: TerminalPolicy::Liquidate,
            starting_cash_cents: 10_000_000,
        },
        obs_window: 2,
        feature_width: 1,
        feature_validity_channels: false,
        breach: None,
        day_accounting: None,
        tick_size_price: 0.25,
        reward: RewardSpec::EquityLogGrowth { scale: 100.0 },
    }
}

fn dataset() -> Arc<Dataset> {
    let closes = [
        80_000_i64, 80_004, 80_002, 80_007, 80_005, 80_009, 80_011, 80_010,
    ];
    let mut bars = Vec::new();
    let mut features = Vec::new();
    let mut open = closes[0];
    for (index, &close) in closes.iter().enumerate() {
        let time_ns = BASE_NS + index as i64 * MINUTE;
        bars.push(BarEvent {
            key: EventKey { time_ns, seq: 0 },
            close_time_ns: time_ns + MINUTE,
            open,
            high: open.max(close) + 2,
            low: open.min(close) - 2,
            close,
            spread_ticks: Some(0),
        });
        features.push(index as f64 / 10.0);
        open = close;
    }
    Arc::new(Dataset::new(bars, features, 1, None).expect("fixture dataset is valid"))
}

fn batch(count: usize) -> BatchEnvironment {
    BatchEnvironment::new(spec(), dataset(), count, 2).expect("fixture batch is valid")
}

fn single_reset(seed: u64) -> (TradingEnvironment, Observation) {
    let mut env = TradingEnvironment::new(spec(), dataset()).expect("fixture env is valid");
    let observation = env.reset(seed).expect("fixture reset");
    (env, observation)
}

#[test]
fn a_panicking_step_fails_only_its_row_and_closes_it() {
    let mut batch = batch(3);
    let resets = batch
        .reset(&[0, 1, 2], &[11, 12, 13])
        .expect("valid reset batch");
    assert!(resets.iter().all(Result::is_ok));

    // Row 1 carries the panicking intent; rows 0 and 2 hold.
    let flat: [f64; 12] = [
        0.0, 0.0, 0.0, 0.0, 1.0, 7.0, 79_960.0, 80_040.0, 0.0, 0.0, 0.0, 0.0,
    ];

    let outcomes = batch
        .step_rows_with(&flat, &[true, true, true], None, |env, (action, wants)| {
            if matches!(
                action,
                Action::Enter {
                    lots: PANIC_LOTS,
                    ..
                }
            ) {
                panic!("deliberate fixture panic in row");
            }
            step_row(env, *action, *wants)
        })
        .expect("a panic is a row outcome, not a batch refusal")
        .outcomes;

    assert_eq!(
        outcomes[1],
        StepOutcome::Failed(EnvError::WorkerPanicked("step"))
    );
    assert!(batch.environment(1).expect("row 1").is_closed());
    assert_eq!(
        reason_code(&EnvError::WorkerPanicked("step")),
        REASON_WORKER_PANIC
    );
    assert_eq!(outcomes[1].status_code(), STATUS_FAILED);

    // The neighbours hold the exact transition of a single environment run on the same seed.
    let (mut single, _) = single_reset(11);
    assert_eq!(
        outcomes[0],
        StepOutcome::Stepped(single.step(Action::Hold).expect("hold"))
    );
    let (mut single, _) = single_reset(13);
    assert_eq!(
        outcomes[2],
        StepOutcome::Stepped(single.step(Action::Hold).expect("hold"))
    );

    // The failed row refuses later work as a closed environment; the others keep stepping.
    let again = batch
        .step(&[0.0; 12], &[true, true, true])
        .expect("valid step batch");
    assert!(matches!(again[0], StepOutcome::Stepped(_)));
    assert_eq!(
        again[1],
        StepOutcome::Refused(EnvError::NotReady("environment is closed"))
    );
    assert!(matches!(again[2], StepOutcome::Stepped(_)));
}

#[test]
fn a_panicking_reset_fails_only_its_row_and_closes_it() {
    let mut batch = batch(3);
    let outcomes = batch
        .reset_rows_with(&[0, 1, 2], &[11, PANIC_SEED, 13], |env, seed| {
            if *seed == PANIC_SEED {
                panic!("deliberate fixture panic in reset");
            }
            env.reset(*seed)
        })
        .expect("a panic is a row outcome, not a batch refusal");

    assert_eq!(outcomes[1], Err(EnvError::WorkerPanicked("reset")));
    assert_eq!(
        reset_status_code(&EnvError::WorkerPanicked("reset")),
        STATUS_FAILED
    );
    assert!(batch.environment(1).expect("row 1").is_closed());
    let (_, observation) = single_reset(11);
    assert_eq!(outcomes[0], Ok(observation));
    let (_, observation) = single_reset(13);
    assert_eq!(outcomes[2], Ok(observation));
    assert_eq!(
        batch.reset(&[1], &[5]).expect("valid reset batch")[0],
        Err(EnvError::NotReady("environment is closed"))
    );
}

#[test]
fn panics_in_every_row_are_all_reported_and_the_batch_survives() {
    let mut batch = batch(4);
    let outcomes = batch
        .reset_rows_with(&[0, 1, 2, 3], &[PANIC_SEED; 4], |_, _| {
            panic!("deliberate fixture panic in every row")
        })
        .expect("panics are row outcomes");
    assert!(outcomes
        .iter()
        .all(|outcome| *outcome == Err(EnvError::WorkerPanicked("reset"))));
    assert!((0..4).all(|row| batch.environment(row).expect("row").is_closed()));
    batch.close();
    assert!(batch.drain_events().is_empty());
}
