//! Batch parity at reset and step, observed through the shared data ABI.
//!
//! Each batch row is compared with a single environment run on the same dataset, seed and
//! action tape. The observations and transitions must be equal exactly, and so must the
//! account-state-v1 windows that the ABI builds from them. Idle rows must stay unchanged. The
//! batch shape, the decision coordinates and the ABI verification are all decisioning concerns,
//! so the parity is checked here rather than only in the environment crate.

use std::sync::Arc;

use qrl_decisioning::observation::{verify_account_window, ACCOUNT_STATE_V1_COORDINATES};
use qrl_domain::abi::{Column, ObservationWindow, ObservationWindowColumns, SchemaId};
use qrl_environment::batch::{decode_action, ACTION_WIDTH};
use qrl_environment::rng::splitmix64;
use qrl_environment::{
    BatchEnvironment, Dataset, EnvSpec, Observation, RewardSpec, StepOutcome, TradingEnvironment,
};
use qrl_execution::config::LotRule;
use qrl_execution::{BarEvent, EventKey, ExecutionConfig, ExecutionMode, TerminalPolicy};

const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;
const WIDTH: usize = 3;
const WINDOW: usize = 4;

fn spec() -> EnvSpec {
    EnvSpec {
        repeated_payout: None,
        account_v2: None,
        margin_cents_per_tick_per_lot: None,
        day_accounting: None,
        execution: ExecutionConfig {
            mode: ExecutionMode::BarReference,
            cents_per_tick_per_lot: 2500,
            commission_cents_per_lot: 35000,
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
            starting_cash_cents: 1000000000,
        },
        obs_window: WINDOW,
        feature_width: WIDTH,
        feature_validity_channels: false,
        breach: None,
        tick_size_price: 0.25,
        reward: RewardSpec::EquityLogGrowth { scale: 100.0 },
    }
}

/// A deterministic random-walk dataset with `WIDTH` feature channels per bar.
fn dataset(rows: usize, seed: u64) -> Arc<Dataset> {
    let mut state = seed;
    let mut next = |bound: u64| -> i64 {
        state = splitmix64(state);
        (state % bound) as i64
    };
    let mut bars = Vec::with_capacity(rows);
    let mut features = Vec::with_capacity(rows * WIDTH);
    let mut close = 80_000_i64;
    for index in 0..rows {
        let open = close;
        let moved = close + next(11) - 5;
        let high = open.max(moved) + next(4);
        let low = open.min(moved) - next(4);
        let time_ns = BASE_NS + index as i64 * MINUTE;
        bars.push(BarEvent {
            key: EventKey { time_ns, seq: 0 },
            close_time_ns: time_ns + MINUTE,
            open,
            high,
            low,
            close: moved,
            spread_ticks: Some(0),
        });
        close = moved;
        for _ in 0..WIDTH {
            features.push(next(4001) as f64 / 1000.0 - 2.0);
        }
    }
    Arc::new(Dataset::new(bars, features, WIDTH, None).expect("synthetic dataset is valid"))
}

/// Account-state-v1 window of one observation: a single real row, as the ABI builds it.
fn account_window(observation: &Observation) -> ObservationWindow {
    let values: Vec<f32> = observation
        .account
        .iter()
        .map(|value| *value as f32)
        .collect();
    let window = ObservationWindow::try_new(
        "account-state-v1",
        ObservationWindowColumns {
            values: Column::matrix(1, ACCOUNT_STATE_V1_COORDINATES.len(), values),
            mask: Column::vector(vec![1]),
        },
    )
    .expect("a finite account vector forms a valid window");
    assert_eq!(verify_account_window(&window), Ok(SchemaId::AccountStateV1));
    window
}

/// Decision-coordinate rows: hold, a long and a short entry around the first close.
fn rows(close: i64) -> Vec<[f64; ACTION_WIDTH]> {
    vec![
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, (close - 40) as f64, (close + 40) as f64],
        [2.0, 2.0, (close + 40) as f64, (close - 40) as f64],
    ]
}

#[test]
fn reset_rows_and_their_abi_windows_match_single_environments() {
    let data = dataset(48, 7);
    let seeds = [11_u64, 22, 33];
    let mut batch =
        BatchEnvironment::new(spec(), Arc::clone(&data), seeds.len(), 2).expect("batch is valid");
    let outcomes = batch
        .reset(&[0, 1, 2], &seeds)
        .expect("reset indices are valid");
    for (row, seed) in seeds.iter().enumerate() {
        let mut single = TradingEnvironment::new(spec(), Arc::clone(&data)).expect("env is valid");
        let expected = single.reset(*seed).expect("single reset succeeds");
        let observed = outcomes[row].as_ref().expect("batch reset succeeds");
        assert_eq!(
            observed, &expected,
            "row {row} observation differs at reset"
        );
        assert_eq!(account_window(observed), account_window(&expected));
    }
}

#[test]
fn step_rows_match_single_environments_and_idle_rows_are_unchanged() {
    let data = dataset(48, 9);
    let seeds = [5_u64, 6, 7];
    let mut batch =
        BatchEnvironment::new(spec(), Arc::clone(&data), seeds.len(), 3).expect("batch is valid");
    batch
        .reset(&[0, 1, 2], &seeds)
        .expect("reset indices are valid");
    let mut singles: Vec<TradingEnvironment> = seeds
        .iter()
        .map(|seed| {
            let mut env = TradingEnvironment::new(spec(), Arc::clone(&data)).expect("env is valid");
            env.reset(*seed).expect("single reset succeeds");
            env
        })
        .collect();

    let close = data.bar(0).close;
    let decision = rows(close);
    // Step one: every row acts. Step two: row two is idle and must not move.
    for (step, active) in [[true, true, true], [true, true, false]].iter().enumerate() {
        let flat: Vec<f64> = if step == 0 {
            decision.iter().flatten().copied().collect()
        } else {
            vec![0.0; seeds.len() * ACTION_WIDTH]
        };
        let outcomes = batch.step(&flat, active).expect("batch step is valid");
        for row in 0..seeds.len() {
            if !active[row] {
                assert_eq!(outcomes[row], StepOutcome::Idle, "row {row} must be idle");
                continue;
            }
            let action = decode_action(&flat[row * ACTION_WIDTH..(row + 1) * ACTION_WIDTH])
                .expect("decision rows decode");
            let expected = singles[row].step(action).expect("single step succeeds");
            match &outcomes[row] {
                StepOutcome::Stepped(transition) => {
                    assert_eq!(
                        transition, &expected,
                        "row {row} transition differs at step {step}"
                    );
                    assert_eq!(
                        account_window(&transition.observation),
                        account_window(&expected.observation)
                    );
                }
                other => panic!("row {row} did not step: {other:?}"),
            }
        }
    }
}

#[test]
fn a_malformed_decision_row_is_refused_before_any_environment_changes() {
    let data = dataset(48, 3);
    let mut batch = BatchEnvironment::new(spec(), Arc::clone(&data), 2, 1).expect("batch is valid");
    batch.reset(&[0, 1], &[1, 2]).expect("reset succeeds");
    let position = |batch: &BatchEnvironment| -> Vec<usize> {
        (0..2)
            .map(|index| {
                batch
                    .environment(index)
                    .expect("row exists")
                    .decision_index()
            })
            .collect()
    };
    let before = position(&batch);
    // A non-finite value in any row refuses the whole batch, including the valid row.
    let flat = [0.0, 0.0, 0.0, 0.0, 1.0, f64::NAN, 1.0, 1.0];
    assert!(batch.step(&flat, &[true, true]).is_err());
    assert_eq!(position(&batch), before);
}
