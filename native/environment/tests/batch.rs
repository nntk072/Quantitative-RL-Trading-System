//! Batched environment tests (BATCHED-ENVIRONMENT). Every batch row is compared with a single
//! environment run in lockstep on the same inputs: outcomes, observations, ledgers and snapshots
//! must be equal exactly. The tests also cover batch-size and thread-count independence, the
//! refusal of malformed batches before any change, snapshot and restore, reset and close
//! independence, and event delivery.

mod common;

use std::sync::Arc;

use common::{fixture, parse_actions, parse_dataset, parse_day_ids, parse_spec};
use proptest::prelude::*;
use qrl_domain::Side;
use qrl_environment::batch::{decode_action, ACTION_WIDTH, MAX_BATCH_ENVIRONMENTS, MAX_THREADS};
use qrl_environment::rng::splitmix64;
use qrl_environment::{
    Action, BatchEnvironment, Dataset, Diagnostics, EnvError, EnvSpec, Observation, RewardSpec,
    Snapshot, StepOutcome, TradingEnvironment,
};
use qrl_execution::config::LotRule;
use qrl_execution::{
    BarEvent, EventKey, ExecutionConfig, ExecutionMode, LedgerEntry, TerminalPolicy,
};

const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;

fn spec(window: usize, width: usize, starting_cash_cents: i64) -> EnvSpec {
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
            starting_cash_cents,
        },
        obs_window: window,
        feature_width: width,
        feature_validity_channels: false,
        breach: None,
        tick_size_price: 0.25,
        reward: RewardSpec::EquityLogGrowth { scale: 100.0 },
    }
}

/// A deterministic random-walk dataset of `rows` bars with `width` feature channels.
fn synthetic_dataset(rows: usize, seed: u64, width: usize) -> Arc<Dataset> {
    let mut state = seed;
    let mut next = |bound: u64| -> i64 {
        state = splitmix64(state);
        (state % bound) as i64
    };
    let mut bars = Vec::with_capacity(rows);
    let mut features = Vec::with_capacity(rows * width);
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
        for _ in 0..width {
            features.push(next(4001) as f64 / 1000.0 - 2.0);
        }
    }
    Arc::new(Dataset::new(bars, features, width, None).expect("synthetic dataset is valid"))
}

/// A deterministic action tape: mostly holds, with buy and sell entries whose levels sit 40 ticks
/// away from the decision close. Some entries are refused by the engine (position already open).
fn tape(dataset: &Dataset, steps: usize, seed: u64) -> Vec<Action> {
    let mut state = seed;
    (0..steps)
        .map(|index| {
            state = splitmix64(state);
            if state % 10 < 6 {
                return Action::Hold;
            }
            let close = dataset.bar(index.min(dataset.len() - 1)).close;
            let side = if state & 1 == 0 {
                Side::Buy
            } else {
                Side::Sell
            };
            let lots = 1 + ((state >> 8) % 3) as i64;
            let (stop_ticks, target_ticks) = match side {
                Side::Buy => (close - 40, close + 40),
                Side::Sell => (close + 40, close - 40),
            };
            Action::Enter {
                side,
                lots,
                stop_ticks,
                target_ticks,
            }
        })
        .collect()
}

/// The action of each row at one step: row `r` reads tape `r % tapes.len()`.
fn column(tapes: &[Vec<Action>], rows: usize, step: usize) -> Vec<Action> {
    (0..rows)
        .map(|row| tapes[row % tapes.len()][step])
        .collect()
}

/// The action-matrix row of an action: `[intent, lots, stop_ticks, target_ticks]`.
fn encode(action: &Action) -> [f64; ACTION_WIDTH] {
    match action {
        Action::Hold => [0.0; ACTION_WIDTH],
        Action::Enter {
            side,
            lots,
            stop_ticks,
            target_ticks,
        } => {
            let intent = match side {
                Side::Buy => 1.0,
                Side::Sell => 2.0,
            };
            [
                intent,
                *lots as f64,
                *stop_ticks as f64,
                *target_ticks as f64,
            ]
        }
        // Sized entries are not batch rows; the batch decoder refuses intent code 3.
        Action::EnterSized { .. } => unreachable!("sized entries are not batch rows"),
        Action::Decided { .. } => unreachable!("decided actions are not batch rows"),
        Action::TradeSetup { .. } => unreachable!("trade-setup actions are not batch rows"),
        Action::Strategy { .. } => unreachable!("strategy actions are not batch rows"),
    }
}

fn flatten(actions: &[Action]) -> Vec<f64> {
    actions.iter().flat_map(encode).collect()
}

/// The outcome a single environment produces for one action, classified like the batch does.
fn single_outcome(single: &mut TradingEnvironment, action: Action) -> StepOutcome {
    let was_closed = single.is_closed();
    match single.step(action) {
        Ok(transition) => StepOutcome::Stepped(transition),
        Err(error) if !was_closed && single.is_closed() => StepOutcome::Failed(error),
        Err(error) => StepOutcome::Refused(error),
    }
}

fn singles(spec: EnvSpec, dataset: &Arc<Dataset>, count: usize) -> Vec<TradingEnvironment> {
    (0..count)
        .map(|_| TradingEnvironment::new(spec, Arc::clone(dataset)).expect("valid spec"))
        .collect()
}

fn reset_all(batch: &mut BatchEnvironment, seeds: &[u64]) -> Vec<Result<Observation, EnvError>> {
    let indices: Vec<usize> = (0..seeds.len()).collect();
    batch.reset(&indices, seeds).expect("valid reset batch")
}

/// Every fixture case, run as a three-row batch with one thread and as three singles in lockstep.
#[test]
fn batch_rows_equal_single_environments_on_every_fixture_case() {
    let document = fixture();
    let cases = document["cases"].as_array().expect("cases is an array");
    let rows = 3;
    for case in cases {
        let name = case["name"].as_str().unwrap_or("?");
        let spec = parse_spec(&case["spec"]);
        let (bars, features, sessions) = parse_dataset(case);
        let dataset = Dataset::new(bars, features, spec.feature_width, sessions)
            .expect("fixture dataset is valid");
        let dataset = Arc::new(match parse_day_ids(case) {
            Some(days) => dataset
                .with_day_ids(days)
                .expect("fixture day ids cover every bar"),
            None => dataset,
        });
        let seed = case["seed"].as_u64().expect("seed");
        let actions = parse_actions(case);
        let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), rows, 2)
            .expect("fixture spec is valid");
        let mut reference = singles(spec, &dataset, rows);

        let resets = reset_all(&mut batch, &vec![seed; rows]);
        for (row, single) in reference.iter_mut().enumerate() {
            assert_eq!(resets[row], single.reset(seed), "{name}: reset row {row}");
        }
        for action in &actions {
            let outcomes = batch
                .step(&flatten(&vec![*action; rows]), &vec![true; rows])
                .expect("valid batch");
            for (row, single) in reference.iter_mut().enumerate() {
                assert_eq!(
                    outcomes[row],
                    single_outcome(single, *action),
                    "{name}: step row {row}"
                );
            }
        }
        for (row, single) in reference.iter().enumerate() {
            let env = batch.environment(row).expect("row exists");
            assert_eq!(env.ledger(), single.ledger(), "{name}: ledger row {row}");
            assert_eq!(
                env.snapshot(),
                single.snapshot(),
                "{name}: snapshot row {row}"
            );
        }
    }
}

/// Rows with different tapes match their own singles exactly, in every batch shape tried.
#[test]
fn mixed_tapes_match_their_own_singles_for_every_shape() {
    let spec = spec(4, 3, 10_000_000);
    let dataset = synthetic_dataset(40, 11, 3);
    let tapes: Vec<Vec<Action>> = (0..4).map(|k| tape(&dataset, 39, 100 + k)).collect();
    for &(rows, threads) in &[(1_usize, 1_usize), (4, 1), (4, 3), (9, 8)] {
        let mut batch =
            BatchEnvironment::new(spec, Arc::clone(&dataset), rows, threads).expect("valid");
        let mut reference = singles(spec, &dataset, rows);
        let seeds: Vec<u64> = (0..rows as u64).map(|row| 1_000 + row).collect();
        let resets = reset_all(&mut batch, &seeds);
        for (row, single) in reference.iter_mut().enumerate() {
            assert_eq!(resets[row], single.reset(seeds[row]));
        }
        for step in 0..39 {
            let actions = column(&tapes, rows, step);
            let outcomes = batch
                .step(&flatten(&actions), &vec![true; rows])
                .expect("valid batch");
            for (row, single) in reference.iter_mut().enumerate() {
                assert_eq!(
                    outcomes[row],
                    single_outcome(single, actions[row]),
                    "rows {rows} threads {threads} step {step} row {row}"
                );
            }
        }
    }
}

/// The result of a row does not depend on the batch size or the thread count.
#[test]
fn results_are_independent_of_batch_size_and_thread_count() {
    let spec = spec(4, 2, 10_000_000);
    let dataset = synthetic_dataset(40, 23, 2);
    let tapes: Vec<Vec<Action>> = (0..3).map(|k| tape(&dataset, 39, 500 + k)).collect();
    let mut baseline: Option<Vec<(Vec<StepOutcome>, Vec<LedgerEntry>)>> = None;
    for &(rows, threads) in &[(3_usize, 1_usize), (3, 2), (7, 3), (16, 8), (5, 1)] {
        let mut batch =
            BatchEnvironment::new(spec, Arc::clone(&dataset), rows, threads).expect("valid");
        let seeds: Vec<u64> = vec![42; rows];
        reset_all(&mut batch, &seeds);
        let mut per_row: Vec<Vec<StepOutcome>> = vec![Vec::new(); 3];
        for step in 0..39 {
            let actions = column(&tapes, rows, step);
            let outcomes = batch
                .step(&flatten(&actions), &vec![true; rows])
                .expect("valid batch");
            for row in 0..3 {
                per_row[row].push(outcomes[row].clone());
            }
        }
        // Rows 0..3 of every shape carry the same tapes and seeds; compare them across shapes.
        let observed: Vec<(Vec<StepOutcome>, Vec<LedgerEntry>)> = (0..3)
            .map(|row| {
                (
                    per_row[row].clone(),
                    batch.environment(row).expect("row").ledger().to_vec(),
                )
            })
            .collect();
        match baseline.take() {
            None => baseline = Some(observed),
            Some(expected) => {
                assert!(
                    observed == expected,
                    "rows {rows} threads {threads} differ from the first batch shape"
                );
                baseline = Some(expected);
            }
        }
    }
}

/// Inactive rows are idle and unchanged; once activated they match a fresh single environment.
#[test]
fn inactive_rows_are_idle_and_resume_from_their_own_state() {
    let spec = spec(3, 2, 10_000_000);
    let dataset = synthetic_dataset(30, 5, 2);
    let tape_one = tape(&dataset, 29, 77);
    let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), 3, 2).expect("valid");
    reset_all(&mut batch, &[1, 2, 3]);
    let filler = Action::Enter {
        side: Side::Buy,
        lots: 1,
        stop_ticks: 1,
        target_ticks: 2,
    };
    for _ in 0..5 {
        let outcomes = batch
            .step(
                &flatten(&[filler, Action::Hold, filler]),
                &[true, false, true],
            )
            .expect("valid batch");
        assert_eq!(outcomes[1], StepOutcome::Idle);
        assert_eq!(batch.environment(1).expect("row").decision_index(), 0);
    }
    let mut reference = TradingEnvironment::new(spec, Arc::clone(&dataset)).expect("valid");
    reference.reset(2).expect("reset");
    for action in &tape_one[..20] {
        let mut actions = [filler, *action, filler];
        actions[0] = Action::Hold;
        let outcomes = batch
            .step(&flatten(&actions), &[false, true, false])
            .expect("valid batch");
        assert_eq!(outcomes[1], single_outcome(&mut reference, *action));
    }
    assert_eq!(
        batch.environment(1).expect("row").ledger(),
        reference.ledger()
    );
}

/// A reset of one row leaves the other rows untouched, and a closed row refuses only its own reset.
#[test]
fn reset_is_per_row_and_closed_rows_are_refused_alone() {
    let breach_spec = {
        let mut breach = spec(2, 1, 10_000);
        breach.execution.commission_cents_per_lot = 0;
        breach.execution.default_spread_ticks = 0;
        breach.execution.protective_slippage_ticks = 0;
        breach.execution.market_slippage_ticks = 0;
        breach
    };
    let bars = |closes: [i64; 4]| -> Vec<BarEvent> {
        closes
            .iter()
            .enumerate()
            .map(|(index, &price)| {
                let time_ns = BASE_NS + index as i64 * MINUTE;
                BarEvent {
                    key: EventKey { time_ns, seq: 0 },
                    close_time_ns: time_ns + MINUTE,
                    open: price,
                    high: price,
                    low: price,
                    close: price,
                    spread_ticks: Some(0),
                }
            })
            .collect()
    };
    let dataset = Arc::new(
        Dataset::new(
            bars([80_000, 80_000, 79_000, 79_000]),
            vec![0.5; 4],
            1,
            None,
        )
        .expect("valid"),
    );
    let mut batch = BatchEnvironment::new(breach_spec, dataset, 2, 1).expect("valid");
    reset_all(&mut batch, &[1, 2]);
    let big_buy = Action::Enter {
        side: Side::Buy,
        lots: 10,
        stop_ticks: 1_000,
        target_ticks: 90_000,
    };
    batch
        .step(&flatten(&[big_buy, Action::Hold]), &[true, true])
        .expect("valid batch");
    // The mark is the decision bar's close (Python's order): the bar-2 close is judged on the step whose decision
    // bar is 2, so the breach lands one step after the bar-2 transition.
    let first = batch
        .step(&flatten(&[Action::Hold, Action::Hold]), &[true, true])
        .expect("valid batch");
    assert!(matches!(first[0], StepOutcome::Stepped(_)));
    assert!(matches!(first[1], StepOutcome::Stepped(_)));
    let second = batch
        .step(&flatten(&[Action::Hold, Action::Hold]), &[true, true])
        .expect("valid batch");
    assert_eq!(second[0], StepOutcome::Failed(EnvError::BreachNotModelled));
    assert!(matches!(second[1], StepOutcome::Stepped(_)));

    let resets = reset_all(&mut batch, &[5, 6]);
    assert!(matches!(resets[0], Err(EnvError::NotReady(_))));
    assert!(resets[1].is_ok());
}

/// Resetting row 0 mid-episode leaves row 1 exactly as it was.
#[test]
fn resetting_one_row_leaves_the_other_rows_unchanged() {
    let spec = spec(3, 2, 10_000_000);
    let dataset = synthetic_dataset(30, 9, 2);
    let tape_0 = tape(&dataset, 29, 1);
    let tape_1 = tape(&dataset, 29, 2);
    let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 2).expect("valid");
    reset_all(&mut batch, &[10, 11]);
    for step in 0..6 {
        batch
            .step(&flatten(&[tape_0[step], tape_1[step]]), &[true, true])
            .expect("valid batch");
    }
    let before = batch.snapshot(&[1]).expect("row 1 snapshot");
    let fresh = reset_all(&mut batch, &[99]);
    let mut reference = TradingEnvironment::new(spec, Arc::clone(&dataset)).expect("valid");
    assert_eq!(fresh[0], reference.reset(99));
    assert_eq!(batch.snapshot(&[1]).expect("row 1 snapshot"), before);
}

/// Each row keeps the seed it was reset with, recorded in its snapshot; the kernel draws nothing,
/// so the seed is the only per-row difference between rows that see the same tape.
#[test]
fn per_row_seeds_are_recorded_in_each_snapshot() {
    let spec = spec(3, 2, 10_000_000);
    let dataset = synthetic_dataset(20, 41, 2);
    let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), 3, 2).expect("valid");
    let seeds = [7_u64, 8, 9];
    reset_all(&mut batch, &seeds);
    for step in 0..4 {
        batch
            .step(&flatten(&[Action::Hold; 3]), &[true, true, true])
            .expect("valid batch");
        let snapshots = batch.snapshot(&[0, 1, 2]).expect("snapshots");
        for (snapshot, seed) in snapshots.iter().zip(seeds) {
            assert_eq!(snapshot.seed, seed, "seed after step {step}");
            assert_eq!(snapshot.decision_index, step + 1);
        }
    }
    let mut other = BatchEnvironment::new(spec, dataset, 3, 1).expect("valid");
    reset_all(&mut other, &[seeds[2], seeds[1], seeds[0]]);
    let reversed = other.snapshot(&[0, 1, 2]).expect("snapshots");
    assert_eq!(reversed[0].seed, 9);
    assert_eq!(reversed[2].seed, 7);
}

/// Malformed batches are refused as a whole, and no environment changes.
#[test]
fn malformed_batches_are_refused_before_any_change() {
    let spec = spec(3, 2, 10_000_000);
    let dataset = synthetic_dataset(30, 3, 2);
    let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 2).expect("valid");
    reset_all(&mut batch, &[1, 2]);
    let buy = Action::Enter {
        side: Side::Buy,
        lots: 1,
        stop_ticks: 79_000,
        target_ticks: 81_000,
    };
    batch
        .step(&flatten(&[buy, Action::Hold]), &[true, true])
        .expect("valid batch");
    let before = batch.snapshot(&[0, 1]).expect("snapshot");
    let ledgers_before: Vec<Vec<LedgerEntry>> = (0..2)
        .map(|row| batch.environment(row).expect("row").ledger().to_vec())
        .collect();

    let valid = [0.0, 0.0, 0.0, 0.0];
    let mut rows = Vec::new();
    rows.extend_from_slice(&valid);
    rows.extend_from_slice(&valid);
    let refusals: Vec<(&str, Vec<f64>, Vec<bool>)> = vec![
        ("short action matrix", rows[..7].to_vec(), vec![true, true]),
        (
            "long action matrix",
            [rows.clone(), vec![0.0]].concat(),
            vec![true, true],
        ),
        ("short mask", rows.clone(), vec![true]),
        (
            "NaN in an active row",
            with(&rows, 1, f64::NAN),
            vec![true, true],
        ),
        (
            "NaN in an idle row",
            with(&rows, 5, f64::NAN),
            vec![true, false],
        ),
        (
            "infinite stop",
            with(&rows, 2, f64::INFINITY),
            vec![true, true],
        ),
        ("intent three", with(&rows, 0, 3.0), vec![true, true]),
        ("intent minus one", with(&rows, 4, -1.0), vec![true, true]),
        ("fractional intent", with(&rows, 4, 0.5), vec![true, true]),
        ("payload on hold", with(&rows, 1, 1.0), vec![true, true]),
        (
            "fractional lots",
            with_entry(&rows, 0, [1.0, 0.5, 79_000.0, 81_000.0]),
            vec![true, true],
        ),
        (
            "lots beyond exact integers",
            with_entry(&rows, 0, [1.0, 9_007_199_254_740_994.0, 79_000.0, 81_000.0]),
            vec![true, true],
        ),
    ];
    for (label, actions, active) in refusals {
        let result = batch.step(&actions, &active);
        assert!(
            matches!(result, Err(EnvError::InvalidBatch(_))),
            "{label}: expected a batch refusal, got {result:?}"
        );
        assert_eq!(
            batch.snapshot(&[0, 1]).expect("snapshot"),
            before,
            "{label}"
        );
        for (row, want) in ledgers_before.iter().enumerate() {
            assert_eq!(
                batch.environment(row).expect("row").ledger(),
                want.as_slice(),
                "{label}: ledger row {row}"
            );
        }
    }

    // Reset and restore batch-level validation.
    assert!(matches!(
        batch.reset(&[0, 1], &[1]),
        Err(EnvError::InvalidBatch(_))
    ));
    assert!(matches!(
        batch.reset(&[0, 0], &[1, 2]),
        Err(EnvError::InvalidBatch(_))
    ));
    assert!(matches!(
        batch.reset(&[0, 2], &[1, 2]),
        Err(EnvError::InvalidBatch(_))
    ));
    assert!(matches!(
        batch.snapshot(&[0, 7]),
        Err(EnvError::InvalidBatch(_))
    ));
    assert!(matches!(
        batch.restore(&[0], &[]),
        Err(EnvError::InvalidBatch(_))
    ));
    assert_eq!(batch.snapshot(&[0, 1]).expect("snapshot"), before);

    // A well-formed row that the engine refuses is a row refusal, not a batch refusal.
    let zero_stop = Action::Enter {
        side: Side::Sell,
        lots: 1,
        stop_ticks: 0,
        target_ticks: 81_000,
    };
    let outcomes = batch
        .step(&flatten(&[zero_stop, Action::Hold]), &[true, false])
        .expect("well-formed batch");
    assert!(matches!(
        outcomes[0],
        StepOutcome::Refused(EnvError::InvalidAction(_))
    ));
    assert_eq!(outcomes[1], StepOutcome::Idle);
    assert_eq!(batch.snapshot(&[0, 1]).expect("snapshot"), before);
}

fn with(rows: &[f64], position: usize, value: f64) -> Vec<f64> {
    let mut out = rows.to_vec();
    out[position] = value;
    out
}

fn with_entry(rows: &[f64], row: usize, entry: [f64; ACTION_WIDTH]) -> Vec<f64> {
    let mut out = rows.to_vec();
    out[row * ACTION_WIDTH..(row + 1) * ACTION_WIDTH].copy_from_slice(&entry);
    out
}

#[test]
fn the_row_decoder_fails_closed() {
    assert_eq!(decode_action(&[0.0, 0.0, 0.0, 0.0]), Ok(Action::Hold));
    assert!(decode_action(&[0.0, 1.0, 0.0, 0.0]).is_err());
    assert!(decode_action(&[f64::NAN, 0.0, 0.0, 0.0]).is_err());
    assert!(decode_action(&[1.0, 1.0, 2.0]).is_err());
    assert!(decode_action(&[2.5, 1.0, 2.0, 3.0]).is_err());
    assert_eq!(
        decode_action(&[2.0, 3.0, 79_000.0, 81_000.0]),
        Ok(Action::Enter {
            side: Side::Sell,
            lots: 3,
            stop_ticks: 79_000,
            target_ticks: 81_000,
        })
    );
}

#[test]
fn constructor_bounds_are_enforced_before_allocation() {
    let spec = spec(2, 1, 10_000_000);
    let dataset = synthetic_dataset(5, 1, 1);
    assert!(BatchEnvironment::new(spec, Arc::clone(&dataset), 0, 1).is_err());
    assert!(
        BatchEnvironment::new(spec, Arc::clone(&dataset), MAX_BATCH_ENVIRONMENTS + 1, 1).is_err()
    );
    assert!(BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 0).is_err());
    assert!(BatchEnvironment::new(spec, Arc::clone(&dataset), 2, MAX_THREADS + 1).is_err());
    let batch = BatchEnvironment::new(spec, dataset, 2, 3).expect("valid");
    assert_eq!(batch.len(), 2);
    assert_eq!(batch.threads(), 3);
}

/// Snapshots replay row by row; restoring them into a fresh batch continues the same episodes.
#[test]
fn batch_snapshot_and_restore_continue_the_same_episodes() {
    let spec = spec(4, 2, 10_000_000);
    let dataset = synthetic_dataset(40, 17, 2);
    let tapes: Vec<Vec<Action>> = (0..3).map(|k| tape(&dataset, 39, 900 + k)).collect();
    let mut uninterrupted = BatchEnvironment::new(spec, Arc::clone(&dataset), 3, 2).expect("valid");
    let mut original = BatchEnvironment::new(spec, Arc::clone(&dataset), 3, 2).expect("valid");
    reset_all(&mut uninterrupted, &[5, 6, 7]);
    reset_all(&mut original, &[5, 6, 7]);
    for step in 0..15 {
        let actions = column(&tapes, 3, step);
        uninterrupted
            .step(&flatten(&actions), &[true, true, true])
            .expect("valid");
        original
            .step(&flatten(&actions), &[true, true, true])
            .expect("valid");
    }
    let snapshots: Vec<Snapshot> = original.snapshot(&[0, 1, 2]).expect("snapshots");
    let mut restored = BatchEnvironment::new(spec, Arc::clone(&dataset), 3, 1).expect("valid");
    restored.restore(&[0, 1, 2], &snapshots).expect("restore");
    assert_eq!(restored.snapshot(&[0, 1, 2]).expect("snapshots"), snapshots);
    for step in 15..39 {
        let actions = column(&tapes, 3, step);
        let want = uninterrupted
            .step(&flatten(&actions), &[true, true, true])
            .expect("valid");
        let got = restored
            .step(&flatten(&actions), &[true, true, true])
            .expect("valid");
        assert_eq!(got, want, "step {step}");
    }
    for row in 0..3 {
        assert_eq!(
            restored.environment(row).expect("row").ledger(),
            uninterrupted.environment(row).expect("row").ledger(),
            "ledger row {row}"
        );
    }
}

/// A corrupt snapshot refuses the whole restore, and the batch keeps its state.
#[test]
fn corrupt_snapshots_refuse_the_whole_restore() {
    let spec = spec(3, 2, 10_000_000);
    let dataset = synthetic_dataset(30, 19, 2);
    let tapes: Vec<Vec<Action>> = (0..2).map(|k| tape(&dataset, 29, 300 + k)).collect();
    let mut source = BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 1).expect("valid");
    reset_all(&mut source, &[1, 2]);
    for step in 0..8 {
        let actions = column(&tapes, 2, step);
        source
            .step(&flatten(&actions), &[true, true])
            .expect("valid");
    }
    let good = source.snapshot(&[0, 1]).expect("snapshots");

    let mut target = BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 2).expect("valid");
    reset_all(&mut target, &[3, 4]);
    target
        .step(&flatten(&[Action::Hold, Action::Hold]), &[true, true])
        .expect("valid");
    let before = target.snapshot(&[0, 1]).expect("snapshots");

    let mut bad_index = good.clone();
    bad_index[1].decision_index += 1;
    assert!(matches!(
        target.restore(&[0, 1], &bad_index),
        Err(EnvError::SnapshotMismatch(_))
    ));
    assert_eq!(target.snapshot(&[0, 1]).expect("snapshots"), before);

    // A snapshot whose first row is valid and second row is not must not partially restore.
    let mut bad_trajectory = good.clone();
    bad_trajectory[1].trajectory_digest ^= 1;
    assert!(target.restore(&[0, 1], &bad_trajectory).is_err());
    assert_eq!(target.snapshot(&[0, 1]).expect("snapshots"), before);

    // A fresh row has nothing to snapshot, so the whole snapshot is refused.
    let mut fresh = BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 1).expect("valid");
    reset_all(&mut fresh, &[8]);
    assert!(matches!(
        fresh.snapshot(&[0, 1]),
        Err(EnvError::NotReady(_))
    ));
    assert!(fresh.snapshot(&[0]).is_ok());

    target
        .restore(&[0, 1], &good)
        .expect("good snapshots restore");
    assert_eq!(target.snapshot(&[0, 1]).expect("snapshots"), good);
}

/// Undrained entries survive a reset, and a drain returns every entry exactly once.
#[test]
fn drained_events_account_for_every_ledger_entry_across_resets() {
    let spec = spec(3, 2, 10_000_000);
    let dataset = synthetic_dataset(30, 29, 2);
    let tapes: Vec<Vec<Action>> = (0..2).map(|k| tape(&dataset, 29, 700 + k)).collect();
    let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 2).expect("valid");
    reset_all(&mut batch, &[1, 2]);
    for step in 0..10 {
        let actions = column(&tapes, 2, step);
        batch
            .step(&flatten(&actions), &[true, true])
            .expect("valid");
    }
    let first = batch.drain_events();
    let drained_0 = first.iter().filter(|(index, _)| *index == 0).count();
    let drained_1 = first.iter().filter(|(index, _)| *index == 1).count();
    assert_eq!(drained_0, batch.environment(0).expect("row").ledger().len());
    assert_eq!(drained_1, batch.environment(1).expect("row").ledger().len());
    assert!(batch.drain_events().is_empty());

    for step in 10..20 {
        let actions = column(&tapes, 2, step);
        batch
            .step(&flatten(&actions), &[true, true])
            .expect("valid");
    }
    let old_0 = batch.environment(0).expect("row").ledger().to_vec();
    let old_1_len = batch.environment(1).expect("row").ledger().len();
    let pending_0: Vec<LedgerEntry> = old_0[drained_0..].to_vec();
    let pending_1: Vec<LedgerEntry> =
        batch.environment(1).expect("row").ledger()[drained_1..].to_vec();
    reset_all(&mut batch, &[3, 4]);
    let second = batch.drain_events();
    let expected: Vec<(usize, LedgerEntry)> = pending_0
        .iter()
        .map(|entry| (0, *entry))
        .chain(pending_1.iter().map(|entry| (1, *entry)))
        .collect();
    assert_eq!(second, expected);
    assert_eq!(old_1_len, drained_1 + pending_1.len());
}

#[test]
fn benchmark_diagnostics_skips_archiving_undrained_entries_across_reset() {
    let spec = spec(3, 2, 10_000_000);
    let dataset = synthetic_dataset(30, 29, 2);
    let tapes: Vec<Vec<Action>> = (0..2).map(|k| tape(&dataset, 29, 700 + k)).collect();
    let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 2).expect("valid");
    batch.set_diagnostics(Diagnostics::Benchmark);
    reset_all(&mut batch, &[1, 2]);
    for step in 0..10 {
        let actions = column(&tapes, 2, step);
        batch
            .step(&flatten(&actions), &[true, true])
            .expect("valid");
    }
    assert!(!batch.environment(0).expect("row").ledger().is_empty());
    reset_all(&mut batch, &[3, 4]);
    assert!(batch.drain_events().is_empty());
}

/// A closed batch refuses resets, steps and snapshots per row, and still drains its events.
#[test]
fn close_refuses_further_work_and_keeps_events() {
    let spec = spec(3, 2, 10_000_000);
    let dataset = synthetic_dataset(30, 31, 2);
    let tapes = tape(&dataset, 29, 4);
    let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 1).expect("valid");
    reset_all(&mut batch, &[1, 2]);
    for action in tapes.iter().take(5) {
        batch
            .step(&flatten(&[*action, *action]), &[true, true])
            .expect("valid");
    }
    batch.close();
    let resets = reset_all(&mut batch, &[1, 2]);
    assert!(resets
        .iter()
        .all(|r| matches!(r, Err(EnvError::NotReady(_)))));
    let outcomes = batch
        .step(&flatten(&[Action::Hold, Action::Hold]), &[true, true])
        .expect("valid");
    assert!(outcomes
        .iter()
        .all(|o| matches!(o, StepOutcome::Refused(EnvError::NotReady(_)))));
    assert!(matches!(
        batch.snapshot(&[0, 1]),
        Err(EnvError::NotReady(_))
    ));
    assert!(!batch.drain_events().is_empty());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Random shapes, thread counts, seeds and tapes: every row equals its single environment.
    #[test]
    fn random_batches_equal_their_singles(
        rows in 1_usize..6,
        threads in 1_usize..5,
        seed in any::<u64>(),
        steps in 1_usize..45,
    ) {
        let spec = spec(4, 3, 10_000_000);
        let dataset = synthetic_dataset(40, seed, 3);
        let tapes: Vec<Vec<Action>> = (0..rows)
            .map(|row| tape(&dataset, steps, seed ^ (row as u64 + 1)))
            .collect();
        let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), rows, threads)
            .expect("valid");
        let mut reference = singles(spec, &dataset, rows);
        let seeds: Vec<u64> = (0..rows as u64).map(|row| seed.wrapping_add(row)).collect();
        let resets = reset_all(&mut batch, &seeds);
        for (row, single) in reference.iter_mut().enumerate() {
            prop_assert_eq!(&resets[row], &single.reset(seeds[row]));
        }
        for step in 0..steps {
            let actions = column(&tapes, rows, step);
            let outcomes = batch
                .step(&flatten(&actions), &vec![true; rows])
                .expect("valid batch");
            for (row, single) in reference.iter_mut().enumerate() {
                prop_assert_eq!(&outcomes[row], &single_outcome(single, actions[row]));
            }
        }
        for (row, single) in reference.iter().enumerate() {
            prop_assert_eq!(batch.environment(row).expect("row").ledger(), single.ledger());
        }
    }
}

/// Outcomes of every step of a two-row run, the drained events and the level of each row.
type LevelRun = (Vec<Vec<StepOutcome>>, Vec<(usize, LedgerEntry)>, Vec<usize>);

/// Steps two rows over a fixed tape at one diagnostics level and returns the outcome of every
/// step together with the drained events.
fn run_at_level(level: Diagnostics, detail: Option<&[bool]>) -> LevelRun {
    let spec = spec(4, 2, 10_000_000);
    let dataset = synthetic_dataset(40, 17, 2);
    let tapes = [tape(&dataset, 39, 3), tape(&dataset, 39, 4)];
    let mut batch =
        BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 2).expect("fixture spec is valid");
    batch.set_diagnostics(level);
    let _ = reset_all(&mut batch, &[21, 22]);
    let mut steps = Vec::new();
    for step in 0..39 {
        let flat = flatten(&column(&tapes, 2, step));
        match detail {
            None => steps.push(batch.step(&flat, &[true, true]).expect("valid batch")),
            Some(mask) => {
                let result = batch
                    .step_detailed(&flat, &[true, true], mask)
                    .expect("valid batch");
                steps.push(result.outcomes);
            }
        }
    }
    let levels = (0..2)
        .map(|row| batch.environment(row).expect("row").diagnostics() as usize)
        .collect();
    (steps, batch.drain_events(), levels)
}

/// The trajectory fields of a stepped row, without diagnostics; `None` for a row that did not step.
type Trajectory = Option<(f64, bool, bool, i64, usize, Observation)>;

fn trajectory(outcome: &StepOutcome) -> Trajectory {
    match outcome {
        StepOutcome::Stepped(t) => Some((
            t.reward,
            t.terminated,
            t.truncated,
            t.equity_cents,
            t.decision_index,
            t.observation.clone(),
        )),
        _ => None,
    }
}

#[test]
fn each_diagnostics_level_sets_its_evidence_and_keeps_the_trajectory() {
    let levels = [
        Diagnostics::Full,
        Diagnostics::Standard,
        Diagnostics::Benchmark,
    ];
    type Reference = (Vec<Vec<Trajectory>>, Vec<(usize, LedgerEntry)>);
    let mut reference: Option<Reference> = None;
    for level in levels {
        let (steps, events, env_levels) = run_at_level(level, None);
        assert_eq!(env_levels, vec![level as usize; 2], "{level:?}: env level");
        let mut saw_parts = false;
        let mut saw_delta = false;
        for outcome in steps.iter().flatten() {
            if let StepOutcome::Stepped(transition) = outcome {
                saw_parts |= !transition.reward_parts.is_empty();
                saw_delta |= !transition.ledger_delta.is_empty();
                match level {
                    Diagnostics::Full => {}
                    Diagnostics::Standard => {
                        assert!(
                            transition.ledger_delta.is_empty(),
                            "standard carries no ledger delta"
                        );
                    }
                    Diagnostics::Benchmark => {
                        assert!(
                            transition.reward_parts.is_empty(),
                            "benchmark carries no parts"
                        );
                        assert!(
                            transition.ledger_delta.is_empty(),
                            "benchmark carries no ledger delta"
                        );
                    }
                }
            }
        }
        match level {
            Diagnostics::Full => assert!(saw_parts && saw_delta, "full carries parts and ledger"),
            Diagnostics::Standard => {
                assert!(saw_parts && !saw_delta, "standard carries parts only")
            }
            Diagnostics::Benchmark => {
                assert!(!saw_parts && !saw_delta, "benchmark carries neither")
            }
        }
        // Every level leaves the trajectory and the retained ledger unchanged.
        let fields: Vec<Vec<Trajectory>> = steps
            .iter()
            .map(|step| step.iter().map(trajectory).collect())
            .collect();
        match &reference {
            None => reference = Some((fields, events)),
            Some((want_fields, want_events)) => {
                assert_eq!(&fields, want_fields, "{level:?}: trajectory");
                assert_eq!(&events, want_events, "{level:?}: drained ledger");
            }
        }
    }
    assert!(reference.is_some(), "at least one level ran");
}

#[test]
fn sparse_detailed_steps_return_diagnostics_only_for_selected_stepped_rows() {
    let mask = [true, false];
    let (plain, plain_events, _) = run_at_level(Diagnostics::Full, None);
    let (_, detailed_events, levels) = run_at_level(Diagnostics::Benchmark, Some(&mask[..]));
    assert_eq!(
        levels,
        vec![Diagnostics::Benchmark as usize; 2],
        "batch level kept"
    );
    assert_eq!(
        plain_events, detailed_events,
        "events are independent of the detail mask"
    );

    let spec = spec(4, 2, 10_000_000);
    let dataset = synthetic_dataset(40, 17, 2);
    let tapes = [tape(&dataset, 39, 3), tape(&dataset, 39, 4)];
    let mut batch = BatchEnvironment::new(spec, Arc::clone(&dataset), 2, 2).expect("spec");
    batch.set_diagnostics(Diagnostics::Benchmark);
    let _ = reset_all(&mut batch, &[21, 22]);
    let mut stepped_detail_rows = 0;
    for (step, plain_step) in plain.iter().enumerate() {
        let flat = flatten(&column(&tapes, 2, step));
        let result = batch
            .step_detailed(&flat, &[true, true], &mask)
            .expect("valid batch");
        // Trajectories equal the plain run; the detailed row's diagnostics equal the Full run.
        assert_eq!(
            result.outcomes.iter().map(trajectory).collect::<Vec<_>>(),
            plain_step.iter().map(trajectory).collect::<Vec<_>>(),
            "step {step}: trajectory"
        );
        // Non-detailed rows and detailed rows carry no diagnostics in their transitions.
        for outcome in &result.outcomes {
            if let StepOutcome::Stepped(transition) = outcome {
                assert!(transition.reward_parts.is_empty());
                assert!(transition.ledger_delta.is_empty());
            }
        }
        for diagnostics in &result.diagnostics {
            assert_eq!(diagnostics.row, 0, "only row 0 is selected");
            let StepOutcome::Stepped(full) = &plain_step[0] else {
                panic!("the detailed row stepped in the plain run");
            };
            assert_eq!(
                diagnostics.reward_parts, full.reward_parts,
                "step {step}: parts"
            );
            assert_eq!(
                diagnostics.ledger_delta, full.ledger_delta,
                "step {step}: ledger delta"
            );
            stepped_detail_rows += 1;
        }
        if !matches!(result.outcomes[0], StepOutcome::Stepped(_)) {
            assert!(
                result.diagnostics.is_empty(),
                "refused or idle rows carry none"
            );
        }
    }
    assert!(
        stepped_detail_rows > 0,
        "the detailed row produced diagnostics"
    );
    assert!(batch
        .step_detailed(&[0.0; 8], &[true, true], &[true])
        .is_err());
    assert_eq!(
        batch.environment(0).expect("row").diagnostics(),
        Diagnostics::Benchmark
    );
}

#[test]
fn restore_preserves_exit_layer_and_entry_state_visibility() {
    let mut batch =
        BatchEnvironment::new(spec(2, 3, 1_000_000_000), synthetic_dataset(10, 1, 3), 1, 1)
            .expect("valid batch");
    batch.set_entry_state_visibility(true);
    assert_eq!(batch.account_width(), 10);
    batch
        .set_exit_layer(qrl_environment::exits::ExitLayer {
            ema: None,
            progress: None,
            take_profit: None,
            max_age_hours: None,
            adverse_cut: None,
            breakeven: None,
            swing: None,
            trailing: None,
            tick_exits: false,
            session_end: true,
        })
        .expect("valid exit layer");
    let reset_obs = batch.reset(&[0], &[7]).expect("reset succeeds");
    assert_eq!(reset_obs[0].as_ref().expect("obs").account.len(), 10);
    let snap = batch.snapshot(&[0]).expect("snapshot succeeds");
    batch.restore(&[0], &snap).expect("restore succeeds");
    let step_obs = batch
        .step(&[0.0, 0.0, 0.0, 0.0], &[true])
        .expect("step succeeds");
    let qrl_environment::StepOutcome::Stepped(t) = &step_obs[0] else {
        panic!("expected stepped outcome");
    };
    assert_eq!(t.observation.account.len(), 10);
}

#[test]
fn set_tick_series_shares_one_arc_dataset_across_all_rows() {
    let mut batch =
        BatchEnvironment::new(spec(2, 3, 1_000_000_000), synthetic_dataset(10, 1, 3), 4, 1)
            .expect("valid batch");
    batch
        .set_tick_series(qrl_environment::dataset::TickSeries {
            ts_ns: vec![BASE_NS],
            bid: vec![80_000.0],
            ask: vec![80_000.0],
        })
        .expect("tick series attaches");
    let ds0 = batch.environment(0).expect("row 0").dataset();
    for row in 1..4 {
        let ds_i = batch.environment(row).expect("row").dataset();
        assert!(Arc::ptr_eq(ds0, ds_i));
    }
}
