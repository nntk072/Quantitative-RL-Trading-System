//! Property tests (NATIVE-ENVIRONMENT) with a fixed seed.
//!
//! Random bar paths and action tapes are run through the environment. The properties are
//! causality (appending future bars does not change earlier transitions), replay determinism
//! (snapshot, restore and continue), flat accounting at a liquidated end (equity equals balance),
//! fail-closed refusals of malformed actions, finiteness of every observation and seed isolation of
//! the per-episode streams.

use std::sync::Arc;

use proptest::collection::vec;
use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestCaseError, TestRng, TestRunner};
use qrl_domain::Side;
use qrl_environment::rng::{stream_seed, Stream};
use qrl_environment::{Action, Dataset, EnvSpec, RewardSpec, TradingEnvironment, Transition};
use qrl_execution::config::LotRule;
use qrl_execution::{BarEvent, EventKey, ExecutionConfig, ExecutionMode, TerminalPolicy};

const SEED: [u8; 32] = *b"qrl-environment-prop-seed-000001";
const CASES: u32 = 96;
const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;
const START_CASH: i64 = 1_000_000_000;
const WINDOW: usize = 5;
const WIDTH: usize = 2;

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

fn spec(mode: ExecutionMode) -> EnvSpec {
    EnvSpec {
        repeated_payout: None,
        account_v2: None,
        margin_cents_per_tick_per_lot: None,
        day_accounting: None,
        execution: ExecutionConfig {
            mode,
            cents_per_tick_per_lot: 2500,
            commission_cents_per_lot: 4000,
            lot_rule: LotRule {
                min_lots: 1,
                max_lots: 12,
                step_lots: 1,
            },
            default_spread_ticks: 2,
            protective_slippage_ticks: 1,
            market_slippage_ticks: 1,
            liquidity_cap_lots: None,
            terminal: TerminalPolicy::Liquidate,
            starting_cash_cents: START_CASH,
        },
        obs_window: WINDOW,
        feature_width: WIDTH,
        feature_validity_channels: false,
        breach: None,
        tick_size_price: 0.25,
        reward: RewardSpec::EquityLogGrowth { scale: 100.0 },
    }
}

/// Bar path around 80000 ticks. Each bar is valid: high and low bound open and close.
fn bar_path() -> impl Strategy<Value = Vec<(i64, i64, i64, i64)>> {
    vec((-10i64..=10, 0i64..=6, 0i64..=6), 6..=24).prop_map(|steps| {
        let mut price = 80_000i64;
        steps
            .into_iter()
            .map(|(move_ticks, up, down)| {
                let open = price;
                let close = open + move_ticks;
                price = close;
                (open, open.max(close) + up, open.min(close) - down, close)
            })
            .collect()
    })
}

fn build_dataset(path: &[(i64, i64, i64, i64)], start: usize, len: usize) -> Arc<Dataset> {
    let bars: Vec<BarEvent> = path[..len]
        .iter()
        .enumerate()
        .map(|(index, (open, high, low, close))| {
            let time_ns = BASE_NS + index as i64 * MINUTE;
            BarEvent {
                key: EventKey { time_ns, seq: 0 },
                close_time_ns: time_ns + MINUTE,
                open: *open,
                high: *high,
                low: *low,
                close: *close,
                spread_ticks: if index % 3 == 0 { None } else { Some(2) },
            }
        })
        .collect();
    let features: Vec<f64> = (0..len * WIDTH)
        .map(|i| ((i * 37 + start * 11) % 97) as f64 / 13.0 - 3.0)
        .collect();
    Arc::new(Dataset::new(bars, features, WIDTH, None).expect("generated dataset is valid"))
}

fn action_strategy() -> impl Strategy<Value = Action> {
    prop_oneof![
        3 => Just(Action::Hold),
        2 => (any::<bool>(), 1i64..=14, 20i64..=120, 20i64..=120).prop_map(|(buy, lots, stop, target)| {
            let base = 80_000;
            if buy {
                Action::Enter {
                    side: Side::Buy,
                    lots,
                    stop_ticks: base - stop,
                    target_ticks: base + target,
                }
            } else {
                Action::Enter {
                    side: Side::Sell,
                    lots,
                    stop_ticks: base + stop,
                    target_ticks: base - target,
                }
            }
        }),
    ]
}

fn finite_transition(transition: &Transition) -> Result<(), TestCaseError> {
    prop_assert!(transition.reward.is_finite());
    prop_assert!(transition.observation.account.iter().all(|v| v.is_finite()));
    prop_assert!(transition.observation.seq.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn appending_future_bars_does_not_change_earlier_transitions() {
    let mut runner = fixed_runner();
    runner
        .run(
            &(bar_path(), vec(action_strategy(), 1..=20), 1usize..=3),
            |(path, actions, cut)| {
                let full_len = path.len();
                let prefix_len = full_len.saturating_sub(cut).max(2);
                let full_data = build_dataset(&path, 0, full_len);
                let prefix_data = build_dataset(&path, 0, prefix_len);
                let mut full =
                    TradingEnvironment::new(spec(ExecutionMode::BarReference), full_data)
                        .expect("valid spec");
                let mut prefix =
                    TradingEnvironment::new(spec(ExecutionMode::BarReference), prefix_data)
                        .expect("valid spec");
                let full_reset = full.reset(9).expect("reset");
                let prefix_reset = prefix.reset(9).expect("reset");
                prop_assert_eq!(full_reset, prefix_reset);
                for action in actions {
                    let short = prefix.step(action);
                    let long = full.step(action);
                    match (short, long) {
                        (Ok(short), Ok(long)) => {
                            if short.truncated {
                                break;
                            }
                            prop_assert_eq!(&short.observation, &long.observation);
                            prop_assert_eq!(short.equity_cents, long.equity_cents);
                            prop_assert_eq!(short.reward.to_bits(), long.reward.to_bits());
                        }
                        (Err(_), Err(_)) => {}
                        (short, long) => {
                            return Err(TestCaseError::fail(format!(
                                "prefix and full run disagree on acceptance: {short:?} vs {long:?}"
                            )));
                        }
                    }
                }
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn snapshot_restore_continues_bit_for_bit() {
    let mut runner = fixed_runner();
    runner
        .run(
            &(bar_path(), vec(action_strategy(), 2..=16), 0usize..=8),
            |(path, actions, split)| {
                let split = split.min(actions.len());
                let data = build_dataset(&path, 0, path.len());
                let mut straight =
                    TradingEnvironment::new(spec(ExecutionMode::BarReference), Arc::clone(&data))
                        .expect("valid spec");
                straight.reset(77).expect("reset");
                let expected: Vec<Option<Transition>> = actions
                    .iter()
                    .map(|action| straight.step(*action).ok())
                    .collect();

                let mut prefix =
                    TradingEnvironment::new(spec(ExecutionMode::BarReference), Arc::clone(&data))
                        .expect("valid spec");
                prefix.reset(77).expect("reset");
                for action in &actions[..split] {
                    let _ = prefix.step(*action);
                }
                let snapshot = prefix.snapshot().expect("snapshot");
                let mut restored = TradingEnvironment::restore(
                    spec(ExecutionMode::BarReference),
                    Arc::clone(&data),
                    &snapshot,
                )
                .expect("restore");
                prop_assert_eq!(restored.decision_index(), prefix.decision_index());
                for (offset, action) in actions[split..].iter().enumerate() {
                    let got = restored.step(*action).ok();
                    let want = &expected[split + offset];
                    if let (Some(got), Some(want)) = (&got, want) {
                        prop_assert_eq!(got.reward.to_bits(), want.reward.to_bits());
                    }
                    prop_assert_eq!(&got, want);
                }
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn liquidated_end_is_flat_and_balanced() {
    let mut runner = fixed_runner();
    runner
        .run(
            &(bar_path(), vec(action_strategy(), 1..=24)),
            |(path, actions)| {
                let data = build_dataset(&path, 0, path.len());
                let mut env = TradingEnvironment::new(spec(ExecutionMode::BarReference), data)
                    .expect("valid spec");
                env.reset(5).expect("reset");
                let mut last: Option<Transition> = None;
                for action in actions {
                    match env.step(action) {
                        Ok(transition) => {
                            finite_transition(&transition)?;
                            let truncated = transition.truncated;
                            last = Some(transition);
                            if truncated {
                                break;
                            }
                        }
                        Err(qrl_environment::EnvError::Truncated) => break,
                        Err(_) => {}
                    }
                }
                if let Some(transition) = last.filter(|t| t.truncated) {
                    prop_assert_eq!(transition.observation.account[1], 0.0);
                    prop_assert_eq!(env.balance_cents(), transition.equity_cents);
                }
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn malformed_actions_are_refused_without_state_change() {
    let mut runner = fixed_runner();
    runner
        .run(
            &(bar_path(), -50i64..=0, 1i64..=40),
            |(path, bad_stop, target)| {
                let data = build_dataset(&path, 0, path.len());
                let mut env = TradingEnvironment::new(spec(ExecutionMode::BarReference), data)
                    .expect("valid spec");
                env.reset(3).expect("reset");
                let before_equity = env.equity_cents();
                let before_ledger = env.ledger().len();
                let refused = env.step(Action::Enter {
                    side: Side::Buy,
                    lots: 1,
                    stop_ticks: bad_stop,
                    target_ticks: 80_000 + target,
                });
                prop_assert!(refused.is_err());
                prop_assert_eq!(env.decision_index(), 0);
                prop_assert_eq!(env.equity_cents(), before_equity);
                prop_assert_eq!(env.ledger().len(), before_ledger);
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn distinct_episode_seeds_give_distinct_streams() {
    let mut runner = fixed_runner();
    runner
        .run(&(any::<u64>(), any::<u64>()), |(a, b)| {
            if a != b {
                for stream in [Stream::Market, Stream::Policy, Stream::Tie] {
                    prop_assert_ne!(stream_seed(a, stream), stream_seed(b, stream));
                }
            }
            prop_assert_ne!(
                stream_seed(a, Stream::Market),
                stream_seed(a, Stream::Policy)
            );
            Ok(())
        })
        .unwrap();
}
