//! Hand-calculated semantics (NATIVE-ENVIRONMENT). Every expected value is derived in a comment from
//! the tick and cent conventions: one tick is 0.25 price units, worth 25 cents per lot; costs are
//! zero unless stated; a decision fills at the next open and marks at the close of the bar it
//! processes.

use std::sync::Arc;

use qrl_domain::Side;
use qrl_environment::observation::sequence_window;
use qrl_environment::rng::{splitmix64, stream_seed, Stream};
use qrl_environment::{
    Action, Dataset, EnvError, EnvSpec, RewardSpec, Snapshot, TradingEnvironment,
};
use qrl_execution::config::LotRule;
use qrl_execution::{
    BarEvent, EntryKind, EventKey, ExecutionConfig, ExecutionMode, TerminalPolicy,
};

const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;
const START: i64 = 1_000_000_000;

fn zero_cost_spec(window: usize, width: usize) -> EnvSpec {
    EnvSpec {
        repeated_payout: None,
        account_v2: None,
        margin_cents_per_tick_per_lot: None,
        day_accounting: None,
        execution: ExecutionConfig {
            mode: ExecutionMode::BarReference,
            cents_per_tick_per_lot: 2500,
            commission_cents_per_lot: 0,
            lot_rule: LotRule {
                min_lots: 1,
                max_lots: 10,
                step_lots: 1,
            },
            default_spread_ticks: 0,
            protective_slippage_ticks: 0,
            market_slippage_ticks: 0,
            liquidity_cap_lots: None,
            terminal: TerminalPolicy::Liquidate,
            starting_cash_cents: START,
        },
        obs_window: window,
        feature_width: width,
        feature_validity_channels: false,
        breach: None,
        tick_size_price: 0.25,
        reward: RewardSpec::EquityLogGrowth { scale: 100.0 },
    }
}

fn bar(index: usize, open: i64, high: i64, low: i64, close: i64) -> BarEvent {
    let time_ns = BASE_NS + index as i64 * MINUTE;
    BarEvent {
        key: EventKey { time_ns, seq: 0 },
        close_time_ns: time_ns + MINUTE,
        open,
        high,
        low,
        close,
        spread_ticks: Some(0),
    }
}

fn flat(index: usize, price: i64) -> BarEvent {
    bar(index, price, price, price, price)
}

fn dataset(bars: Vec<BarEvent>, width: usize) -> Arc<Dataset> {
    let rows = bars.len();
    let features: Vec<f64> = (0..rows * width).map(|i| (i + 1) as f64).collect();
    Arc::new(Dataset::new(bars, features, width, None).expect("valid dataset"))
}

/// Bars for the hand trade: fill at 80000, mark at 80040 on bar 2, then the last bars. A step marks its decision
/// bar's close (Python's order), so bar 2's mark is read by the step decided on bar 2.
fn hand_trade_bars() -> Vec<BarEvent> {
    vec![
        flat(0, 80_000),
        flat(1, 80_000),
        bar(2, 80_000, 80_040, 80_000, 80_040),
        flat(3, 80_040),
        flat(4, 80_040),
    ]
}

fn buy_one(stop: i64, target: i64) -> Action {
    Action::Enter {
        side: Side::Buy,
        lots: 1,
        stop_ticks: stop,
        target_ticks: target,
    }
}

fn assert_close(label: &str, got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{label}: got {got}, want {want}"
    );
}

#[test]
fn hand_trade_reward_account_vector_and_truncation() {
    let mut env =
        TradingEnvironment::new(zero_cost_spec(2, 1), dataset(hand_trade_bars(), 1)).unwrap();
    let reset = env.reset(7).unwrap();
    assert_eq!(reset.seq, vec![0.0, 0.0]);
    assert_eq!(reset.seq_mask, vec![0.0, 0.0]);
    assert_eq!(reset.account, [0.0; 6]);

    // Decision 0 buys one lot at the bar-1 open, ask = bid = 80000 with zero spread. The fill marks at the fill
    // quote, 80000, so the equity change and the reward are zero. The window holds row 0 (feature 1.0). Stop 79960
    // is 40 ticks = 10.0 price below entry 80000. Close 80000 ticks = 20000.0 price, so norm_dist = 10 / 20000.
    let first = env.step(buy_one(79_960, 81_000)).unwrap();
    assert_eq!(first.reward, 0.0);
    assert_eq!(first.equity_cents, START);
    assert_eq!(first.observation.seq, vec![0.0, 1.0]);
    assert_eq!(first.observation.seq_mask, vec![0.0, 1.0]);
    assert_close("first account", first.observation.account[4], 5e-4);
    assert_eq!(first.observation.account[1], 1.0);

    // Decision 1 is on bar 1 (close 80000): the mark is still flat, so the equity and the reward stay put.
    let flat_bar = env.step(Action::Hold).unwrap();
    assert_eq!(flat_bar.reward, 0.0);
    assert_eq!(flat_bar.equity_cents, START);

    // Decision 2 is on bar 2: the mark is bar 2's close 80040. The bid gives unrealized (80040 - 80000) * 25 =
    // 1000 cents, so equity 10_001_000 and reward 100 * ln(100010 / 100000). The window holds rows 1 and 2. Account:
    // ln(100.1), pos 1, open PnL 10 / 100000, unrealised_r = 10 / 100010 * 100, dist 10 / close 20010, trailing
    // drawdown 0 (equity is the peak).
    let second = env.step(Action::Hold).unwrap();
    assert_close(
        "log growth reward",
        second.reward,
        100.0 * (100_010.0_f64 / 100_000.0).ln(),
    );
    assert_eq!(second.equity_cents, 1_000_100_000);
    assert_eq!(second.observation.seq, vec![2.0, 3.0]);
    assert_eq!(second.observation.seq_mask, vec![1.0, 1.0]);
    let account = second.observation.account;
    assert_close("norm equity", account[0], (100_010.0_f64 / 100_000.0).ln());
    assert_close("norm pnl", account[2], 10.0 / 100_000.0);
    assert_close("unrealised r", account[3], 10.0 / 100_010.0 * 100.0);
    assert_close("norm dist", account[4], 10.0 / 20_010.0);
    assert_eq!(account[5], 0.0);

    // Decision 3 is on bar 3 (close 80040), and the next bar is the last: the position is liquidated at the bar-4
    // bid 80040, realizing 40 * 25 = 1000 cents. Equity equals balance and the transition truncates.
    let third = env.step(Action::Hold).unwrap();
    assert!(third.truncated);
    assert!(!third.terminated);
    assert_eq!(third.equity_cents, 1_000_100_000);
    assert_eq!(third.reward, 0.0);
    assert_eq!(third.observation.account[1], 0.0);
    assert_eq!(env.balance_cents(), env.equity_cents());
    assert!(env
        .ledger()
        .iter()
        .any(|entry| entry.kind == EntryKind::Fill
            && entry.price_ticks == Some(80_000)
            && entry.lots == 1));
    assert!(matches!(env.step(Action::Hold), Err(EnvError::Truncated)));
}

#[test]
fn trailing_drawdown_is_measured_from_the_peak() {
    // Bar 2 marks at 80040 (peak 10_001_000). Bar 3 marks at 79980 without touching the stop at
    // 79960: equity 10_000_000 - 20 * 25 = 9_999_500. Trailing drawdown is (100010 - 99995) / 100010.
    let bars = vec![
        flat(0, 80_000),
        flat(1, 80_000),
        bar(2, 80_000, 80_040, 80_000, 80_040),
        bar(3, 80_040, 80_040, 79_980, 79_980),
        flat(4, 79_980),
        flat(5, 79_980),
    ];
    let mut env = TradingEnvironment::new(zero_cost_spec(2, 1), dataset(bars, 1)).unwrap();
    env.reset(1).unwrap();
    env.step(buy_one(79_960, 90_000)).unwrap();
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    let transition = env.step(Action::Hold).unwrap();
    assert_eq!(transition.equity_cents, 999_950_000);
    assert_close(
        "trailing drawdown",
        transition.observation.account[5],
        15.0 / 100_010.0,
    );
    assert_close(
        "unrealised r",
        transition.observation.account[3],
        -5.0 / 99_995.0 * 100.0,
    );
}

#[test]
fn sequence_window_is_clipped_to_the_current_session() {
    let bars: Vec<BarEvent> = (0..6).map(|i| flat(i, 80_000)).collect();
    let features: Vec<f64> = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let sessions = vec![0, 0, 1, 1, 1, 1];
    let clipped = Dataset::new(bars.clone(), features.clone(), 1, Some(sessions)).unwrap();
    let (seq, mask) = sequence_window(&clipped, 4, 4, false);
    assert_eq!(seq, vec![0.0, 0.0, 30.0, 40.0]);
    assert_eq!(mask, vec![0.0, 0.0, 1.0, 1.0]);

    let open = Dataset::new(bars, features, 1, None).unwrap();
    let (seq, mask) = sequence_window(&open, 4, 4, false);
    assert_eq!(seq, vec![10.0, 20.0, 30.0, 40.0]);
    assert_eq!(mask, vec![1.0, 1.0, 1.0, 1.0]);
    let (seq, mask) = sequence_window(&open, 0, 4, false);
    assert_eq!(seq, vec![0.0; 4]);
    assert_eq!(mask, vec![0.0; 4]);
}

#[test]
fn equity_delta_reward_divides_by_fixed_risk() {
    let mut spec = zero_cost_spec(2, 1);
    spec.reward = RewardSpec::EquityDeltaR {
        fixed_risk_usd: 250.0,
    };
    let mut env = TradingEnvironment::new(spec, dataset(hand_trade_bars(), 1)).unwrap();
    env.reset(3).unwrap();
    env.step(buy_one(79_960, 81_000)).unwrap();
    env.step(Action::Hold).unwrap();
    let transition = env.step(Action::Hold).unwrap();
    // Equity change 1000 cents = 10.0 dollars; divided by 250.0 risk.
    assert_close("delta r", transition.reward, 10.0 / 250.0);
}

#[test]
fn refusals_leave_the_environment_unchanged() {
    let mut env =
        TradingEnvironment::new(zero_cost_spec(2, 1), dataset(hand_trade_bars(), 1)).unwrap();
    assert!(matches!(env.step(Action::Hold), Err(EnvError::NotReady(_))));
    assert!(matches!(env.snapshot(), Err(EnvError::NotReady(_))));
    env.reset(0).unwrap();
    assert!(matches!(
        env.step(buy_one(0, 81_000)),
        Err(EnvError::InvalidAction(_))
    ));
    assert_eq!(env.decision_index(), 0);
    assert!(env.ledger().is_empty());

    env.step(buy_one(79_960, 81_000)).unwrap();
    // An entry decided while a position is open is held (production submits and cancels it): one lot, one bar on.
    let lots = env.position_lots();
    env.step(buy_one(79_900, 81_100)).unwrap();
    assert_eq!(env.position_lots(), lots);
    assert_eq!(env.decision_index(), 2);
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert!(matches!(env.step(Action::Hold), Err(EnvError::Truncated)));

    env.close();
    assert!(matches!(env.step(Action::Hold), Err(EnvError::NotReady(_))));
    assert!(matches!(env.reset(9), Err(EnvError::NotReady(_))));
}

#[test]
fn breach_is_refused_and_closes_the_environment() {
    // A starting balance of 10_000 cents loses more than itself on 10 lots falling 1000 ticks:
    // (79000 - 80000) * 25 * 10 = -250_000 cents.
    let mut spec = zero_cost_spec(2, 1);
    spec.execution.starting_cash_cents = 1000000;
    let bars = vec![
        flat(0, 80_000),
        flat(1, 80_000),
        flat(2, 79_000),
        flat(3, 79_000),
    ];
    let mut env = TradingEnvironment::new(spec, dataset(bars, 1)).unwrap();
    env.reset(0).unwrap();
    env.step(Action::Enter {
        side: Side::Buy,
        lots: 10,
        stop_ticks: 1_000,
        target_ticks: 90_000,
    })
    .unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.step(Action::Hold), Err(EnvError::BreachNotModelled));
    assert!(matches!(env.step(Action::Hold), Err(EnvError::NotReady(_))));
}

#[test]
fn invalid_specs_and_datasets_fail_closed() {
    let good = zero_cost_spec(2, 1);
    let mut quote = good;
    quote.execution.mode = ExecutionMode::QuoteReplay;
    assert!(matches!(quote.validate(), Err(EnvError::InvalidSpec(_))));
    let mut tick = good;
    tick.tick_size_price = 0.0;
    assert!(matches!(tick.validate(), Err(EnvError::InvalidSpec(_))));
    let mut window = good;
    window.obs_window = 0;
    assert!(matches!(window.validate(), Err(EnvError::InvalidSpec(_))));
    let mut reward = good;
    reward.reward = RewardSpec::EquityLogGrowth { scale: f64::NAN };
    assert!(matches!(reward.validate(), Err(EnvError::InvalidSpec(_))));
    let mut balance = good;
    balance.execution.starting_cash_cents = 0;
    assert!(matches!(balance.validate(), Err(EnvError::InvalidSpec(_))));
    assert!(matches!(
        TradingEnvironment::new(good, dataset(hand_trade_bars(), 2)),
        Err(EnvError::InvalidSpec(_))
    ));

    let unordered = vec![flat(1, 80_000), flat(0, 80_000)];
    assert!(matches!(
        Dataset::new(unordered, vec![1.0, 2.0], 1, None),
        Err(EnvError::InvalidDataset(_))
    ));
    // Non-finite feature values are missing values, not a dataset error.
    assert!(Dataset::new(hand_trade_bars(), vec![f64::NAN; 5], 1, None).is_ok());
    assert!(matches!(
        Dataset::new(hand_trade_bars(), vec![1.0; 5], 1, Some(vec![0, 0])),
        Err(EnvError::InvalidDataset(_))
    ));
    assert!(matches!(
        Dataset::new(hand_trade_bars(), vec![1.0; 4], 0, None),
        Err(EnvError::InvalidDataset(_))
    ));
    assert!(matches!(
        Dataset::new(vec![flat(0, 80_000)], vec![1.0], 1, None),
        Err(EnvError::InvalidDataset(_))
    ));
}

fn tape() -> Vec<Action> {
    vec![
        buy_one(79_960, 81_000),
        Action::Hold,
        Action::Hold,
        Action::Enter {
            side: Side::Sell,
            lots: 2,
            stop_ticks: 80_100,
            target_ticks: 79_000,
        },
        Action::Hold,
    ]
}

#[test]
fn snapshot_restore_replays_the_same_trajectory() {
    let bars = vec![
        flat(0, 80_000),
        flat(1, 80_000),
        bar(2, 80_000, 80_040, 79_990, 80_040),
        bar(3, 80_040, 80_050, 79_950, 79_960),
        bar(4, 79_960, 80_010, 79_900, 79_990),
        flat(5, 79_990),
    ];
    let spec = zero_cost_spec(3, 1);
    let data = dataset(bars, 1);
    let mut reference = TradingEnvironment::new(spec, Arc::clone(&data)).unwrap();
    reference.reset(42).unwrap();
    let mut expected = Vec::new();
    for action in tape() {
        expected.push(reference.step(action).unwrap());
    }

    let mut env = TradingEnvironment::new(spec, Arc::clone(&data)).unwrap();
    env.reset(42).unwrap();
    env.step(tape()[0]).unwrap();
    env.step(tape()[1]).unwrap();
    let snapshot: Snapshot = env.snapshot().unwrap();
    let mut restored = TradingEnvironment::restore(spec, Arc::clone(&data), &snapshot).unwrap();
    assert_eq!(restored.decision_index(), 2);
    for (action, want) in tape().into_iter().skip(2).zip(expected.iter().skip(2)) {
        let got = restored.step(action).unwrap();
        assert_eq!(&got, want);
        assert_eq!(got.reward.to_bits(), want.reward.to_bits());
    }

    let mut tampered = snapshot.clone();
    tampered.trajectory_digest ^= 1;
    assert!(matches!(
        TradingEnvironment::restore(spec, Arc::clone(&data), &tampered),
        Err(EnvError::SnapshotMismatch(_))
    ));
    let mut other_spec = spec;
    other_spec.obs_window = 4;
    assert!(matches!(
        TradingEnvironment::restore(other_spec, Arc::clone(&data), &snapshot),
        Err(EnvError::SnapshotMismatch(_))
    ));
    let other_data = dataset(vec![flat(0, 1), flat(1, 1)], 1);
    assert!(matches!(
        TradingEnvironment::restore(spec, other_data, &snapshot),
        Err(EnvError::SnapshotMismatch(_))
    ));
}

#[test]
fn stream_seeds_are_derived_explicitly_and_independently() {
    assert_eq!(
        stream_seed(5, Stream::Market),
        stream_seed(5, Stream::Market)
    );
    assert_ne!(
        stream_seed(5, Stream::Market),
        stream_seed(5, Stream::Policy)
    );
    assert_ne!(stream_seed(5, Stream::Policy), stream_seed(5, Stream::Tie));
    assert_ne!(
        stream_seed(5, Stream::Market),
        stream_seed(6, Stream::Market)
    );
    assert_eq!(splitmix64(0), splitmix64(0));
    assert_ne!(splitmix64(0), splitmix64(1));
}
