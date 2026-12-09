//! Hand-calculated tests of the opt-in behaviour (NATIVE-ENVIRONMENT): validity channels, the DSR
//! reward, the breach latch, reward parts and diagnostics levels. Conventions as in `semantics.rs`:
//! one tick is 0.25 price units, worth 25 cents per lot; costs are zero; a decision fills at the next
//! open and marks at the close of the bar it processes.

use std::sync::Arc;

use qrl_domain::Side;
use qrl_environment::{
    Action, BreachReason, BreachSpec, Dataset, Diagnostics, DsrSpec, EnvError, EnvSpec, RewardSpec,
    TradingEnvironment,
};
use qrl_execution::config::LotRule;
use qrl_execution::{
    BarEvent, EntryKind, EventKey, ExecutionConfig, ExecutionMode, Reason, TerminalPolicy,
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

fn env(spec: EnvSpec, bars: Vec<BarEvent>, values: Vec<f64>) -> TradingEnvironment {
    let width = spec.feature_width;
    let dataset = Dataset::new(bars, values, width, None).expect("valid dataset");
    TradingEnvironment::new(spec, Arc::new(dataset)).expect("valid environment")
}

fn buy(lots: i64) -> Action {
    Action::Enter {
        side: Side::Buy,
        lots,
        stop_ticks: 1_000,
        target_ticks: 90_000,
    }
}

fn assert_close(label: &str, got: f64, want: f64) {
    let scale = want.abs().max(1.0);
    assert!(
        (got - want).abs() <= 1e-12 * scale,
        "{label}: got {got}, want {want}"
    );
}

#[test]
fn validity_channels_sanitise_missing_values_and_append_indicators() {
    // Row 0 holds a missing value in channel 1. With validity the row is [values | indicators]:
    // [1, 0, 1, 0]. Padding rows are zero; the mask marks the single real row.
    let mut spec = spec(3, 2, 1_000_000_000);
    spec.feature_validity_channels = true;
    let bars = (0..4).map(|i| flat(i, 80_000)).collect();
    let values = vec![1.0, f64::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut env = env(spec, bars, values);
    let reset = env.reset(0).unwrap();
    assert_eq!(reset.seq.len(), 3 * 4);
    assert!(reset.seq.iter().all(|v| *v == 0.0));
    let transition = env.step(Action::Hold).unwrap();
    let seq = &transition.observation.seq;
    assert_eq!(&seq[0..8], &[0.0; 8]);
    assert_eq!(&seq[8..12], &[1.0, 0.0, 1.0, 0.0]);
    assert_eq!(transition.observation.seq_mask, vec![0.0, 0.0, 1.0]);
}

#[test]
fn without_validity_the_sanitised_row_has_the_feature_width() {
    let spec = spec(2, 2, 1_000_000_000);
    let bars = (0..3).map(|i| flat(i, 80_000)).collect();
    let mut env = env(spec, bars, vec![f64::INFINITY, 2.0, 3.0, 4.0, 5.0, 6.0]);
    env.reset(0).unwrap();
    let transition = env.step(Action::Hold).unwrap();
    // One real row, left-padded: [0, 0 | 0, 2] with the missing value sanitised to zero.
    assert_eq!(transition.observation.seq, vec![0.0, 0.0, 0.0, 2.0]);
}

#[test]
fn dsr_reward_matches_the_hand_calculation() {
    // eta 0.5, initial balance 100. The first transition holds a flat position (fill at the open,
    // marked at the same price): r = 0, so the moments and the differential are zero.
    // The second transition gains 100 cents on one lot (four ticks): step_pnl = 1, r = 0.01.
    //   A = 0.5 * 0.01 = 0.005, B = 0.5 * 0.0001 = 0.00005, denom = B - A^2 = 0.000025
    //   dsr = (B * r - 0.5 * A * r^2) / denom^1.5 = (5e-7 - 2.5e-7) / 1.25e-7 = 2.0
    let mut spec = spec(2, 1, 1_000_000);
    spec.reward = RewardSpec::Dsr(DsrSpec {
        eta: 0.5,
        soft_max_loss_usd: None,
        max_loss_usd: 100.0,
        soft_trailing_dd: None,
        trailing_dd_limit: 0.0,
    });
    let bars = vec![
        flat(0, 80_000),
        flat(1, 80_000),
        flat(2, 80_004),
        flat(3, 80_004),
    ];
    let mut env = env(spec, bars, vec![0.0, 0.0, 0.0, 0.0]);
    env.reset(0).unwrap();
    let first = env.step(buy(1)).unwrap();
    assert_close("first reward", first.reward, 0.0);
    // The decision bar's mark is read one step later: bar 1 (80_000) is flat, bar 2 (80_004) is the move.
    let flat_bar = env.step(Action::Hold).unwrap();
    assert_close("flat-bar reward", flat_bar.reward, 0.0);
    let second = env.step(Action::Hold).unwrap();
    assert_close("second reward", second.reward, 2.0);
    assert_eq!(second.reward_parts.len(), 3);
    assert_eq!(second.reward_parts[0].0, "dsr");
    assert_close("dsr part", second.reward_parts[0].1, 2.0);
    let parts_sum: f64 = second.reward_parts.iter().map(|(_, v)| v).sum();
    assert_close("parts sum to the reward", parts_sum, second.reward);
}

#[test]
fn trailing_drawdown_breach_force_closes_pays_the_penalty_and_terminates() {
    // 10 lots bought at 80_000 and marked at 79_900: -100 ticks * 25 * 10 = -25_000 cents.
    // Equity 75_000 against a peak of 100_000 is a drawdown of 25_000 >= 0.2 * 100_000.
    let mut spec = spec(2, 1, 10_000_000);
    spec.breach = Some(BreachSpec {
        episodic: true,
        drawdown_anchor: qrl_environment::DrawdownAnchor::Static,
        max_loss_allowance_cents: None,
        trailing_dd_fraction: 0.2,
        max_loss_floor_cents: None,
        breach_penalty: -10.0,
    });
    // The breach is read on decision bar 2's mark, before the decision fills, and the forced close fills at bar 3's open.
    // The fifth bar keeps the breaching step from being the last transition.
    let bars = vec![
        flat(0, 80_000),
        flat(1, 80_000),
        flat(2, 79_900),
        flat(3, 79_900),
        flat(4, 79_900),
    ];
    let dataset = Arc::new(Dataset::new(bars, vec![0.0; 5], 1, None).unwrap());
    let mut env = TradingEnvironment::new(spec, Arc::clone(&dataset)).unwrap();
    env.reset(3).unwrap();
    env.step(buy(10)).unwrap();
    let quiet = env.step(Action::Hold).unwrap();
    assert!(!quiet.terminated, "bar 1 is not a breach");
    let breach = env.step(Action::Hold).unwrap();
    assert!(breach.terminated);
    assert!(!breach.truncated);
    assert_eq!(breach.breach, Some(BreachReason::TrailingDd));
    assert_close("breach reward", breach.reward, -10.0);
    assert_eq!(breach.reward_parts, vec![("breach", -10.0)]);
    assert_eq!(breach.equity_cents, 7_500_000);
    assert_eq!(env.breach(), Some(BreachReason::TrailingDd));
    assert!(env.is_terminated());

    // The forced close is a forced-exit fill that flattens the account.
    let closes: Vec<_> = env
        .ledger()
        .iter()
        .filter(|entry| entry.kind == EntryKind::Fill && entry.reason == Reason::ForcedExit)
        .collect();
    assert_eq!(closes.len(), 1);
    assert_eq!(env.position_lots(), 0);

    // A breached episode refuses further steps. Its snapshot replays, breach included.
    assert_eq!(env.step(Action::Hold), Err(EnvError::Terminated));
    let snapshot = env.snapshot().unwrap();
    assert_eq!(snapshot.actions.len(), 3);
    let restored = TradingEnvironment::restore(spec, dataset, &snapshot).unwrap();
    assert!(restored.is_terminated());
    assert_eq!(restored.breach(), Some(BreachReason::TrailingDd));
    assert_eq!(restored.equity_cents(), 7_500_000);
}

#[test]
fn static_floor_breach_is_latched_with_the_trailing_check_disabled() {
    // Equity 75_000 is below the static floor 90_000; the trailing check is disabled.
    let mut spec = spec(2, 1, 10_000_000);
    spec.breach = Some(BreachSpec {
        episodic: true,
        drawdown_anchor: qrl_environment::DrawdownAnchor::Static,
        max_loss_allowance_cents: None,
        trailing_dd_fraction: 0.0,
        max_loss_floor_cents: Some(9000000),
        breach_penalty: -1.0,
    });
    let bars = vec![
        flat(0, 80_000),
        flat(1, 80_000),
        flat(2, 79_900),
        flat(3, 79_900),
    ];
    let mut env = env(spec, bars, vec![0.0; 4]);
    env.reset(0).unwrap();
    env.step(buy(10)).unwrap();
    assert_eq!(
        env.step(Action::Hold).unwrap().breach,
        None,
        "bar 1 is not a breach"
    );
    let breach = env.step(Action::Hold).unwrap();
    assert_eq!(breach.breach, Some(BreachReason::MaxDrawdown));
    assert_eq!(breach.reward, -1.0);
}

#[test]
fn breach_latch_without_a_floor_still_fails_closed_on_non_positive_equity() {
    // 10 lots falling 1_000 ticks against 10_000 cents: equity -240_000. The breach is latched, but
    // the account vector of a non-positive equity is undefined, so the step is refused as an error
    // that closes the environment. Survival mode, which would report the terminal observation, is
    // not modelled.
    let mut spec = spec(2, 1, 1_000_000);
    spec.breach = Some(BreachSpec {
        episodic: true,
        drawdown_anchor: qrl_environment::DrawdownAnchor::Static,
        max_loss_allowance_cents: None,
        trailing_dd_fraction: 0.0,
        max_loss_floor_cents: None,
        breach_penalty: -1.0,
    });
    let bars = vec![
        flat(0, 80_000),
        flat(1, 80_000),
        flat(2, 79_000),
        flat(3, 79_000),
    ];
    let mut env = env(spec, bars, vec![0.0; 4]);
    env.reset(0).unwrap();
    env.step(buy(10)).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.step(Action::Hold), Err(EnvError::BreachNotModelled));
    assert!(env.is_closed());
}

#[test]
fn diagnostics_levels_do_not_change_the_trajectory_or_the_ledger() {
    let mut reference = None;
    for level in [
        Diagnostics::Full,
        Diagnostics::Standard,
        Diagnostics::Benchmark,
    ] {
        let spec = spec(2, 1, 1_000_000_000);
        let bars = vec![
            flat(0, 80_000),
            flat(1, 80_000),
            flat(2, 80_004),
            flat(3, 80_004),
        ];
        let mut env = env(spec, bars, vec![0.0; 4]);
        env.set_diagnostics(level);
        env.reset(5).unwrap();
        let entry = env.step(buy(1)).unwrap();
        let hold = env.step(Action::Hold).unwrap();
        let ledger_len = env.ledger().len();
        match level {
            Diagnostics::Full => {
                assert!(!hold.reward_parts.is_empty());
                assert!(
                    !entry.ledger_delta.is_empty(),
                    "the fill bar has ledger entries"
                );
                assert_eq!(hold.ledger_delta.len(), 1, "one mark entry per bar");
            }
            Diagnostics::Standard => {
                assert!(!hold.reward_parts.is_empty());
                assert!(hold.ledger_delta.is_empty());
            }
            Diagnostics::Benchmark => {
                assert!(hold.reward_parts.is_empty());
                assert!(hold.ledger_delta.is_empty());
            }
        }
        let digest = env.snapshot().unwrap().trajectory_digest;
        let outcome = (
            entry.reward,
            hold.reward,
            hold.equity_cents,
            ledger_len,
            digest,
        );
        match reference {
            None => reference = Some(outcome),
            Some(expected) => assert_eq!(outcome, expected, "level {}", level.name()),
        }
    }
}

#[test]
fn diagnostics_names_round_trip_and_reject_unknown_names() {
    for level in [
        Diagnostics::Full,
        Diagnostics::Standard,
        Diagnostics::Benchmark,
    ] {
        assert_eq!(Diagnostics::parse(level.name()), Some(level));
    }
    assert_eq!(Diagnostics::parse("verbose"), None);
}

#[test]
fn breach_options_are_validated() {
    let mut bad = spec(2, 1, 10_000_000);
    bad.breach = Some(BreachSpec {
        episodic: true,
        drawdown_anchor: qrl_environment::DrawdownAnchor::Static,
        max_loss_allowance_cents: None,
        trailing_dd_fraction: 0.2,
        max_loss_floor_cents: Some(20000000),
        breach_penalty: -1.0,
    });
    assert!(bad.validate().is_err());
    bad.breach = Some(BreachSpec {
        episodic: true,
        drawdown_anchor: qrl_environment::DrawdownAnchor::Static,
        max_loss_allowance_cents: None,
        trailing_dd_fraction: 0.2,
        max_loss_floor_cents: None,
        breach_penalty: 1.0,
    });
    assert!(bad.validate().is_err());
    bad.reward = RewardSpec::Dsr(DsrSpec {
        eta: 0.0,
        soft_max_loss_usd: None,
        max_loss_usd: 1.0,
        soft_trailing_dd: None,
        trailing_dd_limit: 0.0,
    });
    bad.breach = None;
    assert!(bad.validate().is_err());
}
