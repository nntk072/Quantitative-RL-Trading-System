//! Hand-calculated tests of the day-boundary account state and the maximum-loss ratchets
//! (NATIVE-ENVIRONMENT items 2 and 3). Conventions as in `options.rs`: one tick is 0.25 price units,
//! worth 25 cents per lot; costs are zero; a decision fills at the next open and marks at the close
//! of the bar it processes. The differential against Python is in `environment_differential_v1.json`.

use std::sync::Arc;

use qrl_domain::Side;
use qrl_environment::{
    Action, BreachReason, BreachSpec, DailyBasis, Dataset, DayAccounting, DrawdownAnchor, EnvError,
    EnvSpec, RewardSpec, TradingEnvironment,
};
use qrl_execution::config::LotRule;
use qrl_execution::{BarEvent, EventKey, ExecutionConfig, ExecutionMode, TerminalPolicy};

const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;
const START_CENTS: i64 = 10_000_000;

fn spec(breach: Option<BreachSpec>, day: Option<DayAccounting>) -> EnvSpec {
    EnvSpec {
        repeated_payout: None,
        account_v2: None,
        margin_cents_per_tick_per_lot: None,
        day_accounting: day,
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
            starting_cash_cents: START_CENTS,
        },
        obs_window: 2,
        feature_width: 1,
        feature_validity_channels: false,
        breach,
        tick_size_price: 0.25,
        reward: RewardSpec::EquityLogGrowth { scale: 100.0 },
    }
}

fn bar(index: usize, open: i64, close: i64) -> BarEvent {
    let time_ns = BASE_NS + index as i64 * MINUTE;
    BarEvent {
        key: EventKey { time_ns, seq: 0 },
        close_time_ns: time_ns + MINUTE,
        open,
        high: open.max(close),
        low: open.min(close),
        close,
        spread_ticks: Some(0),
    }
}

/// Bars 0 and 1 at 80_000; the long fills at bar 1's open. The closes that follow set the marks.
fn path(closes: &[i64]) -> Vec<BarEvent> {
    let mut bars = vec![bar(0, 80_000, 80_000), bar(1, 80_000, 80_000)];
    for (offset, close) in closes.iter().enumerate() {
        let index = offset + 2;
        bars.push(bar(index, bars[index - 1].close, *close));
    }
    bars
}

fn enter_long() -> Action {
    Action::Enter {
        side: Side::Buy,
        lots: 10,
        stop_ticks: 1,
        target_ticks: 10_000_000,
    }
}

fn breach(anchor: DrawdownAnchor, allowance: Option<i64>, floor: Option<i64>) -> BreachSpec {
    BreachSpec {
        episodic: true,
        trailing_dd_fraction: 0.0,
        max_loss_floor_cents: floor,
        drawdown_anchor: anchor,
        max_loss_allowance_cents: allowance,
        breach_penalty: -10.0,
    }
}

/// Runs the long through the bar closes; returns the reason of the first breach and its equity.
fn run(
    spec: EnvSpec,
    bars: Vec<BarEvent>,
    days: Option<Vec<i64>>,
) -> Vec<(Option<BreachReason>, i64)> {
    let width = 1;
    let count = bars.len();
    let mut dataset = Dataset::new(bars, vec![0.0; count], width, None).expect("valid dataset");
    if let Some(days) = days {
        dataset = dataset.with_day_ids(days).expect("day ids cover every bar");
    }
    let mut env = TradingEnvironment::new(spec, Arc::new(dataset)).expect("valid spec");
    env.reset(7).expect("reset");
    let mut records = vec![];
    env.step(enter_long()).expect("entry is admitted");
    for _ in 1..count - 1 {
        if env.is_terminated() {
            break;
        }
        let transition = env.step(Action::Hold).expect("hold is admitted");
        records.push((transition.breach, transition.equity_cents));
    }
    records
}

#[test]
fn intraday_ratchet_floor_binds_where_the_static_floor_would_not() {
    // A step marks its decision bar's close (Python's order), so the decision bars 1, 2 and 3 are the records.
    // Marks: 100_000 at bar 1, peak 102_500 at bar 2 (+10 ticks * 10 lots * 25), then 92_000 at bar 3.
    // Static floor 90_000 is not breached. Intraday floor is max(90_000, 102_500 - 10_000) = 92_500,
    // so 92_000 breaches on bar 3.
    let bars = path(&[80_010, 79_968, 79_968]);
    let intraday = breach(DrawdownAnchor::IntradayTrailing, Some(1_000_000), None);
    let records = run(spec(Some(intraday), None), bars.clone(), None);
    assert_eq!(records[0], (None, 10_000_000));
    assert_eq!(records[1], (None, 10_250_000));
    assert_eq!(records[2], (Some(BreachReason::MaxDrawdown), 9_200_000));

    let static_floor = breach(DrawdownAnchor::Static, None, Some(9_000_000));
    let records = run(spec(Some(static_floor), None), bars, None);
    assert_eq!(records[2], (None, 9_200_000));
}

#[test]
fn end_of_day_ratchet_uses_the_completed_day_high_only() {
    // Days [0,0,0,1,1]: bar 2 is the last bar of day 0, so the completed-day high is 102_500 once the mark of
    // bar 2 is recorded (its decision step). Bar 3 is the first bar of day 1 and reads that high: floor 92_500.
    let bars = path(&[80_010, 79_968, 79_968]);
    let days = vec![0, 0, 0, 1, 1];
    let eod = breach(DrawdownAnchor::EndOfDay, Some(1_000_000), None);
    let records = run(spec(Some(eod), None), bars.clone(), Some(days.clone()));
    assert_eq!(records[2], (Some(BreachReason::MaxDrawdown), 9_200_000));

    // Without the day change the completed-day high is never recorded: the floor stays at the initial balance less
    // the allowance, and 92_000 is not below 90_000.
    let same_day = vec![0, 0, 0, 0, 0];
    let eod = breach(DrawdownAnchor::EndOfDay, Some(1_000_000), None);
    let records = run(spec(Some(eod), None), bars, Some(same_day));
    assert_eq!(records[2], (None, 9_200_000));
}

#[test]
fn daily_loss_is_strict_and_anchored_at_the_first_bar_of_the_day() {
    // Day 0: bars 0 and 1. Day 1 starts at bar 2, anchored at the equity of 100_000 before bar 2.
    // Bar 2 closes at 79_980 (-20 ticks * 250 = -5_000): daily pnl -5_000 is not below -5_000.
    // Bar 3 closes at 79_978 (-22 ticks): daily pnl -5_500 breaches the 5_000 limit.
    let bars = path(&[79_980, 79_978, 79_978]);
    let day = DayAccounting {
        basis: DailyBasis::SessionEquity,
        daily_loss_limit_cents: Some(500000),
        soft_daily_loss_limit_cents: None,
    };
    let days = Some(vec![0, 0, 1, 1, 1]);
    let stop = breach(DrawdownAnchor::Static, None, None);
    let records = run(spec(Some(stop), Some(day)), bars, days);
    assert_eq!(records[0], (None, 10_000_000));
    assert_eq!(records[1], (None, 9_500_000));
    assert_eq!(records[2], (Some(BreachReason::DailyLoss), 9_450_000));
}

#[test]
fn breach_validation_refuses_inconsistent_day_and_floor_settings() {
    let dataset = Arc::new(
        Dataset::new(path(&[80_000, 80_000]), vec![0.0; 4], 1, None).expect("valid dataset"),
    );
    let day = DayAccounting {
        basis: DailyBasis::SessionEquity,
        daily_loss_limit_cents: Some(500000),
        soft_daily_loss_limit_cents: None,
    };
    // A daily limit needs the breach latch.
    assert!(matches!(
        TradingEnvironment::new(spec(None, Some(day)), Arc::clone(&dataset)),
        Err(EnvError::InvalidSpec(_))
    ));
    // Day accounting needs day identifiers in the dataset.
    assert!(matches!(
        TradingEnvironment::new(
            spec(Some(breach(DrawdownAnchor::Static, None, None)), Some(day)),
            Arc::clone(&dataset),
        ),
        Err(EnvError::InvalidSpec(_))
    ));
    // The end-of-day ratchet needs day identifiers too.
    assert!(matches!(
        TradingEnvironment::new(
            spec(
                Some(breach(DrawdownAnchor::EndOfDay, Some(1_000), None)),
                None
            ),
            Arc::clone(&dataset),
        ),
        Err(EnvError::InvalidSpec(_))
    ));
    // A ratchet needs an allowance; the static floor takes none.
    assert!(matches!(
        TradingEnvironment::new(
            spec(
                Some(breach(DrawdownAnchor::IntradayTrailing, None, None)),
                None
            ),
            Arc::clone(&dataset),
        ),
        Err(EnvError::InvalidSpec(_))
    ));
    assert!(matches!(
        TradingEnvironment::new(
            spec(
                Some(breach(DrawdownAnchor::Static, Some(1_000), None)),
                None
            ),
            Arc::clone(&dataset),
        ),
        Err(EnvError::InvalidSpec(_))
    ));
    // A ratchet and a static floor are not both given.
    assert!(matches!(
        TradingEnvironment::new(
            spec(
                Some(breach(DrawdownAnchor::EndOfDay, Some(1_000), Some(90_000))),
                None
            ),
            Arc::clone(&dataset),
        ),
        Err(EnvError::InvalidSpec(_))
    ));
}

#[test]
fn day_identifiers_mark_day_starts_and_ends_and_must_cover_every_bar() {
    let dataset = Dataset::new(path(&[80_000, 80_000]), vec![0.0; 4], 1, None)
        .expect("valid dataset")
        .with_day_ids(vec![0, 0, 1, 1])
        .expect("covers every bar");
    assert!(!dataset.starts_day(0) && !dataset.starts_day(1));
    assert!(dataset.starts_day(2) && !dataset.starts_day(3));
    assert!(!dataset.ends_day(0) && dataset.ends_day(1));
    assert!(
        !dataset.ends_day(2) && dataset.ends_day(3),
        "the last bar ends its day"
    );
    let short = Dataset::new(path(&[80_000, 80_000]), vec![0.0; 4], 1, None).expect("valid");
    assert!(short.with_day_ids(vec![0, 1]).is_err());
}
