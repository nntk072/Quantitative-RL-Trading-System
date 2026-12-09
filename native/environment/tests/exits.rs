//! Exit layer, max-age guard (NATIVE-ENVIRONMENT). Hand-calculated: one tick is 25 cents per lot, costs
//! are zero, and bars are one minute apart. A long bought at the bar-1 open (80000) is older than
//! `max_age_hours` once its age passes that limit. The layer closes it on that bar at the bar's close
//! quote, and the same run without the layer keeps it open.

use std::sync::Arc;

use qrl_domain::Side;
use qrl_environment::exits::{AdverseCut, ExitLayer};
use qrl_environment::{
    Action, BatchEnvironment, Dataset, EnvError, EnvSpec, RewardSpec, TradingEnvironment,
};
use qrl_execution::config::LotRule;
use qrl_execution::{
    BarEvent, EntryKind, EventKey, ExecutionConfig, ExecutionMode, Reason, TerminalPolicy,
};

const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;
const START: i64 = 1_000_000_000;

fn spec() -> EnvSpec {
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
        obs_window: 2,
        feature_width: 1,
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

fn bars() -> Vec<BarEvent> {
    vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_020, 80_000, 80_020),
        bar(3, 80_020, 80_040, 80_020, 80_040),
        bar(4, 80_040, 80_100, 80_040, 80_100),
        bar(5, 80_100, 80_100, 80_100, 80_100),
        bar(6, 80_100, 80_100, 80_100, 80_100),
        bar(7, 80_100, 80_100, 80_100, 80_100),
    ]
}

fn dataset() -> Arc<Dataset> {
    let rows = bars().len();
    let features: Vec<f64> = (0..rows).map(|i| (i + 1) as f64).collect();
    Arc::new(Dataset::new(bars(), features, 1, None).expect("valid dataset"))
}

fn buy() -> Action {
    Action::Enter {
        side: Side::Buy,
        lots: 1,
        stop_ticks: 79_000,
        target_ticks: 81_000,
    }
}

#[test]
fn max_age_guard_books_the_close_on_the_breaching_bar_at_the_next_open() {
    // Entry fills at the bar-1 open. Age at bar 3 is 2 minutes, at bar 4 it is 3 minutes. A 2.5-minute
    // limit is breached first on bar 4: the close is booked there at bar 5's open 80100 (zero slippage), as
    // production's guard exit is (D-67), realizing (80100 - 80000) * 25 = 2500 cents.
    let mut env = TradingEnvironment::new(spec(), dataset()).unwrap();
    env.set_exit_layer(ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        max_age_hours: Some(2.5 / 60.0),
        breakeven: None,
        swing: None,
        trailing: None,
        tick_exits: false,
        session_end: false,
        adverse_cut: None,
    })
    .unwrap();
    env.reset(7).unwrap();
    env.step(buy()).unwrap();
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 1, "still open at age 2 minutes");
    env.step(Action::Hold).unwrap();
    assert_eq!(
        env.position_lots(),
        1,
        "the breach on bar 4 is judged on bar 4's own decision step"
    );
    env.step(Action::Hold).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "the breach on bar 4 books the close at bar 5's open"
    );
    let close = env
        .ledger()
        .iter()
        .find(|entry| entry.kind == EntryKind::Fill && entry.reason == Reason::ManualClose)
        .expect("the layer closes through the engine");
    assert_eq!(close.price_ticks, Some(80_100));
    assert_eq!(env.equity_cents(), START + 250_000);
    assert_eq!(env.balance_cents(), START + 250_000);
}

#[test]
fn without_the_layer_the_same_position_stays_open() {
    let mut env = TradingEnvironment::new(spec(), dataset()).unwrap();
    env.reset(7).unwrap();
    env.step(buy()).unwrap();
    for _ in 0..3 {
        env.step(Action::Hold).unwrap();
    }
    assert_eq!(env.position_lots(), 1);
}

#[test]
fn invalid_max_age_is_refused_and_leaves_no_layer() {
    let mut env = TradingEnvironment::new(spec(), dataset()).unwrap();
    for hours in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            env.set_exit_layer(ExitLayer {
                ema: None,
                progress: None,
                take_profit: None,
                max_age_hours: Some(hours),
                breakeven: None,
                swing: None,
                trailing: None,
                tick_exits: false,
                session_end: false,
                adverse_cut: None,
            }),
            Err(EnvError::InvalidSpec(_))
        ));
    }
    env.reset(7).unwrap();
    env.step(buy()).unwrap();
    for _ in 0..3 {
        env.step(Action::Hold).unwrap();
    }
    assert_eq!(
        env.position_lots(),
        1,
        "refused layers never close the position"
    );
}

fn sell_one(stop: i64, target: i64) -> Action {
    Action::Enter {
        side: Side::Sell,
        lots: 1,
        stop_ticks: stop,
        target_ticks: target,
    }
}

fn cut_bars(low2: i64, low3: i64) -> Vec<BarEvent> {
    vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, low2, 79_950),
        bar(3, 79_950, 79_960, low3, 79_900),
        bar(4, 79_900, 79_900, 79_900, 79_900),
        bar(5, 79_900, 79_900, 79_900, 79_900),
    ]
}

fn dataset_of(bars: Vec<BarEvent>) -> Arc<Dataset> {
    let rows = bars.len();
    let features: Vec<f64> = (0..rows).map(|i| (i + 1) as f64).collect();
    Arc::new(Dataset::new(bars, features, 1, None).expect("valid dataset"))
}

#[test]
fn adverse_cut_without_respect_books_on_the_breaching_bar_at_the_next_open() {
    // A long from the bar-1 open (80000) with a stop at 79850 that no bar reaches. Bar 2's low 79900 is
    // an adverse 100 ticks = 25.0 USD, at the 20 USD cut: the close is requested on bar 2 and fills at bar
    // 3's open 79950, so (79950 - 80000) * 25 = -1250 cents.
    let mut env = TradingEnvironment::new(spec(), dataset_of(cut_bars(79_900, 79_890))).unwrap();
    env.set_exit_layer(ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        max_age_hours: None,
        breakeven: None,
        swing: None,
        trailing: None,
        tick_exits: false,
        session_end: false,
        adverse_cut: Some(AdverseCut {
            max_loss_usd: 20.0,
            respect_planned_risk: false,
            planned_risk_mult: 1.1,
        }),
    })
    .unwrap();
    env.reset(7).unwrap();
    env.step(Action::Enter {
        side: Side::Buy,
        lots: 1,
        stop_ticks: 79_850,
        target_ticks: 81_000,
    })
    .unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 1, "bar 1 is not an adverse breach");
    env.step(Action::Hold).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "the breach on bar 2 books the close at bar 3's open"
    );
    let close = env
        .ledger()
        .iter()
        .find(|entry| entry.kind == EntryKind::Fill && entry.reason == Reason::ManualClose)
        .expect("the cut closes through the engine");
    assert_eq!(close.price_ticks, Some(79_950));
    assert_eq!(env.equity_cents(), START - 125_000);
}

#[test]
fn respected_planned_risk_keeps_the_cut_outside_the_structural_stop() {
    // Stop 79900 is 100 ticks = 25.0 USD of planned risk, so the cut is max(20, 1.1 * 25) = 27.5 USD,
    // which is 110 ticks of adverse excursion. Bar 2's low 79910 is 90 ticks: no cut. Bar 3's low 79890
    // reaches the stop first, which closes the trade as a stop loss at 79900, not as a manual close.
    let mut env = TradingEnvironment::new(spec(), dataset_of(cut_bars(79_910, 79_890))).unwrap();
    env.set_exit_layer(ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        max_age_hours: None,
        breakeven: None,
        swing: None,
        trailing: None,
        tick_exits: false,
        session_end: false,
        adverse_cut: Some(AdverseCut {
            max_loss_usd: 20.0,
            respect_planned_risk: true,
            planned_risk_mult: 1.1,
        }),
    })
    .unwrap();
    env.reset(7).unwrap();
    env.step(Action::Enter {
        side: Side::Buy,
        lots: 1,
        stop_ticks: 79_900,
        target_ticks: 81_000,
    })
    .unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(
        env.position_lots(),
        1,
        "the cut does not fire inside the structural stop"
    );
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 0);
    assert!(
        !env.ledger()
            .iter()
            .any(|entry| entry.reason == Reason::ManualClose),
        "the structural stop closes the trade, not the cut"
    );
    assert!(env
        .ledger()
        .iter()
        .any(|entry| entry.reason == Reason::StopLoss && entry.price_ticks == Some(79_900)));
    assert_eq!(env.equity_cents(), START - 250_000);
}

#[test]
fn adverse_cut_on_a_short_uses_the_bar_high() {
    // A short from the bar-1 open (80000), stop 80150 not reached. Bar 2's high 80110 is an adverse 110
    // ticks = 27.5 USD, above the 20 USD cut: the close is booked on bar 2 at bar 3's open 80050:
    // (80000 - 80050) * 25 = -1250 cents.
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_110, 79_990, 80_050),
        bar(3, 80_050, 80_050, 80_050, 80_050),
    ];
    let mut env = TradingEnvironment::new(spec(), dataset_of(bars)).unwrap();
    env.set_exit_layer(ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        max_age_hours: None,
        breakeven: None,
        swing: None,
        trailing: None,
        tick_exits: false,
        session_end: false,
        adverse_cut: Some(AdverseCut {
            max_loss_usd: 20.0,
            respect_planned_risk: false,
            planned_risk_mult: 1.1,
        }),
    })
    .unwrap();
    env.reset(7).unwrap();
    env.step(sell_one(80_150, 79_000)).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), -1, "bar 1 is not an adverse breach");
    env.step(Action::Hold).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "the breach on bar 2 books the close at bar 3's open"
    );
    let close = env
        .ledger()
        .iter()
        .find(|entry| entry.kind == EntryKind::Fill && entry.reason == Reason::ManualClose)
        .expect("the short is cut through the engine");
    assert_eq!(close.price_ticks, Some(80_050));
    assert_eq!(env.equity_cents(), START - 125_000);
}

#[test]
fn batch_applies_the_layer_to_every_environment_and_refuses_invalid_layers() {
    // Two environments over the same bars: the layer books the close of the long in both on the bar after
    // fill, at the next bar's open.
    let mut batch = BatchEnvironment::new(spec(), dataset(), 2, 1).unwrap();
    assert!(batch
        .set_exit_layer(ExitLayer {
            ema: None,
            progress: None,
            take_profit: None,
            max_age_hours: Some(0.0),
            breakeven: None,
            swing: None,
            trailing: None,
            tick_exits: false,
            session_end: false,
            adverse_cut: None,
        })
        .is_err());
    batch
        .set_exit_layer(ExitLayer {
            ema: None,
            progress: None,
            take_profit: None,
            max_age_hours: Some(1e-9),
            breakeven: None,
            swing: None,
            trailing: None,
            tick_exits: false,
            session_end: false,
            adverse_cut: None,
        })
        .unwrap();
    batch.reset(&[0, 1], &[7, 7]).unwrap();
    let buy = [1.0, 1.0, 1.0, 10_000_000.0];
    let actions = [buy, buy].concat();
    batch.step(&actions, &[true, true]).unwrap();
    assert_eq!(batch.environment(0).unwrap().position_lots(), 1);
    assert_eq!(batch.environment(1).unwrap().position_lots(), 1);
    let hold = [0.0; 4];
    batch.step(&[hold, hold].concat(), &[true, true]).unwrap();
    assert_eq!(batch.environment(0).unwrap().position_lots(), 1);
    batch.step(&[hold, hold].concat(), &[true, true]).unwrap();
    assert_eq!(
        batch.environment(0).unwrap().position_lots(),
        0,
        "the breach books the close at the next open"
    );
    assert_eq!(
        batch.environment(1).unwrap().position_lots(),
        0,
        "the breach books the close at the next open"
    );
    batch.step(&[hold, hold].concat(), &[true, true]).unwrap();
    assert_eq!(batch.environment(0).unwrap().position_lots(), 0);
    assert_eq!(batch.environment(1).unwrap().position_lots(), 0);
}

fn bars_of(bars: [(i64, i64, i64, i64); 5]) -> Vec<BarEvent> {
    // (open, high, low, close) of bars 0..=4 in ticks; bar 1 fills the entry. Bar 4 keeps bar 3 off the
    // dataset's last bar, which the engine liquidates as a terminal close.
    (0..5)
        .map(|i| bar(i, bars[i].0, bars[i].1, bars[i].2, bars[i].3))
        .collect()
}

/// Feature rows of three columns (swing high, swing low, close) given in ticks; the dataset stores them
/// as prices (ticks times the 0.25 tick size), as the feature frame does.
fn feature_dataset(bars: Vec<BarEvent>, rows: &[[i64; 3]]) -> Arc<Dataset> {
    let features: Vec<f64> = rows
        .iter()
        .flat_map(|row| row.iter().map(|value| *value as f64 * 0.25))
        .collect();
    Arc::new(Dataset::new(bars, features, 3, None).expect("valid dataset"))
}

fn swing_spec() -> EnvSpec {
    EnvSpec {
        repeated_payout: None,
        account_v2: None,
        margin_cents_per_tick_per_lot: None,
        feature_width: 3,
        ..spec()
    }
}

/// Swing high 80500 and swing low 79000 at every bar, with the bar's close.
fn constant_rows(bars: &[BarEvent]) -> Vec<[i64; 3]> {
    bars.iter().map(|b| [80_500, 79_000, b.close]).collect()
}

fn swing_layer(
    breakeven: Option<qrl_environment::exits::Breakeven>,
    trailing: Option<qrl_environment::exits::Trailing>,
) -> ExitLayer {
    ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        max_age_hours: None,
        adverse_cut: None,
        breakeven,
        swing: Some(qrl_environment::exits::SwingColumns {
            high: 0,
            low: 1,
            close: Some(2),
        }),
        trailing,
        tick_exits: false,
        session_end: false,
    }
}

fn breakeven_only() -> ExitLayer {
    swing_layer(
        Some(qrl_environment::exits::Breakeven {
            trigger_r: 1.0,
            buffer_ticks: 0,
        }),
        None,
    )
}

fn enter(env: &mut TradingEnvironment, stop: i64, target: i64, reference: Option<i64>) {
    env.reset(7).unwrap();
    env.set_entry_reference(reference);
    env.step(Action::Enter {
        side: Side::Buy,
        lots: 1,
        stop_ticks: stop,
        target_ticks: target,
    })
    .unwrap();
}

fn breakeven_case(high2: i64, low2: i64) -> (Vec<BarEvent>, Vec<[i64; 3]>) {
    // Entry at the bar-1 open 80000 with the stop at 79900, an initial risk of 100 ticks.
    let bars = bars_of([
        (80_000, 80_000, 80_000, 80_000),
        (80_000, 80_000, 80_000, 80_000),
        (80_000, high2, low2, high2.min(80_100)),
        (80_100, 80_110, 79_990, 80_050),
        (80_050, 80_050, 80_050, 80_050),
    ]);
    let rows = constant_rows(&bars);
    (bars, rows)
}

#[test]
fn breakeven_moves_the_stop_to_entry_once_the_reference_is_taken_and_the_trigger_reached() {
    // The reference 79950 is 50 ticks under entry; bar 2's low 79950 takes it, so the state machine moves
    // to breakeven. Bar 2's high 80120 is 120 ticks favorable, past the 100-tick trigger, so the stop moves
    // to 80000. Bar 3's low 79990 reaches that stop, which closes the trade at 80000 for zero realized cents.
    let (bars, rows) = breakeven_case(80_120, 79_950);
    let mut env = TradingEnvironment::new(swing_spec(), feature_dataset(bars, &rows)).unwrap();
    env.set_exit_layer(breakeven_only()).unwrap();
    enter(&mut env, 79_900, 81_000, Some(79_950));
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 1, "open after the trigger bar");
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 0, "the moved stop closes the trade");
    let stop = env
        .ledger()
        .iter()
        .find(|entry| entry.kind == EntryKind::Fill && entry.reason == Reason::StopLoss)
        .expect("the moved stop fills as a stop loss");
    assert_eq!(stop.price_ticks, Some(80_000));
    assert_eq!(env.equity_cents(), START);
}

#[test]
fn breakeven_does_not_move_below_the_trigger() {
    // The reference is taken (low 79950) but bar 2's high 80090 is only 90 ticks favorable, under the
    // 100-tick trigger: the stop stays at 79900 and bar 3's low 79990 does not reach it.
    let (bars, rows) = breakeven_case(80_090, 79_950);
    let mut env = TradingEnvironment::new(swing_spec(), feature_dataset(bars, &rows)).unwrap();
    env.set_exit_layer(breakeven_only()).unwrap();
    enter(&mut env, 79_900, 81_000, Some(79_950));
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 1);
}

#[test]
fn breakeven_waits_for_the_stop_mode_to_leave_fixed() {
    // No reference is set and the target lies beyond the swing, so the state machine stays fixed. The
    // trigger is reached on bar 2, but Python applies breakeven only when the mode has left fixed.
    let (bars, rows) = breakeven_case(80_120, 79_950);
    let mut env = TradingEnvironment::new(swing_spec(), feature_dataset(bars, &rows)).unwrap();
    env.set_exit_layer(breakeven_only()).unwrap();
    enter(&mut env, 79_900, 81_000, None);
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 1);
}

/// A trailing case: the target 80550 lies under the bar-2 swing high 80600, so the machine leaves fixed
/// on the new swing high (80600 > 80500) without the target being farther. The bar-2 swing low sets the
/// trail.
fn trailing_case(swing_low2: i64) -> (Vec<BarEvent>, Vec<[i64; 3]>) {
    let bars = bars_of([
        (80_000, 80_000, 80_000, 80_000),
        (80_000, 80_000, 80_000, 80_000),
        (80_000, 80_200, 80_000, 80_100),
        (80_100, 80_100, 79_940, 79_960),
        (79_960, 79_960, 79_960, 79_960),
    ]);
    let rows = vec![
        [80_500, 79_000, 80_000],
        [80_500, 79_000, 80_000],
        [80_600, swing_low2, 80_100],
        [80_600, 79_950, 79_960],
        [80_600, 79_950, 79_960],
    ];
    (bars, rows)
}

#[test]
fn trailing_moves_the_stop_to_the_confirmed_swing_low() {
    // Bar 2's swing low 79950 is above the 79900 stop and below the close 80100, so the stop moves to 79950.
    // Bar 3's low 79940 reaches it: the trade closes at 79950, (79950 - 80000) * 25 = -1250 cents.
    let (bars, rows) = trailing_case(79_950);
    let mut env = TradingEnvironment::new(swing_spec(), feature_dataset(bars, &rows)).unwrap();
    env.set_exit_layer(swing_layer(
        None,
        Some(qrl_environment::exits::Trailing { buffer_points: 0.0 }),
    ))
    .unwrap();
    enter(&mut env, 79_900, 80_550, None);
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 0, "the trailed stop closes the trade");
    let stop = env
        .ledger()
        .iter()
        .find(|entry| entry.kind == EntryKind::Fill && entry.reason == Reason::StopLoss)
        .expect("the trailed stop fills as a stop loss");
    assert_eq!(stop.price_ticks, Some(79_950));
    assert_eq!(env.equity_cents(), START - 125_000);
}

#[test]
fn trailing_does_not_loosen_the_stop() {
    // Bar 2's swing low 79850 is under the 79900 stop, so the stop stays put and bar 3's low 79940 does
    // not reach it.
    let (bars, rows) = trailing_case(79_850);
    let mut env = TradingEnvironment::new(swing_spec(), feature_dataset(bars, &rows)).unwrap();
    env.set_exit_layer(swing_layer(
        None,
        Some(qrl_environment::exits::Trailing { buffer_points: 0.0 }),
    ))
    .unwrap();
    enter(&mut env, 79_900, 80_550, None);
    env.step(Action::Hold).unwrap();
    env.step(Action::Hold).unwrap();
    assert_eq!(env.position_lots(), 1);
}

#[test]
fn swing_columns_outside_the_feature_width_are_refused() {
    let (bars, rows) = breakeven_case(80_120, 79_950);
    let mut env = TradingEnvironment::new(swing_spec(), feature_dataset(bars, &rows)).unwrap();
    let result = env.set_exit_layer(ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        max_age_hours: None,
        adverse_cut: None,
        breakeven: None,
        swing: Some(qrl_environment::exits::SwingColumns {
            high: 0,
            low: 3,
            close: None,
        }),
        trailing: None,
        tick_exits: false,
        session_end: false,
    });
    assert!(matches!(result, Err(EnvError::InvalidSpec(_))));
}
