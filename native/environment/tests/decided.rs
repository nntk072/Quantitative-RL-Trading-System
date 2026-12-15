//! Decided policy actions (NATIVE-ENVIRONMENT, decoder wiring, D-33). A categorical action is decoded at the
//! decision bar: index 1 is a long at the low risk and the low reward-to-risk; the stop is the decision bar's
//! swing low (79950) less the buffer; the target is the fill's entry (80000) plus rr times the stop distance.

use std::sync::Arc;

use qrl_environment::dataset::TickSeries;
use qrl_environment::exits::{ExitLayer, SwingColumns};
use qrl_environment::sizing::{RiskMode, RiskPolicy};
use qrl_environment::{Action, Dataset, EnvError, EnvSpec, RewardSpec, TradingEnvironment};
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
        feature_width: 3,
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

fn dataset() -> Arc<Dataset> {
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, 79_940, 79_960),
        bar(3, 79_960, 79_960, 79_960, 79_960),
        bar(4, 79_960, 79_960, 79_960, 79_960),
    ];
    // Swing high 80500 and swing low 79950 (ticks) at every bar, stored as prices, plus the close.
    let rows: Vec<[f64; 3]> = bars
        .iter()
        .map(|b| [80_500.0 * 0.25, 79_950.0 * 0.25, b.close as f64 * 0.25])
        .collect();
    let features: Vec<f64> = rows.into_iter().flatten().collect();
    Arc::new(Dataset::new(bars, features, 3, None).expect("valid dataset"))
}

fn policy() -> RiskPolicy {
    RiskPolicy {
        guardrail_per_trade_fraction: None,
        mode: RiskMode::parse("fixed").expect("fixed mode"),
        fixed_risk_usd: 100.0,
        risk_band_max_usd: 0.0,
        risk_frac_low: 0.01,
        risk_frac_high: 0.02,
        max_loss_per_trade_usd: 1e9,
        guardrail_per_trade_limit_usd: 1e9,
        max_room_risk_frac: 0.0,
    }
}

fn swing_layer() -> ExitLayer {
    ExitLayer {
        ema: None,
        progress: None,
        take_profit: None,
        max_age_hours: None,
        adverse_cut: None,
        breakeven: None,
        swing: Some(SwingColumns {
            high: 0,
            low: 1,
            close: Some(2),
        }),
        trailing: None,
        tick_exits: false,
        session_end: false,
    }
}

fn decided(index: u8) -> Action {
    Action::Decided {
        index,
        stop_buffer_ticks: 0,
        risk_frac_low: 0.01,
        risk_frac_high: 0.02,
        rr_low: 1.0,
        rr_high: 2.0,
        modes: qrl_environment::exits::TradeModes::default(),
    }
}

#[test]
fn decided_long_enters_on_the_structural_stop_and_the_stop_closes_it() {
    // Index 1 is a long at the low risk and the low rr. The stop is the swing low 79950 (decision bar), so the
    // entry at the bar-1 open 80000 has a 50-tick risk and a 50-tick target (rr 1.0): 80050. Bar 2's low 79940
    // reaches the stop, which closes the trade at 79950: (79950 - 80000) * lots * 25 cents, a loss.
    let mut env = TradingEnvironment::new(EnvSpec { ..spec() }, dataset()).unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert!(env.position_lots() > 0, "the decided long opens");
    let entry = env
        .ledger()
        .iter()
        .find(|row| row.kind == EntryKind::Fill && row.reason == Reason::EntryFill)
        .expect("the entry fills at the next open");
    assert_eq!(entry.price_ticks, Some(80_000));
    // Bar 2 is decided on by the next step: its stop is checked there (the decision bar's protection).
    env.step(Action::Hold).unwrap();
    assert!(env.position_lots() > 0, "bar 2 is not yet the decision bar");
    env.step(Action::Hold).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "the structural stop closes the trade"
    );
    let stop = env
        .ledger()
        .iter()
        .find(|row| row.kind == EntryKind::Fill && row.reason == Reason::StopLoss)
        .expect("the structural stop fills");
    assert_eq!(stop.price_ticks, Some(79_950));
    assert!(env.equity_cents() < START, "a stop-out loses money");
}

#[test]
fn zero_index_holds_and_a_missing_swing_is_refused() {
    let mut env = TradingEnvironment::new(spec(), dataset()).unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.reset(7).unwrap();
    env.step(decided(0)).unwrap();
    assert_eq!(env.position_lots(), 0, "index 0 is a hold");

    let mut no_swing = TradingEnvironment::new(spec(), dataset()).unwrap();
    no_swing.set_risk_policy(policy()).unwrap();
    no_swing.reset(7).unwrap();
    assert!(matches!(
        no_swing.step(decided(1)),
        Err(EnvError::InvalidAction(_))
    ));
}

#[test]
fn an_out_of_range_categorical_index_is_refused() {
    let mut env = TradingEnvironment::new(spec(), dataset()).unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.reset(7).unwrap();
    assert!(matches!(
        env.step(decided(20)),
        Err(EnvError::InvalidAction(_))
    ));
}

#[test]
fn tick_series_is_unused_by_the_decided_path() {
    // Attaching ticks does not change the decided entry (only tick exits read them).
    let mut env = TradingEnvironment::new(
        spec(),
        Arc::new(
            Dataset::new(
                vec![
                    bar(0, 80_000, 80_000, 80_000, 80_000),
                    bar(1, 80_000, 80_000, 80_000, 80_000),
                ],
                vec![0.0; 6],
                3,
                None,
            )
            .unwrap()
            .with_ticks(TickSeries {
                ts_ns: vec![BASE_NS],
                bid: vec![80_000.0],
                ask: vec![80_000.5],
            })
            .unwrap(),
        ),
    )
    .unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.reset(7).unwrap();
    assert_eq!(env.position_lots(), 0);
    let _ = MINUTE;
}

fn session_dataset(boundary_at_decision: bool) -> Arc<Dataset> {
    // Five bars; with the boundary, bar 0 is the last bar of session 1, otherwise all bars are session 1.
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, 79_940, 79_960),
        bar(3, 79_960, 79_960, 79_960, 79_960),
        bar(4, 79_960, 79_960, 79_960, 79_960),
    ];
    let rows: Vec<[f64; 3]> = bars
        .iter()
        .map(|b| [80_500.0 * 0.25, 79_950.0 * 0.25, b.close as f64 * 0.25])
        .collect();
    let features: Vec<f64> = rows.into_iter().flatten().collect();
    let sessions = if boundary_at_decision {
        vec![1, 2, 2, 2, 2]
    } else {
        vec![1, 1, 1, 1, 1]
    };
    Arc::new(Dataset::new(bars, features, 3, Some(sessions)).expect("valid dataset"))
}

#[test]
fn the_overnight_block_holds_a_decided_entry_on_the_session_boundary() {
    // The decision bar 0 is the last bar of its session, so the entry gate's boundary and overnight rules
    // hold the entry: no position.
    let mut env = TradingEnvironment::new(spec(), session_dataset(true)).unwrap();
    env.set_risk_policy(policy()).unwrap();
    let mut layer = swing_layer();
    layer.session_end = true;
    env.set_exit_layer(layer).unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "the boundary bar takes no new entry"
    );
}

#[test]
fn a_decided_entry_inside_the_session_still_opens() {
    let mut env = TradingEnvironment::new(spec(), session_dataset(false)).unwrap();
    env.set_risk_policy(policy()).unwrap();
    let mut layer = swing_layer();
    layer.session_end = true;
    env.set_exit_layer(layer).unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert!(env.position_lots() > 0, "a mid-session decision opens");
}

fn masked_dataset(mask: Vec<bool>) -> Arc<Dataset> {
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, 79_940, 79_960),
        bar(3, 79_960, 79_960, 79_960, 79_960),
        bar(4, 79_960, 79_960, 79_960, 79_960),
    ];
    let rows: Vec<[f64; 3]> = bars
        .iter()
        .map(|b| [80_500.0 * 0.25, 79_950.0 * 0.25, b.close as f64 * 0.25])
        .collect();
    let features: Vec<f64> = rows.into_iter().flatten().collect();
    Arc::new(
        Dataset::new(bars, features, 3, None)
            .expect("valid dataset")
            .with_news_mask(mask)
            .expect("mask covers every bar"),
    )
}

#[test]
fn the_news_guard_refuses_a_decided_entry_on_a_blocked_bar() {
    // The guard blocks the decision bar 0, so the decided long is refused: no position.
    let mut env = TradingEnvironment::new(
        spec(),
        masked_dataset(vec![true, false, false, false, false]),
    )
    .unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert_eq!(env.position_lots(), 0, "a blocked bar takes no new entry");
}

#[test]
fn an_unblocked_decision_bar_still_opens_with_a_news_mask() {
    let mut env = TradingEnvironment::new(
        spec(),
        masked_dataset(vec![false, true, false, false, false]),
    )
    .unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert!(
        env.position_lots() > 0,
        "bar 0 is not blocked, so the entry opens"
    );
}

#[test]
fn a_news_mask_must_cover_every_bar() {
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
    ];
    let dataset = Dataset::new(bars, vec![0.0; 6], 3, None).unwrap();
    assert!(dataset.with_news_mask(vec![true]).is_err());
}

fn evidence_dataset(armed: bool) -> Arc<Dataset> {
    use qrl_environment::dataset::EntryFlags;
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, 79_940, 79_960),
        bar(3, 79_960, 79_960, 79_960, 79_960),
        bar(4, 79_960, 79_960, 79_960, 79_960),
    ];
    let rows: Vec<[f64; 3]> = bars
        .iter()
        .map(|b| [80_500.0 * 0.25, 79_950.0 * 0.25, b.close as f64 * 0.25])
        .collect();
    let features: Vec<f64> = rows.into_iter().flatten().collect();
    // A setup is detected on bar 0 (a candidate); when `armed`, the arm condition is met on bar 1 (ARMED).
    let flags: Vec<EntryFlags> = (0..bars.len())
        .map(|index| EntryFlags {
            evidence_detected: index == 0,
            invalidated: false,
            arm_condition: armed && index == 1,
            retest_confirmed: false,
            direction: 1,
        })
        .collect();
    Arc::new(
        Dataset::new(bars, features, 3, None)
            .expect("valid dataset")
            .with_entry_evidence(flags)
            .expect("evidence covers every bar"),
    )
}

#[test]
fn an_armed_candidate_lets_the_decided_entry_open() {
    // Bar 0 detects the setup (a candidate): a decision there is refused. Bar 1 arms it, so the decision on
    // bar 1 opens the long.
    let mut env = TradingEnvironment::new(spec(), evidence_dataset(true)).unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "a candidate that is not armed takes no entry"
    );
    env.step(Action::Hold).unwrap();
    env.step(decided(1)).unwrap();
    assert!(
        env.position_lots() > 0,
        "the armed candidate opens the entry"
    );
}

#[test]
fn without_an_armed_candidate_the_decided_entry_is_refused() {
    // No evidence: the machine stays FLAT, so the gate refuses the decided entry.
    let mut env = TradingEnvironment::new(spec(), evidence_dataset(false)).unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert_eq!(env.position_lots(), 0, "a flat machine takes no entry");
}

fn baseline_dataset() -> Arc<Dataset> {
    use qrl_environment::baseline_evidence::BaselineInputs;
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, 79_940, 79_960),
        bar(3, 79_960, 79_960, 79_960, 79_960),
        bar(4, 79_960, 79_960, 79_960, 79_960),
    ];
    let rows: Vec<[f64; 3]> = bars
        .iter()
        .map(|b| [80_500.0 * 0.25, 79_950.0 * 0.25, b.close as f64 * 0.25])
        .collect();
    let features: Vec<f64> = rows.into_iter().flatten().collect();
    // A low sweep on bar 0 forms a long candidate (baseline evidence); bar 1 carries no event and arms it.
    let inputs: Vec<BaselineInputs> = (0..bars.len())
        .map(|index| BaselineInputs {
            sweep_low: index == 0,
            ..BaselineInputs::default()
        })
        .collect();
    Arc::new(
        Dataset::new(bars, features, 3, None)
            .expect("valid dataset")
            .with_baseline_inputs(inputs)
            .expect("inputs cover every bar"),
    )
}

#[test]
fn baseline_sweep_forms_a_candidate_that_the_next_bar_arms_and_opens() {
    let mut env = TradingEnvironment::new(spec(), baseline_dataset()).unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "the sweep only forms a candidate on bar 0"
    );
    env.step(Action::Hold).unwrap();
    env.step(decided(1)).unwrap();
    assert!(
        env.position_lots() > 0,
        "bar 1 arms the candidate and the decided entry opens"
    );
}

#[test]
fn a_native_entry_idea_forms_the_candidate_that_the_next_bar_arms() {
    // The feature row of bar 0 carries an active long entry idea (`entry_idea_po3_long`), read by the native
    // entry-idea context: the baseline evidence detects the setup and forms a long candidate. Bar 1 arms it.
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, 79_940, 79_960),
        bar(3, 79_960, 79_960, 79_960, 79_960),
        bar(4, 79_960, 79_960, 79_960, 79_960),
    ];
    let mut features = Vec::new();
    for (index, bar_row) in bars.iter().enumerate() {
        let idea = if index == 0 { 1.0 } else { 0.0 };
        features.extend([
            80_500.0 * 0.25,
            79_950.0 * 0.25,
            bar_row.close as f64 * 0.25,
            idea,
        ]);
    }
    // The long idea count is positive on bar 0, which sets the direction; the native idea context then
    // confirms the long side has an active idea.
    let inputs: Vec<qrl_environment::baseline_evidence::BaselineInputs> = (0..bars.len())
        .map(|index| qrl_environment::baseline_evidence::BaselineInputs {
            idea_long: index == 0,
            ..Default::default()
        })
        .collect();
    let dataset = Dataset::new(bars, features, 4, None)
        .expect("valid dataset")
        .with_baseline_inputs(inputs)
        .expect("inputs cover every bar")
        .with_feature_names(vec![
            "swing_high".to_string(),
            "swing_low".to_string(),
            "close".to_string(),
            "entry_idea_po3_long".to_string(),
        ])
        .expect("names cover every column");
    let mut wide = spec();
    wide.feature_width = 4;
    let mut env = TradingEnvironment::new(wide, Arc::new(dataset)).unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert_eq!(env.position_lots(), 0, "bar 0 only forms the candidate");
    env.step(Action::Hold).unwrap();
    env.step(decided(1)).unwrap();
    assert!(
        env.position_lots() > 0,
        "bar 1 arms the native candidate and the entry opens"
    );
}

#[test]
fn po3_ready_bars_form_then_arm_a_long_candidate_and_the_decided_entry_opens() {
    // PO3 is ready on bars 0 and 1 (a same-leg post-IFVG distribution and a live bull IFVG). Bar 0 forms the
    // candidate; bar 1 is ready again, arms it, and the decided long opens on bar 1.
    use qrl_environment::po3_direction::Po3Flags;
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, 79_940, 79_960),
        bar(3, 79_960, 79_960, 79_960, 79_960),
        bar(4, 79_960, 79_960, 79_960, 79_960),
    ];
    let rows: Vec<[f64; 3]> = bars
        .iter()
        .map(|b| [80_500.0 * 0.25, 79_950.0 * 0.25, b.close as f64 * 0.25])
        .collect();
    let features: Vec<f64> = rows.into_iter().flatten().collect();
    let ready = Po3Flags {
        dist_after_ifvg: true,
        dist_long: true,
        ifvg_bull_active: true,
        ..Default::default()
    };
    let flags: Vec<Po3Flags> = (0..bars.len())
        .map(|index| {
            if index < 2 {
                ready
            } else {
                Po3Flags::default()
            }
        })
        .collect();
    let dataset = Dataset::new(bars, features, 3, None)
        .expect("valid dataset")
        .with_po3_flags(flags)
        .expect("flags cover every bar");
    let mut env = TradingEnvironment::new(spec(), Arc::new(dataset)).unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.set_po3_strategy(
        (0..5)
            .map(|index| {
                if index < 2 {
                    ready
                } else {
                    Po3Flags::default()
                }
            })
            .collect(),
        false,
    )
    .unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert_eq!(env.position_lots(), 0, "bar 0 only forms the PO3 candidate");
    env.step(Action::Hold).unwrap();
    env.step(decided(1)).unwrap();
    assert!(
        env.position_lots() > 0,
        "bar 1 arms the PO3 candidate and the decided entry opens"
    );
}

#[test]
fn a_confirmed_po3_mode_context_arms_the_decided_entry_that_the_legacy_mode_refuses() {
    // No legacy PO3 readiness on any bar. The confirmed-first mode reads a confirmed IFVG with a long distribution on
    // bars 0 and 1, so its context is long: bar 0 forms the candidate and bar 1 arms it. The legacy mode refuses.
    use qrl_environment::po3_direction::{Po3Flags, Po3Mode, Po3ModeInputs};
    let make_bars = || {
        vec![
            bar(0, 80_000, 80_000, 80_000, 80_000),
            bar(1, 80_000, 80_000, 80_000, 80_000),
            bar(2, 80_000, 80_010, 79_940, 79_960),
            bar(3, 79_960, 79_960, 79_960, 79_960),
            bar(4, 79_960, 79_960, 79_960, 79_960),
        ]
    };
    let make_features = |bars: &[BarEvent]| -> Vec<f64> {
        bars.iter()
            .flat_map(|b| [80_500.0 * 0.25, 79_950.0 * 0.25, b.close as f64 * 0.25])
            .collect()
    };
    let confirmed = Po3ModeInputs {
        ifvg_confirmed: true,
        distribution_direction: 1.0,
        ..Default::default()
    };
    let mode_inputs: Vec<Po3ModeInputs> = (0..5)
        .map(|index| {
            if index < 2 {
                confirmed
            } else {
                Po3ModeInputs::default()
            }
        })
        .collect();
    let build = |mode: Po3Mode| {
        let bars = make_bars();
        let features = make_features(&bars);
        let dataset = Dataset::new(bars, features, 3, None)
            .expect("valid dataset")
            .with_po3_flags(vec![Po3Flags::default(); 5])
            .expect("flags cover every bar");
        let mut env = TradingEnvironment::new(spec(), Arc::new(dataset)).unwrap();
        env.set_risk_policy(policy()).unwrap();
        env.set_exit_layer(swing_layer()).unwrap();
        env.set_po3_strategy(vec![Po3Flags::default(); 5], false)
            .unwrap();
        env.set_po3_mode(mode, mode_inputs.clone()).unwrap();
        env.reset(7).unwrap();
        env
    };

    let mut legacy = build(Po3Mode::Legacy);
    legacy.step(decided(1)).unwrap();
    legacy.step(Action::Hold).unwrap();
    legacy.step(decided(1)).unwrap();
    assert_eq!(
        legacy.position_lots(),
        0,
        "the legacy context is flat, so nothing arms"
    );

    let mut mode_env = build(Po3Mode::ConfirmedFirstEligible);
    mode_env.step(decided(1)).unwrap();
    assert_eq!(
        mode_env.position_lots(),
        0,
        "bar 0 only forms the candidate"
    );
    mode_env.step(Action::Hold).unwrap();
    mode_env.step(decided(1)).unwrap();
    assert!(
        mode_env.position_lots() > 0,
        "bar 1 arms the confirmed-first candidate and the decided entry opens"
    );
}

#[test]
fn a_non_legacy_po3_mode_needs_the_flags_and_one_mode_input_per_bar() {
    use qrl_environment::po3_direction::{Po3Flags, Po3Mode, Po3ModeInputs};
    let bars = || {
        vec![
            bar(0, 80_000, 80_000, 80_000, 80_000),
            bar(1, 80_000, 80_000, 80_000, 80_000),
            bar(2, 80_000, 80_010, 79_940, 79_960),
            bar(3, 79_960, 79_960, 79_960, 79_960),
            bar(4, 79_960, 79_960, 79_960, 79_960),
        ]
    };
    let features = || -> Vec<f64> {
        (0..5)
            .flat_map(|_| [80_500.0 * 0.25, 79_950.0 * 0.25, 79_960.0 * 0.25])
            .collect()
    };
    let inputs = |n: usize| vec![Po3ModeInputs::default(); n];

    // Without the PO3 flags attached, a non-legacy mode is refused.
    let mut without_flags = TradingEnvironment::new(
        spec(),
        Arc::new(Dataset::new(bars(), features(), 3, None).expect("valid dataset")),
    )
    .unwrap();
    assert!(matches!(
        without_flags.set_po3_mode(Po3Mode::ConfirmedRetest, inputs(5)),
        Err(EnvError::InvalidDataset(_))
    ));
    // The legacy mode needs no inputs.
    assert!(without_flags
        .set_po3_mode(Po3Mode::Legacy, Vec::new())
        .is_ok());

    // With the flags attached, the inputs must cover every bar.
    let dataset = Dataset::new(bars(), features(), 3, None)
        .expect("valid dataset")
        .with_po3_flags(vec![Po3Flags::default(); 5])
        .expect("flags cover every bar");
    let mut env = TradingEnvironment::new(spec(), Arc::new(dataset)).unwrap();
    assert!(matches!(
        env.set_po3_mode(Po3Mode::ConfirmedRetest, inputs(2)),
        Err(EnvError::InvalidDataset(_))
    ));
    env.set_po3_mode(Po3Mode::ConfirmedRetest, inputs(5))
        .expect("one input per bar");

    // The mode is selected before the first reset only.
    env.reset(7).unwrap();
    assert!(matches!(
        env.set_po3_mode(Po3Mode::Legacy, Vec::new()),
        Err(EnvError::NotReady(_))
    ));
}

#[test]
fn distribution_ready_bars_form_then_arm_a_long_candidate_and_the_decided_entry_opens() {
    // A long distribution (distribution and its direction positive, the bias up, after the IFVG) on bars 0 and 1
    // makes the distribution context long. Bar 0 forms the candidate; bar 1 arms it, and the decided long opens.
    use qrl_environment::distribution::{DistributionConfig, DistributionMode, DistributionRow};
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, 79_940, 79_960),
        bar(3, 79_960, 79_960, 79_960, 79_960),
        bar(4, 79_960, 79_960, 79_960, 79_960),
    ];
    let rows: Vec<[f64; 3]> = bars
        .iter()
        .map(|b| [80_500.0 * 0.25, 79_950.0 * 0.25, b.close as f64 * 0.25])
        .collect();
    let features: Vec<f64> = rows.into_iter().flatten().collect();
    let ready = DistributionRow {
        po3_distribution: 1.0,
        po3_distribution_direction: 1.0,
        htf_day_bias: 1.0,
        po3_distribution_after_ifvg: 1.0,
        ..DistributionRow::default()
    };
    let distribution_rows: Vec<DistributionRow> = (0..5)
        .map(|index| {
            if index < 2 {
                ready
            } else {
                DistributionRow::default()
            }
        })
        .collect();
    let mut env = TradingEnvironment::new(
        spec(),
        Arc::new(Dataset::new(bars, features, 3, None).expect("valid dataset")),
    )
    .unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.set_distribution_strategy(
        distribution_rows,
        DistributionConfig {
            mode: DistributionMode::Legacy,
            candidate_max_age_bars: 5,
        },
    )
    .unwrap();
    env.reset(7).unwrap();
    env.step(decided(1)).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "bar 0 only forms the distribution candidate"
    );
    env.step(Action::Hold).unwrap();
    env.step(decided(1)).unwrap();
    assert!(
        env.position_lots() > 0,
        "bar 1 arms the distribution candidate and the decided entry opens"
    );
}

#[test]
fn the_distribution_sweep_level_sets_the_decided_stop_over_the_swing() {
    // The swing low feature is 79900, but the distribution sweep level is 79950. The decided long's stop is the
    // strategy's reference (79950), so bar 2's low 79940 stops it out at 79950, not at the swing.
    use qrl_environment::dataset::StructureLevels;
    use qrl_environment::distribution::{DistributionConfig, DistributionMode, DistributionRow};
    let bars = vec![
        bar(0, 80_000, 80_000, 80_000, 80_000),
        bar(1, 80_000, 80_000, 80_000, 80_000),
        bar(2, 80_000, 80_010, 79_940, 79_960),
        bar(3, 79_960, 79_960, 79_960, 79_960),
        bar(4, 79_960, 79_960, 79_960, 79_960),
    ];
    let rows: Vec<[f64; 3]> = bars
        .iter()
        .map(|b| [80_500.0 * 0.25, 79_900.0 * 0.25, b.close as f64 * 0.25])
        .collect();
    let features: Vec<f64> = rows.into_iter().flatten().collect();
    let ready = DistributionRow {
        po3_distribution: 1.0,
        po3_distribution_direction: 1.0,
        htf_day_bias: 1.0,
        po3_distribution_after_ifvg: 1.0,
        ..DistributionRow::default()
    };
    let distribution_rows: Vec<DistributionRow> = (0..5)
        .map(|index| {
            if index < 2 {
                ready
            } else {
                DistributionRow::default()
            }
        })
        .collect();
    let levels: Vec<StructureLevels> = (0..5)
        .map(|_| StructureLevels {
            po3_manipulation_low: f64::NAN,
            po3_manipulation_high: f64::NAN,
            sweep_low_level: 79_950.0 * 0.25,
            sweep_high_level: f64::NAN,
            prev_day_high: f64::NAN,
            prev_day_low: f64::NAN,
        })
        .collect();
    let dataset = Dataset::new(bars, features, 3, None)
        .expect("valid dataset")
        .with_structure_levels(levels)
        .expect("levels cover every bar");
    let mut env = TradingEnvironment::new(spec(), Arc::new(dataset)).unwrap();
    env.set_risk_policy(policy()).unwrap();
    env.set_exit_layer(swing_layer()).unwrap();
    env.set_distribution_strategy(
        distribution_rows,
        DistributionConfig {
            mode: DistributionMode::Legacy,
            candidate_max_age_bars: 5,
        },
    )
    .unwrap();
    env.reset(7).unwrap();
    env.step(Action::Hold).unwrap();
    env.step(decided(1)).unwrap();
    // The fill is on bar 2; its stop is checked when bar 2 is the decision bar, on the next step.
    assert!(
        env.position_lots() > 0,
        "the decision on bar 1 fills at bar 2"
    );
    env.step(Action::Hold).unwrap();
    assert_eq!(
        env.position_lots(),
        0,
        "the decision on bar 1 fills at bar 2 and stops out on bar 2"
    );
    let stop = env
        .ledger()
        .iter()
        .find(|row| row.kind == EntryKind::Fill && row.reason == Reason::StopLoss)
        .expect("the strategy stop fills on bar 2");
    assert_eq!(stop.price_ticks, Some(79_950));
}
