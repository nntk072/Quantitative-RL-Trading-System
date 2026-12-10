//! Tick series on the environment's tick grid (NATIVE-ENVIRONMENT, D-51). Integer-tick fills cannot represent an
//! off-grid quote, so the environment refuses it at attach time instead of rounding it at the fill.

use std::sync::Arc;

use qrl_environment::dataset::TickSeries;
use qrl_environment::{Dataset, EnvError, EnvSpec, RewardSpec, TradingEnvironment};
use qrl_execution::config::LotRule;
use qrl_execution::{BarEvent, EventKey, ExecutionConfig, ExecutionMode, TerminalPolicy};

const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;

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
            starting_cash_cents: 1000000000,
        },
        obs_window: 2,
        feature_width: 3,
        feature_validity_channels: false,
        breach: None,
        tick_size_price: 0.25,
        reward: RewardSpec::EquityLogGrowth { scale: 100.0 },
    }
}

fn environment_with(bid: Vec<f64>, ask: Vec<f64>) -> Result<TradingEnvironment, EnvError> {
    let bars: Vec<BarEvent> = (0..2)
        .map(|i| {
            let time_ns = BASE_NS + i as i64 * MINUTE;
            BarEvent {
                key: EventKey { time_ns, seq: 0 },
                close_time_ns: time_ns + MINUTE,
                open: 80_000,
                high: 80_000,
                low: 80_000,
                close: 80_000,
                spread_ticks: Some(0),
            }
        })
        .collect();
    let dataset = Dataset::new(bars, vec![1.0; 6], 3, None).expect("valid dataset");
    let mut env = TradingEnvironment::new(spec(), Arc::new(dataset)).expect("valid environment");
    let ticks = TickSeries {
        ts_ns: vec![BASE_NS, BASE_NS + 1],
        bid,
        ask,
    };
    env.set_tick_series(ticks)?;
    Ok(env)
}

#[test]
fn on_grid_quotes_attach() {
    assert!(environment_with(vec![20_000.0, 20_000.25], vec![20_000.5, 20_001.0]).is_ok());
}

#[test]
fn an_off_grid_quote_is_refused_instead_of_rounded() {
    // 20_000.1 is 0.4 of a tick away from the grid: the integer kernel would round it silently.
    let refused = environment_with(vec![20_000.1, 20_000.25], vec![20_000.5, 20_001.0]);
    assert!(matches!(refused, Err(EnvError::InvalidDataset(_))));
}
