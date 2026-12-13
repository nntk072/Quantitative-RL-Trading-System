//! One bar of a long position's lifecycle (D-8.2): the single place where the per-bar order of the
//! environment is written down. The order is the one the whole-trade fixtures pin:
//!
//! 0. mark the open position at the bar quote;
//! 1. the stop on the bar path against the current stop (the whole position closes);
//! 2. the target slots in order, each partial leg through `target_close_size` (a partial leg marks
//!    the remainder at its own quote, inside the close);
//! 3. the close-quote guards (max age, stale progress, adverse cut) decide on this bar; a close they
//!    request fills at the next bar's open quote and is booked on this bar, as production does (D-66);
//! 4. the default stop-mode state machine, then the confirmed-swing stop trail in the trailing mode;
//! 5. the take-profit breakeven pull (once, for any non-fixed take-profit mode);
//! 6. the trailing take-profit and the reorder;
//! 7. the target field follows the first remaining slot;
//! 8. the forced session-end close, when the environment books it.

use crate::bar_exit::{
    bar_stop_fill_quote, protective_level_fill_quote, raw_spread_to_price, ProtectiveCost,
};
use crate::position_guards::{
    apply_position_guards, GuardBar, GuardConfig, GuardOutcome, GuardState,
};
use crate::sl_mode::{advance, default_sl_mode_long, SlMode};
use crate::stop_management::{confirmed_swing_trailing_stop_price, tp_breakeven_target};
use crate::target_close::target_close_size;
use crate::tick_exit::adverse_tick_fill_quote;
use crate::tp_trailing::{reorder_remaining_targets, tp_trailing_update};
use crate::{Account, Broker, BrokerError, Position, Quote};

/// The static configuration of a trade.
#[derive(Debug, Clone, PartialEq)]
pub struct TradeConfig {
    pub cost: ProtectiveCost,
    pub broker: Broker,
    pub guard: GuardConfig,
    pub point_size: f64,
    pub tick_fill_slippage_points: f64,
    pub sl_buffer_points: f64,
    pub tp_alpha: f64,
    pub entry_sl_ref_price: Option<f64>,
    pub entry_last_swing_high: Option<f64>,
    pub entry_last_swing_low: Option<f64>,
    pub entry_ns: Option<i64>,
    pub entry_atr: f64,
    pub planned_risk_usd: f64,
    pub sl_initial: f64,
    pub tp_initial_size: f64,
    pub initial_size: f64,
    pub tp_lot_fractions: Vec<f64>,
    pub ema_runner_fraction: f64,
    /// The environment's `allow_agent_tp_mode`: gates the take-profit pull and the trailing target.
    pub allow_tp_mode: bool,
    /// The take-profit mode is `trailing` (the target trails on confirmed swing highs).
    pub tp_mode_trailing: bool,
}

/// The mutable state of a trade between bars.
#[derive(Debug, Clone, PartialEq)]
pub struct TradeState {
    pub account: Account,
    pub position: Position,
    pub stop: f64,
    pub mode: SlMode,
    pub slots: [Option<f64>; 3],
    pub hit_mask: u8,
    pub tp_price: Option<f64>,
    pub tp_pull_done: bool,
    pub guard: GuardState,
    pub entry_price: f64,
}

/// The next bar's open and raw spread. A close the bar's guards request fills at its open quote (D-66); this is
/// a fill input, not a decision input: the decision is made on the bar itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NextBar {
    pub open: f64,
    pub raw_spread: Option<f64>,
}

/// The market inputs of one bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarInputs {
    pub time_ns: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub raw_spread: Option<f64>,
    pub bid: f64,
    pub ask: f64,
    pub swing_high: Option<f64>,
    pub swing_low: Option<f64>,
    /// Whether the environment books the forced session-end close on this bar.
    pub session_end: bool,
    /// The next bar, `None` on the last bar of the tape.
    pub next_bar: Option<NextBar>,
}

/// One close the bar booked: its kind, reason, fill and P&L.
#[derive(Debug, Clone, PartialEq)]
pub struct Close {
    pub kind: &'static str,
    pub reason: &'static str,
    pub price: f64,
    pub pnl: f64,
}

/// Everything the bar did, in order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BarOutcome {
    pub closes: Vec<Close>,
    pub stop_moves: Vec<f64>,
    pub target_moves: Vec<(usize, f64, &'static str)>,
    /// A guard requested a close on the last bar of the tape, where there is no next open to fill at. The
    /// position stays open and the caller's terminal policy closes it.
    pub unpriced_guard: Option<&'static str>,
}

fn mode_name(mode: SlMode) -> &'static str {
    match mode {
        SlMode::Fixed => "fixed",
        SlMode::Breakeven => "breakeven",
        SlMode::Trailing => "trailing",
    }
}

/// The mode name, exposed for the replays.
pub fn sl_mode_name(mode: SlMode) -> &'static str {
    mode_name(mode)
}

/// Runs one bar. Returns the outcome; the state is updated in place. A closed trade has zero size.
pub fn step_bar(
    config: &TradeConfig,
    state: &mut TradeState,
    bar: &BarInputs,
) -> Result<BarOutcome, BrokerError> {
    let mut outcome = BarOutcome::default();
    let broker = config.broker;
    let cost = config.cost;
    // 0. The mark at the bar quote.
    if state.position.size > 0.0 {
        broker.mark_to_market(
            &mut state.account,
            &mut state.position,
            Quote {
                bid: bar.bid,
                ask: bar.ask,
            },
        )?;
    }
    // 1. The stop on the bar path.
    if bar.low <= state.stop {
        let quote = bar_stop_fill_quote(1, state.stop, bar.open, bar.raw_spread, &cost)?;
        let (pnl, price) =
            broker.close_position(&mut state.account, &mut state.position, quote, None)?;
        outcome.closes.push(Close {
            kind: "stop_close",
            reason: "structure_sl",
            price,
            pnl,
        });
        return Ok(outcome);
    }
    // 2. The target slots in order.
    for slot in 1..=3usize {
        if state.position.size <= 0.0 {
            break;
        }
        let bit = 1u8 << (slot - 1);
        let Some(price) = state.slots[slot - 1] else {
            continue;
        };
        if state.hit_mask & bit != 0 || bar.high < price {
            continue;
        }
        let is_final = (slot + 1..=3).all(|later| state.slots[later - 1].is_none());
        let close_size = target_close_size(
            state.position.size,
            config.initial_size,
            Some(config.tp_initial_size),
            &config.tp_lot_fractions,
            state.hit_mask,
            state.slots,
            config.ema_runner_fraction,
            slot,
            is_final,
        );
        if close_size <= 0.0 {
            state.hit_mask |= bit;
            state.slots[slot - 1] = None;
            continue;
        }
        let quote = protective_level_fill_quote(1, price, &cost)?;
        let (pnl, fill) = broker.close_position(
            &mut state.account,
            &mut state.position,
            quote,
            Some(close_size),
        )?;
        let kind = if state.position.size <= 0.0 {
            "tp_close"
        } else {
            "tp_partial_close"
        };
        outcome.closes.push(Close {
            kind,
            reason: slot_reason(slot),
            price: fill,
            pnl,
        });
        state.hit_mask |= bit;
        state.slots[slot - 1] = None;
    }
    if state.position.size <= 0.0 {
        return Ok(outcome);
    }
    // 3. The close-quote guards.
    let guard_bar = GuardBar {
        time_ns: bar.time_ns,
        high: bar.high,
        low: bar.low,
        bid: bar.bid,
        ask: bar.ask,
    };
    // The guard decides on this bar. Its own fill is discarded: the close is booked at the next bar's open quote.
    let before = (state.account, state.position);
    let guard = apply_position_guards(
        &broker,
        &mut state.account,
        &mut state.position,
        config.entry_ns,
        config.entry_atr,
        config.planned_risk_usd,
        &mut state.guard,
        guard_bar,
        false,
        config.tick_fill_slippage_points,
        &config.guard,
    )?;
    if let GuardOutcome::Closed { reason, .. } = guard {
        (state.account, state.position) = before;
        let Some(next) = bar.next_bar else {
            outcome.unpriced_guard = Some(reason);
            return Ok(outcome);
        };
        let quote = adverse_tick_fill_quote(
            open_quote(next.open, next.raw_spread, &cost),
            1,
            config.tick_fill_slippage_points,
        )?;
        let (pnl, price) =
            broker.close_position(&mut state.account, &mut state.position, quote, None)?;
        outcome.closes.push(Close {
            kind: guard_kind(reason),
            reason,
            price,
            pnl,
        });
        return Ok(outcome);
    }
    // 4. The default stop-mode state machine, then the stop trail in the trailing mode.
    let default = default_sl_mode_long(
        state.entry_price,
        config.entry_sl_ref_price,
        state.guard.mae,
        state.tp_price,
        bar.swing_high,
        config.entry_last_swing_high,
        bar.swing_low,
        config.entry_last_swing_low,
    );
    state.mode = advance(state.mode, default);
    if state.mode == SlMode::Trailing {
        if let Some(swing) = bar.swing_low {
            if let Some(new_stop) = confirmed_swing_trailing_stop_price(
                1,
                swing,
                None,
                Some(state.stop),
                config.sl_buffer_points,
            )? {
                state.stop = new_stop;
                outcome.stop_moves.push(new_stop);
            }
        }
    }
    // 5. The take-profit breakeven pull: once, on the nearest unhit target.
    if config.allow_tp_mode && !state.tp_pull_done {
        if let Some(slot) = (1..=3usize)
            .find(|s| state.hit_mask & (1u8 << (s - 1)) == 0 && state.slots[s - 1].is_some())
        {
            state.tp_pull_done = true;
            let current = state.slots[slot - 1].unwrap_or(f64::NAN);
            if let Some(candidate) =
                tp_breakeven_target(1, state.entry_price, config.sl_initial, config.tp_alpha)?
            {
                let tightens = candidate < current;
                let still_ahead = candidate > bar.close;
                if tightens && still_ahead {
                    state.slots[slot - 1] = Some(candidate);
                    outcome.target_moves.push((
                        slot,
                        candidate,
                        "favorable_excursion_reached_alpha_initial_r",
                    ));
                }
            }
        }
    }
    // 6. The trailing take-profit and the reorder.
    if let Some(swing) = bar.swing_high {
        if let Some((slot, price)) =
            tp_trailing_update(&mut state.slots, state.hit_mask, swing, config.point_size)
        {
            outcome
                .target_moves
                .push((slot, price, "new_confirmed_favorable_swing"));
        }
    }
    reorder_remaining_targets(
        &mut state.slots,
        state.hit_mask,
        state.entry_price,
        config.point_size,
    );
    // 7. The target field follows the first remaining slot.
    state.tp_price = state.slots.iter().flatten().next().copied();
    // 8. The forced session-end close at the bar quote, with the tick slippage.
    if bar.session_end {
        let adjusted = adverse_tick_fill_quote(
            Quote {
                bid: bar.bid,
                ask: bar.ask,
            },
            1,
            config.tick_fill_slippage_points,
        )?;
        let (pnl, price) =
            broker.close_position(&mut state.account, &mut state.position, adjusted, None)?;
        outcome.closes.push(Close {
            kind: "eod_close",
            reason: "session_end",
            price,
            pnl,
        });
    }
    Ok(outcome)
}

/// A bar's open quote: bid at the open, ask one spread above (the bar model's convention).
fn open_quote(open: f64, raw_spread: Option<f64>, cost: &ProtectiveCost) -> Quote {
    let spread = raw_spread_to_price(raw_spread, cost.point_size).unwrap_or(cost.spread_points);
    Quote {
        bid: open,
        ask: open + spread,
    }
}

fn slot_reason(slot: usize) -> &'static str {
    match slot {
        1 => "structure_tp1",
        2 => "structure_tp2",
        _ => "structure_tp3",
    }
}

/// Every guard close is booked by the environment as `eod_close`.
fn guard_kind(_reason: &str) -> &'static str {
    "eod_close"
}
