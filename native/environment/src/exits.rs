//! Exit layer (NATIVE-ENVIRONMENT, D-12): guards that close the open position on the bar that breaches
//! them, through the engine's close at the last quote (D-13), the breakeven stop (D-20), and the default
//! stop-mode state machine that decides when breakeven applies (D-21).
//!
//! The guards follow `_apply_position_guards` and `_default_sl_mode` in `simulation/environment`, in
//! Python's order: the max-age close, the favorable and adverse excursions, the stop-mode state machine,
//! the breakeven stop, then the adverse-excursion cut. The layer is opt-in per environment and is not
//! part of the snapshot. Its per-trade state (`TradeState`) is cleared when the account goes flat and on
//! reset, so a restore taken inside a trade starts that trade's history over.
//!
//! Inputs the native kernel does not derive itself: the swing features are read from the caller's
//! feature columns (`SwingColumns`), and the entry's stop reference level is set by the caller before the
//! entry (`TradingEnvironment::set_entry_reference`), because Python takes it from the strategy.
//!
//! The trailing swing stop (D-22) moves the stop to the confirmed swing low (high) less a buffer, only when
//! that tightens the stop and keeps it beyond the feature close. Feature prices are converted to ticks with
//! the spec's tick size, and the stop is rounded to the nearest tick (the engine's stops are whole ticks).
//!
//! Take-profit modes (`allow_agent_tp_mode`, D-69): the breakeven pull of the nearest target and the trailing
//! target to the confirmed swing, under the same default machine and agent lock as the stop modes.
//!
//! Not ported: the EMA exit (Phase C) and overnight replay (Phase E).

use qrl_domain::MONEY_UNITS_PER_USD;
use qrl_execution::{BarEvent, EntryKind, ExecError, ExecutionEngine, Reason};

use crate::EnvError;

const NS_PER_HOUR: f64 = 3_600_000_000_000.0;

/// Guards of the exit layer. Each is off when its field is `None`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExitLayer {
    /// A position older than this many hours, measured from its fill, is closed on the bar that
    /// breaches it.
    pub max_age_hours: Option<f64>,
    /// The intraday adverse-excursion cut of `_apply_position_guards` (`eod_max_loss`).
    pub adverse_cut: Option<AdverseCut>,
    /// The breakeven stop of `_apply_breakeven`.
    pub breakeven: Option<Breakeven>,
    /// The feature columns that hold `last_swing_high` and `last_swing_low` (and optionally `close`).
    /// Without them the state machine cannot leave `fixed`, so breakeven and trailing stay off.
    pub swing: Option<SwingColumns>,
    /// The confirmed-swing trailing stop of `_apply_trailing_stop`.
    pub trailing: Option<Trailing>,
    /// The take-profit machine of `_apply_tp_breakeven` and `_apply_tp_trailing` (`allow_agent_tp_mode`). Off
    /// when `None`; an explicit take-profit mode is then refused, as Python has no take-profit dimension.
    pub take_profit: Option<TakeProfitRule>,
    /// The EMA-21 exit of `_maybe_ema_exit` (`allow_ema_exit`). Off when `None`; a trade that asks for it is then
    /// refused.
    pub ema: Option<EmaRule>,
    /// The stale-progress guard of `_apply_position_guards` (`eod_risk.progress_threshold_atr`, `stale_bars`). Off
    /// when `None`: the counter does not run and no stale close is taken.
    pub progress: Option<ProgressRule>,
    /// Resolve the stop and target on the quote ticks instead of the bar path (`tick_execution_required`).
    /// Needs the dataset's tick series.
    pub tick_exits: bool,
    /// Close an open position at the last bar of each session (`block_overnight`). Needs session ids.
    pub session_end: bool,
}

/// The protective exit found on the tick series inside a bar: the index of the quote that fills it, the
/// exit kind, and the fill time (`resolve_tick_exit` with zero latency).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickExit {
    pub quote_index: usize,
    pub reason: Reason,
    pub time_ns: i64,
}

/// Whether a quote reaches a level in a direction, with the one-ULP tolerance of
/// `tick_price_reaches_level`: `1` reaches upward (price >= level), `-1` downward (price <= level).
fn reaches_level(price: f64, level: f64, direction: i8) -> bool {
    match direction {
        1 => price >= level.next_down(),
        _ => price <= level.next_up(),
    }
}

/// The first tick inside the bar whose side quote reaches the stop or the target, as `resolve_tick_exit`
/// does: a long's stop reads the bid, a short's the ask; the stop is preferred when one tick reaches both.
/// The fill is the first quote at or after the trigger tick.
pub fn resolve_tick_exit(
    ticks: &crate::dataset::TickSeries,
    bar: &BarEvent,
    direction: i8,
    stop_ticks: Option<i64>,
    target_ticks: Option<i64>,
) -> Option<TickExit> {
    let start = ticks.ts_ns.partition_point(|&ts| ts < bar.key.time_ns);
    let end = ticks.ts_ns.partition_point(|&ts| ts < bar.close_time_ns);
    let side = if direction > 0 {
        &ticks.bid
    } else {
        &ticks.ask
    };
    for index in start..end {
        let price = side[index];
        let stop_hit = stop_ticks.is_some_and(|stop| reaches_level(price, stop as f64, -direction));
        let target_hit =
            target_ticks.is_some_and(|target| reaches_level(price, target as f64, direction));
        if !stop_hit && !target_hit {
            continue;
        }
        let reason = if stop_hit {
            Reason::StopLoss
        } else {
            Reason::TakeProfit
        };
        let trigger_ts = ticks.ts_ns[index];
        let quote_index = ticks.ts_ns.partition_point(|&ts| ts < trigger_ts);
        return Some(TickExit {
            quote_index,
            reason,
            time_ns: ticks.ts_ns[quote_index],
        });
    }
    None
}

/// The tick a bar's range-only touch fills at (`nearest_exit_tick_quote` in `market_data/loading/ticks.py`): the
/// window's tick whose exit-side quote (bid for a long, ask for a short) is nearest the level, the earlier tick on a
/// tie. A window with no tick takes the tick nearest in time, before or after it, within `max_gap_ns`. `earliest_ns`
/// bounds the window from below (the entry's time). Returns the tick index.
pub fn nearest_exit_tick(
    ticks: &crate::dataset::TickSeries,
    bar: &qrl_execution::BarEvent,
    direction: i8,
    level: i64,
    earliest_ns: Option<i64>,
    max_gap_ns: Option<i64>,
) -> Option<usize> {
    let side = if direction > 0 {
        &ticks.bid
    } else {
        &ticks.ask
    };
    let start_ns = earliest_ns.map_or(bar.key.time_ns, |earliest| bar.key.time_ns.max(earliest));
    let start = ticks.ts_ns.partition_point(|&ts| ts < start_ns);
    let end = ticks.ts_ns.partition_point(|&ts| ts < bar.close_time_ns);
    if start < end {
        return (start..end).min_by(|&a, &b| {
            (side[a] - level as f64)
                .abs()
                .total_cmp(&(side[b] - level as f64).abs())
        });
    }
    let mut candidates: Vec<(i64, usize)> = Vec::new();
    if end < ticks.ts_ns.len() {
        candidates.push((ticks.ts_ns[end] - bar.close_time_ns, end));
    }
    if start > 0 {
        let before = start - 1;
        if earliest_ns.is_none_or(|earliest| ticks.ts_ns[before] >= earliest) {
            candidates.push((start_ns - ticks.ts_ns[before], before));
        }
    }
    if let Some(gap) = max_gap_ns {
        candidates.retain(|&(distance, _)| distance <= gap);
    }
    candidates.into_iter().min().map(|(_, index)| index)
}

/// The quote index a protective exit fills at after the keyed execution latency (`resolve_tick_exit` in
/// `market_data/loading/ticks.py`): the trigger is found as in [`resolve_tick_exit`], the latency is drawn from the
/// event-keyed generator (`protective_exit:{dir}:{kind}:{trigger_ns}`), and the fill is the first tick at or after the
/// arrival within the wait. With no timely quote the trigger tick itself fills, with no latency.
#[allow(clippy::too_many_arguments)]
pub fn resolve_tick_exit_latency(
    ticks: &crate::dataset::TickSeries,
    bar: &qrl_execution::BarEvent,
    direction: i8,
    stop_ticks: Option<i64>,
    target_ticks: Option<i64>,
    execution_seed: i64,
    max_latency_ns_exclusive: i64,
    max_quote_wait_ns: Option<i64>,
) -> Result<Option<TickExit>, crate::EnvError> {
    if max_latency_ns_exclusive < 0 {
        return Err(crate::EnvError::InvalidSpec(
            "the latency bound must not be negative",
        ));
    }
    let Some(trigger) = resolve_tick_exit(ticks, bar, direction, stop_ticks, target_ticks) else {
        return Ok(None);
    };
    let trigger_ns = ticks.ts_ns[trigger.quote_index];
    let kind = match trigger.reason {
        Reason::StopLoss => "sl",
        _ => "tp",
    };
    let key = format!("protective_exit:{direction}:{kind}:{trigger_ns}");
    let latency =
        qrl_domain::sha256::keyed_latency(execution_seed, &key, max_latency_ns_exclusive as u64)
            as i64;
    let arrival = trigger_ns + latency;
    let index = ticks.ts_ns.partition_point(|&ts| ts < arrival);
    let timely = match (ticks.ts_ns.get(index), max_quote_wait_ns) {
        (Some(&tick), Some(wait)) => tick - arrival <= wait,
        (Some(_), None) => true,
        (None, _) => false,
    };
    let quote_index = if timely { index } else { trigger.quote_index };
    Ok(Some(TickExit {
        quote_index,
        reason: trigger.reason,
        time_ns: ticks.ts_ns[quote_index],
    }))
}

/// Feature column indices of the swing high, the swing low and, optionally, the close.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwingColumns {
    pub high: usize,
    pub low: usize,
    pub close: Option<usize>,
}

/// The trailing stop: the buffer beyond the swing, in price units (`sl_buffer_pts`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trailing {
    pub buffer_points: f64,
}

/// The adverse-excursion cut: the notional adverse excursion of the open position, against the limit
/// of `adverse_position_loss_limit_usd`, is compared on each bar. The limit is the configured loss, or
/// `planned_risk_mult` times the planned risk when that is larger and `respect_planned_risk` is on. The
/// planned risk is fixed at the trade's initial stop, as Python fixes `planned_risk_usd` at entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdverseCut {
    pub max_loss_usd: f64,
    pub respect_planned_risk: bool,
    pub planned_risk_mult: f64,
}

/// The breakeven stop: once the best favorable excursion reaches `trigger_r` times the initial risk, the
/// stop moves to the entry plus `buffer_ticks` on the favorable side, when that tightens the stop. A
/// `trigger_r` of zero or less disables it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Breakeven {
    pub trigger_r: f64,
    pub buffer_ticks: i64,
}

/// The stop mode of the default state machine, in Python's order `fixed < breakeven < trailing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum SlMode {
    #[default]
    Fixed,
    Breakeven,
    Trailing,
}

/// The take-profit mode. It shares the stop-mode ranks (`_TP_MODE_RANK` equals `_SL_MODE_RANK`).
pub type TpMode = SlMode;

/// The stale-progress guard: the progress threshold is `progress_atr` times the entry ATR, read from the decision
/// row's `atr_column`; the position is stale after `stale_bars` bars without progress, closed on an end-of-day bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgressRule {
    pub atr_column: usize,
    pub progress_atr: f64,
    pub stale_bars: u32,
}

/// The take-profit machine: the breakeven pull moves the nearest target to `entry ± alpha * initial R`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TakeProfitRule {
    /// `tp_breakeven_alpha`, the fraction of the initial risk the pulled target sits beyond entry.
    pub alpha: f64,
}

/// The EMA-21 exit: the feature column of `ema_21`, and the share of the entry size that stays open for the
/// EMA once the take-profit ladder has completed (`ema_runner_fraction`, reserved at the entry).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmaRule {
    pub column: usize,
    pub runner_fraction: f64,
}

/// Explicit per-trade modes chosen by the agent. `Some` locks the mode for the trade (Python
/// `sl_mode_overridden` / `tp_mode_overridden`); `None` leaves the default state machine in charge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TradeModes {
    pub sl: Option<SlMode>,
    pub tp: Option<TpMode>,
    /// The trade exits on the EMA-21 cross instead of the structural levels (`exit_mode == "ema_21"`).
    pub ema_exit: bool,
}

/// Per-trade state of the guards. Cleared when the account goes flat.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TradeState {
    /// The stop mode is an agent choice for this trade: the default machine does not advance it.
    pub sl_locked: bool,
    /// The take-profit mode is an agent choice for this trade.
    pub tp_locked: bool,
    /// The take-profit mode (Python `tp_mode`).
    pub tp_mode: TpMode,
    /// The trade exits on the EMA-21 cross (Python `exit_mode == "ema_21"`).
    pub ema_exit: bool,
    /// The breakeven pull of the target has been considered (Python `tp_breakeven_done`).
    pub tp_breakeven_done: bool,
    /// The best favorable excursion since the fill, in ticks (Python `best_favorable`).
    pub best_favorable_ticks: i64,
    /// The worst adverse excursion since the fill, in ticks (Python `mae`).
    pub mae_ticks: i64,
    /// The breakeven stop has moved (Python `breakeven_done`).
    pub breakeven_done: bool,
    /// The stop at the fill, which defines the initial risk (Python `sl_initial_price`).
    pub initial_stop_ticks: Option<i64>,
    /// The stop reference level of the entry (Python `entry_sl_ref_price`).
    pub reference_ticks: Option<i64>,
    /// The nearest take-profit level at the fill (Python `tp_price`).
    pub target_ticks: Option<i64>,
    /// The swing high and low of the decision bar (Python `entry_last_swing_high/low`).
    pub entry_swing_high: Option<f64>,
    pub entry_swing_low: Option<f64>,
    /// The current stop-mode state (Python `sl_mode`).
    pub mode: SlMode,
    /// The entry ATR in ticks, from the decision row (Python `pos.entry_atr`). `None` when absent or not positive.
    pub entry_atr_ticks: Option<f64>,
    /// The favorable excursion at the last progress, in ticks (Python `last_progress_favorable`).
    pub last_progress_ticks: f64,
    /// Bars without progress (Python `stale_counter`).
    pub stale_counter: u32,
}

/// The open trade: its first entry fill time and price in ticks, and its entry size in lots.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpenTrade {
    pub time_ns: i64,
    pub entry_price_ticks: i64,
    pub entry_lots: i64,
}

/// The breakeven stop of one trade, in ticks. `None` when the trigger is disabled, the initial risk is
/// unavailable, the excursion has not reached the trigger, or the stop would not tighten.
pub fn breakeven_target(
    direction: i8,
    entry_ticks: i64,
    initial_stop_ticks: i64,
    best_favorable_ticks: i64,
    rule: Breakeven,
    current_stop_ticks: Option<i64>,
) -> Option<i64> {
    if rule.trigger_r <= 0.0 || initial_stop_ticks == entry_ticks {
        return None;
    }
    let adverse_side = if direction > 0 {
        initial_stop_ticks < entry_ticks
    } else {
        initial_stop_ticks > entry_ticks
    };
    if !adverse_side {
        return None;
    }
    let risk_ticks = (entry_ticks - initial_stop_ticks).abs();
    let trigger_ticks = rule.trigger_r * risk_ticks as f64;
    if (best_favorable_ticks as f64) < trigger_ticks {
        return None;
    }
    let proposed = entry_ticks + i64::from(direction) * rule.buffer_ticks;
    let tightens = match current_stop_ticks {
        None => true,
        Some(current) if direction > 0 => proposed > current,
        Some(current) => proposed < current,
    };
    tightens.then_some(proposed)
}

/// The default stop mode of `_default_sl_mode`, from the trade state and the current bar's swings.
pub fn default_sl_mode(
    direction: i8,
    entry_ticks: i64,
    state: &TradeState,
    current_high: Option<f64>,
    current_low: Option<f64>,
) -> SlMode {
    let ref_taken = match state.reference_ticks {
        Some(reference) if direction > 0 => state.mae_ticks >= entry_ticks - reference,
        Some(reference) => state.mae_ticks >= reference - entry_ticks,
        None => false,
    };
    let tp_farther = match (state.target_ticks, direction > 0) {
        (Some(target), true) => current_high.is_some_and(|high| (target as f64) > high),
        (Some(target), false) => current_low.is_some_and(|low| (target as f64) < low),
        (None, _) => false,
    };
    let new_swing = new_swing(direction, state, current_high, current_low);
    if !ref_taken && tp_farther {
        SlMode::Fixed
    } else if ref_taken {
        SlMode::Breakeven
    } else if new_swing {
        SlMode::Trailing
    } else {
        SlMode::Fixed
    }
}

/// Whether the current bar's confirmed swing has moved beyond the swing at entry, on the trade's side.
fn new_swing(
    direction: i8,
    state: &TradeState,
    current_high: Option<f64>,
    current_low: Option<f64>,
) -> bool {
    if direction > 0 {
        matches!((current_high, state.entry_swing_high), (Some(high), Some(entry)) if high > entry)
    } else {
        matches!((current_low, state.entry_swing_low), (Some(low), Some(entry)) if low < entry)
    }
}

/// The default take-profit mode of `_default_tp_mode`: breakeven once the best favorable excursion reaches
/// half the initial risk, trailing when a new swing has formed in the meantime, otherwise fixed.
pub fn default_tp_mode(
    direction: i8,
    entry_ticks: i64,
    state: &TradeState,
    current_high: Option<f64>,
    current_low: Option<f64>,
) -> TpMode {
    let Some(initial) = state.initial_stop_ticks else {
        return SlMode::Fixed;
    };
    let risk_ticks = (entry_ticks - initial).abs();
    if risk_ticks == 0 || (state.best_favorable_ticks as f64) < 0.5 * risk_ticks as f64 {
        return SlMode::Fixed;
    }
    if new_swing(direction, state, current_high, current_low) {
        SlMode::Trailing
    } else {
        SlMode::Breakeven
    }
}

/// The breakeven pull of the nearest target (`_apply_tp_breakeven`): the target moves to `entry ± alpha * R`
/// once, when that tightens it and the close has not passed it. `None` when there is no target, the initial
/// risk is absent, or the pull does not apply. The target is rounded to whole ticks (shortcut: sub-tick
/// target levels are not represented).
pub fn tp_breakeven_target(
    direction: i8,
    entry_ticks: i64,
    initial_stop_ticks: i64,
    current_target_ticks: Option<i64>,
    close_ticks: f64,
    alpha: f64,
) -> Option<i64> {
    let risk_ticks = (entry_ticks - initial_stop_ticks).abs();
    if risk_ticks == 0 {
        return None;
    }
    let current = current_target_ticks?;
    let proposed =
        (entry_ticks as f64 + f64::from(direction) * alpha * risk_ticks as f64).round() as i64;
    let tightens = if direction > 0 {
        proposed < current
    } else {
        proposed > current
    };
    let still_ahead = if direction > 0 {
        proposed as f64 > close_ticks
    } else {
        (proposed as f64) < close_ticks
    };
    (tightens && still_ahead).then_some(proposed)
}

/// The trailing target (`_apply_tp_trailing`): the confirmed swing on the favorable side, rounded outward to
/// whole ticks, extends the target when it lies beyond it and beyond the close. `None` otherwise.
pub fn tp_trailing_target(
    direction: i8,
    swing_ticks: f64,
    close_ticks: Option<f64>,
    current_target_ticks: Option<i64>,
) -> Option<i64> {
    let candidate = if direction > 0 {
        (swing_ticks - 1e-12).ceil() as i64
    } else {
        (swing_ticks + 1e-12).floor() as i64
    };
    if let Some(close) = close_ticks {
        if f64::from(direction) * (candidate as f64 - close) <= 0.0 {
            return None;
        }
    }
    let current = current_target_ticks?;
    (f64::from(direction) * ((candidate - current) as f64) > 0.0).then_some(candidate)
}

fn finite_at(row: &[f64], column: usize) -> Option<f64> {
    row.get(column).copied().filter(|value| value.is_finite())
}

/// The confirmed-swing trailing stop in ticks (`confirmed_swing_trailing_stop_price`): the swing less the
/// buffer on the protective side, rounded to the nearest tick. `None` unless it tightens the stop and
/// stays beyond the close.
pub fn confirmed_swing_stop(
    direction: i8,
    swing_ticks: f64,
    close_ticks: Option<f64>,
    current_stop_ticks: Option<i64>,
    buffer_ticks: f64,
) -> Option<i64> {
    let sign = f64::from(direction);
    let candidate = (swing_ticks - sign * buffer_ticks).round() as i64;
    if let Some(current) = current_stop_ticks {
        if candidate == current || sign * ((candidate - current) as f64) <= 0.0 {
            return None;
        }
    }
    if let Some(close) = close_ticks {
        if sign * (close - candidate as f64) <= 0.0 {
            return None;
        }
    }
    Some(candidate)
}

impl ExitLayer {
    /// Refuses non-finite or out-of-range limits.
    pub fn validate(&self) -> Result<(), EnvError> {
        if let Some(hours) = self.max_age_hours {
            if !hours.is_finite() || hours <= 0.0 {
                return Err(EnvError::InvalidSpec(
                    "max age must be a positive finite number of hours",
                ));
            }
        }
        if let Some(cut) = self.adverse_cut {
            let finite = [cut.max_loss_usd, cut.planned_risk_mult];
            if !finite.iter().all(|value| value.is_finite())
                || cut.max_loss_usd < 0.0
                || cut.planned_risk_mult < 0.0
            {
                return Err(EnvError::InvalidSpec(
                    "adverse cut limits must be finite and non-negative",
                ));
            }
        }
        if let Some(rule) = self.breakeven {
            if !rule.trigger_r.is_finite() || rule.buffer_ticks < 0 {
                return Err(EnvError::InvalidSpec(
                    "breakeven trigger must be finite and the buffer non-negative",
                ));
            }
        }
        if let Some(trailing) = self.trailing {
            if !trailing.buffer_points.is_finite() || trailing.buffer_points < 0.0 {
                return Err(EnvError::InvalidSpec(
                    "trailing buffer must be finite and non-negative",
                ));
            }
        }
        Ok(())
    }

    /// The first entry fill and the total entry lots of the open trade. The trade starts at the first
    /// entry fill since the last exit that left the account flat.
    pub fn open_trade(engine: &ExecutionEngine) -> Option<OpenTrade> {
        let mut trade: Option<OpenTrade> = None;
        for row in engine.ledger().iter().rev() {
            if row.kind != EntryKind::Fill {
                continue;
            }
            if row.reason == Reason::EntryFill {
                let lots = row.lots.abs();
                trade = Some(match trade {
                    None => OpenTrade {
                        time_ns: row.key.time_ns,
                        entry_price_ticks: row.price_ticks.unwrap_or(0),
                        entry_lots: lots,
                    },
                    Some(seen) => OpenTrade {
                        time_ns: row.key.time_ns,
                        entry_price_ticks: row.price_ticks.unwrap_or(seen.entry_price_ticks),
                        entry_lots: seen.entry_lots + lots,
                    },
                });
            } else if row.position_lots == 0 {
                break;
            }
        }
        trade
    }

    /// The state of a trade that has just filled. `decision_row` is the feature row of the bar the entry
    /// was decided on, `reference_ticks` the stop reference the caller set for the entry, and `modes` the
    /// agent's explicit modes for the trade. An explicit mode starts and stays locked; a deferred one starts
    /// at `fixed`, the configured default of `env.sl_mode` and `env.tp_mode` (shortcut: a non-fixed configured
    /// initial mode is refused by the facade).
    pub fn open_state(
        &self,
        engine: &ExecutionEngine,
        reference_ticks: Option<i64>,
        modes: TradeModes,
        decision_row: &[f64],
        price_per_tick: f64,
    ) -> TradeState {
        let (entry_swing_high, entry_swing_low) = self.swing_values(decision_row, price_per_tick);
        TradeState {
            initial_stop_ticks: engine.active_stop_ticks(),
            reference_ticks,
            target_ticks: engine.active_target_ticks(),
            entry_swing_high,
            entry_swing_low,
            mode: modes.sl.unwrap_or(SlMode::Fixed),
            sl_locked: modes.sl.is_some(),
            tp_mode: modes.tp.unwrap_or(SlMode::Fixed),
            tp_locked: modes.tp.is_some(),
            ema_exit: modes.ema_exit,
            entry_atr_ticks: self
                .progress
                .and_then(|rule| finite_at(decision_row, rule.atr_column))
                .filter(|atr| *atr > 0.0)
                .map(|atr| atr / price_per_tick),
            ..TradeState::default()
        }
    }

    /// The swing high and low at a bar, from the configured columns, in ticks.
    fn swing_values(&self, row: &[f64], price_per_tick: f64) -> (Option<f64>, Option<f64>) {
        match self.swing {
            Some(columns) => (
                finite_at(row, columns.high).map(|price| price / price_per_tick),
                finite_at(row, columns.low).map(|price| price / price_per_tick),
            ),
            None => (None, None),
        }
    }

    /// The close of a bar from the configured column, in ticks.
    fn close_ticks(&self, row: &[f64], price_per_tick: f64) -> Option<f64> {
        let column = self.swing?.close?;
        finite_at(row, column).map(|price| price / price_per_tick)
    }

    /// Whether a take-profit has filled in the open trade (since the last exit that left the account flat).
    fn take_profit_filled(engine: &ExecutionEngine) -> bool {
        // Scanning back from the newest fill, a take-profit of the open trade comes before its entry fill.
        for row in engine.ledger().iter().rev() {
            if row.kind != EntryKind::Fill {
                continue;
            }
            match row.reason {
                Reason::TakeProfit => return true,
                Reason::EntryFill => return false,
                _ => {}
            }
        }
        false
    }

    /// The EMA-21 exit condition (`_maybe_ema_exit`): with a runner, only once a take-profit has filled and no
    /// target remains; after 1R of favorable excursion; and the close beyond EMA-21 (below for a long, above for
    /// a short). `row` is the processed bar's feature row.
    fn ema_exit_due(
        &self,
        engine: &ExecutionEngine,
        state: &TradeState,
        bar: &BarEvent,
        row: &[f64],
        rule: EmaRule,
        price_per_tick: f64,
    ) -> bool {
        if engine.account().position().lots() == 0 {
            return false;
        }
        if rule.runner_fraction > 0.0
            && (engine.active_target_ticks().is_some() || !Self::take_profit_filled(engine))
        {
            return false;
        }
        let Some(initial) = state.initial_stop_ticks else {
            return false;
        };
        let Some(trade) = Self::open_trade(engine) else {
            return false;
        };
        let risk = (trade.entry_price_ticks - initial).abs() as f64;
        if risk <= 0.0 || (state.best_favorable_ticks as f64) + 1e-12 < risk {
            return false;
        }
        let Some(ema) = finite_at(row, rule.column).map(|price| price / price_per_tick) else {
            return false;
        };
        if engine.account().position().lots() > 0 {
            (bar.close as f64) < ema
        } else {
            (bar.close as f64) > ema
        }
    }

    /// The fill time of the open position: the earliest entry fill since the last exit that left the
    /// account flat. `None` when no entry fill is in the ledger for the open position.
    pub fn entry_time_ns(engine: &ExecutionEngine) -> Option<i64> {
        Self::open_trade(engine).map(|trade| trade.time_ns)
    }

    /// Whether the open position is strictly older than `max_age_hours` at `bar_time_ns`.
    pub fn max_age_breached(&self, engine: &ExecutionEngine, bar_time_ns: i64) -> bool {
        let Some(hours) = self.max_age_hours else {
            return false;
        };
        let Some(entry) = Self::entry_time_ns(engine) else {
            return false;
        };
        (bar_time_ns - entry) as f64 / NS_PER_HOUR > hours
    }

    /// Whether the open position's adverse excursion on the bar reaches the cut. A long's adverse
    /// excursion is the entry minus the bar low, a short's is the bar high minus the entry, in ticks,
    /// valued at the tick value for the position lots. The planned risk is the loss at the trade's
    /// initial stop, from the entry fill.
    pub fn adverse_cut_breached(
        &self,
        engine: &ExecutionEngine,
        state: &TradeState,
        bar: &BarEvent,
    ) -> bool {
        let Some(cut) = self.adverse_cut else {
            return false;
        };
        let Some(trade) = Self::open_trade(engine) else {
            return false;
        };
        let lots = engine.account().position().lots();
        if lots == 0 {
            return false;
        }
        let usd_per_tick_per_lot =
            engine.config().cents_per_tick_per_lot as f64 / MONEY_UNITS_PER_USD as f64;
        let planned_risk_usd = state.initial_stop_ticks.map_or(0.0, |stop| {
            (trade.entry_price_ticks - stop).abs() as f64
                * usd_per_tick_per_lot
                * trade.entry_lots as f64
        });
        let limit_usd = if !cut.respect_planned_risk || planned_risk_usd <= 0.0 {
            cut.max_loss_usd
        } else {
            cut.max_loss_usd
                .max(cut.planned_risk_mult * planned_risk_usd)
        };
        let adverse_ticks = if lots > 0 {
            trade.entry_price_ticks - bar.low
        } else {
            bar.high - trade.entry_price_ticks
        };
        let notional_adverse_usd = adverse_ticks as f64 * usd_per_tick_per_lot * lots.abs() as f64;
        notional_adverse_usd >= limit_usd
    }

    /// Runs the guards for one processed bar of an open position, in Python's order: the max-age close,
    /// the favorable and adverse excursions, the stop-mode state machine, the breakeven stop, then the
    /// adverse-excursion cut. `row` is the feature row of the processed bar.
    pub fn guard_bar(
        &self,
        engine: &mut ExecutionEngine,
        state: &mut TradeState,
        bar: &BarEvent,
        row: &[f64],
        price_per_tick: f64,
        eod: bool,
    ) -> Result<Option<Reason>, ExecError> {
        if self.max_age_breached(engine, bar.key.time_ns) {
            return Ok(Some(Reason::ManualClose));
        }
        if let Some(trade) = Self::open_trade(engine) {
            let direction: i8 = if engine.account().position().lots() > 0 {
                1
            } else {
                -1
            };
            let (favorable, adverse) = if direction > 0 {
                (
                    bar.high - trade.entry_price_ticks,
                    trade.entry_price_ticks - bar.low,
                )
            } else {
                (
                    trade.entry_price_ticks - bar.low,
                    bar.high - trade.entry_price_ticks,
                )
            };
            state.best_favorable_ticks = state.best_favorable_ticks.max(favorable);
            state.mae_ticks = state.mae_ticks.max(adverse);
            let (high, low) = self.swing_values(row, price_per_tick);
            // The default machine advances only a deferred stop mode, and only forward (Python `sl_mode_overridden`).
            if !state.sl_locked {
                let default_mode =
                    default_sl_mode(direction, trade.entry_price_ticks, state, high, low);
                if default_mode > state.mode {
                    state.mode = default_mode;
                }
            }
            // Python applies breakeven only once the stop mode has left `fixed`.
            if let (Some(rule), false, Some(initial)) = (
                self.breakeven,
                state.breakeven_done,
                state.initial_stop_ticks,
            ) {
                if state.mode != SlMode::Fixed {
                    let target = breakeven_target(
                        direction,
                        trade.entry_price_ticks,
                        initial,
                        state.best_favorable_ticks,
                        rule,
                        engine.active_stop_ticks(),
                    );
                    if let Some(stop) = target {
                        engine.set_stop_ticks(stop)?;
                        state.breakeven_done = true;
                    }
                }
            }
            // The confirmed-swing trail applies only in the trailing mode (`_apply_trailing_stop`).
            if let (Some(trailing), SlMode::Trailing) = (self.trailing, state.mode) {
                let swing = if direction > 0 { low } else { high };
                if let Some(swing) = swing {
                    let stop = confirmed_swing_stop(
                        direction,
                        swing,
                        self.close_ticks(row, price_per_tick),
                        engine.active_stop_ticks(),
                        trailing.buffer_points / price_per_tick,
                    );
                    if let Some(stop) = stop {
                        engine.set_stop_ticks(stop)?;
                    }
                }
            }
            // The take-profit machine (`_default_tp_mode`, `_apply_tp_breakeven`, `_apply_tp_trailing`), after the
            // stop machine as in `_apply_position_guards`. Off without a take-profit rule.
            if let Some(rule) = self.take_profit {
                if !state.tp_locked {
                    let default_tp =
                        default_tp_mode(direction, trade.entry_price_ticks, state, high, low);
                    if default_tp > state.tp_mode {
                        state.tp_mode = default_tp;
                    }
                }
                if state.tp_mode != SlMode::Fixed && !state.tp_breakeven_done {
                    if let Some(initial) = state.initial_stop_ticks {
                        let close = bar.close as f64;
                        // The pull is considered once, on the first bar that finds a target and an initial risk.
                        if let Some(target) = engine.active_target_ticks() {
                            if initial != trade.entry_price_ticks {
                                state.tp_breakeven_done = true;
                            }
                            if let Some(new_target) = tp_breakeven_target(
                                direction,
                                trade.entry_price_ticks,
                                initial,
                                Some(target),
                                close,
                                rule.alpha,
                            ) {
                                engine.set_target_ticks(new_target)?;
                            }
                        }
                    }
                }
                if state.tp_mode == SlMode::Trailing {
                    let swing = if direction > 0 { high } else { low };
                    if let Some(swing) = swing {
                        let target = tp_trailing_target(
                            direction,
                            swing,
                            Some(bar.close as f64),
                            engine.active_target_ticks(),
                        );
                        if let Some(target) = target {
                            engine.set_target_ticks(target)?;
                        }
                    }
                }
            }
        }
        // The stale-progress counter runs on every bar of an open trade, before the adverse cut (Python order).
        if let (Some(rule), Some(trade)) = (self.progress, Self::open_trade(engine)) {
            let favorable = if engine.account().position().lots() > 0 {
                (bar.high - trade.entry_price_ticks) as f64
            } else {
                (trade.entry_price_ticks - bar.low) as f64
            };
            let threshold = rule.progress_atr * state.entry_atr_ticks.unwrap_or(0.0);
            if threshold > 0.0 && favorable - state.last_progress_ticks >= threshold {
                state.last_progress_ticks = favorable;
                state.stale_counter = 0;
            } else {
                state.stale_counter += 1;
            }
        }
        if self.adverse_cut_breached(engine, state, bar) {
            return Ok(Some(Reason::ManualClose));
        }
        // The stale close runs only on an end-of-day bar, after the adverse cut (`eod and stale_counter >= stale_bars`).
        if let (Some(rule), true) = (self.progress, eod) {
            if state.stale_counter >= rule.stale_bars && Self::open_trade(engine).is_some() {
                return Ok(Some(Reason::EodStale));
            }
        }
        // The EMA-21 exit closes at the processed bar's close quote, as `_maybe_ema_exit` does (D-70). In tick
        // mode the Python exit fills at the next bar's executable tick, so the request is returned for that fill.
        if let (Some(rule), true) = (self.ema, state.ema_exit) {
            if self.ema_exit_due(engine, state, bar, row, rule, price_per_tick) {
                if self.tick_exits {
                    return Ok(Some(Reason::EmaExit));
                }
                engine.close_at_last_quote(Reason::EmaExit)?;
            }
        }
        Ok(None)
    }
}
