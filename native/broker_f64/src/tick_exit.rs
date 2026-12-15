//! Protective exit on a tick book at zero sampled latency (D-8.3).
//!
//! Mirrors the production path of `TradingEnv._check_sl_tp` when `randomized_fill_latency_ms` is
//! zero: `market_data.loading.ticks.resolve_tick_exit` finds the first tick inside the decision bar
//! that reaches the stop or the target (the stop wins when one tick reaches both), the quote used is
//! the first tick at or after the trigger, `trading.execution.quotes.adverse_tick_fill_quote` worsens
//! the transacted side by the slippage, and the broker closes at that adjusted quote. No random
//! draws are made on this path. Sampled latency is out of scope here and is refused by the caller.

use crate::{Account, Broker, BrokerError, Position, Quote};

/// Timestamps in nanoseconds, bid and ask arrays of one tick book.
#[derive(Debug, Clone, PartialEq)]
pub struct TickBook {
    pub(crate) ts_ns: Vec<i64>,
    pub(crate) bid: Vec<f64>,
    pub(crate) ask: Vec<f64>,
}

/// Which protective level the trigger tick reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitKind {
    StopLoss,
    TakeProfit,
}

/// The trigger of a protective exit and the executable quote used to fill it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickExit {
    pub kind: ExitKind,
    pub trigger_ns: i64,
    pub tick_ns: i64,
    pub quote: Quote,
}

impl TickBook {
    /// Builds a book. The three arrays must have equal length and non-decreasing timestamps.
    pub fn new(ts_ns: Vec<i64>, bid: Vec<f64>, ask: Vec<f64>) -> Result<Self, BrokerError> {
        if ts_ns.len() != bid.len() || ts_ns.len() != ask.len() {
            return Err(BrokerError::InvalidTickBook);
        }
        if ts_ns.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(BrokerError::InvalidTickBook);
        }
        Ok(Self { ts_ns, bid, ask })
    }

    /// Index of the first tick at or after `value` (`np.searchsorted(..., side="left")`).
    pub(crate) fn lower_bound(&self, value: i64) -> usize {
        self.ts_ns.partition_point(|&tick| tick < value)
    }
}

/// `market_data.loading.ticks.tick_price_reaches_level`: the level moved one binary-float ULP
/// toward the side the price must reach, so a price exactly at the level reaches it.
pub fn reaches_level(price: f64, level: f64, direction: i8) -> Result<bool, BrokerError> {
    match direction {
        1 => Ok(price >= level.next_down()),
        -1 => Ok(price <= level.next_up()),
        _ => Err(BrokerError::InvalidDirection),
    }
}

/// `resolve_tick_exit` with zero latency. The window is the decision bar from `bar_start_ns` for
/// `bar_minutes`, starting no earlier than `earliest_ns`. Returns the first trigger in the window;
/// the stop is preferred when a tick reaches both levels.
pub fn resolve_tick_exit(
    book: &TickBook,
    bar_start_ns: i64,
    bar_minutes: i64,
    earliest_ns: Option<i64>,
    direction: i8,
    sl: Option<f64>,
    tp: Option<f64>,
) -> Result<Option<TickExit>, BrokerError> {
    if direction != 1 && direction != -1 {
        return Err(BrokerError::InvalidDirection);
    }
    let start_ns = earliest_ns.map_or(bar_start_ns, |earliest| bar_start_ns.max(earliest));
    let end_ns = bar_start_ns + bar_minutes * 60_000_000_000;
    let first = book.lower_bound(start_ns);
    let last = book.lower_bound(end_ns);
    if first >= last {
        return Ok(None);
    }
    let side = if direction == 1 { &book.bid } else { &book.ask };
    for index in first..last {
        let price = side[index];
        let sl_cross = match sl {
            Some(level) => reaches_level(price, level, -direction)?,
            None => false,
        };
        let tp_cross = match tp {
            Some(level) => reaches_level(price, level, direction)?,
            None => false,
        };
        if !sl_cross && !tp_cross {
            continue;
        }
        let kind = if sl_cross {
            ExitKind::StopLoss
        } else {
            ExitKind::TakeProfit
        };
        let trigger_ns = book.ts_ns[index];
        // Zero latency: the fill is the first quote at or after the trigger, which may be an
        // earlier tick sharing the trigger's timestamp.
        let quoted = book.lower_bound(trigger_ns);
        return Ok(Some(TickExit {
            kind,
            trigger_ns,
            tick_ns: book.ts_ns[quoted],
            quote: Quote {
                bid: book.bid[quoted],
                ask: book.ask[quoted],
            },
        }));
    }
    Ok(None)
}

/// `adverse_tick_fill_quote` for a closing order: a long worsens the bid, a short the ask, by
/// `slippage` price points. The untouched side is preserved.
pub fn adverse_tick_fill_quote(
    quote: Quote,
    direction: i8,
    slippage: f64,
) -> Result<Quote, BrokerError> {
    if direction != 1 && direction != -1 {
        return Err(BrokerError::InvalidDirection);
    }
    if !slippage.is_finite() || slippage < 0.0 {
        return Err(BrokerError::InvalidSlippage);
    }
    let mut adjusted = quote;
    if direction == 1 {
        adjusted.bid -= slippage;
    } else {
        adjusted.ask += slippage;
    }
    Ok(adjusted)
}

/// Closes the position at a tick exit with reference-based slippage capping (`_close_at_quote`).
/// Target fills (limit) pay 0 slippage; stop fills pay `min(adverse_vs_reference, slippage)` when
/// `reference` is given (or `slippage` when `None`).
pub fn close_at_tick_exit_with_reference(
    broker: &Broker,
    account: &mut Account,
    position: &mut Position,
    exit: &TickExit,
    slippage: f64,
    reference: Option<f64>,
) -> Result<(f64, f64), BrokerError> {
    let applied = match exit.kind {
        ExitKind::TakeProfit => 0.0,
        ExitKind::StopLoss => match reference {
            Some(level) => {
                let adverse = if position.direction == 1 {
                    (level - exit.quote.bid).max(0.0)
                } else {
                    (exit.quote.ask - level).max(0.0)
                };
                adverse.min(slippage)
            }
            None => slippage,
        },
    };
    let adjusted = adverse_tick_fill_quote(exit.quote, position.direction, applied)?;
    broker.close_position(account, position, adjusted, None)
}

/// Closes the position at a tick exit: the adverse-adjusted quote, the whole remaining size
/// (`_close_at_quote(tick_fill=True)` without a reference cap). Returns `(pnl, fill)`.
pub fn close_at_tick_exit(
    broker: &Broker,
    account: &mut Account,
    position: &mut Position,
    exit: &TickExit,
    slippage: f64,
) -> Result<(f64, f64), BrokerError> {
    let adjusted = adverse_tick_fill_quote(exit.quote, position.direction, slippage)?;
    broker.close_position(account, position, adjusted, None)
}
