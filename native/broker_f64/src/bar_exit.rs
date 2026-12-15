//! Bar-range protective fills (D-8.3b): the fallback when no tick in the decision bar crosses the
//! level.
//!
//! Mirrors the methods `TradingEnv._exit_side_bar_range`, `_stop_fill_quote`,
//! `_untriggered_level_quote` and `_sl_tp_fill_quote`, and the helpers they call in
//! `trading/execution/quotes.py` (`raw_spread_to_price`, `exit_side_bar_range`,
//! `protective_level_fill_quote`, `bar_stop_trigger_price`, `bar_stop_fill_quote`) and
//! `market_data/loading/ticks.py` (`nearest_exit_tick_quote`). Expressions keep the Python order.

use crate::tick_exit::TickBook;
use crate::{BrokerError, Quote};

/// Cost parameters the protective fills read (`CostModel`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProtectiveCost {
    pub spread_points: f64,
    pub slippage_points: f64,
    pub point_size: f64,
}

fn check_direction(direction: i8) -> Result<(), BrokerError> {
    if direction == 1 || direction == -1 {
        Ok(())
    } else {
        Err(BrokerError::InvalidDirection)
    }
}

/// A broker-reported spread in price units; `None` when missing or non-finite
/// (`raw_spread_to_price`).
pub fn raw_spread_to_price(raw_spread_points: Option<f64>, point_size: f64) -> Option<f64> {
    let spread = raw_spread_points?;
    if spread.is_finite() {
        Some(spread * point_size)
    } else {
        None
    }
}

/// Low and high of the exit side of the bar (`exit_side_bar_range`). Longs exit on the bid; shorts
/// on the ask, derived by adding the bar's spread (or the configured spread when none is recorded).
pub fn exit_side_bar_range(
    direction: i8,
    bid_low: f64,
    bid_high: f64,
    spread_price_units: Option<f64>,
    cost: &ProtectiveCost,
) -> Result<(f64, f64), BrokerError> {
    check_direction(direction)?;
    let spread = spread_price_units.unwrap_or(cost.spread_points);
    if direction == 1 {
        Ok((bid_low, bid_high))
    } else {
        Ok((bid_low + spread, bid_high + spread))
    }
}

/// The executable quote that closes at `hit_price`, worsened by the slippage on the transacted side
/// (`protective_level_fill_quote`).
pub fn protective_level_fill_quote(
    direction: i8,
    hit_price: f64,
    cost: &ProtectiveCost,
) -> Result<Quote, BrokerError> {
    check_direction(direction)?;
    let spread = cost.spread_points;
    let slippage = cost.slippage_points;
    if direction == 1 {
        let bid = hit_price - slippage;
        Ok(Quote {
            bid,
            ask: bid + spread,
        })
    } else {
        let ask = hit_price + slippage;
        Ok(Quote {
            bid: ask - spread,
            ask,
        })
    }
}

/// The price a bar stop triggers at: its level, or the opening quote when the bar opens through it
/// (`bar_stop_trigger_price`).
pub fn bar_stop_trigger_price(
    direction: i8,
    stop_price: f64,
    bar_open: f64,
    opening_spread: f64,
) -> f64 {
    if direction == 1 {
        stop_price.min(bar_open)
    } else {
        stop_price.max(bar_open + opening_spread)
    }
}

/// A bar stop's executable quote (`bar_stop_fill_quote`, the body of `TradingEnv._stop_fill_quote`).
pub fn bar_stop_fill_quote(
    direction: i8,
    stop_price: f64,
    bar_open: f64,
    raw_spread_points: Option<f64>,
    cost: &ProtectiveCost,
) -> Result<Quote, BrokerError> {
    let spread =
        raw_spread_to_price(raw_spread_points, cost.point_size).unwrap_or(cost.spread_points);
    let trigger = bar_stop_trigger_price(direction, stop_price, bar_open, spread);
    protective_level_fill_quote(direction, trigger, cost)
}

/// First executable tick at or after the bar close and entry boundary
/// (`nearest_exit_tick_quote_with_time`). `None` when no eligible tick lies within `max_gap_ns`.
pub fn nearest_exit_tick_quote(
    book: &TickBook,
    bar_start_ns: i64,
    direction: i8,
    _level: f64,
    bar_minutes: i64,
    earliest_ns: Option<i64>,
    max_gap_ns: Option<i64>,
) -> Result<Option<Quote>, BrokerError> {
    check_direction(direction)?;
    let end_ns = bar_start_ns + bar_minutes * 60_000_000_000;
    let boundary_ns = earliest_ns.map_or(end_ns, |earliest| end_ns.max(earliest));
    let index = book.ts_ns.partition_point(|&tick| tick < boundary_ns);
    if index >= book.ts_ns.len() {
        return Ok(None);
    }
    if let Some(max_gap) = max_gap_ns {
        if book.ts_ns[index] - boundary_ns > max_gap {
            return Ok(None);
        }
    }
    Ok(Some(Quote {
        bid: book.bid[index],
        ask: book.ask[index],
    }))
}

/// The executable quote of a stop or target that the bar's OHLC reached with no crossing tick
/// (`TradingEnv._untriggered_level_quote`). `Ok(None)` outside tick mode. Tick mode without a book
/// or without a post-window executable tick is an error (`TickBookRequired`).
#[allow(clippy::too_many_arguments)]
pub fn untriggered_level_quote(
    tick_mode: bool,
    book: Option<&TickBook>,
    bar_time_ns: i64,
    direction: i8,
    level: f64,
    entry_ns: Option<i64>,
    _max_wait_ns: i64,
    bar_minutes: i64,
    _cost: &ProtectiveCost,
) -> Result<Option<Quote>, BrokerError> {
    if !tick_mode {
        return Ok(None);
    }
    let book = book.ok_or(BrokerError::TickBookRequired)?;
    let quote = nearest_exit_tick_quote(
        book,
        bar_time_ns,
        direction,
        level,
        bar_minutes,
        entry_ns,
        None,
    )?
    .ok_or(BrokerError::TickBookRequired)?;
    if !(quote.bid.is_finite()
        && quote.ask.is_finite()
        && 0.0 < quote.bid
        && quote.bid <= quote.ask)
    {
        return Err(BrokerError::TickBookRequired);
    }
    Ok(Some(quote))
}
