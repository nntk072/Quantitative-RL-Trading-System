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

/// The tick nearest a level inside the bar window, or the tick nearest in time for an empty window
/// (`nearest_exit_tick_quote`). `None` when no eligible tick lies within `max_gap_ns`.
pub fn nearest_exit_tick_quote(
    book: &TickBook,
    bar_start_ns: i64,
    direction: i8,
    level: f64,
    bar_minutes: i64,
    earliest_ns: Option<i64>,
    max_gap_ns: Option<i64>,
) -> Result<Option<Quote>, BrokerError> {
    check_direction(direction)?;
    let mut start_ns = bar_start_ns;
    if let Some(earliest) = earliest_ns {
        start_ns = start_ns.max(earliest);
    }
    let end_ns = bar_start_ns + bar_minutes * 60_000_000_000;
    let i0 = book.ts_ns.partition_point(|&tick| tick < start_ns);
    let i1 = book.ts_ns.partition_point(|&tick| tick < end_ns);
    let side = if direction == 1 { &book.bid } else { &book.ask };
    let chosen = if i0 < i1 {
        // numpy argmin keeps the first of equal distances.
        let mut best = i0;
        let mut best_distance = (side[i0] - level).abs();
        for (offset, price) in side[i0..i1].iter().enumerate().skip(1) {
            let distance = (price - level).abs();
            if distance < best_distance {
                best = i0 + offset;
                best_distance = distance;
            }
        }
        best
    } else {
        let mut candidates: Vec<(i64, usize)> = Vec::new();
        if i1 < book.ts_ns.len() {
            candidates.push((book.ts_ns[i1] - end_ns, i1));
        }
        if let Some(before) = i0.checked_sub(1) {
            let eligible = earliest_ns.is_none_or(|earliest| book.ts_ns[before] >= earliest);
            if eligible {
                candidates.push((start_ns - book.ts_ns[before], before));
            }
        }
        if let Some(max_gap) = max_gap_ns {
            candidates.retain(|(gap, _)| *gap <= max_gap);
        }
        match candidates.into_iter().min() {
            Some((_, index)) => index,
            None => return Ok(None),
        }
    };
    Ok(Some(Quote {
        bid: book.bid[chosen],
        ask: book.ask[chosen],
    }))
}

/// The executable quote of a stop or target that the bar's OHLC reached with no crossing tick
/// (`TradingEnv._untriggered_level_quote`). `Ok(None)` outside tick mode, and when the book has no
/// eligible tick (the caller then prices at the bar). Tick mode without a book is an error.
#[allow(clippy::too_many_arguments)]
pub fn untriggered_level_quote(
    tick_mode: bool,
    book: Option<&TickBook>,
    bar_time_ns: i64,
    direction: i8,
    level: f64,
    entry_ns: Option<i64>,
    max_wait_ns: i64,
    bar_minutes: i64,
    cost: &ProtectiveCost,
) -> Result<Option<Quote>, BrokerError> {
    if !tick_mode {
        return Ok(None);
    }
    let book = book.ok_or(BrokerError::TickBookRequired)?;
    let Some(quote) = nearest_exit_tick_quote(
        book,
        bar_time_ns,
        direction,
        level,
        bar_minutes,
        entry_ns,
        Some(max_wait_ns),
    )?
    else {
        return Ok(None);
    };
    let exit_price = if direction == 1 { quote.bid } else { quote.ask };
    let tick_is_worse = if direction == 1 {
        exit_price <= level
    } else {
        exit_price >= level
    };
    if !tick_is_worse {
        // The nearest tick is better than the level, so pricing at it would turn a stop into a gain.
        return Ok(Some(protective_level_fill_quote(direction, level, cost)?));
    }
    Ok(Some(quote))
}
