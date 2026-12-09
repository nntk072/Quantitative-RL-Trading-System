//! Market events: OHLC bars and bid/ask quotes, both in integer price ticks.
//!
//! Bar OHLC is bid based, as in the MT5 export: the close is the bid and the ask is the bid plus
//! the bar's spread. A bar carries no intrabar path. Its high and low say that a level was
//! reached during the bar, not when, so the bar cannot establish the order of two touches.

use crate::clock::EventKey;
use crate::ExecError;

/// One completed OHLC bar. `key.time_ns` is the bar's open time; `close_time_ns` is its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarEvent {
    pub key: EventKey,
    pub close_time_ns: i64,
    pub open: i64,
    pub high: i64,
    pub low: i64,
    pub close: i64,
    /// Recorded spread in ticks; `None` means the configured default spread applies.
    pub spread_ticks: Option<i64>,
}

/// One observed bid/ask quote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuoteEvent {
    pub key: EventKey,
    pub bid: i64,
    pub ask: i64,
}

/// A market event in one of the two data representations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarketEvent {
    Bar(BarEvent),
    Quote(QuoteEvent),
}

impl MarketEvent {
    /// The clock key of the event.
    pub const fn key(&self) -> EventKey {
        match self {
            MarketEvent::Bar(bar) => bar.key,
            MarketEvent::Quote(quote) => quote.key,
        }
    }

    /// The timestamp used for time-based rules: the bar open or the quote time.
    pub const fn time_ns(&self) -> i64 {
        self.key().time_ns
    }

    /// Checks the representation invariants of the event. Prices must be positive and OHLC
    /// bounds must hold; a bar must close after it opens; a spread must not be negative.
    pub fn validate(&self) -> Result<(), ExecError> {
        match self {
            MarketEvent::Bar(bar) => {
                if bar.low <= 0 {
                    return Err(ExecError::InvalidEvent("bar prices must be positive ticks"));
                }
                if bar.low > bar.high
                    || bar.low > bar.open.min(bar.close)
                    || bar.high < bar.open.max(bar.close)
                {
                    return Err(ExecError::InvalidEvent("bar OHLC bounds are violated"));
                }
                if bar.close_time_ns <= bar.key.time_ns {
                    return Err(ExecError::InvalidEvent("bar must close after it opens"));
                }
                if matches!(bar.spread_ticks, Some(spread) if spread < 0) {
                    return Err(ExecError::InvalidEvent("bar spread must not be negative"));
                }
                Ok(())
            }
            MarketEvent::Quote(quote) => {
                if quote.bid <= 0 || quote.ask < quote.bid {
                    return Err(ExecError::InvalidEvent(
                        "quote requires positive bid and ask >= bid",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// A pull source of market events. The engine validates order and content on admission, so a
/// source need not sort or deduplicate.
pub trait MarketEventSource {
    /// The next event, or `None` when the source is exhausted.
    fn next_event(&mut self) -> Result<Option<MarketEvent>, ExecError>;
}

/// An in-memory source over a fixed tape, yielding events in the order they were given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceSource {
    events: Vec<MarketEvent>,
    next: usize,
}

impl SliceSource {
    pub fn new(events: Vec<MarketEvent>) -> Self {
        Self { events, next: 0 }
    }
}

impl MarketEventSource for SliceSource {
    fn next_event(&mut self) -> Result<Option<MarketEvent>, ExecError> {
        let event = self.events.get(self.next).copied();
        if event.is_some() {
            self.next += 1;
        }
        Ok(event)
    }
}
