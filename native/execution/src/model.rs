//! Execution models: how a market event is turned into the quotes the engine executes against.
//!
//! A model answers four questions for an event: the quote a market order fills against (the
//! open quote), the quote the event is marked and terminally valued at (the close quote), and
//! the price range the exit side of a position can reach on the event. The engine owns the
//! ordering of stops, targets, forced exits and marks; the model owns only the data semantics.
//!
//! Bar semantics follow the Python backtest. MT5 OHLC is bid based, so the exit side of a short
//! position transacts on `low + spread` and `high + spread`. A bar does not reveal intrabar order.

use qrl_domain::units::Side;

use crate::config::ExecutionMode;
use crate::market::MarketEvent;
use crate::ExecError;

/// A bid/ask pair in integer ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quote {
    pub bid: i64,
    pub ask: i64,
}

/// The executable price of a market order on `side`: a buy transacts at the ask, a sell at the bid.
pub const fn executable(side: Side, quote: Quote) -> i64 {
    match side {
        Side::Buy => quote.ask,
        Side::Sell => quote.bid,
    }
}

/// Moves an executable price adversely: a buy pays more, a sell receives less.
pub const fn adverse(side: Side, price: i64, slippage_ticks: i64) -> i64 {
    match side {
        Side::Buy => price + slippage_ticks,
        Side::Sell => price - slippage_ticks,
    }
}

/// The data semantics of one execution mode.
pub trait ExecutionModel: std::fmt::Debug + Send {
    /// The mode this model implements.
    fn mode(&self) -> ExecutionMode;

    /// Whether the model consumes this event representation.
    fn accepts(&self, event: &MarketEvent) -> bool;

    /// The quote at which a market order that becomes executable on `event` fills.
    fn open_quote(&self, event: &MarketEvent) -> Result<Quote, ExecError>;

    /// The quote at which `event` is marked and at which terminal liquidation values.
    fn close_quote(&self, event: &MarketEvent) -> Result<Quote, ExecError>;

    /// The `(low, high)` price range an exit on `exit_side` can reach during `event`.
    fn exit_range(&self, event: &MarketEvent, exit_side: Side) -> Result<(i64, i64), ExecError>;
}

/// Bar data with a fixed stop-first convention, or with ambiguity bounds (the conservative
/// interval mode). Both share the same bar semantics; only the ambiguity handling differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarModel {
    mode: ExecutionMode,
    default_spread_ticks: i64,
}

impl BarModel {
    pub const fn new(mode: ExecutionMode, default_spread_ticks: i64) -> Self {
        Self {
            mode,
            default_spread_ticks,
        }
    }

    fn spread(&self, bar: &crate::market::BarEvent) -> i64 {
        bar.spread_ticks.unwrap_or(self.default_spread_ticks)
    }
}

impl ExecutionModel for BarModel {
    fn mode(&self) -> ExecutionMode {
        self.mode
    }

    fn accepts(&self, event: &MarketEvent) -> bool {
        matches!(event, MarketEvent::Bar(_))
    }

    fn open_quote(&self, event: &MarketEvent) -> Result<Quote, ExecError> {
        match event {
            MarketEvent::Bar(bar) => Ok(Quote {
                bid: bar.open,
                ask: bar.open + self.spread(bar),
            }),
            MarketEvent::Quote(_) => Err(ExecError::InvalidEvent("bar model received a quote")),
        }
    }

    fn close_quote(&self, event: &MarketEvent) -> Result<Quote, ExecError> {
        match event {
            MarketEvent::Bar(bar) => Ok(Quote {
                bid: bar.close,
                ask: bar.close + self.spread(bar),
            }),
            MarketEvent::Quote(_) => Err(ExecError::InvalidEvent("bar model received a quote")),
        }
    }

    fn exit_range(&self, event: &MarketEvent, exit_side: Side) -> Result<(i64, i64), ExecError> {
        match event {
            MarketEvent::Bar(bar) => match exit_side {
                Side::Sell => Ok((bar.low, bar.high)),
                Side::Buy => {
                    let spread = self.spread(bar);
                    Ok((bar.low + spread, bar.high + spread))
                }
            },
            MarketEvent::Quote(_) => Err(ExecError::InvalidEvent("bar model received a quote")),
        }
    }
}

/// Observed bid/ask quotes. The executable side is the observed one, and there is no range
/// within an event: a quote is a point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuoteModel;

impl ExecutionModel for QuoteModel {
    fn mode(&self) -> ExecutionMode {
        ExecutionMode::QuoteReplay
    }

    fn accepts(&self, event: &MarketEvent) -> bool {
        matches!(event, MarketEvent::Quote(_))
    }

    fn open_quote(&self, event: &MarketEvent) -> Result<Quote, ExecError> {
        match event {
            MarketEvent::Quote(quote) => Ok(Quote {
                bid: quote.bid,
                ask: quote.ask,
            }),
            MarketEvent::Bar(_) => Err(ExecError::InvalidEvent("quote model received a bar")),
        }
    }

    fn close_quote(&self, event: &MarketEvent) -> Result<Quote, ExecError> {
        self.open_quote(event)
    }

    fn exit_range(&self, event: &MarketEvent, exit_side: Side) -> Result<(i64, i64), ExecError> {
        let quote = self.open_quote(event)?;
        let price = executable(exit_side, quote);
        Ok((price, price))
    }
}

/// Builds the model for a configuration.
pub fn model_for(mode: ExecutionMode, default_spread_ticks: i64) -> Box<dyn ExecutionModel> {
    match mode {
        ExecutionMode::BarReference | ExecutionMode::ConservativeInterval => {
            Box::new(BarModel::new(mode, default_spread_ticks))
        }
        ExecutionMode::QuoteReplay => Box::new(QuoteModel),
    }
}
