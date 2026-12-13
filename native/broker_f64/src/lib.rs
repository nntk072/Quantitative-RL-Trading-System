//! Float broker and account arithmetic of the native trading path (D-8).
//!
//! Mirrors `trading/execution/broker.py` (`Broker.open_position`, `close_position`,
//! `mark_to_market`, `required_margin`, `CostModel.fill_price` and `total_cost`) and the balance and
//! equity updates of `trading/account/account_state.py` (`close_trade`, `update_equity`). Every
//! expression keeps the Python operand order, so the results agree with Python bit for bit. The
//! refusals match the Python guards: an invalid side or size opens nothing, and an invalid quote is
//! an error before any account mutation.
//!
//! The daily-loss counters and the session anchors are account-lifecycle state, not broker state,
//! and are not part of this crate.

/// Bid and ask of one executable quote.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quote {
    pub bid: f64,
    pub ask: f64,
}

/// Explicit transaction costs and the value of one price unit (`CostModel`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostModel {
    pub commission_per_lot: f64,
    pub point_value: f64,
}

/// Broker parameters (`Broker`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Broker {
    pub margin_pct: f64,
    pub contract_size: f64,
    pub cost: CostModel,
}

/// Balance, equity and unrealised P&L of the account (`AccountState`, the fields the broker moves).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Account {
    pub balance: f64,
    pub equity: f64,
    pub open_pnl: f64,
}

/// An open position (`Position`, the fields the broker reads and writes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position {
    /// +1 long, -1 short.
    pub direction: i8,
    /// Remaining lots.
    pub size: f64,
    pub entry_price: f64,
    pub margin_used: f64,
    pub mark_price: f64,
}

/// A Python `ValueError` raised by the broker or the account.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrokerError {
    /// Bid or ask is non-finite, non-positive, or the ask is below the bid.
    InvalidQuote,
    /// A direction other than +1 or -1 reached the fill price.
    InvalidDirection,
    /// A position with no remaining quantity was closed.
    NoRemainingQuantity,
    /// A requested close quantity was non-finite or not positive.
    InvalidCloseSize,
    /// A balance or equity became non-finite.
    NonFinite,
    /// A tick book with unequal arrays or decreasing timestamps.
    InvalidTickBook,
    /// A tick slippage that is non-finite or negative.
    InvalidSlippage,
    /// Tick execution is on but no tick book is available (`TickExecutionUnavailable`).
    TickBookRequired,
    /// A session window or instant outside the calendar's domain.
    InvalidSession,
    /// A sampled order latency that is negative.
    InvalidLatency,
    /// A stop-management input outside its domain (negative buffer or favourable excursion, or an
    /// initial stop on the favourable side of entry).
    InvalidStop,
}

pub mod bar_exit;
pub mod entry_geometry;
pub mod ftmo_clock;
pub mod guardrails;
pub mod legacy_clock;
pub mod lifecycle;
pub mod ny_calendar;
pub mod position_guards;
pub mod risk_budget;
pub mod sl_mode;
pub mod stop_management;
pub mod target_close;
pub mod tick_execution;
pub mod tick_exit;
pub mod tp_trailing;

/// Remaining quantity at or below this is a closed position (`close_position`).
const CLOSED_EPSILON: f64 = 1e-9;

fn finite(value: f64) -> Result<f64, BrokerError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(BrokerError::NonFinite)
    }
}

/// Refuses impossible or non-finite executable prices (`_validate_quote`).
fn validate_quote(quote: Quote) -> Result<Quote, BrokerError> {
    if !quote.bid.is_finite() || !quote.ask.is_finite() || quote.bid <= 0.0 || quote.ask < quote.bid
    {
        return Err(BrokerError::InvalidQuote);
    }
    Ok(quote)
}

impl CostModel {
    /// Explicit broker fees of one side: commission only (`total_cost`).
    pub fn total_cost(&self, lots: f64) -> f64 {
        self.commission_per_lot * lots
    }

    /// Long fills at the ask, short at the bid (`fill_price`).
    pub fn fill_price(&self, quote: Quote, direction: i8) -> Result<f64, BrokerError> {
        match direction {
            1 => Ok(quote.ask),
            -1 => Ok(quote.bid),
            _ => Err(BrokerError::InvalidDirection),
        }
    }
}

impl Broker {
    /// Margin of a position: `price * lots * contract_size * margin_pct` (`required_margin`).
    pub fn required_margin(&self, price: f64, lots: f64) -> f64 {
        price * lots * self.contract_size * self.margin_pct
    }

    /// Unrealised P&L at a price: `(mark - entry) * direction * size * contract * point`.
    fn unrealised(&self, mark: f64, position: &Position) -> f64 {
        (mark - position.entry_price)
            * f64::from(position.direction)
            * position.size
            * self.contract_size
            * self.cost.point_value
    }

    /// Opens a position (`open_position`). `Ok(None)` when the side or size is invalid, or the
    /// equity does not cover the margin; the account is then unchanged.
    pub fn open_position(
        &self,
        account: &mut Account,
        quote: Quote,
        lots: f64,
        direction: i8,
    ) -> Result<Option<Position>, BrokerError> {
        if !(direction == 1 || direction == -1) || !lots.is_finite() || lots <= 0.0 {
            return Ok(None);
        }
        let quote = validate_quote(quote)?;
        let fill = self.cost.fill_price(quote, direction)?;
        let margin = self.required_margin(fill, lots);
        if account.equity < margin {
            return Ok(None);
        }
        let cost = self.cost.total_cost(lots);
        account.balance -= cost;
        finite(account.balance)?;
        Ok(Some(Position {
            direction,
            size: lots,
            entry_price: fill,
            margin_used: margin,
            mark_price: fill,
        }))
    }

    /// Closes all or part of a position and returns `(pnl, fill)` (`close_position`).
    pub fn close_position(
        &self,
        account: &mut Account,
        position: &mut Position,
        quote: Quote,
        size: Option<f64>,
    ) -> Result<(f64, f64), BrokerError> {
        if !position.size.is_finite() || position.size <= 0.0 {
            return Err(BrokerError::NoRemainingQuantity);
        }
        if let Some(requested) = size {
            if !requested.is_finite() || requested <= 0.0 {
                return Err(BrokerError::InvalidCloseSize);
            }
        }
        let quote = validate_quote(quote)?;
        let fill = self.cost.fill_price(quote, -position.direction)?;
        let close_size = match size {
            None => position.size,
            Some(requested) => requested.min(position.size),
        };
        let cost = self.cost.total_cost(close_size);
        let pnl = (fill - position.entry_price)
            * f64::from(position.direction)
            * close_size
            * self.contract_size
            * self.cost.point_value
            - cost;
        close_trade(account, pnl)?;
        position.size -= close_size;
        if position.size <= CLOSED_EPSILON {
            position.size = 0.0;
            position.margin_used = 0.0;
        } else {
            position.margin_used = self.required_margin(position.entry_price, position.size);
            self.mark_to_market(account, position, quote)?;
        }
        Ok((pnl, fill))
    }

    /// Values an open position at its close side and updates the account (`mark_to_market`).
    pub fn mark_to_market(
        &self,
        account: &mut Account,
        position: &mut Position,
        quote: Quote,
    ) -> Result<f64, BrokerError> {
        let quote = validate_quote(quote)?;
        let mark = if position.direction == 1 {
            quote.bid
        } else {
            quote.ask
        };
        position.mark_price = mark;
        let unrealised = self.unrealised(mark, position);
        update_equity(account, unrealised)?;
        Ok(unrealised)
    }
}

/// Realises a closed trade's P&L into the balance (`AccountState.close_trade`). Equity is reset to
/// the balance and the open P&L to zero, as the Python account does.
pub fn close_trade(account: &mut Account, pnl: f64) -> Result<(), BrokerError> {
    let pnl = finite(pnl)?;
    let balance = account.balance + pnl;
    finite(balance)?;
    account.balance = balance;
    account.open_pnl = 0.0;
    account.equity = account.balance;
    Ok(())
}

/// Sets equity from the balance and the open P&L (`AccountState.update_equity`).
pub fn update_equity(account: &mut Account, open_pnl: f64) -> Result<(), BrokerError> {
    let open_pnl = finite(open_pnl)?;
    let equity = account.balance + open_pnl;
    finite(equity)?;
    account.open_pnl = open_pnl;
    account.equity = equity;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn broker() -> Broker {
        Broker {
            margin_pct: 0.02,
            contract_size: 1.0,
            cost: CostModel {
                commission_per_lot: 0.5,
                point_value: 1.0,
            },
        }
    }

    #[test]
    fn long_fills_at_ask_and_pays_commission_on_the_balance_only() {
        let mut account = Account {
            balance: 100_000.0,
            equity: 100_000.0,
            open_pnl: 0.0,
        };
        let quote = Quote {
            bid: 20000.0,
            ask: 20000.6,
        };
        let position = broker()
            .open_position(&mut account, quote, 2.0, 1)
            .expect("valid quote")
            .expect("margin covered");
        assert_eq!(position.entry_price, 20000.6);
        assert_eq!(account.balance, 100_000.0 - 1.0);
        // The open does not revalue equity: only the balance moves, as in Python.
        assert_eq!(account.equity, 100_000.0);
    }

    #[test]
    fn invalid_side_and_size_open_nothing_and_leave_the_account_unchanged() {
        let mut account = Account {
            balance: 1.0,
            equity: 1.0,
            open_pnl: 0.0,
        };
        let quote = Quote { bid: 1.0, ask: 1.0 };
        assert_eq!(
            broker().open_position(&mut account, quote, 1.0, 0),
            Ok(None)
        );
        assert_eq!(
            broker().open_position(&mut account, quote, -1.0, 1),
            Ok(None)
        );
        assert_eq!(account.balance, 1.0);
    }

    #[test]
    fn impossible_quote_is_an_error_before_any_mutation() {
        let mut account = Account {
            balance: 100.0,
            equity: 100.0,
            open_pnl: 0.0,
        };
        let crossed = Quote { bid: 2.0, ask: 1.0 };
        assert_eq!(
            broker().open_position(&mut account, crossed, 1.0, 1),
            Err(BrokerError::InvalidQuote)
        );
        assert_eq!(account.balance, 100.0);
    }

    #[test]
    fn partial_close_keeps_the_remainder_marked_at_its_close_side() {
        let mut account = Account {
            balance: 100_000.0,
            equity: 100_000.0,
            open_pnl: 0.0,
        };
        let entry = Quote {
            bid: 100.0,
            ask: 100.0,
        };
        let mut position = broker()
            .open_position(&mut account, entry, 4.0, 1)
            .expect("valid")
            .expect("margin");
        let later = Quote {
            bid: 110.0,
            ask: 110.5,
        };
        let (pnl, fill) = broker()
            .close_position(&mut account, &mut position, later, Some(1.0))
            .expect("valid close");
        assert_eq!(fill, 110.0, "a long closes at the bid");
        assert_eq!(pnl, (110.0 - 100.0) * 1.0 - 0.5);
        assert_eq!(position.size, 3.0);
        assert_eq!(
            position.mark_price, 110.0,
            "the remainder is marked at the bid"
        );
    }
}
