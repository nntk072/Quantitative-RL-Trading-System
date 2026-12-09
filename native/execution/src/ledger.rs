//! Ledger entries: the auditable record of every order outcome, fill and mark, in clock order.
//!
//! Every entry carries the account snapshot after its action (cash, gross realized PnL, signed
//! position). Only mark entries carry equity, because equity is defined at a mark quote.

use qrl_domain::units::Side;

use crate::clock::EventKey;

/// What happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    /// An entry order was admitted to the pending lifecycle.
    Accepted,
    /// An order was refused before any fill (lot constraint).
    Rejected,
    /// A pending order was cancelled by the engine (protection, data end or position closed).
    Cancelled,
    /// A pending order was not filled before its expiry.
    Expired,
    /// A fill against an order, entry or exit.
    Fill,
    /// The account was valued at the event's close quote.
    Mark,
}

/// Why it happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    None,
    /// Requested lots outside the lot rule.
    LotConstraint,
    /// A protective level was on the wrong side of the executable entry price.
    ProtectionSide,
    /// The entry's fill from flat needs more margin than the account's equity (`insufficient_margin`).
    InsufficientMargin,
    /// The order was not filled before its expiry.
    Expired,
    /// The data ended with the entry still pending.
    TerminalNoFill,
    /// The position was closed while an entry remained pending.
    PositionClosed,
    EntryFill,
    StopLoss,
    TakeProfit,
    ForcedExit,
    /// A close requested by the exit layer, at the last processed bar's close quote.
    ManualClose,
    TerminalClose,
    /// The EMA-21 exit of `_maybe_ema_exit`, at the processed bar's close quote (D-70).
    EmaExit,
    /// A resting limit was cancelled at the session boundary before it filled (`block_overnight`).
    SessionEndBeforeFill,
    /// The stale-progress close of `_apply_position_guards` on an end-of-day bar (`eod_close`, reason `stale`).
    EodStale,
    /// A resting limit cancelled when a non-episodic breach blocks the session (`session_blocked_before_limit_fill`).
    SessionBlockedBeforeFill,
}

/// One ledger record. Prices are ticks, cash, fees and PnL are cents, quantities are lot steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LedgerEntry {
    pub key: EventKey,
    pub kind: EntryKind,
    pub reason: Reason,
    pub order_id: Option<u64>,
    pub side: Option<Side>,
    pub price_ticks: Option<i64>,
    /// Lot steps of the order, fill or cancelled remainder; zero for a mark.
    pub lots: i64,
    pub fee_cents: i64,
    pub cash_cents: i64,
    pub realized_gross_cents: i64,
    pub position_lots: i64,
    /// Equity at the mark quote, present only on mark entries.
    pub equity_cents: Option<i64>,
    /// True when the bar touched both the stop and a target and the order of the touches is
    /// unknown. Only the conservative interval mode sets it.
    pub ambiguous: bool,
    /// Conservative interval mode only: realized gross PnL of the target-first outcome minus the
    /// booked stop-first outcome, for an ambiguous bar. Positive means the adverse booking gave up
    /// that much gross PnL.
    pub alt_realized_delta_cents: Option<i64>,
}
