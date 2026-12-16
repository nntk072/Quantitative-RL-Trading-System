//! The execution engine: one instrument, one position, pending entries, protective exits.
//!
//! Order of work for one market event (the same for every mode):
//! 1. admit the event on the clock; the key must be strictly after the last admitted key;
//! 2. expire a pending entry whose expiry is before the event time;
//! 3. fill the pending entry at the event's open quote, or cancel it if a protective level is on
//!    the wrong side of the executable price;
//! 4. apply protection to the open position: the stop first, then the targets nearest first;
//! 5. apply a forced exit if one is due at this event time;
//! 6. mark the account at the event's close quote.
//!
//! A submission made after an event is keyed after it, so it can first execute on a later event.
//! This is the decision boundary: features known at a bar close act on the next bar's open.
//!
//! Faults: an error raised after the clock admitted a key leaves the engine partially updated, so
//! the engine is marked faulted and refuses further calls. The ledger up to that point stays
//! readable. Errors raised before admission (malformed events, clock regression, invalid
//! submissions) change nothing.

use qrl_domain::units::Side;
use qrl_domain::{Account, Fill, Order, OrderIntent, OrderState, Price, Quantity};

use crate::clock::{EventClock, EventKey};
use crate::config::{ExecutionConfig, TerminalPolicy};
use crate::ledger::{EntryKind, LedgerEntry, Reason};
use crate::market::{BarEvent, MarketEvent};
use crate::model::{adverse, executable, model_for, ExecutionModel, Quote};
use crate::{checked_add, ExecError};

/// A take-profit level and the lot steps it closes when touched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub ticks: i64,
    pub lots: i64,
}

/// Protective levels attached to an entry, and an optional forced-exit time.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Protection {
    /// Stop price in ticks. A long stops below the entry, a short above it.
    pub stop_ticks: Option<i64>,
    /// Targets nearest first: ascending for a long, descending for a short.
    pub targets: Vec<Target>,
    /// Close whatever remains at the first market event at or after this time.
    pub forced_exit_at_ns: Option<i64>,
    /// A single take-profit at the first fill from flat: the fill price plus `rr` times the distance from
    /// the fill to the stop, rounded to the nearest tick (Python `compute_sl_tp_from_structure`). It covers
    /// the whole entry. Needs a stop, and replaces `targets` at the fill.
    pub rr_target: Option<f64>,
}

/// An entry submitted after an event. `key` must be after the last admitted key.
#[derive(Debug, Clone, PartialEq)]
pub struct EntryRequest {
    pub key: EventKey,
    pub side: Side,
    pub lots: i64,
    /// A pending entry is cancelled at the first event whose time is after this instant.
    pub expires_at_ns: Option<i64>,
    pub protection: Protection,
    /// A resting limit entry. Its fill and its expiry are resolved by the caller from the quote data
    /// (`fill_limit_at`, `cancel_pending_at`); the bar path neither fills nor expires it.
    pub limit: Option<LimitEntry>,
}

/// A resting buy or sell limit: a buy fills at an ask at or below `price_ticks` (strictly below when
/// `require_trade_through`), a sell at a bid at or above it (strictly above under trade-through).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LimitEntry {
    pub price_ticks: i64,
    pub require_trade_through: bool,
}

#[derive(Debug)]
struct PendingEntry {
    order: Order,
    expires_at_ns: Option<i64>,
    protection: Protection,
    limit: Option<LimitEntry>,
}

/// A fill that closes lots of the open position.
#[derive(Debug, Clone, Copy)]
struct Exit {
    side: Side,
    lots: i64,
    price_ticks: i64,
    reason: Reason,
    ambiguous: bool,
    alt_realized_delta_cents: Option<i64>,
}

/// Deterministic execution of one instrument under an [`ExecutionConfig`].
#[derive(Debug)]
pub struct ExecutionEngine {
    config: ExecutionConfig,
    model: Box<dyn ExecutionModel>,
    clock: EventClock,
    account: Account,
    pending: Option<PendingEntry>,
    active: Option<Protection>,
    ledger: Vec<LedgerEntry>,
    next_order_id: u64,
    last_event: Option<MarketEvent>,
    finished: bool,
    faulted: bool,
    /// When set, the caller fills market entries at quotes it resolved (`fill_market_entry_at`), so the bar path
    /// must not fill them at the bar open. Off by default.
    external_market_fills: bool,
    /// The quote the next mark uses in place of the processed event's close: the decision bar's close, which
    /// Python marks before the next bar's fills. Taken by the mark.
    decision_quote: Option<Quote>,
    /// The quote of an entry filled since the last mark. Python marks an entry at its fill quote, so the next mark
    /// uses it. Taken by the mark, or by a tick-execution fill that marks itself.
    entry_fill_quote: Option<Quote>,
    /// Margin of one tick of one native lot step, in cents: `tick * lot_step * contract_size * margin_pct * 100`. An entry
    /// that opens from flat needs `price * lots` of this, and is refused when the equity is below it (`insufficient_margin`,
    /// `trading/execution/broker.py` `open_position`). None models no margin requirement.
    margin_cents_per_tick_per_lot: Option<f64>,
}

impl ExecutionEngine {
    /// Builds an engine for a validated configuration.
    pub fn new(config: ExecutionConfig) -> Result<Self, ExecError> {
        config.validate()?;
        Ok(Self {
            model: model_for(config.mode, config.default_spread_ticks),
            account: Account::new(config.starting_cash_cents)?,
            config,
            clock: EventClock::new(),
            pending: None,
            active: None,
            ledger: Vec::new(),
            next_order_id: 1,
            last_event: None,
            finished: false,
            faulted: false,
            external_market_fills: false,
            decision_quote: None,
            entry_fill_quote: None,
            margin_cents_per_tick_per_lot: None,
        })
    }

    /// Sets the margin requirement of an entry from flat (see `margin_cents_per_tick_per_lot`).
    pub fn set_margin_cents_per_tick_per_lot(&mut self, value: Option<f64>) {
        self.margin_cents_per_tick_per_lot = value;
    }

    /// Whether an entry of `lots` filled at `price` from flat is refused for margin: the equity at the fill quote is below
    /// the required margin (`broker.open_position`, `acc.equity < margin`).
    fn insufficient_margin(&self, price: i64, lots: i64, quote: Quote) -> Result<bool, ExecError> {
        let Some(per_tick_per_lot) = self.margin_cents_per_tick_per_lot else {
            return Ok(false);
        };
        let margin = price as f64 * lots as f64 * per_tick_per_lot;
        Ok((self.equity_at(quote)? as f64) < margin)
    }

    /// Hands market-entry fills to the caller (`fill_market_entry_at`). Refused once the clock has admitted an item,
    /// so the mode cannot change between events.
    pub fn set_external_market_fills(&mut self, external: bool) -> Result<(), ExecError> {
        self.ensure_usable()?;
        if self.clock.last().is_some() {
            return Err(ExecError::InvalidSubmission(
                "the market-fill mode is set before the first event",
            ));
        }
        self.external_market_fills = external;
        Ok(())
    }

    /// Whether market entries are filled by the caller rather than at the bar open.
    pub fn external_market_fills(&self) -> bool {
        self.external_market_fills
    }

    /// Whether a market entry (not a resting limit) is pending.
    pub fn has_pending_market(&self) -> bool {
        matches!(&self.pending, Some(pending) if pending.limit.is_none())
    }

    /// The configuration the engine was built with.
    pub fn config(&self) -> &ExecutionConfig {
        &self.config
    }

    /// The account after every processed action.
    pub fn account(&self) -> &Account {
        &self.account
    }

    /// The ledger in clock order.
    pub fn ledger(&self) -> &[LedgerEntry] {
        &self.ledger
    }

    /// Moves the active stop of the open position to `stop_ticks` (an absolute price in ticks). The move is
    /// not a ledger event. Refused when the account is flat or the position has no protection.
    pub fn set_stop_ticks(&mut self, stop_ticks: i64) -> Result<(), ExecError> {
        self.ensure_usable()?;
        if self.account.position().lots() == 0 {
            return Err(ExecError::InvalidSubmission("no open position to protect"));
        }
        match self.active.as_mut() {
            Some(protection) => {
                protection.stop_ticks = Some(stop_ticks);
                Ok(())
            }
            None => Err(ExecError::InvalidSubmission(
                "the open position has no protection",
            )),
        }
    }

    /// Moves the nearest take-profit level of the open position to `target_ticks` (an absolute price in ticks).
    /// Like `set_stop_ticks`, the move is not a ledger event. Refused when flat or the position has no target.
    pub fn set_target_ticks(&mut self, target_ticks: i64) -> Result<(), ExecError> {
        self.ensure_usable()?;
        if self.account.position().lots() == 0 {
            return Err(ExecError::InvalidSubmission("no open position to protect"));
        }
        match self
            .active
            .as_mut()
            .and_then(|protection| protection.targets.first_mut())
        {
            Some(target) => {
                target.ticks = target_ticks;
                Ok(())
            }
            None => Err(ExecError::InvalidSubmission(
                "the open position has no take-profit level",
            )),
        }
    }

    /// The nearest remaining take-profit level of the open position, in ticks, or `None`.
    pub fn active_target_ticks(&self) -> Option<i64> {
        self.active
            .as_ref()
            .and_then(|protection| protection.targets.first().map(|target| target.ticks))
    }

    /// The protective targets of the open position, in submission order.
    pub fn active_targets(&self) -> &[Target] {
        self.active
            .as_ref()
            .map_or(&[], |protection| protection.targets.as_slice())
    }

    /// The active stop of the open position, in ticks, or `None` when flat or unprotected.
    pub fn active_stop_ticks(&self) -> Option<i64> {
        self.active
            .as_ref()
            .and_then(|protection| protection.stop_ticks)
    }

    /// Whether `finish` has run.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Submits an entry. Returns the order id. A lot-constraint violation is a recorded
    /// rejection, not an error: the order exists and is marked rejected in the ledger.
    pub fn submit(&mut self, request: EntryRequest) -> Result<u64, ExecError> {
        self.ensure_usable()?;
        if self.pending.is_some() || self.active.is_some() || self.account.position().lots() != 0 {
            return Err(ExecError::InvalidSubmission(
                "an entry is already pending or a position is open",
            ));
        }
        if request.lots <= 0 {
            return Err(ExecError::InvalidSubmission("entry lots must be positive"));
        }
        validate_protection_shape(request.side, request.lots, &request.protection)?;
        self.clock.admit(request.key)?;
        let outcome = self.admit_submission(request);
        self.fault_on_error(outcome)
    }

    /// The last key admitted on the clock (an event, a close or a fill), if any.
    pub fn last_key(&self) -> Option<EventKey> {
        self.clock.last()
    }

    /// Processes one market event.
    pub fn process(&mut self, event: MarketEvent) -> Result<(), ExecError> {
        self.ensure_usable()?;
        if !self.model.accepts(&event) {
            return Err(ExecError::InvalidEvent(
                "event representation is not accepted by this execution mode",
            ));
        }
        event.validate()?;
        self.clock.admit(event.key())?;
        self.last_event = Some(event);
        let outcome = self.advance(&event, true);
        self.fault_on_error(outcome)
    }

    /// Applies the bar-path protection of `event` to the open position without processing the event. `event` must be
    /// the last admitted one: its pending fills and mark came from `process_unprotected`, and its stop and targets are
    /// checked here, in the step that decides on the bar (Python `_check_sl_tp` on the decision bar).
    pub fn protect_at(&mut self, event: MarketEvent) -> Result<(), ExecError> {
        self.ensure_usable()?;
        if self.clock.last() != Some(event.key()) {
            return Err(ExecError::InvalidEvent(
                "protection needs the last admitted event",
            ));
        }
        event.validate()?;
        let outcome = self.apply_protection(&event);
        self.fault_on_error(outcome)
    }

    /// Applies the bar-path protection of `bar` when its range reaches the stop or a target, booked after the last
    /// admitted event. The tick path needs this: an entry filled on a tick of this bar admits a later key, so the bar's
    /// own key is no longer the last one. The bar's prices are unchanged; only its key moves.
    pub fn protect_bar_after_last(&mut self, bar: BarEvent) -> Result<(), ExecError> {
        self.ensure_usable()?;
        let key = match self.clock.last() {
            Some(last) => EventKey {
                time_ns: bar.key.time_ns.max(last.time_ns),
                seq: last
                    .seq
                    .checked_add(1)
                    .ok_or(ExecError::InvalidEvent("event sequence overflow"))?,
            },
            None => bar.key,
        };
        let event = MarketEvent::Bar(BarEvent { key, ..bar });
        event.validate()?;
        self.clock.admit(key)?;
        let outcome = self.apply_protection(&event);
        self.fault_on_error(outcome)
    }

    /// Processes one market event without the bar-path protection: the stop and targets are not applied
    /// to it. Used by the tick-execution mode, which resolves protective exits on the quote ticks instead.
    /// Pending fills, the forced exit and the mark are unchanged.
    pub fn process_unprotected(&mut self, event: MarketEvent) -> Result<(), ExecError> {
        self.ensure_usable()?;
        if !self.model.accepts(&event) {
            return Err(ExecError::InvalidEvent(
                "event representation is not accepted by this execution mode",
            ));
        }
        event.validate()?;
        self.clock.admit(event.key())?;
        self.last_event = Some(event);
        let outcome = self.advance(&event, false);
        self.fault_on_error(outcome)
    }

    /// Sets the quote the next event's mark uses (the decision bar's close), or clears it with `None`.
    pub fn set_decision_quote(&mut self, quote: Option<Quote>) {
        self.decision_quote = quote;
    }

    /// The close quote of `event` under this execution model.
    pub fn close_quote_of(&self, event: &MarketEvent) -> Result<Quote, ExecError> {
        self.model.close_quote(event)
    }

    /// Closes the open position at `quote` with the market slippage, keyed at `key` (which must be after
    /// the last admitted key). This is the tick-exit close: the quote is the first tick at or after the
    /// trigger. A flat account is a no-op.
    pub fn close_at_quote_at(
        &mut self,
        key: EventKey,
        quote: Quote,
        reason: Reason,
    ) -> Result<(), ExecError> {
        self.close_at_quote_with_slippage_at(key, quote, reason, self.config.market_slippage_ticks)
    }

    /// Closes the open position at `quote` with an explicit adverse slippage in ticks, keyed at `key`.
    /// Limit exits (take-profit) pass `0`; stop and market exits pass `min(adverse_vs_reference, cap)`.
    pub fn close_at_quote_with_slippage_at(
        &mut self,
        key: EventKey,
        quote: Quote,
        reason: Reason,
        slippage_ticks: i64,
    ) -> Result<(), ExecError> {
        self.ensure_usable()?;
        let lots = self.account.position().lots();
        if lots == 0 {
            return Ok(());
        }
        self.clock.admit(key)?;
        let exit_side = if lots > 0 { Side::Sell } else { Side::Buy };
        let price = adverse(exit_side, executable(exit_side, quote), slippage_ticks);
        let outcome = self
            .close(
                key,
                Exit {
                    side: exit_side,
                    lots: lots.abs(),
                    price_ticks: price,
                    reason,
                    ambiguous: false,
                    alt_realized_delta_cents: None,
                },
            )
            .and_then(|()| self.after_protective_close())
            .and_then(|()| self.mark_at(key, quote));
        self.fault_on_error(outcome)
    }

    /// Closes the open position at `next`'s open quote, with the market slippage, keyed just after the last
    /// processed event. A guard that fires on the processed bar books its exit here: production fills at the next
    /// bar's open and books the close on the trigger bar (D-67). A flat account is a no-op.
    pub fn close_at_next_open(
        &mut self,
        next: MarketEvent,
        reason: Reason,
    ) -> Result<(), ExecError> {
        self.ensure_usable()?;
        let lots = self.account.position().lots();
        if lots == 0 {
            return Ok(());
        }
        let last = self
            .last_event
            .ok_or(ExecError::InvalidSubmission("no event has been processed"))?
            .key();
        let key = EventKey {
            time_ns: last.time_ns,
            seq: last
                .seq
                .checked_add(1)
                .ok_or(ExecError::InvalidSubmission("event sequence overflow"))?,
        };
        self.clock.admit(key)?;
        let exit_side = if lots > 0 { Side::Sell } else { Side::Buy };
        let quote = self.model.open_quote(&next)?;
        let price = adverse(
            exit_side,
            executable(exit_side, quote),
            self.config.market_slippage_ticks,
        );
        let outcome = self
            .close(
                key,
                Exit {
                    side: exit_side,
                    lots: lots.abs(),
                    price_ticks: price,
                    reason,
                    ambiguous: false,
                    alt_realized_delta_cents: None,
                },
            )
            .and_then(|()| self.after_protective_close())
            .and_then(|()| self.mark_at(key, quote));
        self.fault_on_error(outcome)
    }

    /// Closes the open position at the last processed event's close quote, with the market slippage:
    /// a long sells at the bid, a short buys at the ask, each moved against the account by
    /// `market_slippage_ticks`. This is the Python `_close_at_quote(tick_fill=True)`. The close is keyed
    /// just after that event. A flat account is a no-op.
    pub fn close_at_last_quote(&mut self, reason: Reason) -> Result<(), ExecError> {
        self.ensure_usable()?;
        let lots = self.account.position().lots();
        if lots == 0 {
            return Ok(());
        }
        let event = self
            .last_event
            .ok_or(ExecError::InvalidSubmission("no event has been processed"))?;
        let last = event.key();
        let key = EventKey {
            time_ns: last.time_ns,
            seq: last
                .seq
                .checked_add(1)
                .ok_or(ExecError::InvalidSubmission("event sequence overflow"))?,
        };
        self.clock.admit(key)?;
        let outcome = self.close_at_quote_admitted(key, &event, lots, reason);
        self.fault_on_error(outcome)
    }

    fn close_at_quote_admitted(
        &mut self,
        key: EventKey,
        event: &MarketEvent,
        lots: i64,
        reason: Reason,
    ) -> Result<(), ExecError> {
        let exit_side = if lots > 0 { Side::Sell } else { Side::Buy };
        let quote = self.model.close_quote(event)?;
        let price = adverse(
            exit_side,
            executable(exit_side, quote),
            self.config.market_slippage_ticks,
        );
        self.close(
            key,
            Exit {
                side: exit_side,
                lots: lots.abs(),
                price_ticks: price,
                reason,
                ambiguous: false,
                alt_realized_delta_cents: None,
            },
        )?;
        self.after_protective_close()?;
        self.mark_at(key, quote)
    }

    /// Ends the run: cancels a pending entry, liquidates an open position if the terminal policy
    /// says so, and marks the account at the last event. Idempotent once it has succeeded.
    pub fn finish(&mut self) -> Result<(), ExecError> {
        self.ensure_not_faulted()?;
        if self.finished {
            return Ok(());
        }
        let outcome = self.wind_down();
        self.fault_on_error(outcome)
    }

    fn ensure_not_faulted(&self) -> Result<(), ExecError> {
        if self.faulted {
            Err(ExecError::InvalidSubmission(
                "engine is faulted after an error past admission",
            ))
        } else {
            Ok(())
        }
    }

    fn ensure_usable(&self) -> Result<(), ExecError> {
        self.ensure_not_faulted()?;
        if self.finished {
            return Err(ExecError::InvalidSubmission("engine has finished"));
        }
        Ok(())
    }

    fn fault_on_error<T>(&mut self, outcome: Result<T, ExecError>) -> Result<T, ExecError> {
        if outcome.is_err() {
            self.faulted = true;
        }
        outcome
    }

    fn tick_value(&self) -> i64 {
        self.config.cents_per_tick_per_lot
    }

    fn fee_for(&self, lots: i64) -> Result<i64, ExecError> {
        lots.checked_mul(self.config.commission_cents_per_lot)
            .ok_or(ExecError::Domain(qrl_domain::DomainError::Overflow))
    }

    fn next_id(&mut self) -> u64 {
        let id = self.next_order_id;
        self.next_order_id += 1;
        id
    }

    fn push(&mut self, kind: EntryKind, reason: Reason, draft: Draft) -> Result<(), ExecError> {
        let position = self.account.position();
        let equity_cents = match kind {
            EntryKind::Mark => Some(draft.equity_cents.unwrap_or(0)),
            _ => None,
        };
        self.ledger.push(LedgerEntry {
            key: draft.key,
            kind,
            reason,
            order_id: draft.order_id,
            side: draft.side,
            price_ticks: draft.price_ticks,
            lots: draft.lots,
            fee_cents: draft.fee_cents,
            cash_cents: self.account.cash_cents(),
            realized_gross_cents: position.realized_pnl_cents(),
            position_lots: position.lots(),
            equity_cents,
            ambiguous: draft.ambiguous,
            alt_realized_delta_cents: draft.alt_realized_delta_cents,
        });
        Ok(())
    }

    fn admit_submission(&mut self, request: EntryRequest) -> Result<u64, ExecError> {
        let id = self.next_id();
        let quantity = Quantity::from_lots(request.lots)?;
        let mut order = Order::new(
            id,
            OrderIntent {
                side: request.side,
                quantity,
            },
        );
        let key = request.key;
        if !self.config.lot_rule.admits(request.lots) {
            order.reject()?;
            self.push(
                EntryKind::Rejected,
                Reason::LotConstraint,
                Draft::order(key, id, request.side, request.lots),
            )?;
            return Ok(id);
        }
        order.accept()?;
        self.push(
            EntryKind::Accepted,
            Reason::None,
            Draft::order(key, id, request.side, request.lots),
        )?;
        self.pending = Some(PendingEntry {
            order,
            expires_at_ns: request.expires_at_ns,
            protection: request.protection,
            limit: request.limit,
        });
        Ok(id)
    }

    fn advance(&mut self, event: &MarketEvent, protected: bool) -> Result<(), ExecError> {
        self.expire_pending(event)?;
        self.fill_pending(event)?;
        if protected {
            self.apply_protection(event)?;
        }
        self.apply_forced_exit(event)?;
        self.mark(event)
    }

    fn expire_pending(&mut self, event: &MarketEvent) -> Result<(), ExecError> {
        let expired = matches!(
            &self.pending,
            Some(pending) if pending.limit.is_none()
                && pending.expires_at_ns.is_some_and(|expiry| event.time_ns() > expiry)
        );
        if !expired {
            return Ok(());
        }
        if let Some(mut pending) = self.pending.take() {
            pending.order.cancel()?;
            let draft = Draft::order(
                event.key(),
                pending.order.id(),
                pending.order.side(),
                pending.order.remaining_lots(),
            );
            self.push(EntryKind::Expired, Reason::Expired, draft)?;
        }
        Ok(())
    }

    fn fill_pending(&mut self, event: &MarketEvent) -> Result<(), ExecError> {
        let Some(pending) = self.pending.take() else {
            return Ok(());
        };
        if pending.limit.is_some() || self.external_market_fills {
            // A resting limit fills from the quote data the caller resolves, never at the bar open. A market entry
            // is filled by the caller when external fills are on.
            self.pending = Some(pending);
            return Ok(());
        }
        let open = self.model.open_quote(event)?;
        let price = executable(pending.order.side(), open);
        self.fill_entry_at(event.key(), pending, price, open)
    }

    /// Fills a resting limit entry at the executable quote the caller resolved for it, at `key`. The limit
    /// itself is checked by the caller against the same quote. Refused when no limit entry is pending.
    pub fn fill_limit_at(&mut self, key: EventKey, quote: Quote) -> Result<(), ExecError> {
        self.ensure_usable()?;
        self.clock.admit(key)?;
        let Some(mut pending) = self.pending.take() else {
            return Err(ExecError::InvalidSubmission("no entry is pending"));
        };
        if pending.limit.is_none() {
            self.pending = Some(pending);
            return Err(ExecError::InvalidSubmission(
                "the pending entry is not a limit",
            ));
        }
        let side = pending.order.side();
        // Production refuses a limit fill whose stop is on the wrong side of the untransacted quote (a buyer's bid, a
        // seller's ask: `sl_already_hit`). The engine's protection check below uses the executable price, so it
        // would miss a stop that lies between the bid and the ask.
        let untransacted = match side {
            Side::Buy => quote.bid,
            Side::Sell => quote.ask,
        };
        let stop_at_fill = pending
            .protection
            .stop_ticks
            .is_some_and(|stop| match side {
                Side::Buy => stop >= untransacted,
                Side::Sell => stop <= untransacted,
            });
        if self.account.position().lots() == 0 && stop_at_fill {
            pending.order.cancel()?;
            let draft = Draft::order(
                key,
                pending.order.id(),
                side,
                pending.order.remaining_lots(),
            );
            self.push(EntryKind::Cancelled, Reason::ProtectionSide, draft)?;
            return Ok(());
        }
        let price = executable(side, quote);
        let outcome = self
            .fill_entry_at(key, pending, price, quote)
            .and_then(|()| self.mark_entry_fill(key));
        self.fault_on_error(outcome)
    }

    /// Fills a pending market entry at `key` at the executable side of the tick quote the caller resolved for it
    /// (`TickBook::resolve_randomized`), in place of the bar open. Refused when no market entry is pending.
    pub fn fill_market_entry_at(&mut self, key: EventKey, quote: Quote) -> Result<(), ExecError> {
        self.ensure_usable()?;
        self.clock.admit(key)?;
        let Some(pending) = self.pending.take() else {
            return Err(ExecError::InvalidSubmission("no entry is pending"));
        };
        if pending.limit.is_some() {
            self.pending = Some(pending);
            return Err(ExecError::InvalidSubmission("the pending entry is a limit"));
        }
        let price = executable(pending.order.side(), quote);
        let outcome = self
            .fill_entry_at(key, pending, price, quote)
            .and_then(|()| self.mark_entry_fill(key));
        self.fault_on_error(outcome)
    }

    /// Cancels the pending entry at `key` with `reason` (a limit whose TTL ran out, or a session change).
    pub fn cancel_pending_at(&mut self, key: EventKey, reason: Reason) -> Result<(), ExecError> {
        self.ensure_usable()?;
        self.clock.admit(key)?;
        let Some(mut pending) = self.pending.take() else {
            return Ok(());
        };
        pending.order.cancel()?;
        let draft = Draft::order(
            key,
            pending.order.id(),
            pending.order.side(),
            pending.order.remaining_lots(),
        );
        self.push(EntryKind::Cancelled, reason, draft)
    }

    /// The pending limit entry's limit, expiry and side, for the caller to resolve its fill window.
    pub fn pending_limit(&self) -> Option<(LimitEntry, Option<i64>, Side)> {
        self.pending.as_ref().and_then(|pending| {
            pending
                .limit
                .map(|limit| (limit, pending.expires_at_ns, pending.order.side()))
        })
    }

    /// Fills a pending entry at `price` on the event `key`: the protection is validated once, against the first
    /// fill from flat; a remainder of an open entry keeps filling under the same protection.
    fn fill_entry_at(
        &mut self,
        key: EventKey,
        mut pending: PendingEntry,
        price: i64,
        quote: Quote,
    ) -> Result<(), ExecError> {
        let side = pending.order.side();
        // The protection is validated once, against the first fill of an entry from flat. A
        // remainder of an entry that is already open keeps filling under the same protection.
        let was_flat = self.account.position().lots() == 0;
        if was_flat && protection_violated(side, price, quote, &pending.protection) {
            pending.order.cancel()?;
            let draft = Draft::order(
                key,
                pending.order.id(),
                side,
                pending.order.remaining_lots(),
            );
            self.push(EntryKind::Cancelled, Reason::ProtectionSide, draft)?;
            return Ok(());
        }
        let remaining = pending.order.remaining_lots();
        let lots = self
            .config
            .liquidity_cap_lots
            .map_or(remaining, |cap| remaining.min(cap));
        if was_flat && self.insufficient_margin(price, lots, quote)? {
            pending.order.cancel()?;
            let draft = Draft::order(
                key,
                pending.order.id(),
                side,
                pending.order.remaining_lots(),
            );
            self.push(EntryKind::Cancelled, Reason::InsufficientMargin, draft)?;
            return Ok(());
        }
        let fill = Fill::new(
            pending.order.id(),
            side,
            Price::from_ticks(price)?,
            Quantity::from_lots(lots)?,
            self.fee_for(lots)?,
        )?;
        self.account.apply_fill(&fill, self.tick_value())?;
        pending.order.apply_fill(&fill)?;
        if was_flat {
            let mut protection = pending.protection.clone();
            if let (Some(rr), Some(stop)) = (protection.rr_target, protection.stop_ticks) {
                let risk = (price - stop).abs() as f64;
                let reach = (rr * risk).round() as i64;
                let target = match side {
                    Side::Buy => price + reach,
                    Side::Sell => price - reach,
                };
                protection.targets = vec![Target {
                    ticks: target,
                    lots: remaining,
                }];
            }
            self.active = Some(protection);
        }
        self.push(EntryKind::Fill, Reason::EntryFill, Draft::fill(key, &fill))?;
        // Python marks an entry at its fill quote (`_open_entry_position`): the next mark uses it.
        self.entry_fill_quote = Some(quote);
        if pending.order.state() != OrderState::Filled {
            self.pending = Some(pending);
        }
        Ok(())
    }

    fn apply_protection(&mut self, event: &MarketEvent) -> Result<(), ExecError> {
        let lots = self.account.position().lots();
        let Some(mut protection) = self.active.take() else {
            return Ok(());
        };
        if lots == 0 {
            return Ok(());
        }
        let exit_side = if lots > 0 { Side::Sell } else { Side::Buy };
        let (low, high) = self.model.exit_range(event, exit_side)?;
        let stop_touched = protection.stop_ticks.is_some_and(|stop| match exit_side {
            Side::Sell => low <= stop,
            Side::Buy => high >= stop,
        });
        let touched: Vec<usize> = protection
            .targets
            .iter()
            .enumerate()
            .filter(|(_, target)| {
                target.lots > 0
                    && match exit_side {
                        Side::Sell => high >= target.ticks,
                        Side::Buy => low <= target.ticks,
                    }
            })
            .map(|(index, _)| index)
            .collect();

        if let (true, Some(stop)) = (stop_touched, protection.stop_ticks) {
            let open = self.model.open_quote(event)?;
            let trigger = match exit_side {
                Side::Sell => stop.min(executable(Side::Sell, open)),
                Side::Buy => stop.max(executable(Side::Buy, open)),
            };
            let stop_price = adverse(exit_side, trigger, self.config.protective_slippage_ticks);
            let conservative =
                self.model.mode() == crate::config::ExecutionMode::ConservativeInterval;
            let ambiguous = conservative && !touched.is_empty();
            let mut alt = None;
            if ambiguous {
                alt = Some(self.target_first_delta(
                    exit_side,
                    lots.abs(),
                    stop_price,
                    &protection,
                    touched[0],
                )?);
            }
            self.close(
                event.key(),
                Exit {
                    side: exit_side,
                    lots: lots.abs(),
                    price_ticks: stop_price,
                    reason: Reason::StopLoss,
                    ambiguous,
                    alt_realized_delta_cents: alt,
                },
            )?;
            return self.after_protective_close();
        }

        for index in touched {
            let open_lots = self.account.position().lots().abs();
            if open_lots == 0 {
                break;
            }
            let target = protection.targets[index];
            let lots_closed = target.lots.min(open_lots);
            let price = adverse(
                exit_side,
                target.ticks,
                self.config.protective_slippage_ticks,
            );
            self.close(
                event.key(),
                Exit {
                    side: exit_side,
                    lots: lots_closed,
                    price_ticks: price,
                    reason: Reason::TakeProfit,
                    ambiguous: false,
                    alt_realized_delta_cents: None,
                },
            )?;
            protection.targets[index].lots -= lots_closed;
        }
        if self.account.position().lots() != 0 {
            self.active = Some(protection);
        }
        self.after_protective_close()
    }

    fn after_protective_close(&mut self) -> Result<(), ExecError> {
        if self.account.position().lots() == 0 {
            self.active = None;
            self.cancel_pending_after_flat()?;
        }
        Ok(())
    }

    /// Cancels a pending entry whose position was closed by protection before it finished
    /// filling. The remainder must not open a fresh position on a later event.
    fn cancel_pending_after_flat(&mut self) -> Result<(), ExecError> {
        if let Some(mut pending) = self.pending.take() {
            pending.order.cancel()?;
            let key = self.clock.last().ok_or(ExecError::InvalidSubmission(
                "a pending entry exists without an admitted key",
            ))?;
            let draft = Draft::order(
                key,
                pending.order.id(),
                pending.order.side(),
                pending.order.remaining_lots(),
            );
            self.push(EntryKind::Cancelled, Reason::PositionClosed, draft)?;
        }
        Ok(())
    }

    /// Realized gross PnL of target-first minus stop-first for an ambiguous bar. Computed on a
    /// copy of the account with zero fees, so the booked account is untouched.
    fn target_first_delta(
        &self,
        exit_side: Side,
        open_lots: i64,
        stop_price: i64,
        protection: &Protection,
        first_touched: usize,
    ) -> Result<i64, ExecError> {
        let target = protection.targets[first_touched];
        let closed = target.lots.min(open_lots);
        let target_price = adverse(
            exit_side,
            target.ticks,
            self.config.protective_slippage_ticks,
        );
        let mut stop_first = self.account;
        apply_lots(
            &mut stop_first,
            exit_side,
            open_lots,
            stop_price,
            self.tick_value(),
        )?;
        let mut target_first = self.account;
        apply_lots(
            &mut target_first,
            exit_side,
            closed,
            target_price,
            self.tick_value(),
        )?;
        apply_lots(
            &mut target_first,
            exit_side,
            open_lots - closed,
            stop_price,
            self.tick_value(),
        )?;
        target_first
            .position()
            .realized_pnl_cents()
            .checked_sub(stop_first.position().realized_pnl_cents())
            .ok_or(ExecError::Domain(qrl_domain::DomainError::Overflow))
    }

    fn apply_forced_exit(&mut self, event: &MarketEvent) -> Result<(), ExecError> {
        let due = matches!(
            &self.active,
            Some(protection) if protection.forced_exit_at_ns.is_some_and(|at| event.time_ns() >= at)
        );
        let lots = self.account.position().lots();
        if !due || lots == 0 {
            return Ok(());
        }
        let exit_side = if lots > 0 { Side::Sell } else { Side::Buy };
        let open = self.model.open_quote(event)?;
        let price = adverse(
            exit_side,
            executable(exit_side, open),
            self.config.market_slippage_ticks,
        );
        self.close(
            event.key(),
            Exit {
                side: exit_side,
                lots: lots.abs(),
                price_ticks: price,
                reason: Reason::ForcedExit,
                ambiguous: false,
                alt_realized_delta_cents: None,
            },
        )?;
        self.after_protective_close()
    }

    fn mark(&mut self, event: &MarketEvent) -> Result<(), ExecError> {
        let decision = self.decision_quote.take();
        let filled = self.entry_fill_quote.take();
        let quote = match (filled, decision) {
            (Some(quote), _) | (None, Some(quote)) => quote,
            (None, None) => self.model.close_quote(event)?,
        };
        let equity = self.equity_at(quote)?;
        self.push(
            EntryKind::Mark,
            Reason::None,
            Draft {
                key: event.key(),
                order_id: None,
                side: None,
                price_ticks: None,
                lots: 0,
                fee_cents: 0,
                ambiguous: false,
                alt_realized_delta_cents: None,
                equity_cents: Some(equity),
            },
        )
    }

    /// Records a mark at `key` and `quote`, after a close, so the ledger's equity reflects the close.
    fn mark_at(&mut self, key: EventKey, quote: Quote) -> Result<(), ExecError> {
        let equity = self.equity_at(quote)?;
        self.push(
            EntryKind::Mark,
            Reason::None,
            Draft {
                key,
                order_id: None,
                side: None,
                price_ticks: None,
                lots: 0,
                fee_cents: 0,
                ambiguous: false,
                alt_realized_delta_cents: None,
                equity_cents: Some(equity),
            },
        )
    }

    /// Marks an entry filled after the event's own mark (a tick-execution fill) at its fill quote.
    fn mark_entry_fill(&mut self, key: EventKey) -> Result<(), ExecError> {
        match self.entry_fill_quote.take() {
            Some(quote) => self.mark_at(key, quote),
            None => Ok(()),
        }
    }

    /// Equity at a quote: a long is valued at the bid, a short at the ask.
    /// The account's equity in cents at `quote`, an open position marked at its close side. Withdrawals are not
    /// subtracted: the caller does that, as the ledger does.
    pub fn equity_at_quote(&self, quote: Quote) -> Result<i64, ExecError> {
        self.equity_at(quote)
    }

    fn equity_at(&self, quote: Quote) -> Result<i64, ExecError> {
        let lots = self.account.position().lots();
        let mark = if lots < 0 { quote.ask } else { quote.bid };
        Ok(self.account.equity_cents(Price::from_ticks(mark)?)?)
    }

    fn close(&mut self, key: EventKey, exit: Exit) -> Result<(), ExecError> {
        let id = self.next_id();
        let quantity = Quantity::from_lots(exit.lots)?;
        let mut order = Order::new(
            id,
            OrderIntent {
                side: exit.side,
                quantity,
            },
        );
        order.accept()?;
        let fill = Fill::new(
            id,
            exit.side,
            Price::from_ticks(exit.price_ticks)?,
            quantity,
            self.fee_for(exit.lots)?,
        )?;
        self.account.apply_fill(&fill, self.tick_value())?;
        order.apply_fill(&fill)?;
        let mut draft = Draft::fill(key, &fill);
        draft.ambiguous = exit.ambiguous;
        draft.alt_realized_delta_cents = exit.alt_realized_delta_cents;
        self.push(EntryKind::Fill, exit.reason, draft)
    }

    fn wind_down(&mut self) -> Result<(), ExecError> {
        if let Some(mut pending) = self.pending.take() {
            pending.order.cancel()?;
            let key = self.clock.last().ok_or(ExecError::InvalidSubmission(
                "a pending entry exists without an admitted key",
            ))?;
            let draft = Draft::order(
                key,
                pending.order.id(),
                pending.order.side(),
                pending.order.remaining_lots(),
            );
            self.push(EntryKind::Cancelled, Reason::TerminalNoFill, draft)?;
        }
        let lots = self.account.position().lots();
        if lots != 0 && self.config.terminal == TerminalPolicy::Liquidate {
            let last = self.last_event.ok_or(ExecError::InvalidSubmission(
                "an open position has no market data",
            ))?;
            let exit_side = if lots > 0 { Side::Sell } else { Side::Buy };
            let close = self.model.close_quote(&last)?;
            let price = adverse(
                exit_side,
                executable(exit_side, close),
                self.config.market_slippage_ticks,
            );
            self.close(
                last.key(),
                Exit {
                    side: exit_side,
                    lots: lots.abs(),
                    price_ticks: price,
                    reason: Reason::TerminalClose,
                    ambiguous: false,
                    alt_realized_delta_cents: None,
                },
            )?;
            self.active = None;
            if let Some(last) = self.last_event {
                self.mark(&last)?;
            }
        }
        self.finished = true;
        Ok(())
    }
}

/// Fields of one ledger record before the account snapshot is attached.
struct Draft {
    key: EventKey,
    order_id: Option<u64>,
    side: Option<Side>,
    price_ticks: Option<i64>,
    lots: i64,
    fee_cents: i64,
    ambiguous: bool,
    alt_realized_delta_cents: Option<i64>,
    equity_cents: Option<i64>,
}

impl Draft {
    fn order(key: EventKey, id: u64, side: Side, lots: i64) -> Self {
        Self {
            key,
            order_id: Some(id),
            side: Some(side),
            price_ticks: None,
            lots,
            fee_cents: 0,
            ambiguous: false,
            alt_realized_delta_cents: None,
            equity_cents: None,
        }
    }

    fn fill(key: EventKey, fill: &Fill) -> Self {
        Self {
            key,
            order_id: Some(fill.order_id),
            side: Some(fill.side),
            price_ticks: Some(fill.price.ticks()),
            lots: fill.quantity.lots(),
            fee_cents: fill.fee_cents,
            ambiguous: false,
            alt_realized_delta_cents: None,
            equity_cents: None,
        }
    }
}

fn apply_lots(
    account: &mut Account,
    side: Side,
    lots: i64,
    price_ticks: i64,
    tick_value: i64,
) -> Result<(), ExecError> {
    if lots <= 0 {
        return Ok(());
    }
    let fill = Fill::new(
        0,
        side,
        Price::from_ticks(price_ticks)?,
        Quantity::from_lots(lots)?,
        0,
    )?;
    account.apply_fill(&fill, tick_value)?;
    Ok(())
}

/// A protective stop already reached by the entry quote refuses the entry (`sl_already_hit`): a long when its bid
/// is at or below the stop, a short when its ask is at or above it. A target on the wrong side of the executable
/// price refuses too; production sizes its targets from the fill quote and has no such check at fill.
fn protection_violated(side: Side, price: i64, quote: Quote, protection: &Protection) -> bool {
    let stop_bad = protection.stop_ticks.is_some_and(|stop| match side {
        Side::Buy => stop >= quote.bid,
        Side::Sell => stop <= quote.ask,
    });
    let target_bad = protection.targets.iter().any(|target| match side {
        Side::Buy => target.ticks <= price,
        Side::Sell => target.ticks >= price,
    });
    stop_bad || target_bad
}

/// Shape checks on a protection: positive levels, strict ordering of targets away from the
/// entry, and total target lots not above the entry lots.
fn validate_protection_shape(
    side: Side,
    entry_lots: i64,
    protection: &Protection,
) -> Result<(), ExecError> {
    if let Some(rr) = protection.rr_target {
        if protection.stop_ticks.is_none() {
            return Err(ExecError::InvalidSubmission(
                "a reward-to-risk target needs a stop",
            ));
        }
        if !rr.is_finite() || rr <= 0.0 {
            return Err(ExecError::InvalidSubmission(
                "the reward-to-risk multiple must be a positive finite number",
            ));
        }
        if !protection.targets.is_empty() {
            return Err(ExecError::InvalidSubmission(
                "a reward-to-risk target replaces explicit targets",
            ));
        }
    }
    if matches!(protection.stop_ticks, Some(stop) if stop <= 0) {
        return Err(ExecError::InvalidSubmission(
            "stop must be a positive price",
        ));
    }
    let mut total = 0_i64;
    let mut previous: Option<i64> = None;
    for target in &protection.targets {
        if target.ticks <= 0 || target.lots <= 0 {
            return Err(ExecError::InvalidSubmission(
                "target price and lots must be positive",
            ));
        }
        if let Some(prior) = previous {
            let ordered = match side {
                Side::Buy => target.ticks > prior,
                Side::Sell => target.ticks < prior,
            };
            if !ordered {
                return Err(ExecError::InvalidSubmission(
                    "targets must be strictly ordered away from the entry, nearest first",
                ));
            }
        }
        previous = Some(target.ticks);
        total = checked_add(total, target.lots)?;
    }
    if total > entry_lots {
        return Err(ExecError::InvalidSubmission(
            "target lots exceed the entry lots",
        ));
    }
    Ok(())
}
