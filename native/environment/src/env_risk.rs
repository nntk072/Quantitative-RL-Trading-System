//! Risk guardrails, repeated payouts, reward inputs, and ledger absorption for [`TradingEnvironment`].

use qrl_domain::MONEY_UNITS_PER_USD;
use qrl_execution::{EntryKind, EventKey, LedgerEntry, MarketEvent, Reason};

use crate::env::TradingEnvironment;
use crate::exits::ExitLayer;
use crate::reward::RewardInputs;
use crate::spec::{BreachSpec, DailyBasis, DayAccounting, DrawdownAnchor, RewardSpec};
use crate::{BreachReason, EnvError};

impl TradingEnvironment {
    /// Applies peak drawdown rules (intraday fraction and end-of-day dollar limit).
    pub(crate) fn apply_peak_dd(
        &mut self,
        index: usize,
    ) -> Result<(bool, Option<&'static str>), EnvError> {
        let Some(rule) = self.peak_dd else {
            return Ok((false, None));
        };
        let mut blocked = false;
        let mut closing = false;
        let mut intraday_active = false;
        if rule.intraday_fraction > 0.0 && self.peak_cents > 0 {
            let drawdown = (self.peak_cents - self.equity_cents) as f64 / self.peak_cents as f64;
            if drawdown >= rule.intraday_fraction {
                intraday_active = true;
                blocked = true;
                closing = true;
            }
        }
        let mut eod_bar_locked = false;
        if rule.eod_usd > 0.0 {
            // `index` is the bar after the decision bar; the end-of-day check reads the decision bar (`index - 1`).
            if self.dataset.ends_day(index.saturating_sub(1)) {
                let drawdown_usd = (self.peak_eod_cents - self.equity_cents).max(0) as f64
                    / MONEY_UNITS_PER_USD as f64;
                self.peak_eod_locked = drawdown_usd >= rule.eod_usd;
                eod_bar_locked = self.peak_eod_locked;
                if eod_bar_locked {
                    closing = true;
                }
            }
            blocked |= self.peak_eod_locked;
        }
        if closing && self.engine.account().position().lots() != 0 {
            self.request_close_next(index)?;
        }
        // Python fires the penalty on an intraday active bar, and on an end-of-day bar that locks.
        let fired = intraday_active || eod_bar_locked;
        let penalty = if !fired {
            None
        } else if self.peak_eod_locked {
            Some("peak_eod_dd")
        } else {
            Some("peak_dd")
        };
        Ok((blocked, penalty))
    }

    /// Runs the exit layer's guards on processed bar `index` (`eod` on an end-of-day bar).
    pub(crate) fn run_guard(&mut self, index: usize, eod: bool) -> Result<(), EnvError> {
        if let Some(layer) = self.exit_layer {
            if self.engine.account().position().lots() == 0 {
                self.trade_state = None;
            } else {
                let mut state = match self.trade_state {
                    Some(state) => state,
                    None => {
                        let decision_row = self.dataset.feature_row(index.saturating_sub(1));
                        let reference = self.pending_reference_ticks.take();
                        let modes = self.pending_modes.take().unwrap_or_default();
                        layer.open_state(
                            &self.engine,
                            reference,
                            modes,
                            decision_row,
                            self.spec.tick_size_price,
                        )
                    }
                };
                if let Some(reason) = layer.guard_bar(
                    &mut self.engine,
                    &mut state,
                    self.dataset.bar(index),
                    self.dataset.feature_row(index),
                    self.spec.tick_size_price,
                    eod,
                )? {
                    if index + 1 < self.dataset.len() {
                        if self.exit_layer.is_some_and(|layer| layer.tick_exits) {
                            // Tick mode: the exit fills at the next bar's first quote tick, in that bar's step.
                            self.pending_close = Some(reason);
                        } else {
                            let following = MarketEvent::Bar(*self.dataset.bar(index + 1));
                            self.engine.close_at_next_open(following, reason)?;
                        }
                    }
                }
                self.trade_state = if self.engine.account().position().lots() == 0 {
                    None
                } else {
                    Some(state)
                };
            }
        }
        Ok(())
    }

    /// Reward inputs of a transition that did not breach, in account currency and fractions.
    pub(crate) fn reward_inputs(
        &self,
        before_cents: i64,
        after_cents: i64,
        realized_close_cents: Option<i64>,
        index: usize,
    ) -> RewardInputs {
        let initial = self.spec.initial_balance();
        let equity = after_cents as f64 / MONEY_UNITS_PER_USD as f64;
        let peak = self.peak_cents as f64 / MONEY_UNITS_PER_USD as f64;
        let day = self.spec.day_accounting;
        let anchor = self.daily_anchor_cents(day);
        let daily_loss = ((anchor - after_cents) as f64 / MONEY_UNITS_PER_USD as f64).max(0.0);
        let session_anchor = self.session_start_equity_cents as f64 / MONEY_UNITS_PER_USD as f64;
        let daily_drawdown_pct = if session_anchor > 0.0 {
            daily_loss / session_anchor * 100.0
        } else {
            0.0
        };
        let max_loss_limit = self
            .spec
            .breach
            .and_then(|b| b.max_loss_allowance_cents)
            .filter(|&c| c > 0)
            .map(|c| c as f64 / MONEY_UNITS_PER_USD as f64);
        RewardInputs {
            sweep: self
                .sweep_inputs
                .as_ref()
                .and_then(|bars| bars.get(index).copied()),
            planned_risk_usd: self.planned_risk_usd,
            realized_close_pnl: realized_close_cents
                .map(|cents| cents as f64 / MONEY_UNITS_PER_USD as f64),
            step_pnl: (after_cents - before_cents) as f64 / MONEY_UNITS_PER_USD as f64,
            before: before_cents as f64 / MONEY_UNITS_PER_USD as f64,
            after: equity,
            initial,
            loss_from_initial: (initial - equity).max(0.0),
            trailing_dd: if peak <= 0.0 {
                0.0
            } else {
                ((peak - equity) / peak).max(0.0)
            },
            daily_loss,
            daily_loss_limit: day
                .and_then(|day| day.daily_loss_limit_cents)
                .map(|cents| cents as f64 / MONEY_UNITS_PER_USD as f64),
            soft_daily_loss_limit: day
                .and_then(|day| day.soft_daily_loss_limit_cents)
                .map(|cents| cents as f64 / MONEY_UNITS_PER_USD as f64),
            max_loss_limit,
            daily_drawdown_pct,
            session_id: self.reward_session_id,
            session_entry_count: self.reward_session_entries,
            hard_breach: false,
        }
    }

    /// Captures the planned risk of the open trade once per position.
    pub(crate) fn capture_planned_risk(&mut self) {
        if self.planned_risk_usd.is_some() || self.engine.account().position().lots() == 0 {
            return;
        }
        if let (Some(trade), Some(stop)) = (ExitLayer::open_trade(&self.engine), self.active_stop) {
            let usd_per_tick =
                self.engine.config().cents_per_tick_per_lot as f64 / MONEY_UNITS_PER_USD as f64;
            self.planned_risk_usd = Some(
                (trade.entry_price_ticks - stop).abs() as f64
                    * usd_per_tick
                    * trade.entry_lots as f64,
            );
            self.planned_sign = Some(self.engine.account().position().lots().signum());
        }
    }

    /// Planned risk of a trade that opened and closed inside this step.
    pub(crate) fn same_step_planned_risk(
        &self,
        ledger_start: usize,
        stop: Option<i64>,
    ) -> Option<f64> {
        let mut entry: Option<i64> = None;
        let mut lots = 0_i64;
        for row in self.engine.ledger().iter().skip(ledger_start) {
            if row.kind == EntryKind::Fill && row.reason == Reason::EntryFill {
                entry = entry.or(row.price_ticks);
                lots += row.lots.abs();
            }
        }
        let (entry, stop) = (entry?, stop?);
        if lots == 0 {
            return None;
        }
        let usd_per_tick =
            self.engine.config().cents_per_tick_per_lot as f64 / MONEY_UNITS_PER_USD as f64;
        Some((entry - stop).abs() as f64 * usd_per_tick * lots as f64)
    }

    /// Net realized P&L of the position closes filled from `ledger_start`, in cents.
    pub(crate) fn realized_close_cents(
        &self,
        ledger_start: usize,
    ) -> Result<Option<i64>, EnvError> {
        let ledger = self.engine.ledger();
        let mut total: Option<i64> = None;
        for index in ledger_start..ledger.len() {
            let exit = &ledger[index];
            let is_exit = exit.kind == EntryKind::Fill
                && matches!(
                    exit.reason,
                    Reason::StopLoss
                        | Reason::TakeProfit
                        | Reason::ForcedExit
                        | Reason::ManualClose
                        | Reason::TerminalClose
                        | Reason::EmaExit
                );
            if !is_exit {
                continue;
            }
            let previous_gross = index
                .checked_sub(1)
                .map_or(0, |i| ledger[i].realized_gross_cents);
            let gross = exit.realized_gross_cents - previous_gross;
            let entry = ledger[..index]
                .iter()
                .rev()
                .find(|e| e.kind == EntryKind::Fill && e.reason == Reason::EntryFill);
            let entry = entry.ok_or(EnvError::InvalidDataset("exit fill without an entry fill"))?;
            let closed = exit.lots.abs();
            let entry_fee = entry.fee_cents * closed / entry.lots.abs().max(1);
            total = Some(total.unwrap_or(0) + gross - exit.fee_cents - entry_fee);
        }
        Ok(total)
    }

    /// The daily-loss anchor in cents for the basis of `day`.
    pub(crate) fn daily_anchor_cents(&self, day: Option<DayAccounting>) -> i64 {
        match day.map(|day| day.basis) {
            Some(DailyBasis::MidnightBalance) => self.session_start_balance_cents,
            Some(DailyBasis::SessionEquity) | None => self.session_start_equity_cents,
        }
    }

    /// The maximum-loss floor of the breach latch in cents, when configured.
    pub(crate) fn max_loss_floor_cents(&self, breach: &BreachSpec) -> Option<i64> {
        let initial = self.spec.execution.starting_cash_cents;
        let anchor = match breach.drawdown_anchor {
            DrawdownAnchor::Static => return breach.max_loss_floor_cents,
            DrawdownAnchor::EndOfDay => self.peak_eod_cents,
            DrawdownAnchor::IntradayTrailing => self.peak_cents,
        };
        let allowance = breach.max_loss_allowance_cents.unwrap_or(0);
        let mut floor = (initial - allowance).max(anchor - allowance);
        if let Some(payout_floor) = self.payout_floor_cents {
            floor = floor.max(payout_floor);
        }
        Some(floor.min(initial))
    }

    /// Whether a breach ends the episode.
    pub(crate) fn breach_ends_episode(&self, reason: BreachReason) -> bool {
        let episodic = self.spec.breach.is_none_or(|breach| breach.episodic);
        episodic
            || self.spec.repeated_payout.is_some()
            || matches!(reason, BreachReason::EquityNonPositive)
            || matches!(self.spec.reward, RewardSpec::Survival)
    }

    /// Withdraws the repeated payout of a flat account whose balance reached the target.
    pub(crate) fn repeated_payout_step(&mut self, flat: bool) -> Result<i64, EnvError> {
        let Some(policy) = self.spec.repeated_payout else {
            return Ok(0);
        };
        if !flat || self.balance_cents() < policy.profit_target_cents {
            return Ok(0);
        }
        let balance = self.balance_cents();
        let (fraction, floor) = match self.spec.breach.map(|breach| breach.drawdown_anchor) {
            Some(DrawdownAnchor::Static) => (1.0, None),
            _ => (0.5, Some(self.spec.execution.starting_cash_cents)),
        };
        let profit = (balance - policy.operating_balance_cents).max(0) as f64;
        let payout = (profit * fraction).round() as i64;
        if payout <= 0 {
            return Ok(0);
        }
        self.withdrawn_cents = self
            .withdrawn_cents
            .checked_add(payout)
            .ok_or(EnvError::InvalidDataset("withdrawal overflow"))?;
        self.equity_cents -= payout;
        self.peak_cents = self.peak_cents.max(self.equity_cents);
        self.session_start_equity_cents = self.equity_cents;
        self.session_start_balance_cents = self.balance_cents();
        self.payout_floor_cents = floor;
        Ok(payout)
    }

    /// Latches the year after a non-episodic breach on processed bar `index`.
    pub(crate) fn latch_year(&mut self, index: usize) -> Result<(), EnvError> {
        self.year_failed = true;
        if self.engine.is_finished() {
            return Ok(());
        }
        let key = self.dataset.bar(index).key;
        self.engine.close_at_last_quote(Reason::ManualClose)?;
        let after = EventKey {
            time_ns: key.time_ns,
            seq: key
                .seq
                .checked_add(2)
                .ok_or(EnvError::InvalidDataset("event sequence overflow"))?,
        };
        self.engine
            .cancel_pending_at(after, Reason::SessionBlockedBeforeFill)?;
        Ok(())
    }

    /// The breach of an account at `equity` with the account peak `peak`.
    pub(crate) fn breach_reason_at(&self, equity: i64, peak: i64) -> Option<BreachReason> {
        let breach = self.spec.breach?;
        if breach.trailing_dd_fraction > 0.0 {
            let drawdown = (peak - equity) as f64;
            let cap = breach.trailing_dd_fraction * self.spec.execution.starting_cash_cents as f64;
            if drawdown >= cap {
                return Some(BreachReason::TrailingDd);
            }
        }
        if let Some(floor) = self.max_loss_floor_cents(&breach) {
            if equity < floor {
                return Some(BreachReason::MaxDrawdown);
            }
        }
        if let Some(limit) = self
            .spec
            .day_accounting
            .and_then(|day| day.daily_loss_limit_cents)
        {
            // Python: `daily_pnl < -daily_loss_limit`, strict.
            let daily_pnl = equity - self.daily_anchor_cents(self.spec.day_accounting);
            if daily_pnl < -limit {
                return Some(BreachReason::DailyLoss);
            }
        }
        if equity <= 0 {
            return Some(BreachReason::EquityNonPositive);
        }
        None
    }

    /// Folds ledger entries added since the last call into fees, equity and peak.
    pub(crate) fn absorb_ledger(&mut self) -> Result<(), EnvError> {
        let length = self.engine.ledger().len();
        for index in self.ledger_cursor..length {
            let entry: LedgerEntry = self.engine.ledger()[index];
            self.fees_cents = self
                .fees_cents
                .checked_add(entry.fee_cents)
                .ok_or(EnvError::InvalidDataset("fee overflow"))?;
            if entry.kind == EntryKind::Mark {
                if let Some(equity) = entry.equity_cents {
                    self.equity_cents = equity - self.withdrawn_cents;
                    self.peak_cents = self.peak_cents.max(self.equity_cents);
                }
            }
        }
        self.ledger_cursor = length;
        Ok(())
    }
}
