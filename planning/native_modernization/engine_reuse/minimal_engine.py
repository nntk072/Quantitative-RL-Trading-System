"""Minimal deterministic in-process event engine (contender 2).

The engine is built on existing ``trading`` primitives: ``CostModel`` for
quotes, ``Broker`` for position open, close and mark, and ``AccountState`` for
balance and equity. Floors, capacity, observation and reward come from
:mod:`.rules`. The event loop follows the physical order in :mod:`.contract`.
The mid-episode state is a picklable dataclass, so snapshot and restore are
exact.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass

from trading.account import AccountState
from trading.execution.broker import Broker, Position
from trading.execution.costs import CostModel

from . import rules
from .contract import (
    ACTION_FLATTEN,
    ACTION_HOLD,
    ACTION_LONG,
    RANK_ACTION,
    RANK_GAP,
    RANK_INTRABAR,
    RANK_VALUATION,
    SYSTEM_ACTION,
    EventKey,
    FillReason,
    FillRecord,
    RiskOutcome,
    RiskRecord,
    SpikeConfig,
    StepRecord,
    validate_action,
)
from .fixture import BarTape

ENGINE_NAME = "minimal_event_engine"
Quote = tuple[float, float]


@dataclass
class _State:
    """Picklable mid-episode state."""

    bar: int
    acc: AccountState
    pos: Position | None
    entry_bar: int
    stop: float
    target: float
    latched: str | None
    session_day: int
    prev_equity: float
    refusal: RiskOutcome | None
    mask: tuple[bool, bool, bool, bool]


class MinimalEventEngine:
    """In-process event engine implementing the shared contract."""

    name = ENGINE_NAME

    def __init__(self, tape: BarTape, config: SpikeConfig | None = None) -> None:
        """Bind a validated tape and the shared configuration.

        Args:
            tape: Validated bar arrays.
            config: Shared parameters. Defaults to :class:`SpikeConfig`.
        """
        self.tape = tape
        self.cfg = config or SpikeConfig()
        self.cost = CostModel(
            spread_points=self.cfg.spread_points,
            point_size=self.cfg.point_size,
            point_value=self.cfg.point_value,
            commission_per_lot=0.0,
        )
        self.broker = Broker(
            contract_size=self.cfg.contract_size,
            margin_pct=self.cfg.margin_pct,
            cost_model=self.cost,
        )
        self._s: _State | None = None

    # ----- episode control ---------------------------------------------

    def reset(self) -> StepRecord:
        """Start at bar 0 with a fresh account.

        Returns:
            The record for the first valuation.
        """
        acc = AccountState(initial_balance=self.cfg.initial_balance)
        acc.update_equity(0.0)
        self._s = _State(
            bar=0,
            acc=acc,
            pos=None,
            entry_bar=-1,
            stop=math.nan,
            target=math.nan,
            latched=None,
            session_day=int(self.tape.day[0]),
            prev_equity=acc.equity,
            refusal=None,
            mask=(True, False, False, False),
        )
        record = StepRecord(valuation_bar=0, action=SYSTEM_ACTION, mask=(True, False, False, False))
        self._valuation(record, b=0)
        return record

    def step(self, action: int) -> StepRecord:
        """Apply one action decided at the current close.

        Args:
            action: Action code in 0..3.

        Returns:
            The record for the next valuation bar, or a truncated record when
            the tape ends.
        """
        s = self._require()
        code = validate_action(action)
        b = s.bar + 1
        if b >= len(self.tape):
            end_key = EventKey(len(self.tape), RANK_ACTION, 0)
            record = StepRecord(valuation_bar=s.bar, action=code, mask=s.mask, truncated=True)
            record.risk.append(RiskRecord(end_key, code, "truncated_no_next_bar", 0.0, 0.0))
            record.keys.append(end_key)
            record.balance = float(s.acc.balance)
            record.equity = float(s.acc.equity)
            record.open_pnl = float(s.acc.open_pnl)
            record.session_start_equity = float(s.acc.session_start_equity)
            record.latched = s.latched is not None
            record.observation = self._observation(s.bar)
            return record
        s.bar = b
        record = StepRecord(valuation_bar=b, action=code, mask=(True, False, False, False))
        day = int(self.tape.day[b])
        if day != s.session_day:
            s.acc.reset_daily()
            s.session_day = day
        if s.pos is not None and s.entry_bar < b:
            self._protective(record, b, gap=True)
        self._execute(record, b, code)
        if s.pos is not None and s.entry_bar < b:
            self._protective(record, b, gap=False)
        self._valuation(record, b=b)
        return record

    # ----- event handlers ----------------------------------------------

    def _execute(self, record: StepRecord, b: int, code: int) -> None:
        s = self._require()
        key = EventKey(b, RANK_ACTION, 0)
        if code == ACTION_HOLD:
            record.risk.append(RiskRecord(key, code, "no_trade", 0.0, 0.0))
            return
        if code == ACTION_FLATTEN:
            if s.pos is None:
                outcome: RiskOutcome = "rejected_flat"
                record.risk.append(RiskRecord(key, code, outcome, 0.0, 0.0))
                return
            self._close(record, b, RANK_ACTION, "flatten", self._open_quote(b))
            record.risk.append(RiskRecord(key, code, "accepted", 0.0, 0.0))
            return
        direction = 1 if code == ACTION_LONG else -1
        requested = rules.requested_risk(self.cfg)
        capacity = rules.remaining_capacity(self.cfg, s.acc.equity, s.acc.session_start_equity)
        if s.refusal is not None:
            record.risk.append(RiskRecord(key, code, s.refusal, requested, capacity))
            return
        pos = self.broker.open_position(s.acc, self._open_quote(b), self.cfg.lots, direction)
        if pos is None:
            record.risk.append(RiskRecord(key, code, "rejected_margin", requested, capacity))
            return
        s.pos = pos
        s.entry_bar = b
        fill = pos.entry_price
        s.stop = fill - direction * self.cfg.stop_distance
        s.target = fill + direction * self.cfg.target_distance
        record.fills.append(
            FillRecord(
                key, "entry", direction, self.cfg.lots, fill, self.cost.total_cost(self.cfg.lots)
            )
        )
        record.keys.append(key)
        record.risk.append(RiskRecord(key, code, "accepted", requested, capacity))

    def _protective(self, record: StepRecord, b: int, gap: bool) -> None:
        """Check stop and target on the open quote (gap) or inside the bar (intrabar)."""
        s = self._require()
        pos = s.pos
        assert pos is not None
        rank = RANK_GAP if gap else RANK_INTRABAR
        o = float(self.tape.open[b])
        h = float(self.tape.high[b])
        lo = float(self.tape.low[b])
        sp = self._spread()
        long = pos.direction == 1
        if gap:
            px = o if long else o + sp
            sl_hit = px <= s.stop if long else px >= s.stop
            tp_hit = px >= s.target if long else px <= s.target
        elif long:
            sl_hit = lo <= s.stop
            tp_hit = h >= s.target
        else:
            sl_hit = h + sp >= s.stop
            tp_hit = lo + sp <= s.target
        if not (sl_hit or tp_hit):
            return
        seq = 0
        if sl_hit and tp_hit:
            record.risk.append(
                RiskRecord(EventKey(b, rank, 0), SYSTEM_ACTION, "ambiguous_stop_wins", 0.0, 0.0)
            )
            seq = 1
        if sl_hit:
            level = min(s.stop, o) if long else max(s.stop, o + sp)
            reason: FillReason = "stop"
        else:
            level = max(s.target, o) if long else min(s.target, o + sp)
            reason = "target"
        self._close(record, b, rank, reason, self._level_quote(level, -pos.direction), seq=seq)

    def _close(
        self,
        record: StepRecord,
        b: int,
        rank: int,
        reason: FillReason,
        quote: Quote,
        seq: int = 0,
    ) -> None:
        s = self._require()
        pos = s.pos
        assert pos is not None
        direction, lots = pos.direction, pos.size
        _, fill = self.broker.close_position(s.acc, pos, quote)
        s.pos = None
        s.entry_bar = -1
        s.stop = math.nan
        s.target = math.nan
        key = EventKey(b, rank, seq)
        record.fills.append(
            FillRecord(key, reason, direction, lots, fill, self.cost.total_cost(lots))
        )
        record.keys.append(key)

    def _valuation(self, record: StepRecord, b: int) -> None:
        s = self._require()
        close_quote = self._close_quote(b)
        if s.pos is not None:
            self.broker.mark_to_market(s.acc, s.pos, close_quote)
        else:
            s.acc.update_equity(0.0)
        record.keys.append(EventKey(b, RANK_VALUATION, 0))
        breach = None
        if s.latched is None:
            breach = rules.breach_reason(self.cfg, s.acc.equity, s.acc.session_start_equity)
        if breach is not None:
            s.latched = breach
            record.breach = breach
            if s.pos is not None:
                record.risk.append(
                    RiskRecord(
                        EventKey(b, RANK_VALUATION, 1), SYSTEM_ACTION, "breach_liquidated", 0.0, 0.0
                    )
                )
                self._close(record, b, RANK_VALUATION, "breach", close_quote, seq=1)
                s.acc.update_equity(0.0)
        equity = s.acc.equity
        reward = rules.step_reward(self.cfg, s.prev_equity, equity, breach is not None)
        s.prev_equity = equity
        record.reward = reward
        record.balance = float(s.acc.balance)
        record.equity = float(equity)
        record.open_pnl = float(s.acc.open_pnl)
        record.session_start_equity = float(s.acc.session_start_equity)
        record.latched = s.latched is not None
        record.observation = self._observation(b)
        flat = s.pos is None
        s.refusal = rules.entry_refusal(
            self.cfg,
            flat=flat,
            latched=s.latched is not None,
            equity=equity,
            session_start_equity=s.acc.session_start_equity,
            margin_price=float(self.tape.close[b]),
        )
        entry_ok = s.refusal is None
        s.mask = (True, entry_ok, entry_ok, not flat)
        record.mask = s.mask

    # ----- quotes and derived values ------------------------------------

    def _spread(self) -> float:
        return self.cost.spread_points

    def _open_quote(self, b: int) -> Quote:
        return self.cost.bar_quote(float(self.tape.open[b]))

    def _close_quote(self, b: int) -> Quote:
        return self.cost.bar_quote(float(self.tape.close[b]))

    def _level_quote(self, level: float, closing_direction: int) -> Quote:
        """Quote whose executed side equals ``level``.

        ``Broker.close_position`` fills a long at bid and a short at ask. A quote
        built around the level makes ``fill_price`` return exactly the level.
        """
        spread = self._spread()
        if closing_direction == -1:
            return (level, level + spread)
        return (level - spread, level)

    def _observation(self, b: int) -> tuple[float, ...]:
        s = self._require()
        capacity = rules.remaining_capacity(self.cfg, s.acc.equity, s.acc.session_start_equity)
        direction = 0 if s.pos is None else s.pos.direction
        open_lots = 0.0 if s.pos is None else float(s.pos.size)
        closes = None if b == 0 else (float(self.tape.close[b - 1]), float(self.tape.close[b]))
        return rules.observation_vector(
            self.cfg,
            direction=direction,
            open_lots=open_lots,
            equity=s.acc.equity,
            open_pnl=s.acc.open_pnl,
            capacity=capacity,
            latched=s.latched is not None,
            closes=closes,
        )

    def _require(self) -> _State:
        if self._s is None:
            raise RuntimeError("call reset() before step()")
        return self._s

    # ----- serialisation -----------------------------------------------

    def snapshot(self) -> bytes:
        """Serialise the full mid-episode state.

        Returns:
            Pickle of the internal state dataclass.
        """
        return pickle.dumps(self._require(), protocol=5)

    def restore(self, blob: bytes) -> None:
        """Replace the mid-episode state with a snapshot.

        Args:
            blob: Bytes produced by :meth:`snapshot` for the same tape and config.

        Raises:
            TypeError: If the blob is not an engine snapshot.
        """
        state = pickle.loads(blob)  # noqa: S301 - local snapshot written by this engine
        if not isinstance(state, _State):
            raise TypeError("snapshot does not contain minimal engine state")
        self._s = state


__all__ = ["ENGINE_NAME", "MinimalEventEngine"]
