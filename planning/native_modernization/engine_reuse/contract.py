"""Backend-neutral contract for the engine-reuse spike.

The repository has no class named ``SimulationBackend``. The closest existing
contract is :class:`simulation.contracts.SimulationTransition` returned by
``TradingEnv.transition``. This module defines the minimal interface the three
contenders implement for the trial and the per-step record they must emit.

Semantics (explicit-intent tape, shared by the minimal engine and NautilusTrader):

* Instrument: CFD-like index, quote = (bid, ask), ``bid = bar price`` and
  ``ask = bid + spread``, spread in price units from ``CostModel.spread_points``.
* Decision at the close of bar ``t``: the action is validated against the
  state and mask at that close. Execution is at the open quote of bar ``t + 1``.
  A decision that is masked at the close is recorded as rejected and never
  executed later.
* Per bar ``b``, events are processed in the physical order of the quote path
  and keyed ``(b, rank, seq)``:
  rank 0 session boundary (anchor reset at the first bar of a new UTC day);
  rank 1 gap check at the open quote for positions opened before ``b``;
  rank 2 execution of the validated action at the open quote;
  rank 3 intrabar stop and target checks for positions opened before ``b``
  that are still open;
  rank 4 mark-to-market, floor evaluation, breach liquidation and reward at
  the close.
* A position opened on bar ``b`` cannot trigger its stop or target on ``b``.
* Ambiguous bar: stop and target both inside the bar range with no tick book.
  The stop wins (declared policy, same as the SEMANTIC-ORACLE contract). The
  intrabar path is not observed, so this rule applies only to rank 3.
* Stop fills are at the stop level, or at the open quote when the bar opens
  through the stop (rank 1). Target fills are at the target level, or at the
  open quote when the bar opens through the target (rank 1).
* Risk floors: daily floor ``session_start_equity - daily_loss_limit`` and
  account floor ``initial_balance - max_loss_limit``. A breach is strictly
  below a floor. Breach latches for the episode, liquidates at the close,
  and replaces the reward with ``breach_reward``.
* Reward: ``ln(E_after / E_before)`` on non-breach steps.
* Observation: fixed 7-vector, see :data:`OBSERVATION_FIELDS`.
* Action mask: index 0 hold, 1 long, 2 short, 3 flatten, evaluated at the
  valuation of the previous close. Entries are masked out when a position is
  open, the latch is set, the requested risk exceeds remaining capacity, or
  the equity does not cover the margin at the close.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

ACTION_HOLD = 0
ACTION_LONG = 1
ACTION_SHORT = 2
ACTION_FLATTEN = 3
ACTION_NAMES: tuple[str, ...] = ("hold", "long", "short", "flatten")

SYSTEM_ACTION = -1  # records not caused by a decision (ambiguity, breach liquidation)

RANK_SESSION = 0
RANK_GAP = 1
RANK_ACTION = 2
RANK_INTRABAR = 3
RANK_VALUATION = 4

OBSERVATION_FIELDS: tuple[str, ...] = (
    "position_direction",
    "open_lots",
    "equity_return_from_initial",
    "open_pnl_over_initial",
    "daily_capacity_over_initial",
    "breach_latch",
    "close_log_return",
)

FillReason = Literal["entry", "stop", "target", "flatten", "breach"]
RiskOutcome = Literal[
    "accepted",
    "no_trade",
    "rejected_masked",
    "rejected_latched",
    "rejected_capacity",
    "rejected_margin",
    "rejected_flat",
    "ambiguous_stop_wins",
    "breach_liquidated",
    "truncated_no_next_bar",
]


@dataclass(frozen=True)
class SpikeConfig:
    """Parameters shared by every contender.

    Attributes:
        spread_points: Quote spread in price units (``CostModel.spread_points``).
        point_size: Minimum price increment in price units.
        point_value: Account currency per price unit per contract unit.
        contract_size: Contract units per lot.
        margin_pct: Required margin fraction of notional.
        initial_balance: Starting balance in account currency.
        lots: Fixed entry size in lots.
        stop_distance: Stop distance in price units from the entry fill.
        target_distance: Target distance in price units from the entry fill.
        daily_loss_limit: Maximum loss in one session, in account currency.
        max_loss_limit: Maximum loss from the initial balance, in account currency.
        breach_reward: Reward replacing the log-growth term on a breach step.
    """

    spread_points: float = 0.6
    point_size: float = 0.01
    point_value: float = 1.0
    contract_size: float = 1.0
    margin_pct: float = 0.02
    initial_balance: float = 100_000.0
    lots: float = 1.0
    stop_distance: float = 15.0
    target_distance: float = 10.0
    daily_loss_limit: float = 5_000.0
    max_loss_limit: float = 10_000.0
    breach_reward: float = -10.0

    @property
    def account_floor(self) -> float:
        """Lowest permitted equity from the initial balance."""
        return self.initial_balance - self.max_loss_limit


@dataclass(frozen=True)
class EventKey:
    """Ordering key ``(bar, rank, seq)`` for one fill or decision."""

    bar: int
    rank: int
    seq: int

    def as_list(self) -> list[int]:
        """Return the key as a JSON-friendly list.

        Returns:
            ``[bar, rank, seq]``.
        """
        return [self.bar, self.rank, self.seq]


@dataclass(frozen=True)
class FillRecord:
    """One executed fill."""

    key: EventKey
    reason: FillReason
    direction: int
    lots: float
    price: float
    cost: float


@dataclass(frozen=True)
class RiskRecord:
    """One risk or action-validity decision."""

    key: EventKey
    action: int
    outcome: RiskOutcome
    requested_risk: float
    capacity: float


@dataclass
class StepRecord:
    """Everything one contender reports for one ``reset`` or ``step`` call.

    Attributes:
        valuation_bar: Bar index whose close this record values.
        action: Action applied, or ``-1`` for ``reset``.
        mask: Action mask for the next decision, indexed by action code.
        fills: Fills booked while processing the step.
        risk: Risk or validity decisions taken while processing the step.
        balance: Account balance after valuation.
        equity: Account equity after valuation.
        open_pnl: Unrealised P&L after valuation.
        session_start_equity: Equity anchor of the current session.
        breach: Breach reason set at this step, or ``None``.
        latched: Whether the breach latch is set.
        reward: Scalar reward of the step.
        observation: Fixed-length observation vector.
        terminated: Terminal flag. The spike never terminates on its own.
        truncated: Truncation flag at the end of the tape.
        keys: Strictly increasing event keys emitted during the step.
    """

    valuation_bar: int
    action: int
    mask: tuple[bool, bool, bool, bool]
    fills: list[FillRecord] = field(default_factory=list)
    risk: list[RiskRecord] = field(default_factory=list)
    balance: float = 0.0
    equity: float = 0.0
    open_pnl: float = 0.0
    session_start_equity: float = 0.0
    breach: str | None = None
    latched: bool = False
    reward: float = 0.0
    observation: tuple[float, ...] = ()
    terminated: bool = False
    truncated: bool = False
    keys: list[EventKey] = field(default_factory=list)


class SimulationBackend(Protocol):
    """Interface each contender implements for the trial.

    ``snapshot`` returns ``None`` when the engine cannot serialise its mid-episode
    state. The caller must then replay from ``reset`` instead.
    """

    name: str

    def reset(self) -> StepRecord:
        """Start the episode at the first bar and return its first record."""
        ...

    def step(self, action: int) -> StepRecord:
        """Apply one action at the current decision bar and return the record."""
        ...

    def snapshot(self) -> bytes | None:
        """Serialise the mid-episode state, or return ``None`` if unsupported."""
        ...

    def restore(self, blob: bytes) -> None:
        """Restore a state produced by :meth:`snapshot`."""
        ...


def validate_action(action: int) -> int:
    """Return the action code or raise for an unknown code.

    Args:
        action: Candidate action code.

    Returns:
        The validated integer action code.

    Raises:
        ValueError: If the code is not one of the four declared actions.
    """
    if isinstance(action, bool) or int(action) != action or not 0 <= int(action) <= 3:
        raise ValueError(f"action must be an integer in 0..3, got {action!r}")
    return int(action)


def log_growth_reward(equity_before: float, equity_after: float) -> float:
    """Return ``ln(E_after / E_before)`` for positive equities.

    Args:
        equity_before: Equity at the previous valuation.
        equity_after: Equity at this valuation.

    Returns:
        Log growth between the two valuations.

    Raises:
        ValueError: If either equity is not positive.
    """
    if equity_before <= 0.0 or equity_after <= 0.0:
        raise ValueError("log growth requires positive equities")
    import math

    return math.log(equity_after / equity_before)


__all__ = [
    "ACTION_FLATTEN",
    "ACTION_HOLD",
    "ACTION_LONG",
    "ACTION_NAMES",
    "ACTION_SHORT",
    "OBSERVATION_FIELDS",
    "RANK_ACTION",
    "RANK_GAP",
    "RANK_INTRABAR",
    "RANK_SESSION",
    "RANK_VALUATION",
    "SYSTEM_ACTION",
    "EventKey",
    "FillReason",
    "FillRecord",
    "RiskOutcome",
    "RiskRecord",
    "SimulationBackend",
    "SpikeConfig",
    "StepRecord",
    "log_growth_reward",
    "validate_action",
]
