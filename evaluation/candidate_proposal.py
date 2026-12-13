"""Versioned candidate-proposal and conditional-outcome research records.

These records describe hypothetical fixed-entry proposals. They do not imply
policy actions or full closed-loop policy value. Unfilled and censored proposals
must never carry realized return labels.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Literal

CANDIDATE_PROPOSAL_SCHEMA_VERSION = "candidate-proposal-v3"

ProposalChoice = tuple[str, float]
ProposalChoiceMenu = tuple[ProposalChoice, ...]
CandidateProposalGeometry = tuple[
    ProposalChoiceMenu,
    ProposalChoiceMenu,
    ProposalChoice,
    ProposalChoice,
]

EntryType = Literal["market", "limit"]
PolicyEligibility = Literal["eligible", "not_evaluated"]


def _timestamp(value: str, field: str) -> datetime:
    """Parse an ISO timestamp and require an explicit timezone.

    Args:
        value: Timestamp text in ISO 8601 format.
        field: Field name included in validation errors.

    Returns:
        Parsed timezone-aware timestamp.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed


def _finite(value: float | None, field: str, *, required: bool = False) -> float | None:
    """Parse an optional finite number and enforce requiredness when set.

    Args:
        value: Numeric input, or ``None`` when the field is absent.
        field: Field name included in validation errors.
        required: Whether ``None`` is rejected.

    Returns:
        Finite floating-point value, or ``None`` for an allowed absent value.
    """
    if value is None:
        if required:
            raise ValueError(f"{field} is required")
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field} must be finite")
    return numeric


@dataclass(frozen=True, slots=True)
class CandidateProposal:
    """One causal, bounded entry hypothesis for a stable semantic setup."""

    candidate_id: int
    idea_family: str
    source_timeframe: str
    direction: int
    source_event_id: str
    signal_confirmed_at: str
    quote_observed_at: str
    valid_from: str
    expires_at: str
    entry_type: EntryType
    proposed_entry_price: float
    permissible_stop_choices: tuple[tuple[str, float], ...]
    permissible_target_choices: tuple[tuple[str, float], ...]
    price_increment: float
    max_wait_seconds: float
    selected_stop_choice: tuple[str, float] | None = None
    selected_target_choice: tuple[str, float] | None = None
    source_zone_low: float | None = None
    source_zone_high: float | None = None
    atr_scale: float | None = None
    spread_at_proposal: float | None = None
    source_geometry_id: str = "market_quote"
    current_session: str = "unknown"
    current_regime: str = "unknown"
    latency_estimate_ms: float | None = None
    estimated_round_trip_cost_points: float | None = None
    evidence_quality_flags: tuple[str, ...] = ()
    causal_feature_availability: tuple[str, ...] = ()
    policy_eligibility: PolicyEligibility = "not_evaluated"
    eligible_action_fill_time: str | None = None
    session_close_time: str | None = None
    proposal_id: str = ""
    schema_version: str = CANDIDATE_PROPOSAL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate causal chronology and executable price geometry.

        Raises:
            ValueError: If any identity, price-grid, timing, stop and target menu, source-zone,
                cost, or policy-eligibility field is missing or inconsistent. Each failing check
                names its field in the message.
        """
        if self.schema_version != CANDIDATE_PROPOSAL_SCHEMA_VERSION:
            raise ValueError("unsupported candidate proposal schema version")
        if isinstance(self.candidate_id, bool) or int(self.candidate_id) <= 0:
            raise ValueError("candidate_id must identify a non-no-trade setup")
        if self.direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        if not self.idea_family.strip() or not self.source_timeframe.strip():
            raise ValueError("idea_family and source_timeframe are required")
        if not self.source_event_id.strip():
            raise ValueError("source_event_id is required for candidate identity")
        if not self.source_geometry_id.strip():
            raise ValueError("source_geometry_id is required for proposal identity")
        if self.entry_type not in {"market", "limit"}:
            raise ValueError("entry_type must be market or limit")

        confirmed = _timestamp(self.signal_confirmed_at, "signal_confirmed_at")
        quote_observed = _timestamp(self.quote_observed_at, "quote_observed_at")
        valid_from = _timestamp(self.valid_from, "valid_from")
        expires_at = _timestamp(self.expires_at, "expires_at")
        if valid_from < confirmed:
            raise ValueError("candidate cannot become valid before signal confirmation")
        if quote_observed > valid_from:
            raise ValueError("proposal quote cannot be observed after candidate validity begins")
        if expires_at <= valid_from:
            raise ValueError("expires_at must be after valid_from")

        entry = _finite(self.proposed_entry_price, "proposed_entry_price", required=True)
        increment = _finite(self.price_increment, "price_increment", required=True)
        wait = _finite(self.max_wait_seconds, "max_wait_seconds", required=True)
        assert entry is not None and increment is not None and wait is not None
        if increment <= 0.0 or wait <= 0.0:
            raise ValueError("price_increment and max_wait_seconds must be positive")
        if (expires_at - valid_from).total_seconds() > wait + 1e-9:
            raise ValueError("candidate expiry cannot exceed its declared maximum wait")

        def on_grid(price: float) -> bool:
            """Check whether a price is aligned to the declared increment.

            Args:
                price: Candidate price to check.

            Returns:
                Whether the price is an integer multiple of the increment.
            """
            return math.isclose(price / increment, round(price / increment), abs_tol=1e-8)

        if not on_grid(entry):
            raise ValueError("proposed entry must align to price_increment")

        stops = tuple((str(name), float(price)) for name, price in self.permissible_stop_choices)
        targets = tuple(
            (str(name), float(price)) for name, price in self.permissible_target_choices
        )
        if not stops or not targets:
            raise ValueError(
                "candidate proposal requires at least one legal stop and target choice"
            )
        if len({name for name, _ in stops}) != len(stops) or len(
            {name for name, _ in targets}
        ) != len(targets):
            raise ValueError("stop and target choice names must be unique")
        if any(not name.strip() or not math.isfinite(price) for name, price in stops + targets):
            raise ValueError("stop and target choices require named finite prices")
        if any(not on_grid(price) for _, price in stops + targets):
            raise ValueError("stop and target choices must align to price_increment")
        selected_stop = self.selected_stop_choice
        selected_target = self.selected_target_choice
        if (selected_stop is None) != (selected_target is None):
            raise ValueError("selected stop and target choices must be provided together")
        if selected_stop is not None and selected_stop not in stops:
            raise ValueError("selected stop choice must be in the permissible menu")
        if selected_target is not None and selected_target not in targets:
            raise ValueError("selected target choice must be in the permissible menu")
        if any(self.direction * (entry - price) <= 0.0 for _, price in stops):
            raise ValueError("all stop choices must be on the loss side of entry")
        oriented_targets = tuple(self.direction * (price - entry) for _, price in targets)
        if any(value <= 0.0 for value in oriented_targets):
            raise ValueError("all target choices must be beyond entry")
        if any(
            right <= left
            for left, right in zip(oriented_targets, oriented_targets[1:], strict=False)
        ):
            raise ValueError("target choices must be ordered away from entry")

        low = _finite(self.source_zone_low, "source_zone_low")
        high = _finite(self.source_zone_high, "source_zone_high")
        if (low is None) != (high is None):
            raise ValueError("source zone requires both low and high")
        if low is not None and high is not None and low > high:
            raise ValueError("source zone bounds must be ordered")
        if (
            self.entry_type == "limit" and low is not None and high is not None
        ) and not low <= entry <= high:
            raise ValueError("limit entry must lie within its declared source zone")
        atr = _finite(self.atr_scale, "atr_scale")
        spread = _finite(self.spread_at_proposal, "spread_at_proposal")
        latency = _finite(self.latency_estimate_ms, "latency_estimate_ms")
        round_trip_cost = _finite(
            self.estimated_round_trip_cost_points, "estimated_round_trip_cost_points"
        )
        if atr is not None and atr <= 0.0:
            raise ValueError("atr_scale must be positive")
        if spread is not None and spread < 0.0:
            raise ValueError("spread_at_proposal cannot be negative")
        if latency is not None and latency < 0.0:
            raise ValueError("latency_estimate_ms cannot be negative")
        if round_trip_cost is not None and round_trip_cost < 0.0:
            raise ValueError("estimated_round_trip_cost_points cannot be negative")
        if not self.current_session.strip() or not self.current_regime.strip():
            raise ValueError("current_session and current_regime must be explicit or 'unknown'")
        if self.policy_eligibility not in {"eligible", "not_evaluated"}:
            raise ValueError("policy_eligibility must be eligible or not_evaluated")
        action_fill = (
            _timestamp(self.eligible_action_fill_time, "eligible_action_fill_time")
            if self.eligible_action_fill_time
            else None
        )
        session_close = (
            _timestamp(self.session_close_time, "session_close_time")
            if self.session_close_time
            else None
        )
        if self.policy_eligibility == "eligible":
            if action_fill is None or session_close is None:
                raise ValueError(
                    "eligible policy proposal requires action fill and session close times"
                )
            if action_fill < valid_from or session_close <= action_fill:
                raise ValueError("eligible action chronology is invalid")
        elif action_fill is not None or session_close is not None:
            raise ValueError("unclassified policy eligibility cannot carry eligibility times")

        object.__setattr__(self, "candidate_id", int(self.candidate_id))
        object.__setattr__(self, "direction", int(self.direction))
        object.__setattr__(self, "permissible_stop_choices", stops)
        object.__setattr__(self, "permissible_target_choices", targets)
        object.__setattr__(self, "selected_stop_choice", selected_stop)
        object.__setattr__(self, "selected_target_choice", selected_target)
        object.__setattr__(self, "evidence_quality_flags", tuple(self.evidence_quality_flags))
        object.__setattr__(
            self, "causal_feature_availability", tuple(self.causal_feature_availability)
        )
        if not self.proposal_id:
            payload = asdict(self)
            payload.pop("proposal_id")
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            object.__setattr__(self, "proposal_id", f"cp2-{digest[:24]}")

    def to_record(self) -> dict[str, object]:
        """Return a JSON-compatible, versioned record.

        Returns:
            Candidate fields as a mapping suitable for JSON serialization.
        """
        return asdict(self)


__all__ = [
    "CANDIDATE_PROPOSAL_SCHEMA_VERSION",
    "CandidateProposal",
    "CandidateProposalGeometry",
    "EntryType",
    "PolicyEligibility",
    "ProposalChoice",
    "ProposalChoiceMenu",
]
