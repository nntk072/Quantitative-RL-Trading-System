"""Build bounded, causal candidate proposal sets from eligible setups."""

from __future__ import annotations

from collections.abc import Callable

from decisioning.trade_setup import TradeSetupCandidate
from evaluation.candidate_proposal import (
    CANDIDATE_PROPOSAL_SCHEMA_VERSION,
    CandidateProposal,
    CandidateProposalGeometry,
    EntryType,
    PolicyEligibility,
    _finite,
)


def build_decision_proposals(
    candidate: TradeSetupCandidate,
    *,
    source_event_id: str,
    signal_confirmed_at: str,
    quote_observed_at: str,
    valid_from: str,
    expires_at: str,
    bid: float,
    ask: float,
    price_increment: float,
    max_wait_seconds: float,
    geometry_for_entry: Callable[[float], CandidateProposalGeometry | None],
    source_zone: tuple[float, float] | None = None,
    source_geometry_id: str = "market_quote",
    include_market: bool = True,
    atr_scale: float | None = None,
    current_session: str = "unknown",
    current_regime: str = "unknown",
    latency_estimate_ms: float | None = None,
    estimated_round_trip_cost_points: float | None = None,
    evidence_quality_flags: tuple[str, ...] = (),
    causal_feature_availability: tuple[str, ...] = (),
    policy_eligibility: PolicyEligibility = "not_evaluated",
    eligible_action_fill_time: str | None = None,
    session_close_time: str | None = None,
) -> tuple[CandidateProposal, ...]:
    """Build a bounded market and optional zone-midpoint proposal set.

    ``geometry_for_entry`` returns stop and target menus followed by the fixed
    selected stop and target. The caller should use the production structural
    order builder and return ``None`` when no legal geometry exists.

    Args:
        candidate: Eligible setup selected for proposal generation.
        source_event_id: Stable identity of the source setup event.
        signal_confirmed_at: Time when the setup became observable.
        quote_observed_at: Time when the proposal quote was observed.
        valid_from: Earliest time at which the proposal can be acted on.
        expires_at: Latest time at which the proposal remains valid.
        bid: Bid quote used for market entry and spread calculations.
        ask: Ask quote used for market entry and spread calculations.
        price_increment: Minimum valid price step for generated order prices.
        max_wait_seconds: Maximum allowed time from validity to expiry.
        geometry_for_entry: Builder returning menus and fixed choices for an entry price.
        source_zone: Optional low and high boundaries for a zone-midpoint limit.
        source_geometry_id: Stable identity for the geometry source.
        include_market: Whether to include a quote-side market proposal.
        atr_scale: Optional ATR scale recorded with the proposal.
        current_session: Session label at proposal time.
        current_regime: Regime label at proposal time.
        latency_estimate_ms: Optional execution-latency estimate.
        estimated_round_trip_cost_points: Optional estimated round-trip cost.
        evidence_quality_flags: Quality limitations attached to the proposal.
        causal_feature_availability: Feature availability evidence at decision time.
        policy_eligibility: Whether policy eligibility was evaluated for the setup.
        eligible_action_fill_time: Fill time for an eligible action, when known.
        session_close_time: Session boundary that can invalidate the proposal.

    Returns:
        Market and zone-limit proposals with independently built order geometry.

    Raises:
        ValueError: If the candidate is no-trade, lacks an idea or setup timeframe, has a non-
            positive or crossed quote, a non-positive price increment, a direction other than -1 or
            1, or source-zone bounds out of order.
    """
    if candidate.is_no_trade:
        raise ValueError("NO_TRADE does not produce an executable candidate proposal")
    if candidate.idea is None or candidate.setup_timeframe is None:
        raise ValueError("executable candidate requires idea and source timeframe")
    bid_value = _finite(bid, "bid", required=True)
    ask_value = _finite(ask, "ask", required=True)
    increment = _finite(price_increment, "price_increment", required=True)
    assert bid_value is not None and ask_value is not None and increment is not None
    if bid_value <= 0.0 or ask_value < bid_value:
        raise ValueError("proposal quote must be positive and non-crossed")
    if increment <= 0.0:
        raise ValueError("price_increment must be positive")
    direction = int(candidate.direction)
    if direction not in (-1, 1):
        raise ValueError("executable candidate direction must be -1 or 1")
    market_entry = ask_value if direction > 0 else bid_value
    quote_spread = ask_value - bid_value
    entries: list[tuple[EntryType, float]] = [("market", market_entry)] if include_market else []
    if source_zone is not None:
        low = _finite(source_zone[0], "source_zone_low", required=True)
        high = _finite(source_zone[1], "source_zone_high", required=True)
        assert low is not None and high is not None
        if low > high:
            raise ValueError("source zone bounds must be ordered")
        zone_midpoint = (low + high) / 2.0 / increment
        limit_entry = round(zone_midpoint) * increment
        # A limit that is already marketable at proposal time is an immediate
        # order and cannot be treated as a pending-entry hypothesis.
        pending_side = limit_entry < ask_value if direction > 0 else limit_entry > bid_value
        if low <= limit_entry <= high and pending_side:
            entries.append(("limit", float(limit_entry)))

    proposals: list[CandidateProposal] = []
    for entry_type, entry_price in entries:
        geometry = geometry_for_entry(entry_price)
        if geometry is None:
            continue
        stop_choices, target_choices, selected_stop_choice, selected_target_choice = geometry
        proposals.append(
            CandidateProposal(
                candidate_id=candidate.candidate_id,
                idea_family=candidate.idea,
                source_timeframe=candidate.setup_timeframe,
                direction=direction,
                source_event_id=source_event_id,
                signal_confirmed_at=signal_confirmed_at,
                quote_observed_at=quote_observed_at,
                valid_from=valid_from,
                expires_at=expires_at,
                entry_type=entry_type,
                proposed_entry_price=float(entry_price),
                permissible_stop_choices=tuple(stop_choices),
                permissible_target_choices=tuple(target_choices),
                price_increment=increment,
                max_wait_seconds=max_wait_seconds,
                selected_stop_choice=selected_stop_choice,
                selected_target_choice=selected_target_choice,
                source_zone_low=None if source_zone is None else source_zone[0],
                source_zone_high=None if source_zone is None else source_zone[1],
                atr_scale=atr_scale,
                spread_at_proposal=quote_spread,
                source_geometry_id=source_geometry_id,
                current_session=current_session,
                current_regime=current_regime,
                latency_estimate_ms=latency_estimate_ms,
                estimated_round_trip_cost_points=estimated_round_trip_cost_points,
                evidence_quality_flags=evidence_quality_flags,
                causal_feature_availability=causal_feature_availability,
                policy_eligibility=policy_eligibility,
                eligible_action_fill_time=eligible_action_fill_time,
                session_close_time=session_close_time,
            )
        )
    return tuple(proposals)


__all__ = [
    "CANDIDATE_PROPOSAL_SCHEMA_VERSION",
    "CandidateProposal",
    "CandidateProposalGeometry",
    "build_decision_proposals",
]
