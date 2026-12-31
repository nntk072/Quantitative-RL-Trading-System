from __future__ import annotations

from fractions import Fraction
from typing import Any

import pytest

from market_data.futures.calendar import (
    SessionBreak,
    VenueCalendar,
    VenueCalendarRevision,
    VenueSession,
)
from market_data.futures.identity_resolver import (
    CalendarRollEvidence,
    resolve_futures_feature_identity,
)
from market_data.futures.rollover import (
    CalendarRollRule,
    CompletedSessionVolume,
    PriceObservation,
    RollContractEvidence,
    RollDecision,
    RollOpportunityCompletenessWitness,
    RollOverlap,
    VolumeCrossoverRule,
    contract_mapping_content_sha256,
    decide_calendar_roll,
    forward_link_prices,
    roll_ledger_content_sha256,
    roll_opportunity_witness_set_sha256,
    volume_crossover_evidence,
)
from market_data.futures.specs import InstrumentMaster, InstrumentSpec

_SHA_OLD = "a" * 64
_SHA_NEW = "b" * 64
_SHA_VOLUME = "c" * 64


def _calendar(*, revision_id: str = "r1", published_at_ns: int = 0) -> VenueCalendar:
    revision = VenueCalendarRevision(
        calendar_id="FIXTURE.calendar.v1",
        timezone_id="UTC",
        revision_id=revision_id,
        source_ref=f"fixture:{revision_id}",
        source_sha256=_SHA_VOLUME,
        published_at_ns=published_at_ns,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-05",
        sessions=(
            VenueSession("1970-01-01", 0, 8_000, (SessionBreak(7_500, 7_600),)),
            VenueSession("1970-01-02", 86_400_000_000_000, 86_400_000_008_000),
            VenueSession("1970-01-03", None, None, closed_reason="holiday"),
            VenueSession("1970-01-04", 259_200_000_000_000, 259_200_000_008_000),
        ),
    )
    return VenueCalendar((revision,))


def _volume_calendar(*, revision_id: str = "r1", published_at_ns: int = 0) -> VenueCalendar:
    """Build a synthetic calendar whose close clocks match the volume fixtures."""
    revision = VenueCalendarRevision(
        calendar_id="FIXTURE.calendar.v1",
        timezone_id="UTC",
        revision_id=revision_id,
        source_ref=f"fixture:{revision_id}",
        source_sha256=_SHA_VOLUME,
        published_at_ns=published_at_ns,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-05",
        sessions=(
            VenueSession("1970-01-01", 0, 6_000),
            VenueSession("1970-01-02", 6_000, 6_500),
            VenueSession("1970-01-03", None, None, closed_reason="holiday"),
            VenueSession("1970-01-04", 6_500, 7_000),
        ),
    )
    return VenueCalendar((revision,))


def _spec(
    instrument_id: str,
    *,
    expiry_ns: int,
    first_notice_ns: int,
    last_trade_ns: int,
) -> InstrumentSpec:
    return InstrumentSpec(
        instrument_id=instrument_id,
        venue="FIXTURE",
        root="TEST",
        contract_code=instrument_id,
        currency="USD",
        tick_size_num=1,
        tick_size_den=4,
        multiplier_num=1,
        multiplier_den=1,
        expiry_ns=expiry_ns,
        first_notice_ns=first_notice_ns,
        last_trade_ns=last_trade_ns,
        session_calendar_id="FIXTURE.calendar.v1",
        effective_from_ns=0,
        effective_to_ns=None,
        source_ref=f"fixture:{instrument_id}",
    )


def _catalog() -> tuple[InstrumentMaster, tuple[RollContractEvidence, ...]]:
    old = _spec("FIXTURE.TEST.OLD", expiry_ns=10_000, first_notice_ns=8_000, last_trade_ns=9_000)
    new = _spec("FIXTURE.TEST.NEW", expiry_ns=20_000, first_notice_ns=18_000, last_trade_ns=19_000)
    master = InstrumentMaster((old, new))
    evidence = (
        RollContractEvidence(old, published_at_ns=1_000, source_snapshot_sha256=_SHA_OLD),
        RollContractEvidence(new, published_at_ns=2_000, source_snapshot_sha256=_SHA_NEW),
    )
    return master, evidence


def _rule(volume_crossover: VolumeCrossoverRule | None = None) -> CalendarRollRule:
    return CalendarRollRule(
        rule_id="fixture:calendar-roll.v1",
        decision_lead_ns=1_000,
        delivery_buffer_ns=100,
        volume_crossover=volume_crossover,
    )


def _volumes() -> tuple[CompletedSessionVolume, ...]:
    rows: list[CompletedSessionVolume] = []
    for session_date, close_ns, old, new in (
        ("1970-01-01", 6_000, 100, 120),
        ("1970-01-02", 6_500, 100, 130),
    ):
        rows.extend(
            (
                CompletedSessionVolume(
                    "FIXTURE.TEST.OLD", session_date, close_ns, close_ns + 10, old, _SHA_VOLUME
                ),
                CompletedSessionVolume(
                    "FIXTURE.TEST.NEW", session_date, close_ns, close_ns + 20, new, _SHA_VOLUME
                ),
            )
        )
    return tuple(rows)


def test_calendar_roll_uses_only_contract_expiry_published_before_decision() -> None:
    master, evidence = _catalog()
    rule = _rule()

    before_cutoff = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 6_500, 6_600, rule, venue_calendar=_calendar()
    )
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, rule, venue_calendar=_calendar()
    )
    delayed_next = (
        evidence[0],
        RollContractEvidence(evidence[1].spec, 7_101, _SHA_NEW),
    )

    assert before_cutoff is None
    assert decision is not None
    assert decision.old_id == "FIXTURE.TEST.OLD"
    assert decision.new_id == "FIXTURE.TEST.NEW"
    assert decision.decision_ns == 7_100
    assert decision.effective_ns == 7_200
    assert len(decision.evidence_hash) == 64
    with pytest.raises(ValueError, match="no published, eligible next contract"):
        decide_calendar_roll(
            master, "FIXTURE.TEST.OLD", delayed_next, 7_100, 7_200, rule, venue_calendar=_calendar()
        )


def test_roll_fails_closed_when_delivery_cutoff_is_reached() -> None:
    master, evidence = _catalog()

    with pytest.raises(ValueError, match="delivery-risk cutoff"):
        decide_calendar_roll(
            master, "FIXTURE.TEST.OLD", evidence, 7_900, 7_950, _rule(), venue_calendar=_calendar()
        )


def test_volume_crossover_uses_only_completed_published_sessions() -> None:
    rows = _volumes()
    rule = VolumeCrossoverRule(consecutive_sessions=2, minimum_ratio=Fraction(1, 1))
    expected_session_dates = ("1970-01-01", "1970-01-02")

    before_publication, _ = volume_crossover_evidence(
        "FIXTURE.TEST.OLD",
        "FIXTURE.TEST.NEW",
        rows,
        6_510,
        rule,
        expected_session_dates=expected_session_dates,
        venue_calendar=_volume_calendar(),
    )
    after_publication, digest = volume_crossover_evidence(
        "FIXTURE.TEST.OLD",
        "FIXTURE.TEST.NEW",
        rows,
        6_520,
        rule,
        expected_session_dates=expected_session_dates,
        venue_calendar=_volume_calendar(),
    )

    assert not before_publication
    assert after_publication
    assert len(digest) == 64


def test_volume_crossover_rejects_claimed_close_before_resolved_calendar_close() -> None:
    rows = list(_volumes())
    rows[0] = CompletedSessionVolume(
        rows[0].instrument_id,
        rows[0].session_date,
        5_999,
        8_010,
        rows[0].volume,
        rows[0].source_sha256,
    )

    with pytest.raises(ValueError, match="close does not match resolved venue session"):
        volume_crossover_evidence(
            "FIXTURE.TEST.OLD",
            "FIXTURE.TEST.NEW",
            rows,
            9_000,
            VolumeCrossoverRule(consecutive_sessions=2),
            expected_session_dates=("1970-01-01", "1970-01-02"),
            venue_calendar=_volume_calendar(),
        )


def test_volume_crossover_rejects_evidence_from_different_resolved_revision() -> None:
    base = _volume_calendar().revisions[0]
    changed_sessions = list(base.sessions)
    changed_sessions[0] = VenueSession("1970-01-01", 0, 5_999)
    revised = VenueCalendarRevision(
        calendar_id=base.calendar_id,
        timezone_id=base.timezone_id,
        revision_id="r2",
        source_ref="fixture:r2",
        source_sha256=_SHA_NEW,
        published_at_ns=8_000,
        effective_from_date=base.effective_from_date,
        effective_to_date=base.effective_to_date,
        sessions=tuple(changed_sessions),
    )

    with pytest.raises(ValueError, match="close does not match resolved venue session"):
        volume_crossover_evidence(
            "FIXTURE.TEST.OLD",
            "FIXTURE.TEST.NEW",
            _volumes(),
            9_000,
            VolumeCrossoverRule(consecutive_sessions=2),
            expected_session_dates=("1970-01-01", "1970-01-02"),
            venue_calendar=VenueCalendar((_volume_calendar().revisions[0], revised)),
        )


def test_volume_crossover_does_not_accept_evidence_for_other_session_dates() -> None:
    passed, _ = volume_crossover_evidence(
        "FIXTURE.TEST.OLD",
        "FIXTURE.TEST.NEW",
        _volumes(),
        7_000,
        VolumeCrossoverRule(consecutive_sessions=2),
        expected_session_dates=("1970-01-02", "1970-01-04"),
        venue_calendar=_volume_calendar(),
    )

    assert not passed


def test_volume_window_rejects_omitted_open_sessions_and_holidays() -> None:
    rule = VolumeCrossoverRule(consecutive_sessions=2)
    with pytest.raises(ValueError, match="every consecutive open"):
        volume_crossover_evidence(
            "FIXTURE.TEST.OLD",
            "FIXTURE.TEST.NEW",
            _volumes(),
            7_000,
            rule,
            expected_session_dates=("1970-01-01", "1970-01-04"),
            venue_calendar=_calendar(),
        )
    with pytest.raises(ValueError, match="every consecutive open"):
        volume_crossover_evidence(
            "FIXTURE.TEST.OLD",
            "FIXTURE.TEST.NEW",
            _volumes(),
            7_000,
            rule,
            expected_session_dates=("1970-01-02", "1970-01-03"),
            venue_calendar=_calendar(),
        )


def test_volume_window_rejects_missing_calendar_rows() -> None:
    original = _volume_calendar().revisions[0]
    missing_row_revision = VenueCalendarRevision(
        calendar_id=original.calendar_id,
        timezone_id=original.timezone_id,
        revision_id="missing-row",
        source_ref="fixture:missing-row",
        source_sha256=_SHA_VOLUME,
        published_at_ns=0,
        effective_from_date=original.effective_from_date,
        effective_to_date=original.effective_to_date,
        sessions=(original.sessions[0], *original.sessions[2:]),
    )
    with pytest.raises(ValueError, match="lacks a published row"):
        volume_crossover_evidence(
            "FIXTURE.TEST.OLD",
            "FIXTURE.TEST.NEW",
            _volumes(),
            7_000,
            VolumeCrossoverRule(2),
            expected_session_dates=("1970-01-01", "1970-01-02"),
            venue_calendar=VenueCalendar((missing_row_revision,)),
        )


def test_volume_digest_binds_selected_calendar_revision_and_ignores_future_revision() -> None:
    old_calendar = _volume_calendar()
    future_revision = VenueCalendarRevision(
        calendar_id="FIXTURE.calendar.v1",
        timezone_id="UTC",
        revision_id="future-r2",
        source_ref="fixture:future-r2",
        source_sha256=_SHA_NEW,
        published_at_ns=8_000,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-05",
        sessions=old_calendar.revisions[0].sessions,
    )
    extended = VenueCalendar((*old_calendar.revisions, future_revision))
    rule = VolumeCrossoverRule(3)
    session_dates = ("1970-01-01", "1970-01-02", "1970-01-04")
    _, original_digest = volume_crossover_evidence(
        "FIXTURE.TEST.OLD",
        "FIXTURE.TEST.NEW",
        _volumes(),
        7_000,
        rule,
        expected_session_dates=session_dates,
        venue_calendar=old_calendar,
    )
    _, extended_digest = volume_crossover_evidence(
        "FIXTURE.TEST.OLD",
        "FIXTURE.TEST.NEW",
        _volumes(),
        7_000,
        rule,
        expected_session_dates=session_dates,
        venue_calendar=extended,
    )
    changed_sessions = list(old_calendar.revisions[0].sessions)
    changed_sessions[2] = VenueSession("1970-01-03", None, None, closed_reason="exchange holiday")
    changed_revision = VenueCalendarRevision(
        calendar_id="FIXTURE.calendar.v1",
        timezone_id="UTC",
        revision_id="r3",
        source_ref="fixture:r3",
        source_sha256=_SHA_NEW,
        published_at_ns=1,
        effective_from_date="1970-01-01",
        effective_to_date="1970-01-05",
        sessions=tuple(changed_sessions),
    )
    changed_calendar = VenueCalendar((changed_revision,))
    _, changed_digest = volume_crossover_evidence(
        "FIXTURE.TEST.OLD",
        "FIXTURE.TEST.NEW",
        _volumes(),
        7_000,
        rule,
        expected_session_dates=session_dates,
        venue_calendar=changed_calendar,
    )

    assert original_digest == extended_digest
    assert original_digest != changed_digest


@pytest.mark.parametrize("effective_ns", [8_001, 7_550])
def test_calendar_roll_rejects_outside_session_and_maintenance_break(effective_ns: int) -> None:
    master, evidence = _catalog()
    with pytest.raises(ValueError, match="inside an open venue session"):
        decide_calendar_roll(
            master,
            "FIXTURE.TEST.OLD",
            evidence,
            7_100,
            effective_ns,
            _rule(),
            venue_calendar=_calendar(),
        )


def test_calendar_roll_accepts_effective_time_in_open_session() -> None:
    master, evidence = _catalog()
    result = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, _rule(), venue_calendar=_calendar()
    )
    assert result is not None


def test_volume_roll_fails_closed_when_expected_session_is_missing_for_both_contracts() -> None:
    master, evidence = _catalog()
    expected_session_dates = ("1970-01-01", "1970-01-02")
    rows = ()
    volume_rule = VolumeCrossoverRule(consecutive_sessions=2, minimum_ratio=Fraction(1, 1))

    decision = decide_calendar_roll(
        master,
        "FIXTURE.TEST.OLD",
        evidence,
        6_700,
        6_800,
        _rule(volume_rule),
        volume_evidence=rows,
        expected_volume_session_dates=expected_session_dates,
        venue_calendar=_calendar(),
    )

    assert decision is None


def test_forward_linking_scales_only_future_features_and_preserves_raw_prices() -> None:
    master, evidence = _catalog()
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, _rule(), venue_calendar=_calendar()
    )
    assert decision is not None
    observations = (
        PriceObservation("FIXTURE.TEST.OLD", 7_000, 7_000, Fraction(100)),
        PriceObservation("FIXTURE.TEST.OLD", 7_100, 7_100, Fraction(101)),
        PriceObservation("FIXTURE.TEST.NEW", 7_200, 7_200, Fraction(102)),
        PriceObservation("FIXTURE.TEST.NEW", 7_300, 7_300, Fraction(104)),
    )
    overlap = RollOverlap(
        old_id="FIXTURE.TEST.OLD",
        new_id="FIXTURE.TEST.NEW",
        old_price=Fraction(101),
        new_price=Fraction(102),
        old_event_ns=7_050,
        new_event_ns=7_051,
        old_available_at_ns=7_060,
        new_available_at_ns=7_061,
        source_ref="fixture:overlap",
        source_sha256=_SHA_NEW,
    )

    linked = forward_link_prices(
        observations,
        (decision,),
        (overlap,),
        max_overlap_age_ns=100,
        max_overlap_skew_ns=2,
    )
    extended = forward_link_prices(
        observations + (PriceObservation("FIXTURE.TEST.NEW", 7_400, 7_400, Fraction(106)),),
        (decision,),
        (overlap,),
        max_overlap_age_ns=100,
        max_overlap_skew_ns=2,
    )

    assert linked[1].feature_price == Fraction(101)
    assert linked[2].raw_price == Fraction(102)
    assert linked[2].feature_price == Fraction(101)
    assert linked[2].scale == Fraction(101, 102)
    assert linked[2].segment_id == 1
    assert linked[: len(observations)] == extended[: len(observations)]
    assert len(roll_ledger_content_sha256((decision,), (overlap,))) == 64
    assert (
        len(contract_mapping_content_sha256("FIXTURE.TEST.OLD", 6_000, _SHA_OLD, (decision,))) == 64
    )


def test_futures_identity_resolver_requires_verified_coverage_for_causal_rolls() -> None:
    master, evidence = _catalog()
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, _rule(), venue_calendar=_calendar()
    )
    assert decision is not None
    overlap = RollOverlap(
        old_id="FIXTURE.TEST.OLD",
        new_id="FIXTURE.TEST.NEW",
        old_price=Fraction(101),
        new_price=Fraction(102),
        old_event_ns=7_050,
        new_event_ns=7_051,
        old_available_at_ns=7_060,
        new_available_at_ns=7_061,
        source_ref="fixture:overlap",
        source_sha256=_SHA_NEW,
    )

    with pytest.raises(ValueError, match="coverage receipt"):
        resolve_futures_feature_identity(
            venue_calendar=_calendar(),
            instrument_master=master,
            input_timestamp_ns=7_300,
            knowledge_cutoff_ns=7_300,
            session_date="1970-01-01",
            mapping_start_ns=1_000,
            initial_contract=evidence[0],
            contract_evidence=evidence,
            roll_rule=_rule(),
            roll_evidence=(CalendarRollEvidence(decision),),
            overlaps=(overlap,),
        )


def test_futures_identity_resolver_rejects_empty_ledger_without_coverage() -> None:
    master, evidence = _catalog()

    with pytest.raises(ValueError, match="coverage receipt"):
        resolve_futures_feature_identity(
            venue_calendar=_calendar(),
            instrument_master=master,
            input_timestamp_ns=6_500,
            knowledge_cutoff_ns=6_500,
            session_date="1970-01-01",
            mapping_start_ns=1_000,
            initial_contract=evidence[0],
            contract_evidence=evidence,
            roll_rule=_rule(),
            roll_evidence=(),
            overlaps=(),
        )


def test_futures_identity_resolver_rejects_noncausal_or_incomplete_evidence() -> None:
    master, evidence = _catalog()
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, _rule(), venue_calendar=_calendar()
    )
    assert decision is not None
    common: dict[str, Any] = {
        "venue_calendar": _calendar(),
        "instrument_master": master,
        "input_timestamp_ns": 7_300,
        "knowledge_cutoff_ns": 7_300,
        "session_date": "1970-01-01",
        "mapping_start_ns": 1_000,
        "initial_contract": evidence[0],
        "contract_evidence": evidence,
        "roll_rule": _rule(),
        "roll_evidence": (CalendarRollEvidence(decision),),
        "overlaps": (),
    }

    with pytest.raises(ValueError, match="one unique overlap"):
        resolve_futures_feature_identity(**common)
    with pytest.raises(ValueError, match="knowledge cutoff"):
        resolve_futures_feature_identity(**{**common, "knowledge_cutoff_ns": 7_301})
    with pytest.raises(ValueError, match="requested session date"):
        resolve_futures_feature_identity(**{**common, "session_date": "1970-01-02"})
    late_initial = RollContractEvidence(evidence[0].spec, 1_001, _SHA_OLD)
    with pytest.raises(ValueError, match="published by mapping start"):
        resolve_futures_feature_identity(
            **{
                **common,
                "initial_contract": late_initial,
                "contract_evidence": (late_initial, evidence[1]),
            }
        )
    premature_next = RollDecision(
        "FIXTURE.TEST.NEW",
        "FIXTURE.TEST.THIRD",
        7_199,
        7_300,
        _rule().rule_id,
        _SHA_NEW,
    )
    with pytest.raises(ValueError, match="follow the prior mapping activation"):
        resolve_futures_feature_identity(
            **{
                **common,
                "input_timestamp_ns": 7_400,
                "knowledge_cutoff_ns": 7_400,
                "roll_evidence": (
                    CalendarRollEvidence(decision),
                    CalendarRollEvidence(premature_next),
                ),
            }
        )


def test_missing_overlap_resets_structure_and_honors_warmup() -> None:
    master, evidence = _catalog()
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, _rule(), venue_calendar=_calendar()
    )
    assert decision is not None
    observations = (
        PriceObservation("FIXTURE.TEST.OLD", 7_000, 7_000, Fraction(100)),
        PriceObservation("FIXTURE.TEST.NEW", 7_200, 7_200, Fraction(102)),
        PriceObservation("FIXTURE.TEST.NEW", 7_300, 7_300, Fraction(103)),
        PriceObservation("FIXTURE.TEST.NEW", 7_400, 7_400, Fraction(104)),
    )

    linked = forward_link_prices(
        observations,
        (decision,),
        (),
        max_overlap_age_ns=100,
        max_overlap_skew_ns=2,
        warmup_observations=2,
    )

    assert linked[1].structural_reset
    assert linked[1].feature_price is None
    assert linked[2].warmup
    assert linked[2].feature_price is None
    assert linked[3].feature_price == Fraction(104)
    assert linked[3].segment_id == 1


def test_roll_opportunity_witness_covers_both_contracts_for_every_expected_session() -> None:
    decision = RollDecision("OLD", "NEW", 1_000, 2_000, "fixture-v1", _SHA_OLD)
    rows = tuple(
        CompletedSessionVolume(instrument, day, close_ns, close_ns + 10, 0, _SHA_VOLUME)
        for day, close_ns in (("1970-01-01", 100), ("1970-01-02", 200))
        for instrument in ("OLD", "NEW")
    )
    witness = RollOpportunityCompletenessWitness(
        decision=decision,
        expected_session_dates=("1970-01-01", "1970-01-02"),
        volume_rows=rows,
        calendar_id="fixture-calendar-v1",
        calendar_revision_sha256="d" * 64,
        roll_ledger_manifest_sha256="e" * 64,
        coverage_receipt_sha256="f" * 64,
        source_scope="fixture:paired-bars",
    )

    assert witness.status == "complete"
    assert witness.provenance == "unknown"
    assert RollOpportunityCompletenessWitness.from_metadata(witness.to_metadata()) == witness
    assert len(roll_opportunity_witness_set_sha256((witness,))) == 64

    partial = RollOpportunityCompletenessWitness(
        decision=decision,
        expected_session_dates=("1970-01-01", "1970-01-02"),
        volume_rows=rows[:-1],
        calendar_id="fixture-calendar-v1",
        calendar_revision_sha256="d" * 64,
        roll_ledger_manifest_sha256="e" * 64,
        coverage_receipt_sha256="f" * 64,
        source_scope="fixture:paired-bars",
    )
    unknown = RollOpportunityCompletenessWitness(
        decision=decision,
        expected_session_dates=None,
        volume_rows=(),
        calendar_id="fixture-calendar-v1",
        calendar_revision_sha256="d" * 64,
        roll_ledger_manifest_sha256="e" * 64,
        coverage_receipt_sha256="f" * 64,
        source_scope="fixture:paired-bars",
    )
    assert partial.status == "incomplete"
    assert unknown.status == "unknown"


def test_opposite_sign_overlap_resets_scale_and_applies_warmup() -> None:
    master, evidence = _catalog()
    decision = decide_calendar_roll(
        master, "FIXTURE.TEST.OLD", evidence, 7_100, 7_200, _rule(), venue_calendar=_calendar()
    )
    assert decision is not None
    observations = (
        PriceObservation("FIXTURE.TEST.OLD", 7_000, 7_000, Fraction(100)),
        PriceObservation("FIXTURE.TEST.NEW", 7_200, 7_200, Fraction(102)),
        PriceObservation("FIXTURE.TEST.NEW", 7_300, 7_300, Fraction(103)),
    )
    overlap = RollOverlap(
        old_id="FIXTURE.TEST.OLD",
        new_id="FIXTURE.TEST.NEW",
        old_price=Fraction(101),
        new_price=Fraction(-102),
        old_event_ns=7_050,
        new_event_ns=7_051,
        old_available_at_ns=7_060,
        new_available_at_ns=7_061,
        source_ref="fixture:opposite-sign-overlap",
        source_sha256=_SHA_NEW,
    )

    linked = forward_link_prices(
        observations,
        (decision,),
        (overlap,),
        max_overlap_age_ns=100,
        max_overlap_skew_ns=2,
        warmup_observations=1,
    )

    assert linked[1].raw_price == Fraction(102)
    assert linked[1].structural_reset
    assert linked[1].warmup
    assert linked[1].feature_price is None
    assert linked[2].raw_price == Fraction(103)
    assert linked[2].feature_price == Fraction(103)
