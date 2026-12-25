import pandas as pd
from research_tools.evaluation.evaluation import run_candidate_expectancy as module

from evaluation.candidate_proposals import CandidateProposal


def test_registered_mapping_resolver_passes_exact_context_proposal_and_grid(
    monkeypatch, tmp_path
) -> None:
    grid = pd.date_range("2025-01-02T10:00:00Z", periods=2, freq="min")
    proposal = CandidateProposal(
        candidate_id=1,
        idea_family="fvg_retest",
        source_timeframe="M1",
        direction=1,
        source_event_id="event-1",
        signal_confirmed_at="2025-01-02T10:00:00Z",
        quote_observed_at="2025-01-02T10:00:00Z",
        valid_from="2025-01-02T10:00:00Z",
        expires_at="2025-01-02T10:01:00Z",
        entry_type="market",
        proposed_entry_price=100.0,
        permissible_stop_choices=(("stop", 99.0),),
        permissible_target_choices=(("target", 101.0),),
        price_increment=0.01,
        max_wait_seconds=60.0,
        proposal_id="proposal-1",
    )
    expected = object()
    received = {}

    def resolve(**kwargs):
        received.update(kwargs)
        return expected

    monkeypatch.setattr(module, "resolve_registered_horizon_mapping", resolve)
    resolver = module._registered_mapping_resolver(
        registry_root=tmp_path / "registry",
        study_id="study",
        run_id="run",
        dataset_id="dataset",
        protocol_sha256="a" * 64,
        mapping_set_id="b" * 64,
        bar_grid=grid,
    )

    assert resolver(proposal) is expected
    assert received == {
        "registry_root": tmp_path / "registry",
        "study_id": "study",
        "run_id": "run",
        "dataset_id": "dataset",
        "protocol_sha256": "a" * 64,
        "mapping_set_id": "b" * 64,
        "proposal": proposal,
        "bar_grid": grid,
    }
