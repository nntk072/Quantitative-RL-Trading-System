import pandas as pd
import pytest
from research_tools.simulation.evaluation.audit_candidate_outcome_replay_sample import (
    SOURCE_FILES as SAMPLE_SOURCE_FILES,
)
from research_tools.simulation.evaluation.replay_candidate_proposal_outcomes import (
    OUTCOME_SOURCE_FILES,
)
from research_tools.simulation.evaluation.verify_candidate_proposal_outcomes import (
    _selected_bracket_names,
)


def test_selected_bracket_names_require_the_fixed_pair_to_be_in_each_menu() -> None:
    proposals = pd.DataFrame(
        [
            {
                "proposal_id": "proposal-1",
                "permissible_stop_choices": '[["s1", 99.0], ["s2", 98.0]]',
                "permissible_target_choices": '[["t1", 102.0], ["t2", 103.0]]',
                "selected_stop_choice": '["s2", 98.0]',
                "selected_target_choice": '["t1", 102.0]',
            }
        ]
    )

    assert _selected_bracket_names(proposals) == {"proposal-1": ("s2", "t1")}

    proposals.loc[0, "selected_stop_choice"] = '["missing", 98.0]'
    with pytest.raises(ValueError, match="selected stop choice is not in its permissible menu"):
        _selected_bracket_names(proposals)


def test_replay_sample_audits_the_same_sources_as_the_full_outcome_packet() -> None:
    assert set(SAMPLE_SOURCE_FILES) == set(OUTCOME_SOURCE_FILES)
    assert "evaluation/candidate_proposal.py" in OUTCOME_SOURCE_FILES
    assert "research_tools/simulation/evaluation/replay_candidate_proposal_outcomes.py" in (
        OUTCOME_SOURCE_FILES
    )
