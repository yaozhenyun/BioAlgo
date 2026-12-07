"""Check the independent-design directions at the actual role handoff."""
import pytest
from bioalgo import workers
from bioalgo.developer_handoff import focused_developer_handoff


@pytest.mark.parametrize("lane", ["parent", "denovo"])
@pytest.mark.parametrize("round_number", [1, 4])
@pytest.mark.parametrize("role", tuple(workers._SPATIAL_EXPRESSION_ROLE))
def test_role_receives_a_falsifiable_hypothesis(lane, round_number, role):
    prompt, files = workers.dual_development_context(lane, round_number, role, "TASK", {})
    if role == "developer":
        _, files, _ = focused_developer_handoff(prompt, files, None)
        prompt = files["development_task.md"]
    assert "adopt, adapt or reject fusion with evidence" in prompt
    assert "valid coordinates without H&E" in prompt
    assert "never use known clone counts" in prompt
    assert "molecular-only" in prompt and "coordinate-only" in prompt
    assert workers._SPATIAL_EXPRESSION_ROLE[role] in prompt
    assert "Implement the selectable fused and control paths" not in prompt
    assert "first experimental path combines" not in prompt
    if lane == "denovo":
        assert workers.PARENT_PARTITION_REFERENCE not in files
        assert "Build an independent" in prompt


def test_worker_prioritizes_evidence_over_a_specific_implementation():
    assert "Design the candidate's subclone estimator" in workers.SUBCLONE_REFIT
    assert "If alternating" in workers.SUBCLONE_REFIT
    assert "absence of a named algorithm is not a defect" in workers._SPATIAL_EXPRESSION_ROLE["code_reviewer"]
