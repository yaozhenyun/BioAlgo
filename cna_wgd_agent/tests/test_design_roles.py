import json
from pathlib import Path
import pytest

from bioalgo.workers import DeepAgentsWorker
from bioalgo.campaign_limits import campaign_limits
from test_analysis_submission import provider_for, tool_response


@pytest.mark.parametrize("backend", ["native", "json_action"])
@pytest.mark.parametrize("role,tool,artifact", [
    ("literature_researcher", "submit_literature", "literature-review.json"),
    ("idea_generator", "submit_ideas", "design-proposal.json"),
])
def test_design_roles_read_frozen_sources_and_submit_with_shared_budget(tmp_path, monkeypatch, backend, role, tool, artifact):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response(backend, "read_json", {"path": "sources.json", "pointer": "/id"}, "read")
        assert "frozen-source-731" in json.dumps(payload["input"])
        return tool_response(backend, tool, {"content": json.dumps({"source_id": "frozen-source-731", "limits": "hypothesis"})}, "submit")
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget(role, max_requests=4, timeout_seconds=120):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            role, "Read sources then submit the requested JSON.", tmp_path / "worker",
            required_artifacts=[artifact], initial_files={"sources.json": '{"id":"frozen-source-731"}'})
    assert json.loads((Path(result.workspace) / artifact).read_text())["source_id"] == "frozen-source-731"
    assert result.audit["requests_used"] == 2
    assert campaign_limits({})["role_budgets"][role] == {"max_requests": 8, "timeout_seconds": 600}
    for event in result.audit["effective_model_bindings"]:
        assert not set(event["tools"]) & {"execute", "task", "write_file", "edit_file", "delete"}


@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_new_role_bad_json_corrected_in_same_finite_session(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        return tool_response(backend, "submit_ideas", {"content": "{bad" if len(calls)==1 else '{"selected":"mechanism"}'}, "submit"+str(len(calls)))
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("idea_generator", max_requests=3, timeout_seconds=120):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            "idea_generator", "Submit a design JSON object.", tmp_path / "worker", required_artifacts=["design-proposal.json"])
    assert len(calls) == 2
    assert json.loads((Path(result.workspace) / "design-proposal.json").read_text()) == {"selected": "mechanism"}
    validations = [item for event in result.audit["effective_model_bindings"] for item in event.get("design_submission_validation", [])]
    assert [v["accepted"] for v in validations] == [False, True]


@pytest.mark.parametrize("backend", ["native", "json_action"])
@pytest.mark.parametrize("role,tool,artifact", [
    ("literature_researcher", "submit_literature", "literature-review.json"),
    ("idea_generator", "submit_ideas", "design-proposal.json"),
])
def test_real_worker_submission_matches_denovo_controller_schema(tmp_path, monkeypatch, backend, role, tool, artifact):
    from bioalgo.denovo_campaign import validate_literature, validate_design
    from test_denovo_campaign import literature, design
    document = literature() if role == "literature_researcher" else design()
    validate = validate_literature if role == "literature_researcher" else validate_design
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, "_transport", lambda payload:
                        tool_response(backend, tool, {"content": json.dumps(document)}, "submit"))
    with provider.role_budget(role, max_requests=3, timeout_seconds=120):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            role, "Submit the exact requested source-grounded JSON.", tmp_path / "worker",
            required_artifacts=[artifact],
            initial_files={"sources/index.json": '{"sources":["PMID:1","PMID:2","PMID:3"]}'})
    saved = json.loads((Path(result.workspace) / artifact).read_text())
    assert validate(saved, {"PMID:1", "PMID:2", "PMID:3"}) == document
    assert result.audit["requests_used"] == 1
