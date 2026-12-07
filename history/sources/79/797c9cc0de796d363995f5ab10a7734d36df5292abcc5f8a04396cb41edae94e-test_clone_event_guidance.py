"""Check the subclone guidance at the actual worker graph entry point, offline."""
from types import SimpleNamespace

import deepagents
import pytest
from deepagents.middleware import summarization

from bioalgo import workers


class GraphCaptured(Exception):
    pass


@pytest.mark.parametrize(
    ("role", "artifacts", "files", "enabled"),
    [
        ("idea_generator", ["design-proposal.json"], {}, True),
        ("experiment_manager", ["experiment.json"], {"archive.json": "[]"}, True),
        ("developer", ["candidate.py", "design.md"], {}, True),
        ("code_reviewer", ["review.json"], {}, True),
        ("performance_analyst", ["analysis.md"], {}, True),
        ("developer", ["candidate.py", "design.md"], {}, False),
    ],
)
def test_clone_event_guidance_in_worker_graph(tmp_path, monkeypatch, role, artifacts, files, enabled):
    def capture(**options):
        prompt = options["system_prompt"]
        if enabled:
            assert workers.SUBCLONE_ROLE_FOCUS[role] in prompt
            assert "normal/background component" in prompt
            assert "Select K from observations" in prompt
            assert "Clonalscope" in prompt and "SlideCNA" in prompt and "CalicoST" in prompt
            assert "truth maps are evaluator-only" in prompt
            assert "counts used to score it" in prompt
        else:
            assert workers.SUBCLONE_REFIT not in prompt
        raise GraphCaptured

    monkeypatch.setattr(deepagents, "create_deep_agent", capture)
    monkeypatch.setattr(deepagents, "register_harness_profile", lambda *args, **kwargs: None)
    monkeypatch.setattr(workers, "responses_chat_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(summarization, "create_summarization_middleware", lambda *args: None)
    worker = workers.DeepAgentsWorker(SimpleNamespace(configured=True, role_budget_snapshot=lambda: None), explicit_submission=True)
    with pytest.raises(GraphCaptured):
        worker.run(role, "Use the approved task.", tmp_path, required_artifacts=artifacts,
                   initial_files=files, subclone_refit_guidance=enabled)
