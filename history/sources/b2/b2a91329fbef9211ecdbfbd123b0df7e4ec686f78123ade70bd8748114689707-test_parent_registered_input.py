import json
from pathlib import Path
import pytest
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response

@pytest.mark.parametrize('backend',['native','json_action'])
def test_parent_archived_input_reaches_registered_read(tmp_path, monkeypatch, backend):
    root = Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261205T193624Z-b5948bde-parent/stages/round-001-plan-submission-0/attempt-000/workers')
    ws, = root.glob('session_*')
    files = {str(p.relative_to(ws)):p.read_text() for p in ws.rglob('*') if p.is_file()}
    study = json.loads(files['current_membership_study.json'])
    assert study['source_sha256'] and 'pilot' in study
    provider = provider_for(tmp_path, monkeypatch, request_limit=4)
    class ReachedRegisteredRead(BaseException):
        pass
    calls = []
    def transport(payload):
        calls.append(1)
        if len(calls) == 1:
            return tool_response(backend, 'read_json', {'path':'/current_membership_study.json','pointer':'/source_sha256'}, 'read')
        assert study['source_sha256'] in json.dumps(payload['input'])
        raise ReachedRegisteredRead()
    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ReachedRegisteredRead):
        DeepAgentsWorker(provider,backend,explicit_submission=True).run(
            'experiment_manager','Inspect the registered membership evidence.',tmp_path/'workers',
            required_artifacts=['experiment.json','experiment-evidence.json'],initial_files=files)
    assert len(calls) == 2
