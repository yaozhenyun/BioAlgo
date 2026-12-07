import hashlib
import json
from pathlib import Path

import pytest
from bioalgo.candidate_submission import _include_selected_partition, make_candidate_submission
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response


SOURCE = "def partition(obs):\n    return obs['labels'], obs['normal']"
HASH = hashlib.sha256(SOURCE.encode()).hexdigest()
MARKER = '# bioalgo-include-partition ' + HASH
CLI = MARKER + '\n\n\ndef run_candidate(obs):\n    return partition(obs)\n'


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_worker_can_include_bound_model_source(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch, request_limit=3)
    def transport(payload):
        return tool_response(backend, 'submit_candidate', {'candidate_content': CLI, 'design_content': 'The draft uses the measured partition.'}, 'final')
    monkeypatch.setattr(provider, '_transport', transport)
    result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        'developer', 'Submit the prepared code.', tmp_path/'workers',
        required_artifacts=['candidate.py','design.md'],
        initial_files={'partition_study_source.py': SOURCE})
    combined = (Path(result.workspace)/'candidate.py').read_bytes()
    assert combined == CLI.replace(MARKER, SOURCE).encode()
    assert result.audit['completion_basis'] == 'validated_candidate_submission'


def test_replaced_workspace_source_cannot_override_trusted_source(tmp_path):
    (tmp_path/'partition_study_source.py').write_text('raise Exception("replaced")')
    submitted, audit = [], [{}]
    fn = make_candidate_submission(tmp_path, submitted, audit, selected_partition=SOURCE)
    fn.invoke({'candidate_content': CLI, 'design_content':'Example'})
    assert submitted and (tmp_path/'candidate.py').read_text() == CLI.replace(MARKER,SOURCE)
    assert audit[0]['candidate_source_inclusions'][0]['selected_partition_sha256'] == HASH


@pytest.mark.parametrize('value, module', [
    (CLI.replace(HASH,'0'*64), SOURCE), (CLI, None), (CLI+MARKER, SOURCE)])
def test_malformed_or_unbound_inclusion_stays_unsubmitted(tmp_path, value, module):
    submitted=[]
    fn=make_candidate_submission(tmp_path,submitted,selected_partition=module)
    receipt=json.loads(fn.invoke({'candidate_content':value,'design_content':'Example'}))
    assert not submitted and receipt['accepted'] is False
    assert (tmp_path/'candidate.py').read_text() == value


def test_directive_inside_python_string_is_preserved():
    draft=('example = """\n'+MARKER+'\n"""\n').encode()
    assert _include_selected_partition(draft, SOURCE) is None


@pytest.mark.parametrize('ending', [b'\n',b'\r\n'])
def test_source_insertion_retains_original_source_bytes(ending):
    source = "x = 1\r\ny = 2\r\n"
    marker = ('# bioalgo-include-partition '+hashlib.sha256(source.encode()).hexdigest()).encode()
    draft = b'# preceding comment'+ending+marker+ending+b'value = y'+ending
    included, _ = _include_selected_partition(draft, source)
    assert included == b'# preceding comment'+ending+source.encode()+b'value = y'+ending
