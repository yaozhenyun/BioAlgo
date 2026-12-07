import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from bioalgo import partition_specialist as ps
from bioalgo.candidate_submission import _include_selected_partition

RAW = Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261205T182315Z-46d260df-parent/stages/round-001-partition-module-1-source/attempt-000/model-response.txt')

def test_original_parent_response_replays_and_includes_all_three_programs(tmp_path):
    text = RAW.read_text()
    assert sha256(RAW.read_bytes()).hexdigest() == 'e6cdc3c38be074e1e0fc8f208aa0603eb971c0f3f913d6fe9bf490934af31aa0'
    base = tmp_path/'base'
    base.mkdir()
    (base/'model-response.txt').write_text(text)
    response = SimpleNamespace(text=text, response_id='offline-replay', model='offline-replay')
    head = ps.authored_response(base, response)
    head['response_text_sha256'] = sha256(text.encode()).hexdigest()
    for index in range(3):
        directory = tmp_path/str(index)
        directory.mkdir()
        policy = ps.declared_policy(directory, head, index) if index else head
        source = ps.load_source(policy)
        assert source == ps.replay_policy(policy, text, index)[1].encode()
        key = sha256(source).hexdigest()
        marker = ('# bioalgo-include-partition '+key+'\n').encode()
        joined, bound = _include_selected_partition(marker + b'probe = 1\n', source.decode())
        assert bound == key and joined.startswith(source)
        compile(joined, '<candidate>', 'exec')

def test_limit_includes_multibyte_and_every_reconstructed_policy():
    prefix = 'MEMBERSHIP_POLICY = 0\ndef partition(obs): return MEMBERSHIP_POLICY\n#'
    source = prefix + 'x' * (ps.MAX_PARTITION_SOURCE_BYTES - len(prefix.encode()))
    direct = {'source':source, 'method':'bounded'}
    assert ps.response_policy(json.dumps(direct))[1] == source
    with pytest.raises(ValueError, match='UTF-8 bytes'):
        ps.response_policy(json.dumps({**direct,'source':source+'界'}))
    edits = {'method':'copy', 'base_sha256':sha256(source.encode()).hexdigest(), 'edits':[{'old':'return MEMBERSHIP_POLICY','new':'return (MEMBERSHIP_POLICY)'}]}
    with pytest.raises(ValueError, match='UTF-8 bytes'):
        ps.response_policy(json.dumps(edits), base_source=source.encode())
    controls = [{'method':'another', 'assignment':'MEMBERSHIP_POLICY = 1'}]
    with pytest.raises(ValueError, match='UTF-8 bytes'):
        ps.response_policy(json.dumps({**direct,'comparisons':controls}),1)
