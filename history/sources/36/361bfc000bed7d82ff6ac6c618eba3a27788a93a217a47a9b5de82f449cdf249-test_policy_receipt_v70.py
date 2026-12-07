"""Policy signal summaries preserve fail-closed routing and raw response privacy."""
from io import BytesIO
from pathlib import Path
import hashlib
import json
import runpy
import sys

import pytest

from bioalgo.provider import ProviderError
from bioalgo.response_stream import read_response_stream, remember_api_error


RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE / 'tests'))
from test_quota_pause_v61 import f

WATCH = runpy.run_path(str(RELEASE / 'runtime_error_watch.py'))
GUIDANCE = runpy.run_path(str(RELEASE / 'studio/planning_guidance.py'))
ARCHIVE = Path('/opt/bioalgo/runtime/launches/source-probe-recovery-dual-20261126-r1') / 'heartbeat-audits/v69-terminal-upstream-rejection/denovo-original.sse'
SHA = 'cca13006d72c5fe62adeb01d04755426103fb163a809d13802f2375fbcc55b73'


def test_exact_v69_response_keeps_single_request_and_records_explicit_policy_flag(f):
    provider = f.provider
    provider.max_retries = 1
    data = ARCHIVE.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA
    calls = []

    def transport(payload):
        calls.append(payload)
        return read_response_stream(BytesIO(data), provider._transport_state.stats)

    provider._transport = transport
    with pytest.raises(ProviderError) as raised:
        provider.request('Offline test. No network call.', role='developer')
    assert raised.value.category == 'upstream_response_failed'
    assert provider.request_count == len(calls) == 1
    rows = f.ledger()
    end, = (r for r in rows if r.get('event') == 'request_end')
    assert end['completion'] == 'received'
    diagnostics = end['diagnostic']['transport_observation']
    assert diagnostics['usage_policy_flag_reported'] is True
    assert diagnostics['remote_api_error']['code'] == 'invalid_prompt'
    assert not diagnostics.get('api_quota_exhausted')
    assert not any(r.get('event') == 'retry_scheduled' for r in rows)
    assert 'flagged as potentially' not in provider.log_path.read_text()
    (f.run_folder / 'status.json').write_text(json.dumps({'status':'blocked',
        'category':'upstream_response_failed','failed_stage':'round-003-develop-submission-0'}))
    trigger = WATCH['first_error'](f.run_folder, set())
    assert trigger == {'kind':'upstream_policy_flag','run_id':f.run_folder.name,
        'stage':'round-003-develop-submission-0','request_id':end['request_id'],
        'role':'developer','code':'invalid_prompt','completion':'received','retry_permitted':False}


@pytest.mark.parametrize('code,message,flagged', [
    ('invalid_prompt', 'Missing required input', False),
    ('invalid_prompt', 'Your prompt was FLAGGED AS POTENTIALLY VIOLATING OUR USAGE POLICY', True),
    ('bio_policy', None, True),
    ('server_error', 'Flagged as potentially violating our usage policy', False),
])
def test_only_explicit_policy_signals_are_classified(code, message, flagged):
    stats = {}
    remember_api_error(stats, {'code':code,'type':'invalid_request_error','message':message,'param':'do-not-retain'})
    assert stats.get('usage_policy_flag_reported', False) is flagged
    assert 'do-not-retain' not in json.dumps(stats)
    if message:
        assert message not in json.dumps(stats)


def test_v69_paired_image_observation_is_bound_to_the_verified_encoder_image():
    base = GUIDANCE['BASE_DEPENDENCIES']+'\n'+GUIDANCE['BASE_ENCODER_GUIDANCE']
    image = GUIDANCE['RESNET_CANDIDATE_IMAGE']
    active = GUIDANCE['image_capability_contract'](base,image)
    assert '-0.00021' in active and '+0.00162' in active
    assert 'same RNA estimator' in active and 'shuffled patches' in active
    assert GUIDANCE['image_capability_contract'](base,'different') == base
