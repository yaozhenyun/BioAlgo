"""Offline full Provider -> PauseGate -> Controller -> same worker coverage."""
import importlib.util
import json
import threading
import time
from pathlib import Path
import sys

import pytest

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / 'tests'))
sys.path.insert(1, str(R.parent / 'cna-wgd-astra-20261114-r1/tests'))
sys.path.insert(0, '/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo.provider import ProviderError, is_generation_timeout, is_local_relay_outage
from bioalgo.response_stream import StreamGenerationTimeout
from bioalgo.workers import DeepAgentsWorker
from test_efficient_rounds import EFFICIENT, inputs_for, efficient_provider
from test_analysis_submission import tool_response

@pytest.fixture
def f():
    spec = importlib.util.spec_from_file_location('signalpause_fixture', R/'evidence/test_pause_integration.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    case = mod.IntegrationTests(methodName='runTest')
    case.setUp()
    try:
        yield case
    finally:
        case.tearDown()
        case.doCleanups()

@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_generation_timeout_pauses_without_retry_then_resumes_same_manager(f, backend):
    p = f.provider
    p.unrestricted = True; p.engineering_limits = dict(EFFICIENT, model_budget_multiplier=4)
    p.max_retries = 0; p.request_limit = None
    p.max_input_characters = None; p.max_output_tokens = None
    tool, artifacts, args, initial, prompt = inputs_for('experiment_manager')
    root = f.run_folder/'workers'; calls = []
    controller = f.control.Controller(engine_runner=f.engine.main)
    def transport(payload):
        calls.append(payload)
        assert p.generation_timeout == 2400
        if len(calls) == 1:
            return tool_response(backend, 'read_file', {'file_path':'/archive.json'}, 'read-once')
        if len(calls) == 2:
            f.clock.advance(2400)
            raise StreamGenerationTimeout('fixture generation deadline, partial output discarded')
        assert len(calls) == 3
        assert payload['input'] == calls[1]['input']
        return tool_response(backend, tool, args, 'submit-once')
    p._transport = transport
    def run():
        try:
            with p.role_budget('experiment_manager', max_requests=24, timeout_seconds=7200, unrestricted=True) as budget:
                f.outcome['budget_id'] = budget.id
                f.outcome['result'] = DeepAgentsWorker(p,backend,explicit_submission=True).run(
                    'experiment_manager',prompt,root,required_artifacts=artifacts,initial_files=initial)
                f.outcome['final'] = budget.snapshot()
        except BaseException as exc:
            f.outcome['error'] = repr(exc)
    f.worker=threading.Thread(target=run);f.worker.start();f.sleeper.wait(1)
    held=f.desired()
    assert set(held['holds']) == {'manual'}
    assert held['holds']['manual']['context']['source'] == 'generation_timeout'
    first=[x for x in f.ledger() if x['event']=='request_end'][-1]
    assert first['completion']=='unknown'
    assert len(calls)==2 and f.worker.is_alive()
    frozen=p.role_budget_snapshot()
    assert frozen['suspended'] and frozen['requests']==2 and frozen['remaining_seconds']==4800
    f.clock.advance(600);time.sleep(.03)
    assert len(calls)==2 and p.role_budget_snapshot()['remaining_seconds']==4800
    seen=f.status(controller)
    assert seen['state']=='stopped' and seen['can_resume']
    assert f.resume(controller,held,[])['error']['code']=='unknown_confirmation_required'
    assert f.resume(controller,held,[first['request_id']])['status']=='succeeded'
    f.sleeper.tick();f.worker.join(10)
    assert not f.worker.is_alive() and 'error' not in f.outcome, f.outcome
    result=f.outcome['result']
    assert len(list(root.glob('session_*')))==1
    assert (Path(result.workspace)/'experiment.json').exists()
    names=[n for row in result.audit['effective_model_bindings'] for n in row.get('returned_tools',[])]
    assert names.count('read_file')==names.count('submit_experiment')==1
    assert f.outcome['final']['id']==f.outcome['budget_id'] and f.outcome['final']['requests']==3
    assert f.outcome['final']['paused_seconds']==600
    assert f.outcome['final']['elapsed_seconds']>=2400
    ends=[x for x in f.ledger() if x['event']=='request_end']
    assert ends[1]==first and [x['completion'] for x in ends]==['received','unknown','received']
    retries=[x for x in f.ledger() if x['event']=='retry_scheduled']
    assert len(retries)==1 and retries[0]['authorized_generation_resume'] is True
    assert 'authorized_relay_resume' not in retries[0]

def test_repeated_generation_timeouts_each_require_new_manual_resume(f):
    p=f.provider;p.unrestricted=True;p.request_limit=None;p.max_retries=0
    controller=f.control.Controller(engine_runner=f.engine.main)
    calls=[];episodes=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)<3:
            f.clock.advance(2)
            raise StreamGenerationTimeout('fixture')
        return {'status':'completed','output':[{'type':'message','role':'assistant',
                'content':[{'type':'output_text','text':'done'}]}]}
    def resume(_):
        held=f.desired();episodes.append(held['pause_episode_id'])
        seen=f.status(controller)
        assert set(held['holds'])=={'manual'} and len(calls)==len(episodes)
        unknown=[x['request_id'] for x in seen['unknown_external_calls']]
        assert f.resume(controller,held,unknown)['status']=='succeeded'
    p._transport=transport;f.gate.sleep=resume
    with p.role_budget('experiment_manager',max_requests=5,timeout_seconds=30,unrestricted=True):
        assert p.request('fixture',role='experiment_manager').text=='done'
    assert len(calls)==3 and len(set(episodes))==2
    assert len(p.summary()['unknown_completion'])==2

@pytest.mark.parametrize('mode', ['request_cap','role_deadline','global_cap'])
def test_exhausted_budget_does_not_advertise_resumable_generation_pause(f, mode):
    p=f.provider;p.unrestricted=True;p.max_retries=0
    p.request_limit=1 if mode=='global_cap' else None
    def transport(_):
        f.clock.advance(11 if mode=='role_deadline' else 2)
        raise StreamGenerationTimeout('fixture')
    p._transport=transport
    with pytest.raises(ProviderError),p.role_budget('experiment_manager',max_requests=1 if mode=='request_cap' else 3,
                       timeout_seconds=10,unrestricted=True):
        p.request('fixture',role='experiment_manager')
    assert f.desired()['mode']=='run' and p.request_count==1
    assert not any(x['event']=='retry_scheduled' for x in f.ledger())

@pytest.mark.parametrize('patch',[
    {'category':'role_deadline'}, {'timeout_kind':'socket_or_transport'},
    {'phase':'parse'}, {'exception_classes':['TimeoutError']}, {'event':'before_physical_request'}
])
def test_generation_classifier_does_not_relabel_other_failures(patch):
    context=dict(event='request_failed',phase='transport',category='timeout',
                 timeout_kind='generation_deadline',exception_classes=['StreamGenerationTimeout'],relay_target=True)
    assert is_generation_timeout(context) and not is_local_relay_outage(context)
    context.update(patch)
    assert not is_generation_timeout(context)

@pytest.mark.parametrize('backend',['native','json_action'])
def test_analyst_signal_review_reaches_actual_worker_without_added_tools(tmp_path,monkeypatch,backend):
    p=efficient_provider(tmp_path,monkeypatch)
    tool,artifacts,args,initial,prompt=inputs_for('performance_analyst')
    calls=[]
    def transport(payload):
        calls.append(payload)
        text=payload['instructions']
        assert text.index('inspect truth-associated CNA signals BEFORE')<text.index('Then inspect false signals')
        for required in ['short genomic spans','low-amplitude','few spots','New missed or weakened CNA signals',
                         'cannot determine','bulk patient DNA is not per-spot ground truth']:
            assert required in text
        assert p.generation_timeout==2400
        return tool_response(backend,tool,args,'report')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('performance_analyst',max_requests=20,timeout_seconds=7200,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run(
            'performance_analyst',prompt,tmp_path/'workers',required_artifacts=artifacts,initial_files=initial)
    assert len(calls)==1 and (Path(result.workspace)/'analysis.md').exists()
