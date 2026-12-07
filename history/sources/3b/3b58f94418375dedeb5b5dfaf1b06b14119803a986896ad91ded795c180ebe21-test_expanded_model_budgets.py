
from types import SimpleNamespace
import json
import pytest
from bioalgo.campaign_limits import campaign_limits, RoundModelBudget
from bioalgo.engineering_limits import validate, scope
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_efficient_rounds import EFFICIENT, efficient_provider, inputs_for
from test_analysis_submission import tool_response, text_response

EXPANDED = dict(EFFICIENT, model_budget_multiplier=4)

@pytest.mark.parametrize('bad', [0,9,-1,True,4.0,'4',None])
def test_reject_invalid_multiplier(bad):
    with pytest.raises(ValueError):
        validate(dict(EFFICIENT, model_budget_multiplier=bad))

def test_multiplier_requires_efficient_mode():
    with pytest.raises(ValueError):
        validate(dict(EXPANDED, efficient_rounds=False))

def test_only_engineering_model_allowances_change():
    old=campaign_limits({'engineering_limits':EFFICIENT})
    new=campaign_limits({'engineering_limits':EXPANDED})
    for role,budget in new['role_budgets'].items():
        assert budget['max_requests']==old['role_budgets'][role]['max_requests']*4
        assert budget['timeout_seconds']==old['role_budgets'][role]['timeout_seconds']*4
        assert budget['unrestricted'] is True
    assert {k:v for k,v in new.items() if k!='role_budgets'}=={k:v for k,v in old.items() if k!='role_budgets'}

@pytest.mark.parametrize('fresh,requests,seconds', [(False,96,7200),(True,144,10800)])
def test_shared_round_expansion_and_legacy_unchanged(fresh,requests,seconds):
    p=SimpleNamespace(request_count=0,records=[],engineering_limits=EXPANDED)
    budget=RoundModelBudget(p,'round-001',fresh_design=fresh)
    assert (budget.max_requests,budget.max_model_seconds)==(requests,seconds)
    p.request_count=40
    assert budget.stage_budget({'max_requests':32,'timeout_seconds':7200})['max_requests']==32
    p.request_count=requests
    with pytest.raises(ProviderError):budget.stage_budget({'max_requests':32,'timeout_seconds':7200})
    legacy=RoundModelBudget(SimpleNamespace(request_count=0,records=[]),'r',fresh_design=fresh)
    assert legacy.max_requests==requests//4 and legacy.max_model_seconds==seconds//4

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('role',['idea_generator','experiment_manager'])
def test_real_worker_can_correct_eight_rejected_submissions_then_submit(tmp_path,monkeypatch,backend,role):
    provider=efficient_provider(tmp_path,monkeypatch)
    provider.engineering_limits=EXPANDED
    tool,artifacts,args,initial,prompt=inputs_for(role)
    calls=[]
    def transport(payload):
        calls.append(payload)
        return tool_response(backend,tool,{} if len(calls)<=8 else args,'call-'+str(len(calls)))
    monkeypatch.setattr(provider,'_transport',transport)
    budget=campaign_limits({'engineering_limits':EXPANDED})['role_budgets'][role]
    with provider.role_budget(role,**budget):
        result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(
            role,prompt,tmp_path/'workspace',required_artifacts=artifacts,initial_files=initial)
    assert len(calls)==provider.request_count==9
    from pathlib import Path
    assert all((Path(result.workspace)/name).is_file() for name in artifacts)

def test_role_limit_still_counts_and_stops_at_32(tmp_path,monkeypatch):
    p=efficient_provider(tmp_path,monkeypatch);p.engineering_limits=EXPANDED
    monkeypatch.setattr(p,'_transport',lambda payload:text_response('Fixture.'))
    budget=campaign_limits({'engineering_limits':EXPANDED})['role_budgets']['idea_generator']
    with p.role_budget('idea_generator',**budget):
        for _ in range(32):p.request('fixture',role='idea_generator')
        with pytest.raises(ProviderError) as error:p.request('fixture',role='idea_generator')
    assert error.value.category=='role_request_limit'
    assert p.request_count==32
