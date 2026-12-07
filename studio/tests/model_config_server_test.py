"""Isolated model selection tests. Execute only on the BioAlgo server."""
import json
import runpy
from pathlib import Path
import pytest

@pytest.fixture
def api(tmp_path):
    module=runpy.run_path('/opt/bioalgo/runtime/studio/model_config.py')
    # run_path functions share their defining globals, not the returned copy.
    module['credentials'].__globals__['STATE']=tmp_path
    folder=tmp_path/'credential-profiles'
    folder.mkdir()
    for name,(_,url) in module['PROFILES'].items():
        p=folder/(name+'.json')
        p.write_text(json.dumps({'api_key':'fixture-secret-only','base_url':url,'model':'default-model'}))
        p.chmod(0o600)
    p=tmp_path/'credentials.json'
    p.write_bytes((folder/'openai-relay.json').read_bytes());p.chmod(0o600)
    return module,tmp_path

def test_one_key_multiple_models_and_no_secret_public(api):
    m,_=api
    a=m['credentials']({'api_profile':'tsinghua','model':'model-A'})
    b=m['credentials']({'api_profile':'tsinghua','model':'model-B'})
    assert a['api_key']==b['api_key'] and a['model']!=b['model']
    assert set(m['public'](a))=={'api_profile','model','base_url'}
    assert 'fixture-secret' not in json.dumps(m['catalog']())

@pytest.mark.parametrize('options',[{'api_profile':'../credentials'},{'api_profile':'openai','model':'x\ny'},
                                  {'api_profile':'openai','model':''},{'api_profile':'openai','model':'$(cmd)'},
                                  {'api_profile':'openai','base_url':'https://example.com'}])
def test_reject_invalid_selection(api,options):
    with pytest.raises(ValueError):api[0]['credentials'](options)

def test_pinned_selection_survives_default_switch(api):
    m,p=api
    selected=m['public'](m['credentials']({'api_profile':'openai-relay','model':'chosen-model'}))
    (p/'credentials.json').write_bytes((p/'credential-profiles/tsinghua.json').read_bytes())
    assert m['public'](m['credentials'](selected))==selected
    assert m['credentials']()['api_profile']=='tsinghua'

def test_catalog_failure_retains_configured_model(api,monkeypatch):
    m,_=api
    class Offline:
        def open(self,*a,**k):raise OSError('fixture-secret must not appear')
    monkeypatch.setattr(m['urllib'].request,'build_opener',lambda *a:Offline())
    result=m['catalog']('openai')
    row=next(p for p in result['profiles'] if p['id']=='openai')
    assert row['discovery']=='unavailable' and row['models']==['default-model']
    assert 'fixture-secret' not in json.dumps(result)

def test_catalog_success(api,monkeypatch):
    m,_=api
    class Response:
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def read(self,*a):return b'{"data":[{"id":"model-B"},{"id":"model-A"},{"id":"bad\\nmodel"}]}'
    class Online:
        def open(self,req,**kw):
            assert req.full_url=='https://api.openai.com/v1/models'
            return Response()
    monkeypatch.setattr(m['urllib'].request,'build_opener',lambda *a:Online())
    row=next(p for p in m['catalog']('openai')['profiles'] if p['id']=='openai')
    assert row['models']==['default-model','model-A','model-B'] and row['discovery']=='ok'

def test_launch_passes_pinned_selection_to_child_without_launching(api,monkeypatch):
    import types, sys
    m,p=api
    engine=runpy.run_path('/opt/bioalgo/runtime/studio/engine.py')
    g=engine['launch'].__globals__
    monkeypatch.setitem(g,'folder_for',lambda _:p)
    monkeypatch.setitem(g,'locks',lambda:[])
    monkeypatch.setitem(g,'external_active',lambda:[])
    monkeypatch.setitem(g,'credentials',m['credentials'])
    config=p/'base.yaml';config.write_text('max_rounds: 1\n')
    monkeypatch.setitem(g,'BASE_CONFIG',config)
    monkeypatch.setitem(sys.modules,'bioalgo.dual_campaign',types.SimpleNamespace(lane_configurations=lambda c:{'denovo':c}))
    captured={}
    class Intercept(Exception):pass
    def spawn(*args,**kwargs):
        captured.update(kwargs['env'])
        raise Intercept()
    monkeypatch.setattr(engine['subprocess'],'Popen',spawn)
    row={'invocation_id':'fixture','max_rounds':1,'route':'denovo',
         'model_config':m['public'](m['credentials']({'api_profile':'tsinghua','model':'selected-model'}))}
    with pytest.raises(Intercept):engine['launch'](row,{'request_id':'fixture'})
    assert captured['LLM_MODEL']=='selected-model'
    assert captured['LLM_BASE_URL']==m['PROFILES']['tsinghua'][1]
    assert captured['LLM_API_KEY']=='fixture-secret-only'
    assert json.loads((p/'denovo.json').read_text())['model_selection']==row['model_config']
