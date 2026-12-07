"""Large version registries retain all historical owners without relaxing validation."""
import json,uuid
from pathlib import Path
import pytest
from test_versioned_dispatch import module,config

def large_config(tmp_path,count):
    cfg=config(tmp_path)
    example=cfg['releases']['joint_r2']
    for i in range(3,count):
        name='version_'+str(i)
        directory=tmp_path/name;directory.mkdir()
        controller=directory/'control.py';controller.write_text('# fixture')
        state=directory/'state';state.mkdir()
        for child in ['invocations','requests','tombstones']:(state/child).mkdir()
        cfg['releases'][name]={**example,'controller':str(controller),'state_root':str(state)}
    cfg['active_release']=list(cfg['releases'])[-1]
    return cfg

def load(m,cfg,tmp_path,monkeypatch):
    path=tmp_path/'registry.json';raw=json.dumps(cfg)
    assert len(raw.encode())<32768
    path.write_text(raw)
    monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'CONFIG',path)
    return m.load_config()

@pytest.mark.parametrize('count',[17,32])
def test_registry_growth_keeps_every_historical_invocation_and_owner(tmp_path,monkeypatch,count):
    m=module();cfg=load(m,large_config(tmp_path,count),tmp_path,monkeypatch);calls=[]
    identities={label:str(uuid.uuid4()) for label in cfg['releases']}
    for label,iid in identities.items():(Path(cfg['releases'][label]['state_root'])/'invocations'/iid).mkdir()
    def caller(label,request):
        calls.append((label,request['action']))
        if request['action']=='status':return {'status':'succeeded','capabilities':{'start':True,'stop':True},
            'invocations':[{'invocation_id':identities[label],'state':'completed','created_at':label}],'external_active':[]}
        return {'status':'succeeded','release':label}
    dispatch=m.Dispatcher(cfg,caller);status=dispatch.status()
    assert len(status['runtime_releases'])==len(status['invocations'])==count
    assert {row['invocation_id'] for row in status['invocations']}==set(identities.values())
    rid=str(uuid.uuid4());old='relay_pause'
    result=dispatch.handle({'action':'stop','request_id':rid,'invocation_id':identities[old]})
    assert result['release']==old
    cfg['active_release']='joint_r2'
    assert dispatch.handle({'action':'command_status','request_id':rid})['release']==old
    start=dispatch.handle({'action':'start','request_id':str(uuid.uuid4())})
    assert start['release']=='joint_r2' and calls.count(('joint_r2','start'))==1

@pytest.mark.parametrize('bad',['duplicate_state','wrong_digest','invalid_label','oversized','duplicate_json'])
def test_growth_does_not_relax_registry_integrity(tmp_path,monkeypatch,bad):
    m=module();cfg=large_config(tmp_path,3 if bad=='duplicate_json' else 17);path=tmp_path/'registry.json'
    if bad=='duplicate_state':cfg['releases']['version_16']['state_root']=cfg['releases']['legacy']['state_root']
    if bad=='wrong_digest':cfg['releases']['legacy']['controller_sha256']='0'*64
    if bad=='invalid_label':cfg['releases']['INVALID']=cfg['releases'].pop('version_16');cfg['active_release']='INVALID'
    raw=json.dumps(cfg)
    if bad=='oversized':raw+=' '*(32769-len(raw.encode()))
    if bad=='duplicate_json':raw=raw[:-1]+', "active_release": "joint_r2"}'
    path.write_text(raw);monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'CONFIG',path)
    with pytest.raises(ValueError):m.load_config()

def test_unverified_historical_version_blocks_new_start_after_growth(tmp_path,monkeypatch):
    m=module();cfg=load(m,large_config(tmp_path,17),tmp_path,monkeypatch);mutations=[]
    def caller(label,request):
        if request['action']!='status':mutations.append(request)
        if label=='legacy':return {'status':'unknown','error':{'code':'controller_reply_unknown'}}
        return {'status':'succeeded','capabilities':{'start':True},'invocations':[],'external_active':[]}
    dispatch=m.Dispatcher(cfg,caller)
    status=dispatch.status()
    assert not status['capabilities']['start'] and 'legacy' in status['observation_warning']
    result=dispatch.handle({'action':'start','request_id':str(uuid.uuid4())})
    assert result['status']=='rejected' and result['error']['code']=='state_unverified'
    assert not mutations
