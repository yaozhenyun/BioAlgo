"""Validate actual staged snapshot with production retrieval, tool wrappers and offline worker graphs."""
from pathlib import Path
import hashlib,json,re,sqlite3,sys
import pytest
import yaml
from bioalgo.knowledge_store import KnowledgeStore,make_tools,extend_literature
from bioalgo.workers import DeepAgentsWorker
ROOT=Path('/opt/bioalgo')
R=Path(__file__).resolve().parents[1]
N=ROOT/'runtime/releases/knowledge-wgd-20261114-v1/knowledge-base-v4'
OLD=ROOT/'runtime/releases/knowledge-six-20261113-v1/knowledge-base-v3'
BUILD=ROOT/'runtime/knowledge-builds/wgd-literature-20261114-v1'
MIDS=['butters2026', 'cnaqc', 'doubletime', 'hatchet', 'hatchet2', 'ispy', 'ovarian-scwgs-st', 'pcawg-heterogeneity', 'ploidy-benchmark', 'scabsolute', 'wages']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0,str(ROOT/'cna_wgd_agent/tests'))
from test_analysis_submission import provider_for,tool_response,bound_tools

@pytest.fixture
def snapshot():
    cfg=yaml.safe_load((R/'dual.yaml').read_text())['knowledge_snapshot']
    s=KnowledgeStore(cfg['root'],cfg['manifest_sha256'])
    yield s
    s.close()

def schema_validate(value,schema):
    # All constraints used by the bundled method schema; no optional package dependency.
    types={'object':dict,'array':list,'string':str,'integer':int,'null':type(None)}
    if 'type' in schema:
        expected=schema['type'];expected=[expected] if isinstance(expected,str) else expected
        assert any(isinstance(value,types[t]) and not(t=='integer' and isinstance(value,bool)) for t in expected)
    if isinstance(value,dict):
        assert set(schema.get('required',[]))<=set(value)
        for k,v in value.items():
            if k in schema.get('properties',{}):schema_validate(v,schema['properties'][k])
    if isinstance(value,list):
        assert len(value)>=schema.get('minItems',0)
        if schema.get('uniqueItems'):assert len(value)==len({json.dumps(v,sort_keys=True) for v in value})
        if 'items' in schema:
            for v in value:schema_validate(v,schema['items'])
    if isinstance(value,str) and 'pattern' in schema:assert re.search(schema['pattern'],value)

@pytest.mark.parametrize('mid',MIDS)
def test_schema_source_locators_and_evidence_scope(mid,snapshot):
    d=json.loads((N/'methods'/f'{mid}.json').read_text())
    schema_validate(d,json.loads((N/'method.schema.json').read_text()))
    assert d['components'] and d['failure_modes']
    assert d['code_sources']==[]
    assert d['evidence_status']=='primary_paper_reviewed_not_reproduced'
    assert d['code_inspection']['inspected_component_count']==0
    for c in d['components']:
        assert c['code_locations']==[] and c['verification']=='primary_paper_only_no_code_audit'
        assert c['evidence_refs'] and all(r['url'].startswith('https://pmc.ncbi.nlm.nih.gov/') for r in c['evidence_refs'])
    source=d['paper_sources'][0]
    assert source['full_text_available'] and sha(source['local_path'])==source['sha256']
    assert Path(source['text_path']).stat().st_size>30000
    assert 'no code audit' in ' '.join(d['review_notes'])

@pytest.mark.parametrize('mid',MIDS)
def test_real_tool_search_exact_paging_and_original_sources(mid,snapshot):
    tools={t.name:t for t in make_tools(snapshot)}
    for section in ('overview','model','component','paper','paper_raw','codeflow','differences','limits','sources'):
        out=json.loads(tools['knowledge_search'].invoke({'query':mid,'method_id':mid,'section':section,'limit':10}))
        assert out['snapshot_sha256']==snapshot.manifest_sha
        assert out['results'],(mid,section)
        row=out['results'][0];parts=[];offset=0
        while True:
            read=json.loads(tools['knowledge_read'].invoke({'document_id':row['document_id'],'offset':offset,'max_chars':777}))
            parts.append(read['content'])
            if read['next_offset'] is None:break
            offset=read['next_offset']
        assert hashlib.sha256(''.join(parts).encode()).hexdigest()==row['sha256']
        if section=='code':assert len(read['provenance']['commit'])==40 and read['provenance']['line_start']>=1
    assert snapshot.search('模型 关键组件 正常参考 源码差异 适用限制',method_id=mid)['results']

def test_all_previous_documents_and_method_files_are_exact(snapshot):
    db=sqlite3.connect(OLD/'index.sqlite')
    old=list(db.execute('select * from documents'));db.close()
    assert len(old)==1893
    for row in old:assert tuple(snapshot.db.execute('select * from documents where document_id=?',(row[0],)).fetchone())==row
    for p in (OLD/'methods').glob('*.json'):assert (N/'methods'/p.name).read_bytes()==p.read_bytes()
    assert len(snapshot.index()['methods'])==38 and snapshot.index()['document_count']==2597
    assert len(snapshot.search('',method_id='scope')['results'])>0
    assert snapshot.read('scope/overview')['content']!=snapshot.read('clonalscope/overview')['content']

def test_manifest_database_documents_and_archived_sources(snapshot):
    assert snapshot.db.execute('pragma integrity_check').fetchone()[0]=='ok'
    for row in snapshot.db.execute('select content,sha256 from documents'):assert hashlib.sha256(row[0].encode()).hexdigest()==row[1]
    for path,entry in snapshot.manifest['source_files'].items():assert sha(path)==entry['sha256']
    for path,h in snapshot.manifest['method_files'].items():assert sha(N/path)==h
    assert all(x['status']=='verified_primary_metadata' for x in snapshot.manifest['paper_identity_checks'] if x['method_id'] in MIDS)

def test_new_sources_are_design_citable_and_missing_fulltext_is_visible(snapshot):
    context={'sources':[],'file_bindings':[],'source_count':0,'catalog_manifest_sha256':'a'*64}
    out,files=extend_literature(context,{},snapshot)
    ids={x['source_id'] for x in out['sources']}
    for mid in MIDS:assert 'KB:'+mid+':paper:0' in ids
    card=json.loads(files['sources/KB-highspaclone-paper-0.json'])
    assert card['fulltext_status']=='unavailable_metadata_abstract_only'
    assert card['paper_review_complete'] is False
    assert out['knowledge_snapshot_sha256']==snapshot.manifest_sha
    assert all('KB:'+mid+':paper:0' in files['sources/knowledge-index.json'] for mid in MIDS)

def test_only_knowledge_configuration_changes_and_same_bound_sources():
    R=ROOT/'runtime/releases/cna-wgd-wgdliterature-20261114-r1'
    prior=ROOT/'runtime/releases/cna-wgd-knowledge6-20261113-r1'
    old=yaml.safe_load((prior/'dual.yaml').read_text());new=yaml.safe_load((R/'dual.yaml').read_text())
    assert old.pop('knowledge_snapshot')!=new.pop('knowledge_snapshot')
    assert old==new
    a=json.loads((prior/'studio/runtime-paths.json').read_text());b=json.loads((R/'studio/runtime-paths.json').read_text())
    assert a['workflow_sources']==b['workflow_sources'] and a['transport_overrides']==b['transport_overrides']
    for folder in ('studio','workflow','transport'):
        for p in (prior/folder).glob('*.py'):assert (R/folder/p.name).read_bytes()==p.read_bytes()

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('mid',MIDS)
def test_actual_developer_graph_can_consume_new_method_and_limits(mid,backend,snapshot,tmp_path,monkeypatch):
    provider=provider_for(tmp_path,monkeypatch,request_limit=6);calls=[]
    def transport(payload):
        calls.append(payload);names=bound_tools(payload,backend);n=len(calls)
        assert {'knowledge_search','knowledge_read','submit_candidate'}<=names
        text=json.dumps(payload['input'])
        if n==1:return tool_response(backend,'knowledge_search',{'query':mid,'method_id':mid,'section':'model'},'search')
        if n==2:
            assert mid+'/model' in text
            return tool_response(backend,'knowledge_read',{'document_id':mid+'/model','max_chars':12000},'model')
        if n==3:
            model=snapshot.read(mid+'/model')
            assert json.loads(model['content'])['summary'] in text
            assert model['sha256'] in text
            return tool_response(backend,'knowledge_read',{'document_id':mid+'/differences','max_chars':12000},'difference')
        if n==4:return tool_response(backend,'knowledge_read',{'document_id':mid+'/limits','max_chars':12000},'limits')
        assert n==5
        assert 'literature_informed_hypotheses_not_measured' in text
        if mid=='highspaclone':assert 'full text' in text or 'Full paper' in text
        return tool_response(backend,'submit_candidate',{},'submit')
    monkeypatch.setattr(provider,'_transport',transport)
    worker=DeepAgentsWorker(provider,backend,explicit_submission=True);worker.knowledge_store=snapshot
    initial={'candidate.py':'value = 1\n','design.md':'Offline retrieval fixture only; no scientific claim.'}
    result=worker.run('developer','Read this method, differences and limits; submit unchanged fixture.',tmp_path/'workers',required_artifacts=list(initial),initial_files=initial)
    assert result.audit['completion_basis']=='validated_candidate_submission'
    assert provider.request_count==5
    assert (Path(result.workspace)/'candidate.py').read_text()==initial['candidate.py']

def test_all_eighteen_requested_papers_formally_citable(snapshot):
    coverage=json.loads((BUILD/'evidence/coverage-after.json').read_text())
    assert len(coverage['targets'])==18
    assert sum(t['existing_formal_source'] for t in coverage['targets'])==7
    for target in coverage['targets']:
        matching=[r for r in snapshot.manifest['primary_sources'] if r['doi'].lower()==target['doi'].lower()]
        assert matching and target['after_formal_source']
        for row in matching:
            assert snapshot.read(row['model_document_id'])['content']
            assert snapshot.read(row['source_document_id'])['content']
            assert snapshot.search('',method_id=row['method_id'],section='paper')['results']

def test_evidence_distinctions_are_available_in_retrieved_content(snapshot):
    wage=snapshot.read('wages/limits')['content']
    assert 'not a calibrated probability' in wage and 'supplemental 598-gene list' in wage
    assert 'not a drop-in H&E' in snapshot.read('ispy/limits')['content']
    assert 'single clonal WGD' in snapshot.read('hatchet/limits')['content']
    assert 'G2' in snapshot.read('scabsolute/limits')['content']
    assert '2xWGD' in snapshot.read('doubletime/limits')['content']
    assert 'unknown' in snapshot.read('pcawg-heterogeneity/component/unknown')['content']

def test_inherited_sidecar_drift_has_explicit_reconciliation(snapshot):
    import copy
    old=json.loads((OLD/'manifest.json').read_text())
    source_files=copy.deepcopy(old['source_files'])
    reconciliations=snapshot.manifest['provenance_reconciliations']
    assert len(reconciliations)==1
    note=reconciliations[0]
    assert source_files.pop(note['historical_path'])==note['historical_binding']
    assert note['previously_verified_files']==19 and note['current_verified_files']==26
    assert sha(note['frozen_current_manifest'])==note['frozen_current_sha256']
    for path,entry in source_files.items():assert snapshot.manifest['source_files'][path]==entry
    for item in note['verified_files']:
        raw=(Path(note['historical_path']).parent/item['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item['sha256']
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==item['git_blob_sha1']
