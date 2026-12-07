"""Offline origin isolation and full release flow; no model/Docker performance claim."""
from copy import deepcopy
from pathlib import Path
import json

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo import literature_catalog
from bioalgo.autonomy_seal import verify_events
from bioalgo.copykat_release import verify_delivery_identity
from bioalgo.denovo_campaign import validate_design, validate_literature
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.util import read_json, write_json, sha256
from bioalgo.workers import WorkerResult
from test_copykat_campaign_flow import framework


def literature():
    return {'sources':[{'source_id':'PMID:'+str(i),'algorithm':'method '+str(i),
        'procedure':['normalize','segment'], 'assumptions':['RNA informs relative CNA'],
        'reported_evidence':['abstract-only reported data'], 'limitations':['no independent patient evidence'],
        'venue_context':'journal metadata only'} for i in (1,2,3)], 'synthesis':'Evidence is uncertain'}


def design():
    return {'alternatives':[{'id':str(i),'source_ids':['PMID:'+str(i)],'method':'estimate '+str(i),
            'benefits':'hypothesized','risks':'confounding'} for i in (1,2,3)], 'selected_id':'1',
        'specification':{'objective':'log2 relative RNA per spot by genomic gene',
            'algorithm_steps':['mask observed counts','fit baseline','estimate deviations'],
            'reference_free':'infer cautiously','image_dataflow':'image feature spatial weighting with RNA-only fallback',
            'uncertainty':'explicit abstention','resources':'bounded linear memory'},
        'expected_observations':['same cases PCC delta >0; hypothesis'], 'limitations':['no absolute copy']}


@pytest.fixture
def denovo(framework, monkeypatch):
    root, config, roles, replays = framework
    config.update(algorithm_route='denovo', lessons_file='old-lessons.txt', research_synthesis='stale-synthesis.json')
    (root/'seed.py').write_text('PRIOR_SOURCE_MUST_NEVER_ENTER_DENOVO')
    (root/'old-lessons.txt').write_text('PRIOR_LESSONS_MUST_NEVER_ENTER_DENOVO')
    catalog=write_json(root/'catalog.json',{'fixture':'no external evidence claim'})
    calls=[]
    def freeze(destination):
        calls.append(str(destination)); return catalog
    monkeypatch.setattr(literature_catalog,'freeze_literature_catalog',freeze)
    context={'sources':[{'source_id':'PMID:'+str(i)} for i in (1,2,3)],
        'file_bindings':[{'path':str(catalog),'sha256':sha256(catalog)}]}
    monkeypatch.setattr(literature_catalog,'load_literature_catalog',lambda path:(context,{'sources/index.json':json.dumps(context)}))
    original=campaign.DeepAgentsWorker.run
    inspected=[]
    def scripted(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        files=deepcopy(initial_files or {}); inspected.append((role,prompt,files,kwargs.get('evidence')))
        content=None
        if role=='literature_researcher': content={'literature-review.json':json.dumps(literature())}
        if role=='idea_generator': content={'design-proposal.json':json.dumps(design())}
        if role=='code_reviewer' and 'parent.py' not in files:
            assert 'synthetic_probe_image' not in kwargs  # A source-free plan must be allowed to report design blockers.
            content={'review.json':json.dumps({'blockers':[],'recommendations':[]})}
        if role=='developer' and files.get('candidate.py')=='':
            assert 'parent_summary.json' not in files and 'parent_feedback.json' not in files
            self.round=1
            content={'candidate.py':'revision=1\n','design.md':'Fresh model fixture; no measured claim'}
        if content is None:
            return original(self,role,prompt,output,required_artifacts,initial_files=initial_files,**kwargs)
        roles.append(role); output=Path(output); output.mkdir(parents=True)
        for name,text in {**files,**content}.items():
            path=output/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
        audit = {}
        if kwargs.get('review_scope') == 'fresh_design':
            from bioalgo.design_review import DesignReviewContext
            from types import SimpleNamespace
            scoped = DesignReviewContext(files, kwargs['review_input_contract'], prompt)
            scoped.before_request([{'role': 'user', 'content': prompt}])
            scoped.after_response(SimpleNamespace(response_id='fixture-completed'),
                                  SimpleNamespace(request_count=1), {})
            audit['design_review'] = scoped.summary()
        return WorkerResult('fixture',str(output),[{'path':str(output/name),'sha256':sha256(output/name)} for name in required_artifacts],
            'fixture','fixture',audit)
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',scripted)
    return root,config,roles,replays,inspected,calls


def test_denovo_fresh_root_then_existing_refinement_and_delivery(denovo):
    root,config,roles,replays,inspected,calls=denovo
    result=campaign.run_campaign(root,config,'fresh-a')
    assert result['status']=='qualified',result
    assert result['algorithm_route']=='denovo' and result['rounds']==2 and result['measured_candidate_count']==2
    assert len(calls)==1
    records=CandidateArchive(root/'runs/fresh-a/archive').records()
    assert [row['id'] for row in records]==['round-001','round-002']
    assert records[0]['parent_id'] is None and records[1]['parent_id']=='round-001'
    assert 'seed' not in [row['id'] for row in records]
    assert roles.count('literature_researcher')==roles.count('idea_generator')==1
    assert roles.count('experiment_manager')==1
    assert 'PRIOR_' not in json.dumps(inspected)
    seal=read_json(root/'runs/fresh-a/campaign-seal.json')
    assert seal['configuration']['output_resolution']=='bin'
    assert seal['configuration']['genes_per_bin']==25
    delivery=read_json(result['release'])
    assert delivery['candidate']['output_resolution']=='bin'
    assert delivery['candidate']['genes_per_bin']==25
    assert not {'seed_candidate','lessons_file','research_synthesis'} & set(seal['configuration'])
    assert str(root/'seed.py') not in seal['files']
    verify_delivery_identity(result['release'])
    assert len(replays)==3


def test_each_new_launch_has_fresh_literature_design_and_empty_source(denovo):
    root,config,roles,_,inspected,calls=denovo
    config['max_rounds']=1
    for name in ('fresh-one','fresh-two'):
        result=campaign.run_campaign(root,config,name)
        assert result['status']=='not_qualified',result
        assert result['rounds']==1 and result['measured_candidate_count']==1
    assert len(calls)==2 and roles.count('idea_generator')==2
    assert roles.count('experiment_manager')==0
    assert all(item[2]['candidate.py']=='' for item in inspected if item[0]=='developer')


def test_initial_fresh_algorithm_can_qualify_without_fake_parent(denovo,monkeypatch):
    root,config,_,_,_,_=denovo
    config['max_rounds']=1
    original=campaign.evaluate_panel
    def passing(*args,**kwargs):
        args=list(args);args[2]=dict(args[2],id='round-002')
        return original(*args,**kwargs)
    monkeypatch.setattr(campaign,'evaluate_panel',passing)
    result=campaign.run_campaign(root,config,'fresh-first-pass')
    assert result['status']=='qualified',result
    assert result['rounds']==1
    verify_delivery_identity(result['release'])
    records=CandidateArchive(root/'runs/fresh-first-pass/archive').records()
    assert len(records)==1 and records[0]['parent_id'] is None


@pytest.mark.parametrize('kind',['unknown_source','missing_steps','no_alternatives'])
def test_design_cannot_bypass_source_or_scientific_specification(kind):
    doc=design()
    if kind=='unknown_source':doc['alternatives'][0]['source_ids']=['fabricated']
    elif kind=='missing_steps':doc['specification']['algorithm_steps']=[]
    else:doc['alternatives']=[]
    with pytest.raises(ValueError):validate_design(doc,{'PMID:1','PMID:2','PMID:3'})


def test_literature_requires_three_distinct_frozen_sources():
    doc=literature();doc['sources'][1]['source_id']='PMID:1'
    with pytest.raises(ValueError):validate_literature(doc,{'PMID:1','PMID:2','PMID:3'})
