from copy import deepcopy
import json
from pathlib import Path
import pytest
from bioalgo.supplemental_copykat import POLICY, PATIENTS, assess_supplemental_copykat, _checked_binding
from bioalgo.autonomous_release import bound_file


def rows():
    metric={'PCC':.4,'Gain_AUC':.65,'Loss_AUC':.65,'Macro_AUC':.65}
    return [dict(dataset_id=region,patient_id=PATIENTS[region],section_id=region,status='completed',
        fixed_domain_verified=True,domain_coverage=1.,full_coverage=.95,candidate=deepcopy(metric),CopyKAT=deepcopy(metric))
        for region in POLICY['population']]


def test_policy_matches_preregistered_file():
    path=Path(__file__).resolve().parents[1]/'configs/supplemental_copykat_hra000437_v1.json'
    assert json.loads(path.read_text())==POLICY


def test_exact_baseline_passes_at_coverage_boundary():
    result=assess_supplemental_copykat(rows())
    assert result['passed'] and result['independent_patient_count']==5
    assert result['mean_deltas']['PCC']==0


def test_regions_and_patients_are_equal_weight_not_pooled():
    data=rows()
    for row in data:
        if row['patient_id']=='HCC-1':row['candidate']['PCC']+=.08
        if row['patient_id']=='ICC-1':row['candidate']['PCC']-=.01
    result=assess_supplemental_copykat(data)
    assert result['mean_deltas']['PCC']==pytest.approx((.08-.01)/5)
    assert result['passed']


def test_one_patient_regression_cannot_be_hidden_by_other_improvements():
    data=rows()
    for row in data:row['candidate']['PCC']+=.1
    data[-1]['candidate']['PCC']=.379
    result=assess_supplemental_copykat(data)
    assert result['mean_deltas']['PCC']>0
    assert not result['passed'] and not result['checks']['ICC-1_PCC_noninferiority']


def test_mean_must_not_drop_even_when_every_patient_within_margin():
    data=rows()
    for row in data:row['candidate']['PCC']-=.001
    result=assess_supplemental_copykat(data)
    assert not result['passed'] and not result['checks']['mean_PCC_noninferiority']


@pytest.mark.parametrize('mutation', ['missing','duplicate','patient','missing_patient','coverage','fixed','nan','undefined','status','macro'])
def test_missing_or_corrupt_evidence_fails_closed(mutation):
    data=rows()
    if mutation=='missing':data.pop()
    elif mutation=='duplicate':data[-1]=deepcopy(data[0])
    elif mutation=='patient':data[0]['patient_id']='ICC-1'
    elif mutation=='missing_patient':data[0].pop('patient_id')
    elif mutation=='coverage':data[0]['full_coverage']=.949999
    elif mutation=='fixed':data[0]['domain_coverage']=.999999
    elif mutation=='nan':data[0]['candidate']['PCC']=float('nan')
    elif mutation=='undefined':data[0]['CopyKAT']['Gain_AUC']=None
    elif mutation=='status':data[0]['status']='failed'
    elif mutation=='macro':data[0]['candidate']['Macro_AUC']=.9
    assert not assess_supplemental_copykat(data)['passed']


def test_policy_cannot_be_relaxed():
    modified=deepcopy(POLICY);modified['mean_delta_PCC_min']=-1
    with pytest.raises(ValueError,match='policy changed'):assess_supplemental_copykat(rows(),modified)


def test_file_tampering_rejected(tmp_path):
    path=tmp_path/'artifact.json';path.write_text('{}')
    binding=bound_file(path);assert _checked_binding(binding)==path
    path.write_text('{"different":true}')
    with pytest.raises(ValueError,match='binding changed'):_checked_binding(binding)


@pytest.fixture
def frozen_baseline_sources(tmp_path,monkeypatch):
    import bioalgo.supplemental_copykat as baseline
    from bioalgo.util import sha256,stable_hash
    code=tmp_path/'code';code.mkdir()
    for name in baseline.BASELINE_SCIENTIFIC_DEPENDENCIES:
        path=code/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# frozen science\n')
    (code/'provider.py').write_text('# original framework\n')
    source=tmp_path/'source.json';source.write_text('{"source":"immutable"}')
    files={str(p.relative_to(code)):sha256(p) for p in sorted(code.rglob('*.py'))}
    protocol={'execution_limits':{'memory_limit':'1g','cpu_limit':1}}
    frozen={'protocol':protocol,'protocol_sha256':stable_hash(protocol),'files':{str(source):sha256(source)},
        'evaluator_files':files,'evaluator_code_sha256':stable_hash(files)}
    monkeypatch.setattr(baseline,'__file__',str(code/'supplemental_copykat.py'))
    monkeypatch.setattr(baseline,'SOURCE_SCIENTIFIC_SYMBOLS',{})
    return baseline,frozen,code,source


def test_baseline_source_scope_records_framework_changes_without_rewriting_history(frozen_baseline_sources):
    baseline,frozen,code,source=frozen_baseline_sources;before=deepcopy(frozen)
    (code/'provider.py').write_text('# controller robustness changed\n')
    (code/'new_controller.py').write_text('# new module\n')
    from bioalgo.util import sha256
    approval={'changes':{name:{'preparation_sha256':frozen['evaluator_files'].get(name),'freezing_sha256':sha256(code/name),'reason':'Reviewed controller robustness change'} for name in ['provider.py','new_controller.py']}}
    result=baseline._verify_frozen_baseline_sources(frozen,approval)
    assert frozen==before and result['source_file_count']==1
    assert set(result['other_python_code_changes'])=={'provider.py','new_controller.py'}
    assert result['scientific_dependencies']=={name:frozen['evaluator_files'][name] for name in baseline.BASELINE_SCIENTIFIC_DEPENDENCIES}


@pytest.mark.parametrize('mutation',['source','protocol','scientific','initial_code_binding'])
def test_baseline_source_scope_rejects_scientific_or_source_drift(frozen_baseline_sources,mutation):
    baseline,frozen,code,source=frozen_baseline_sources
    if mutation=='source':source.write_text('{"changed":true}')
    elif mutation=='protocol':frozen['protocol']['execution_limits']['cpu_limit']=2
    elif mutation=='scientific':(code/'copykat_protocol.py').write_text('# different scoring\n')
    else:frozen['evaluator_files']['provider.py']='f'*64
    with pytest.raises(ValueError,match='changed'):baseline._verify_frozen_baseline_sources(frozen,{'changes':{}})


@pytest.mark.parametrize('mutation',['unknown_module','known_module','wrong_allowed_hash','missing_reason'])
def test_baseline_unknown_or_unapproved_package_changes_fail_closed(frozen_baseline_sources,mutation):
    baseline,frozen,code,source=frozen_baseline_sources
    from bioalgo.util import sha256
    approval={'changes':{}}
    if mutation=='unknown_module':(code/'unknown_scoring.py').write_text('# unknown\n')
    else:
        (code/'provider.py').write_text('# framework changed\n')
        if mutation!='known_module':
            approval['changes']['provider.py']={'preparation_sha256':frozen['evaluator_files']['provider.py'],
                'freezing_sha256':sha256(code/'provider.py'),'reason':'Reviewed engineering change'}
            if mutation=='wrong_allowed_hash':approval['changes']['provider.py']['freezing_sha256']='0'*64
            else:approval['changes']['provider.py'].pop('reason')
    with pytest.raises(ValueError,match='Unreviewed'):baseline._verify_frozen_baseline_sources(frozen,approval)


def test_scientific_symbol_changes_rejected_even_if_module_change_allowed(tmp_path,monkeypatch):
    import bioalgo.supplemental_copykat as baseline
    from bioalgo.util import sha256
    original=tmp_path/'original.py';original.write_text('def scientific(): return 1\n')
    code=tmp_path/'code';code.mkdir();current=code/'module.py';current.write_text(original.read_text())
    monkeypatch.setattr(baseline,'SOURCE_SCIENTIFIC_SYMBOLS',{'module.py':('scientific',)})
    frozen={'evaluator_files':{'module.py':sha256(original)}}
    approval={'scientific_symbol_sources':{'module.py':bound_file(original)}}
    assert baseline._verify_source_symbols(frozen,approval,code)
    current.write_text('def scientific(): return 2\n')
    with pytest.raises(ValueError,match='scientific symbol changed'):baseline._verify_source_symbols(frozen,approval,code)


@pytest.fixture
def official_execution_fixture(tmp_path,monkeypatch):
    import bioalgo.supplemental_copykat as baseline
    from bioalgo.util import sha256
    run=tmp_path/'run';(run/'input').mkdir(parents=True);(run/'output').mkdir()
    script=run/'input/run.R';script.write_text('# fixture official R\n')
    monkeypatch.setattr(baseline,'OFFICIAL_R_SHA256',sha256(script))
    protocol={'parameters':deepcopy(baseline.OFFICIAL_PARAMETERS),'copykat_version':'1.2.5',
        'coordinate_policy':baseline.COORDINATE_POLICY,'input_genome_build':'GRCh37','genome_argument':'hg20',
        'reference_mode':'official_auto','image':baseline.IMAGE,
        'resource_limits':{'cpus':2,'memory':'24g','memory_swap':'24g','timeout_seconds':21600},
        'input_files':{'run.R':sha256(script)}}
    monkeypatch.setattr(baseline,'_official_environment',lambda run:{'HOME':'/tmp'})
    terminal={'Config':{'Cmd':list(baseline.OFFICIAL_ARGV),'Entrypoint':None,'WorkingDir':'/work','Env':['HOME=/tmp']},
        'HostConfig':{'Binds':[str(run/'input')+':/input:ro',str(run/'output')+':/work'],
            'NetworkMode':'none','ReadonlyRootfs':True,'Privileged':False,
            'Memory':24*1024**3,'MemorySwap':24*1024**3,'NanoCpus':2*10**9},
        'Mounts':[{'Type':'bind','Source':str(run/'input'),'Destination':'/input','RW':False},
            {'Type':'bind','Source':str(run/'output'),'Destination':'/work','RW':True}]}
    return baseline,run,protocol,terminal


def test_official_execution_exact_frozen_contract_passes(official_execution_fixture):
    baseline,run,protocol,terminal=official_execution_fixture
    baseline._checked_official_execution(run,protocol,terminal)


@pytest.mark.parametrize('mutation',['r_source','parameters','mapping','image','argv','binds','network','resource','mount_option','volumes_from','effective_mount','environment','duplicate_env'])
def test_official_execution_drift_rejected(official_execution_fixture,mutation):
    baseline,run,protocol,terminal=official_execution_fixture
    if mutation=='r_source':(run/'input/run.R').write_text('# changed official R\n')
    elif mutation=='parameters':protocol['parameters']['KS.cut']=.2
    elif mutation=='mapping':protocol['input_genome_build']='GRCh38'
    elif mutation=='image':protocol['image']='foreign'
    elif mutation=='argv':terminal['Config']['Cmd'][-1]='/input/other.R'
    elif mutation=='binds':terminal['HostConfig']['Binds'].append('/private:/truth:ro')
    elif mutation=='network':terminal['HostConfig']['NetworkMode']='bridge'
    elif mutation=='mount_option':terminal['HostConfig']['Mounts']=[{'Source':'/truth','Target':'/truth'}]
    elif mutation=='volumes_from':terminal['HostConfig']['VolumesFrom']=['foreign-container']
    elif mutation=='effective_mount':terminal['Mounts'].append({'Type':'bind','Source':'/truth','Destination':'/truth','RW':False})
    elif mutation=='environment':terminal['Config']['Env'].append('R_PROFILE_USER=/work/injected.Rprofile')
    elif mutation=='duplicate_env':terminal['Config']['Env'].append('HOME=/tmp')
    else:terminal['HostConfig']['Memory']+=1
    with pytest.raises(ValueError,match='changed'):baseline._checked_official_execution(run,protocol,terminal)



def test_unknown_upstream_package_can_not_shadow_bound_binning(tmp_path):
    import bioalgo.supplemental_copykat as baseline
    from bioalgo.util import sha256
    file=tmp_path/'binning.py';file.write_text('# original binning\n')
    metadata={'files':[{'path':'binning.py','sha256':sha256(file)}]}
    assert baseline._verify_upstream_file_set(tmp_path,metadata)
    shadow=tmp_path/'binning/__init__.py';shadow.parent.mkdir();shadow.write_text('# shadows original binning module\n')
    with pytest.raises(ValueError,match='source set'):baseline._verify_upstream_file_set(tmp_path,metadata)


def test_loaded_upstream_foreign_path_rejected(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    import bioalgo.supplemental_copykat as baseline
    monkeypatch.setitem(sys.modules,'st_cnabench.evaluate.utils.binning',SimpleNamespace(__file__='/foreign/binning.py'))
    with pytest.raises(ValueError,match='upstream module'):baseline._verify_loaded_upstream(tmp_path,{})



@pytest.fixture
def upstream_namespace_fixture(tmp_path,monkeypatch):
    from types import SimpleNamespace,ModuleType
    from importlib.machinery import ModuleSpec,NamespaceLoader
    import bioalgo.supplemental_copykat as baseline
    name='st_cnabench.evaluate.utils';path=tmp_path/'src/st_cnabench/evaluate/utils';path.mkdir(parents=True)
    import sys
    monkeypatch.setitem(sys.modules,'st_cnabench.evaluate',SimpleNamespace(__path__=[str(path.parent)]))
    module=ModuleType(name);module.__file__=None;module.__path__=[str(path)]
    module.__spec__=ModuleSpec(name,NamespaceLoader(name,[str(path)],None),is_package=True)
    module.__spec__.submodule_search_locations=[str(path)]
    monkeypatch.setattr(baseline,'sys',SimpleNamespace(modules={name:module}))
    return baseline,tmp_path,module,{'src/st_cnabench/evaluate/utils/binning.py':'fixture'}


def test_bound_native_upstream_namespace_is_allowed(upstream_namespace_fixture):
    baseline,source,module,expected=upstream_namespace_fixture
    baseline._verify_loaded_upstream(source,expected)


@pytest.mark.parametrize('mutation',['foreign','multiple','not_namespace','unregistered_directory'])
def test_unbound_upstream_namespace_rejected(upstream_namespace_fixture,mutation):
    baseline,source,module,expected=upstream_namespace_fixture
    if mutation=='foreign':module.__path__=['/foreign']
    elif mutation=='multiple':module.__path__.append('/foreign')
    elif mutation=='not_namespace':module.__spec__.origin='/foreign/unknown.py'
    else:expected={}
    with pytest.raises(ValueError,match='namespace module'):baseline._verify_loaded_upstream(source,expected)



def test_frozen_upstream_metadata_is_not_replaceable(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import bioalgo.supplemental_copykat as baseline
    from bioalgo.util import sha256,write_json
    source=tmp_path/'upstream';source.mkdir();code=source/'binning.py';code.write_text('# frozen bins\n')
    metadata=write_json(tmp_path/'upstream.json',{'commit':'original','files':[{'path':'binning.py','sha256':sha256(code)}]})
    binding={'metadata':bound_file(metadata),'source_directory':str(source),'commit':'original','python_files':{'binning.py':sha256(code)}}
    monkeypatch.setattr(baseline,'sys',SimpleNamespace(modules={}))
    baseline._validate_frozen_upstream(binding)
    write_json(metadata,{'commit':'original','files':[]})
    with pytest.raises(ValueError,match='binding changed'):baseline._validate_frozen_upstream(binding)


def test_different_root_cannot_substitute_its_own_upstream_hash_table(tmp_path):
    import bioalgo.supplemental_copykat as baseline
    root=tmp_path/'root';table=root/'data/st_cnabench/upstream.json';table.parent.mkdir(parents=True);table.write_text('{}')
    binding={'metadata':bound_file(table)};baseline._checked_scoring_root(root,binding)
    other=tmp_path/'other';foreign=other/'data/st_cnabench/upstream.json';foreign.parent.mkdir(parents=True);foreign.write_text('{}')
    with pytest.raises(ValueError,match='different frozen upstream'):baseline._checked_scoring_root(other,binding)



def test_scoring_input_reader_hash_and_symbol_are_both_bound(tmp_path,monkeypatch):
    import bioalgo.supplemental_copykat as baseline
    storage=tmp_path/'artifact_storage.py';storage.write_text('# original reader\n')
    release=tmp_path/'autonomous_release.py';release.write_text('def arrays_path(manifest): return manifest\n')
    monkeypatch.setattr(baseline,'__file__',str(tmp_path/'supplemental_copykat.py'))
    retry=tmp_path/'supplemental_copykat_retry.py';retry.write_text('# original retry validation\n')
    original=baseline._scoring_input_dependencies()
    retry.write_text('# changed retry validation\n')
    assert baseline._scoring_input_dependencies()!=original
    retry.write_text('# original retry validation\n')
    storage.write_text('# changed values reader\n')
    assert baseline._scoring_input_dependencies()!=original
    storage.write_text('# original reader\n');release.write_text('def arrays_path(manifest): return "different"\n')
    assert baseline._scoring_input_dependencies()!=original
