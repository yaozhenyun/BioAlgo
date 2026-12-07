from pathlib import Path
import json,subprocess,shutil
import pytest,yaml
R=Path(__file__).resolve().parents[1]
PYTHON='/opt/bioalgo/runtime/python.sh'
def cli(*args,script=None):
    if script:
        command=['bash',PYTHON,'-I','-B',str(script),*args]
    else:command=['bash',str(R/'bioalgo-wrapper.sh'),'knowledge',*args]
    return subprocess.run(command,capture_output=True,text=True,timeout=60)
@pytest.mark.parametrize('mid',['butters2026', 'cnaqc', 'doubletime', 'hatchet', 'hatchet2', 'ispy', 'ovarian-scwgs-st', 'pcawg-heterogeneity', 'ploidy-benchmark', 'scabsolute', 'wages'])
def test_actual_wrapper_reads_new_methods(mid):
    search=cli('search',mid,'--method',mid,'--section','model');assert search.returncode==0,search.stderr
    result=json.loads(search.stdout);assert result['results'][0]['document_id']==mid+'/model'
    read=cli('read',mid+'/differences');assert read.returncode==0,read.stderr
    out=json.loads(read.stdout);assert out['snapshot_sha256']==result['snapshot_sha256']
    assert out['content'] and out['document_id']==mid+'/differences'
def test_actual_wrapper_index_and_validation():
    index=cli('index');assert index.returncode==0,index.stderr
    assert len(json.loads(index.stdout)['methods'])==38
    valid=cli('validate');assert valid.returncode==0,valid.stderr
    assert json.loads(valid.stdout)['documents']==2597
def test_active_wrapper_rejects_root_override():
    p=cli('--root','/tmp','index')
    assert p.returncode!=0 and 'active pinned snapshot' in p.stderr
@pytest.mark.parametrize('tamper',['manifest','reader'])
def test_cli_hash_binding_rejects_tampering(tmp_path,tamper):
    (tmp_path/'studio').mkdir()
    shutil.copy2(R/'knowledge_cli.py',tmp_path/'knowledge_cli.py')
    cfg=yaml.safe_load((R/'dual.yaml').read_text())
    paths=json.loads((R/'studio/runtime-paths.json').read_text())
    if tamper=='manifest':cfg['knowledge_snapshot']['manifest_sha256']='0'*64
    else:paths['workflow_sources']['bioalgo.knowledge_store']['sha256']='0'*64
    (tmp_path/'dual.yaml').write_text(yaml.safe_dump(cfg))
    (tmp_path/'studio/runtime-paths.json').write_text(json.dumps(paths))
    p=cli('index',script=tmp_path/'knowledge_cli.py')
    assert p.returncode!=0 and ('binding differs' in p.stderr)
