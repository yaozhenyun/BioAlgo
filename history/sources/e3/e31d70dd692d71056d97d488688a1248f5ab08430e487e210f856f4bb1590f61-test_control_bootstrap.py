from pathlib import Path
import json,subprocess,shutil,sys
import pytest
R=Path(__file__).parents[1]

def source_fixture(tmp_path):
 for name in ['engine.py','transport_bootstrap.py','workflow_bootstrap.py']:
  shutil.copyfile(R/'studio'/name,tmp_path/name)
 paths=json.loads((R/'studio/runtime-paths.json').read_text());(tmp_path/'runtime-paths.json').write_text(json.dumps(paths));return paths

def invoke(tmp_path):
 code="import runpy,sys,json; v=runpy.run_path("+repr(str(tmp_path/'engine.py'))+"); assert 'bioalgo.workers' not in sys.modules;assert 'bioalgo.copykat_campaign' not in sys.modules;assert 'numpy' not in sys.modules;print(json.dumps({'transport':bool(v['EFFECTIVE_TRANSPORT']),'workflow':bool(v['EFFECTIVE_WORKFLOW'])}))"
 return subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True,timeout=20)

def test_control_verifies_without_importing_scientific_workers(tmp_path):
 source_fixture(tmp_path);p=invoke(tmp_path);assert p.returncode==0,p.stderr;assert json.loads(p.stdout)=={'transport':True,'workflow':True}

@pytest.mark.parametrize('change',['digest','missing_module','extra_module'])
def test_lightweight_control_still_refuses_bad_sources(tmp_path,change):
 paths=source_fixture(tmp_path);binding=paths['workflow_sources'];key=next(iter(binding))
 if change=='digest':binding[key]['sha256']='0'*64
 elif change=='missing_module':del binding[key]
 else:binding['unexpected']=binding[key]
 (tmp_path/'runtime-paths.json').write_text(json.dumps(paths));p=invoke(tmp_path);assert p.returncode!=0;assert 'ValueError' in p.stderr
