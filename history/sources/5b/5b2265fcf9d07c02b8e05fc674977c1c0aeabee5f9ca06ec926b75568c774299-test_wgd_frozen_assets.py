import copy,json,runpy,ast
from pathlib import Path
import pytest
from bioalgo import wgd_task as w, wgd_simulation, simulation_reference
profile=runpy.run_path('/opt/bioalgo/cna_wgd_agent/tests/test_simulation_human.py')['profile']

def make_catalog(profile,root):
 panels={}
 for key,seeds,split in [('development',[18],'development'),('qualification_parent',[29],'evaluation'),('qualification_denovo',[30],'evaluation')]:
  panel=w.prepare_panel(profile,root/key,seeds=seeds,split=split,spots=80)
  path=root/key/'manifest.json';panels[key]={'manifest':path.relative_to(root).as_posix(),'sha256':w.file_sha(path),'seeds':seeds,'cases':len(panel['cases'])}
 sources={k:{'path':str(p),'sha256':w.file_sha(p)} for k,p in [('wgd_task',Path(w.__file__)),('wgd_simulation',Path(wgd_simulation.__file__)),('reference_loader',Path(simulation_reference.__file__))]}
 catalog={'kind':w.FROZEN_ASSET_KIND,'status':'sealed','policy':w.POLICY,'shape':{'spots':80,'genes':88},'sources':sources,'reference':{'root':str(profile),'files':{p.name:w.file_sha(p) for p in profile.iterdir()}},'panels':panels,'files':{p.relative_to(root).as_posix():w.file_sha(p) for p in root.rglob('*') if p.is_file()}}
 path=root/'manifest.json';w.write(path,catalog)
 return catalog,{'wgd_assets':{'manifest':str(path),'sha256':w.file_sha(path)}}

def test_frozen_admission_loads_reuses_and_rejects_tampering(profile,tmp_path,monkeypatch):
 root=tmp_path/'assets';root.mkdir();catalog,config=make_catalog(profile,root)
 monkeypatch.setattr(w,'prepare_panel',lambda *a,**k:pytest.fail('Startup must never generate a world'))
 a=w.frozen_startup(config,profile,seeds=[18],route='parent',qualification_seed=29,spots=80)
 b=w.frozen_startup(config,profile,seeds=[18],route='denovo',qualification_seed=30,spots=80)
 assert a['development']==b['development']
 assert a['qualification']['seeds']==[29] and b['qualification']['seeds']==[30]
 assert w.record_frozen_panel(a['development'],tmp_path/'run')==a['development']
 assert [p.name for p in (tmp_path/'run').iterdir()]==['manifest.json']
 for bad in [{},{'wgd_assets':{**config['wgd_assets'],'sha256':'0'*64}}]:
  with pytest.raises(ValueError):w.frozen_startup(bad,profile,seeds=[18],route='parent',qualification_seed=29,spots=80)
 for options in [{'seeds':[19]},{'qualification_seed':30},{'route':'both'},{'spots':160}]:
  kwargs={'seeds':[18],'route':'parent','qualification_seed':29,'spots':80};kwargs.update(options)
  with pytest.raises(ValueError):w.frozen_startup(config,profile,**kwargs)
 # A single corrupted observation must fail despite an otherwise valid catalog.
 target=next(root.rglob('observations.npz'));original=target.read_bytes();target.write_bytes(original+b'changed')
 with pytest.raises(ValueError,match='asset bytes'):w.frozen_index(config['wgd_assets'],profile)
 target.write_bytes(original)
 extra=root/'unbound.txt';extra.write_text('extra')
 with pytest.raises(ValueError,match='inventory'):w.frozen_index(config['wgd_assets'],profile)
 extra.unlink()
 # A catalog cannot silently drop or relabel qualification coverage.
 manifest=root/'manifest.json';original=manifest.read_text()
 broken=copy.deepcopy(catalog);broken['panels'].pop('qualification_denovo');w.write(manifest,broken)
 with pytest.raises(ValueError):w.frozen_index({'manifest':str(manifest),'sha256':w.file_sha(manifest)},profile)
 manifest.write_text(original)
 assert w.frozen_index(config['wgd_assets'],profile)==catalog

def test_campaign_uses_frozen_admission_before_provider():
 from bioalgo import copykat_campaign
 source=Path(copykat_campaign.__file__).read_text();tree=ast.parse(source)
 calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)]
 assert not any(isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='wgd_task' and n.func.attr=='prepare_panel' for n in calls)
 assert source.index('frozen_wgd=wgd_task.frozen_startup')<source.index('provider=provider_for(folder,config)')
 assert "record_frozen_panel(frozen_wgd['development']" in source
 assert "record_frozen_panel(frozen_wgd['qualification']" in source
