from pathlib import Path
import json,hashlib,runpy
from bioalgo import copykat_campaign as campaign
from bioalgo.copykat_cohort import cohort_policy
R=Path(__file__).resolve().parents[1]
OLD=R.parent/'cna-wgd-apierror-20261116-r1'
G=runpy.run_path(str(R/'studio/planning_guidance.py'))
B=G['SCRATCH_FEASIBILITY_BRIEF']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def test_actual_failed_job_and_bounded_diagnostics_are_hash_bound():
 d=json.loads((R/'evidence/scratch-incident.json').read_text())
 for item in d['sources']:assert sha(item['path'])==item['sha256']
 assert json.dumps(d,separators=(',',':')) in B
 job=json.loads(Path(d['sources'][0]['path']).read_text())
 assert job['exit_code']==135 and job['status']=='failed' and job['artifacts']==[]
 assert job['spec']['environment']['memory_limit']=='6g' and job['spec']['timeout']==600
 assert '/tmp:rw,nosuid,size=128m' in job['command']
 original=json.loads(Path(d['sources'][2]['path']).read_text())
 control=json.loads(Path(d['sources'][-1]['path']).read_text())
 assert original['candidate_sha256']==control['candidate_sha256']==d['candidate_sha256']
 assert original['exit_code']==135 and not original['state']['OOMKilled']
 assert control['exit_code']==0 and control['output_exists'] and control['science_qualification'] is False
 trace=Path(d['sources'][3]['path']).read_text()
 assert 'Fatal Python error: Bus error' in trace
 assert 'line 33 in mmap' in trace
 assert d['diagnostic']['next_matrix_payload_bytes']>d['diagnostic']['last_sample_tmp_available_bytes']

def test_control_changes_only_temporary_location_not_algorithm_or_caps():
 d=json.loads((R/'evidence/scratch-incident.json').read_text())
 failure=json.loads(Path(d['sources'][1]['path']).read_text())['command']
 control=json.loads(Path(d['sources'][-2]['path']).read_text())['command']
 def normalize(cmd):
  result=[];i=0
  while i<len(cmd):
   if cmd[i]=='--name':result+=['--name','OWNED-DIAGNOSTIC'];i+=2;continue
   if cmd[i]=='--env' and cmd[i+1]=='TMPDIR=/output/scratch':i+=2;continue
   v=cmd[i]
   if v.startswith('type=bind,') and 'target=/output' in v:v='OWNED-OUTPUT-MOUNT'
   if v=='/diagnostic/trace.py':v='/work/candidate.py'
   result.append(v);i+=1
  return result
 assert normalize(failure)==normalize(control)

def test_all_previous_guidance_is_preserved_and_contract_is_additive():
 prior=runpy.run_path(str(OLD/'studio/planning_guidance.py'))['RUNTIME_FEASIBILITY_BRIEF']
 assert G['RUNTIME_FEASIBILITY_BRIEF']==prior+B
 base=campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})
 with G['install'](campaign):
  actual=campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})
  assert actual==base+prior+B and actual.count(B)==1
 assert campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})==base
 assert 'derive it from --output' in B and 'remove only that owned directory' in B
 assert '128 MiB' in B and 'SIGBUS' in B and 'scientific qualification claimed' in B
 assert 'candidate.py' not in B and 'def ' not in B

def test_scientific_sources_data_defaults_transport_and_watch_are_unchanged():
 a=json.loads((OLD/'studio/runtime-paths.json').read_text())
 b=json.loads((R/'studio/runtime-paths.json').read_text())
 for k in ['workflow_sources','transport_overrides']:assert a[k]==b[k]
 assert (OLD/'dual.yaml').read_bytes()==(R/'dual.yaml').read_bytes()
 assert (OLD/'runtime_error_watch.py').read_bytes()==(R/'runtime_error_watch.py').read_bytes()
 for p in (OLD/'studio').glob('*.py'):
  if p.name!='planning_guidance.py':assert p.read_bytes()==(R/'studio'/p.name).read_bytes()
 assert sha(R/'studio_dispatch_v2.py')==sha(R.parents[2]/'runtime/studio-control.py')

def test_terminal_evidence_retains_every_received_request_and_round_identity():
 d=json.loads((R/'evidence/terminal-incident.json').read_text())
 assert d['terminal']['state']=='failed'
 assert d['invocation']['state']=='failed' and not d['invocation']['pending_external_calls']
 for name,count in [('parent',99),('denovo',22)]:
  row=d['lanes'][name]
  for x in row['ledgers']:
   assert sha(x['path'])==x['sha256']
   assert x['sent']==x['received_successfully']==count and x['unknown']==0
  for x in row['round_decisions']:
   assert sha(x['path'])==x['sha256'] and x['outcome']=='interrupted_incomplete'
  for x in row['completed_stage_bindings']:assert sha(x['path'])==x['sha256']
