import json,sys,copy
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo.round_visualization import _report_initial_files,restore_report_context,_worker_report_context
from bioalgo.feedback_paging import restore_feedback
from bioalgo.research_workflow import analyst_figure_inputs
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for,tool_response
from test_v24_visualization_narrative import context,document

REAL=Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261106T093204Z-fd188336-parent/stages/seed-figures/attempt-000/figures/manifest.json')

def large_context():
 data=context()
 data['cases'][0]['description']='Detailed evidence. '*30000
 return data

def test_actual_failed_campaign_context_is_lossless_and_bounded():
 data=_worker_report_context(json.loads(REAL.read_text()))
 assert len(json.dumps(data).encode())>240000
 files=_report_initial_files(data)
 assert len(files)>1 and all(len(x.encode())<=220000 for x in files.values())
 assert restore_report_context(files)==data
 assert len(restore_report_context(files)['cases'])==len(data['cases'])

def test_analyst_receives_all_report_facts_without_dangling_page_references():
 data=large_context();files=_report_initial_files(data)
 inputs=analyst_figure_inputs({'feedback.json':'{}'},{'wgd':{'passed':False}},
    {'manifest_sha256':'f'*64,'worker_initial_files':files})
 assert restore_feedback(inputs)['visualization_context']['context']==data
 assert all(len(s.encode())<=220000 for s in inputs.values())

def test_hash_mismatch_and_extra_files_are_rejected():
 files=_report_initial_files(large_context());name=next(n for n in files if n!='report_context.json')
 bad=dict(files);bad[name]+=' '
 with pytest.raises(ValueError,match='hash'):restore_report_context(bad)
 with pytest.raises(ValueError,match='read-only'):restore_report_context({**files,'candidate.py':'bad'})

@pytest.mark.parametrize('backend',['native','json_action'])
def test_paged_native_and_json_workers_validate_complete_original_facts(tmp_path,monkeypatch,backend):
 data=large_context();files=_report_initial_files(data)
 assert len(files)>1
 provider=provider_for(tmp_path,monkeypatch)
 def transport(payload):
  assert 'bound evidence/' in payload['instructions']
  return tool_response(backend,'submit_visualization',{'content':document()},'paged')
 monkeypatch.setattr(provider,'_transport',transport)
 with provider.role_budget('visualization_agent',max_requests=4,timeout_seconds=120):
  result=DeepAgentsWorker(provider,backend,explicit_submission=True).run('visualization_agent','Interpret supplied evidence.',tmp_path/'worker',required_artifacts=['visualization.md'],initial_files=files)
 receipt=json.loads(Path(result.workspace,'visualization-bindings.json').read_text())
 assert receipt['references'][0]['direction']=='higher'
 assert Path(result.workspace,'visualization.md').is_file()
 assert provider.request_count==1
