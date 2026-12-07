import sys,json,copy,hashlib
from pathlib import Path
sys.path.insert(0,"/opt/bioalgo/cna_wgd_agent/tests")
import pytest
from bioalgo.workers import DeepAgentsWorker
from bioalgo.provider import ProviderError
from bioalgo.worker_context import request_characters
from bioalgo.reader_history import RejectedReaderHistory
from bioalgo.design_submission import ARTIFACTS
from test_analysis_submission import provider_for,text_response,tool_response,bound_tools
from test_denovo_campaign import design

FIXTURE=Path(__file__).parents[1]/'evidence/idea-rejection-fixture'
@pytest.mark.parametrize('finish',['valid','request_limit','legacy_unrouted','archive_changed','archive_missing'])
def test_actual_five_rejections_route_losslessly_before_original_guard(tmp_path,monkeypatch,finish):
 manifest=json.loads((FIXTURE/'manifest.json').read_text());sequence=[]
 for row in manifest['sequence']:
  raw=(FIXTURE/(row['sha256']+'.txt')).read_bytes()
  assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
  sequence.append(raw.decode())
 assert len(sequence)==5
 if finish=='legacy_unrouted':
  monkeypatch.setattr(RejectedReaderHistory,'route',lambda self,inputs,*args,**kwargs:(inputs,[]))
 provider=provider_for(tmp_path,monkeypatch);provider.max_input_characters=180000
 calls=[];references=[]
 def transport(payload):
  calls.append(copy.deepcopy(payload));n=len(calls)
  assert request_characters(payload['input'],payload['instructions'],payload.get('tools'))<=180000
  names=bound_tools(payload,'json_action')
  if n<=6:
   assert 'read_file' in names
   return tool_response('json_action','read_file',{'file_path':'/task_contract.md'},str(n))
  if n>7:assert payload['input'][-2]['content']==sequence[n-8]
  if n==8 and finish in {'archive_changed','archive_missing'}:
   archived,=list((tmp_path/'worker').rglob(manifest['sequence'][0]['sha256']+'.txt'))
   if finish=='archive_changed':archived.write_text('tampered')
   else:archived.unlink()
  for message in payload['input']:
   if message.get('role')=='assistant' and '_bioalgo_rejected_reader_reference' in message.get('content',''):
    ref=json.loads(message['content'])['_bioalgo_rejected_reader_reference'];references.append(ref)
    assert ref['accepted_artifact'] is False and ref['rejected_action_executed'] is False
    assert ref['read_tool_available']==('read_file' in names)
    assert ref['sha256']!=manifest['sequence'][n-8]['sha256']
  if n<=11:
   assert not list((tmp_path/'worker').rglob(ARTIFACTS['idea_generator'][1]))
   return text_response(sequence[n-7])
  assert n==12 and finish=='valid'
  return tool_response('json_action','submit_ideas',{'content':json.dumps(design())},'accepted-fixture')
 monkeypatch.setattr(provider,'_transport',transport)
 initial={'task_contract.md':'Frozen fixture contract.','sources/index.json':json.dumps({'sources':[{'source_id':x} for x in ['PMID:1','PMID:2','PMID:3']]})}
 with provider.role_budget('idea_generator',max_requests=11 if finish=='request_limit' else 16,timeout_seconds=3000):
  if finish=='valid':
   result=DeepAgentsWorker(provider,'json_action',explicit_submission=True).run('idea_generator','Generate a complete concise design. '+'p'*35000,tmp_path/'worker',evidence='e'*20000,initial_files=initial,required_artifacts=[ARTIFACTS['idea_generator'][1]])
   assert Path(result.workspace,ARTIFACTS['idea_generator'][1]).is_file()
   assert len(calls)==12 and references
  else:
   with pytest.raises(ProviderError) as caught:
    DeepAgentsWorker(provider,'json_action',explicit_submission=True).run('idea_generator','Generate a complete concise design. '+'p'*35000,tmp_path/'worker',evidence='e'*20000,initial_files=initial,required_artifacts=[ARTIFACTS['idea_generator'][1]])
   assert caught.value.category==('role_request_limit' if finish=='request_limit' else 'context_integrity' if finish.startswith('archive_') else 'context_budget')
   assert not list((tmp_path/'worker').rglob(ARTIFACTS['idea_generator'][1]))
 if finish in {'valid','request_limit'}:
  for row in manifest['sequence']:
   saved=list((tmp_path/'worker').rglob(row['sha256']+'.txt'));assert len(saved)==1
   assert saved[0].read_bytes()==(FIXTURE/(row['sha256']+'.txt')).read_bytes()
 assert provider.max_input_characters==180000
