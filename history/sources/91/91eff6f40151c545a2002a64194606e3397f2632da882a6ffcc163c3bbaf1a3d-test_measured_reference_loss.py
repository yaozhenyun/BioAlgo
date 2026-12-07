import copy
import json
from pathlib import Path
from bioalgo import partition_specialist as ps

STAGES=Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261205T182315Z-46d260df-denovo/stages')
def test_real_assembled_clone_losses_are_visible_to_module_and_cli_authors():
    name='round-001-partition-module-2-'
    head=json.loads((STAGES/(name+'source')/'complete.json').read_text())['result']
    score=json.loads((STAGES/(name+'scores')/'complete.json').read_text())['result']
    message=ps.ambiguous_reference_feedback(score)
    assert message['stage']=='linked' and message['matched_before_confirmation']==5
    assert message['returned_groups']==1 and message['returned_matches']==0
    assert message['pure_tumour_spots_in_fitted_background']==224
    record=dict(chosen=dict(head=head,score=score),trials=[],scope='development only',last_source_issue=None)
    prompt,files=ps.role_context('developer','draft',{},record)
    assert prompt.startswith('This lane authored and ran partition_study_source.py in this same round.')
    assert head['source_sha256'] in prompt[:1100] and 'supplied 5/12 matched' in prompt[:400]
    assert 'transcriptional_supplied 2/2 called' in prompt[:600]
    assert 'selected_reference_fit_control' in prompt and 'transcriptional-only' in prompt
    assert files['partition_study_source.py'].encode()==ps.load_source(head)
    # An incomplete optional intermediate trace does not establish a cohort-wide loss.
    altered=copy.deepcopy(score)
    altered['membership_stages']['inferred']['linked']['cases']=2
    assert ps.ambiguous_reference_feedback(altered) is None
    # Adequate preservation of measured identities needs no such repair.
    altered=copy.deepcopy(score)
    altered['results']['inferred']['matched']=4
    assert ps.ambiguous_reference_feedback(altered) is None
