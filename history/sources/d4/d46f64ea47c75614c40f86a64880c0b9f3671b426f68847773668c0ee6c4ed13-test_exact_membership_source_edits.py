
from hashlib import sha256
from types import SimpleNamespace
import json
import pytest
from bioalgo import partition_specialist as ps

BASE = 'import numpy as np\nMEMBERSHIP_POLICY = 1\ndef partition(obs):\n    x = obs["reference_mask"]\n    return np.where(x, -1, MEMBERSHIP_POLICY), x\n'


def message(**fields):
    return SimpleNamespace(text=json.dumps(dict(method='source-edit fixture', **fields)),
                           response_id='fixture', model='fixture', tool_calls=[])


def test_edited_program_is_replayable_for_primary_and_comparator(tmp_path, monkeypatch):
    from bioalgo import workers
    base = BASE.encode()
    digest = sha256(base).hexdigest()
    response = message(base_sha256=digest, edits=[{'old':'MEMBERSHIP_POLICY = 1','new':'MEMBERSHIP_POLICY = 3'}],
                       comparisons=[{'method':'second operating point','assignment':'MEMBERSHIP_POLICY = 5'}])
    monkeypatch.setattr(workers, '_worker_request', lambda *a, **kw:response)
    prompt=json.dumps({'previous_source':BASE,'editable_base_sha256':digest})
    primary=tmp_path/'primary';primary.mkdir()
    head=ps.author(None,primary,prompt)
    expected=BASE.replace('POLICY = 1','POLICY = 3')
    assert head['status']=='authored' and head['edit_base_sha256']==digest
    assert (primary/'model-response.txt').read_text()==response.text
    assert ps.load_source(head)==expected.encode()
    competitor=tmp_path/'comparison';competitor.mkdir()
    alt=ps.declared_policy(competitor,head,1)
    assert alt['edit_base_sha256']==digest and ps.load_source(alt)==(expected+'\nMEMBERSHIP_POLICY = 5\n').encode()
    (competitor/'edit-base.py').write_bytes(base+b' ')
    with pytest.raises(ValueError,match='digest'):ps.load_source(alt)
    (primary/'model-response.txt').write_text(response.text+' ')
    with pytest.raises(ValueError,match='reproduce'):ps.load_source(head)


def test_source_edit_cannot_select_unoffered_source_or_mix_submission_forms(tmp_path,monkeypatch):
    from bioalgo import workers
    digest=sha256(BASE.encode()).hexdigest()
    response=message(base_sha256=digest,edits=[dict(old='POLICY = 1',new='POLICY = 2')])
    monkeypatch.setattr(workers,'_worker_request',lambda *a,**kw:response)
    for i,context in enumerate(({}, {'previous_source':BASE}, {'editable_base_sha256':digest,'previous_source':'another program'})):
        d=tmp_path/str(i);d.mkdir()
        result=ps.author(None,d,json.dumps(context));assert result['status']=='invalid_source'
        assert not (d/'partition_head.py').exists()
    with pytest.raises(ValueError):
        ps.response_policy(message(source=BASE,base_sha256=digest,edits=[]).text,base_source=BASE.encode())
    with pytest.raises(ValueError,match='differs'):
        ps.response_policy(response.text,base_source=(BASE+' ').encode())


@pytest.mark.parametrize('edits',[
    [dict(old='abc',new='A'),dict(old='bc',new='B')],
    [dict(old='aa',new='x')],
    [dict(old='absent',new='y')],
    [dict(old='abc',new='abc')],
    []])
def test_ambiguous_missing_overlapping_or_unchanged_edits_fail(edits):
    base=b'abc aaa'
    with pytest.raises(ValueError):ps.apply_source_edits(base,sha256(base).hexdigest(),edits)


def test_edit_locations_are_resolved_against_the_original_program():
    base=b'first second third'
    result=ps.apply_source_edits(base,sha256(base).hexdigest(),
        [{'old':'third','new':'first'},{'old':'first','new':'third'},{'old':'second ','new':''}])
    assert result=='third first'


def test_structural_alternatives_start_from_the_same_primary_source(tmp_path):
    primary=BASE.replace('MEMBERSHIP_POLICY = 1','MEMBERSHIP_POLICY = 3')
    structural={'method':'retain a different region','edits':[{'old':'np.where(x, -1, MEMBERSHIP_POLICY)','new':'np.where(x, -1, 8)'}]}
    literal={'method':'change one setting','assignment':'MEMBERSHIP_POLICY = 7'}
    r=message(base_sha256=sha256(BASE.encode()).hexdigest(),
              edits=[{'old':'POLICY = 1','new':'POLICY = 3'}],comparisons=[structural,literal])
    d=tmp_path/'head';d.mkdir();(d/'model-response.txt').write_text(r.text)
    head=ps.authored_response(d,r,base_source=BASE.encode());head['response_text_sha256']=sha256(r.text.encode()).hexdigest()
    for i,expected in [(1,primary.replace('np.where(x, -1, MEMBERSHIP_POLICY)','np.where(x, -1, 8)')),
                       (2,primary+'\nMEMBERSHIP_POLICY = 7\n')]:
        trial=tmp_path/str(i);trial.mkdir();item=ps.declared_policy(trial,head,i)
        assert ps.load_source(item)==expected.encode()
        assert ps.replay_policy(item,r.text)[1]==expected


def test_structural_only_program_does_not_need_a_configuration_switch():
    plain=BASE.replace('MEMBERSHIP_POLICY = 1','').replace('MEMBERSHIP_POLICY), x','2), x')
    r=message(source=plain,comparisons=[{'method':'other readout','edits':[{'old':'-1, 2','new':'-1, 5'}]}])
    assert ps.response_policy(r.text,1)[1]==plain.replace('-1, 2','-1, 5')
    assert ps.response_policy(r.text,0)[1]==plain


def test_structural_comparisons_cannot_use_another_comparisons_output():
    alt1={'method':'first','edits':[{'old':'POLICY = 1','new':'POLICY = 2'}]}
    alt2={'method':'second','edits':[{'old':'POLICY = 2','new':'POLICY = 3'}]}
    r=message(source=BASE,comparisons=[alt1,alt2])
    with pytest.raises(ValueError,match='exactly once'):ps.response_policy(r.text,2)
