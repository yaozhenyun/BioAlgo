import json
import pytest
from bioalgo.autonomy_seal import CampaignSeal,verify_events


def test_code_or_event_changes_are_detected(tmp_path):
    code=tmp_path/'controller.py'; code.write_text('fixed=1\n')
    seal=CampaignSeal(tmp_path/'run'); seal.create({'goal':'CopyKAT'},[code])
    seal.append('manager_decision',{'parent':'seed'})
    assert seal.verify()['configuration']['goal']=='CopyKAT'
    assert len(verify_events(tmp_path/'run'))==2
    code.write_text('fixed=2\n')
    with pytest.raises(ValueError,match='changed after launch'): seal.verify()
    lines=seal.events.read_text().splitlines(); row=json.loads(lines[1]); row['payload']['parent']='external'
    seal.events.write_text(lines[0]+'\n'+json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='chain changed'): verify_events(tmp_path/'run')


def test_existing_campaign_cannot_be_relabelled_as_new_launch(tmp_path):
    code=tmp_path/'code'; code.write_text('x')
    CampaignSeal(tmp_path/'run').create({},[code])
    with pytest.raises(FileExistsError): CampaignSeal(tmp_path/'run').create({},[code])
