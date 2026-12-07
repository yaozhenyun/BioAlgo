"""API routing integration tests; all research/model execution uses fixtures."""
from types import SimpleNamespace
import pytest
from bioalgo import copykat_campaign as campaign
from bioalgo.model_selection import validate_model_selection, API_DESTINATIONS
from bioalgo.util import read_json
from test_copykat_campaign_flow import framework

@pytest.mark.parametrize('api_profile', list(API_DESTINATIONS))
def test_explicit_model_selection_reaches_sealed_campaign(framework,monkeypatch,api_profile):
    root,config,*_=framework
    original=campaign.provider_for
    def provider(*a):
        v=original(*a);v.base_url=API_DESTINATIONS[api_profile];v.model='gpt-6-astra';return v
    monkeypatch.setattr(campaign,'provider_for',provider)
    config['model_selection']={'api_profile':api_profile,'base_url':API_DESTINATIONS[api_profile],'model':'gpt-6-astra'}
    result=campaign.run_campaign(root,config,'selected-model')
    assert result['status'] in ('qualified','not_qualified')
    # Reaching the end exercises admission and fixture model work, not just a helper.
    assert (root/'runs/selected-model').is_dir()

@pytest.mark.parametrize('difference',['model','base_url'])
def test_provider_mismatch_rejected_before_campaign_creation(framework,monkeypatch,difference):
    root,config,*_=framework
    config['model_selection']={'api_profile':'tsinghua','base_url':API_DESTINATIONS['tsinghua'],'model':'fixture'}
    original=campaign.provider_for
    def provider(*a):
        v=original(*a);setattr(v,difference,'different');return v
    monkeypatch.setattr(campaign,'provider_for',provider)
    with pytest.raises(ValueError,match='pinned API and model'):
        campaign.run_campaign(root,config,'wrong-selection')
    assert not (root/'runs/wrong-selection').exists()

def test_legacy_default_is_not_silently_changed():
    validate_model_selection({},SimpleNamespace(base_url=API_DESTINATIONS['tsinghua'],model='fixture'))
    with pytest.raises(ValueError,match='explicitly authorized'):
        validate_model_selection({},SimpleNamespace(base_url=API_DESTINATIONS['openai'],model='fixture'))

@pytest.mark.parametrize('selection',[{}, {'api_profile':[]}, {'api_profile':'unknown','base_url':'https://evil.test','model':'x'},
    {'api_profile':'openai','base_url':'https://evil.test','model':'x'},
    {'api_profile':'openai','base_url':API_DESTINATIONS['openai'],'model':'x\ny'},
    {'api_profile':'openai','base_url':API_DESTINATIONS['openai'],'model':'x','api_key':'forbidden'}])
def test_unknown_or_malformed_model_configuration_rejected(selection):
    with pytest.raises(ValueError,match='Invalid explicit'):
        validate_model_selection({'model_selection':selection},SimpleNamespace(base_url='x',model='x'))
