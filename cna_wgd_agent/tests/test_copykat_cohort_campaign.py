"""Controller integration fixtures: real policy, fake API/container execution."""
import pytest
from pathlib import Path

from bioalgo import copykat_campaign as campaign
from bioalgo.util import read_json
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal


@pytest.mark.parametrize('multimodal', ['cohort'], indirect=True)
def test_four_patient_controller_qualifies_only_after_all_twenty_real_replays(multimodal):
    result = campaign.run_campaign(multimodal.root, multimodal.config, 'v3-complete')
    assert result['status'] == 'qualified', result
    release = read_json(result['release'])
    assert release['policy']['real_patients'] == ['P2', 'P5', 'P6', 'P9']
    from bioalgo.copykat_release import verify_delivery_identity
    _, verified, config = verify_delivery_identity(result['release'])
    assert config['campaign_version'] == release['policy']['version']
    assert verified['candidate_sha256'] == release['candidate_sha256']
    assert len(multimodal.replays) == 24
    assert any('P9-section-3' in str(item) and 'without_he' in str(item) for item in multimodal.replays)
    assert len(multimodal.render_calls[0]['real_cases']) == 20


@pytest.mark.parametrize('multimodal', ['cohort'], indirect=True)
def test_missing_p9_cannot_publish_or_replay_a_partial_cohort(multimodal):
    multimodal.options['missing_patient'] = 'P9'
    multimodal.config['max_rounds'] = 2
    result = campaign.run_campaign(multimodal.root, multimodal.config, 'v3-missing-p9')
    assert result['status'] == 'not_qualified', result
    assert result['rounds'] == 2
    assert not multimodal.replays
    feedback = read_json(multimodal.root / 'runs/v3-missing-p9/round-002-feedback.json')
    assert feedback['gates']['checks']['real_complete_patients'] is False


@pytest.mark.parametrize('multimodal', ['cohort'], indirect=True)
def test_sixth_round_is_rejected_before_model_or_candidate_work(multimodal):
    multimodal.config['max_rounds'] = 6
    with pytest.raises(ValueError, match='at most five'):
        campaign.run_campaign(multimodal.root, multimodal.config, 'v3-invalid-six-rounds')
    assert not multimodal.roles
    assert not (multimodal.root / 'runs/v3-invalid-six-rounds').exists()


@pytest.mark.parametrize('multimodal', ['cohort'], indirect=True)
def test_four_patient_research_receives_consistent_optional_modality_contract(multimodal, monkeypatch):
    from bioalgo.research_portfolio import load_method_library
    library = Path(__file__).resolve().parents[1] / 'docs/CNA_METHOD_LIBRARY_20260927.json'
    monkeypatch.setattr(campaign, 'load_research', lambda _: ({'method_library': load_method_library(library)}, []))
    original = campaign.DeepAgentsWorker.run
    prompts = []
    limits = []
    multimodal.config['research_synthesis_character_limit'] = 8000

    def run(self, role, prompt, *args, **kwargs):
        if role == 'researcher':
            prompts.append(prompt)
            limits.append(kwargs['research_character_limit'])
        return original(self, role, prompt, *args, **kwargs)

    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    campaign.run_campaign(multimodal.root, multimodal.config, 'v3-research-contract')
    assert len(prompts) == 1
    assert limits == [8000]
    prompt = prompts[0]
    assert 'Complete synthesis limit: 8000 characters' in prompt
    assert 'Use aligned actual H&E when present' in prompt
    assert 'when supplied reference_mask is empty' in prompt
    assert 'coordinates, images, alleles and DNA arrays are unavailable' not in prompt
    assert 'expression-only statistical hypotheses' not in prompt
    assert 'reference_free_pcc_min' in prompt and 'he_improved_patients_min' in prompt
