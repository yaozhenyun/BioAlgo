"""Campaign storage location changes no input, budget, evidence or release gate."""
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import CampaignSeal, verify_events
from bioalgo.copykat_release import verify_delivery_identity
from bioalgo.util import read_json, sha256
from test_copykat_campaign_flow import framework


def test_external_output_keeps_project_inputs_and_verified_release(framework, tmp_path):
    root, config, _, replays = framework
    output_root = tmp_path.parent / (tmp_path.name + ' external outputs')
    config['campaign_output_root'] = str(output_root)
    seed_before = sha256(root / 'seed.py')
    result = campaign.run_campaign(root, config, 'separate-volume')
    assert result['status'] == 'qualified' and result['rounds'] == 2
    folder = output_root / 'separate-volume'
    assert not (root / 'runs/separate-volume').exists()
    assert sha256(root / 'seed.py') == seed_before
    events = verify_events(folder)
    assert events[-1]['event'] == 'qualified'
    seal = CampaignSeal(folder)
    seal.digest = events[0]['payload']['seal_sha256']
    frozen = seal.verify()
    assert frozen['configuration']['campaign_output_root'] == str(output_root)
    assert frozen['configuration']['max_rounds'] == 2
    assert str(root / 'seed.py') in frozen['files']
    assert len(replays) == 3
    release = read_json(result['release'])
    assert Path(result['release']).is_relative_to(folder)
    _, verified, _ = verify_delivery_identity(result['release'])
    assert verified['candidate_sha256'] == release['candidate_sha256']
    with pytest.raises(FileExistsError, match='fresh campaign'):
        campaign.run_campaign(root, config, 'separate-volume')


@pytest.mark.parametrize('value', ['', 'relative/outputs', True, 4, ['outputs']])
def test_invalid_output_root_is_rejected_before_creating_campaign(framework, value):
    root, config, _, _ = framework
    config['campaign_output_root'] = value
    with pytest.raises(ValueError, match='absolute directory path'):
        campaign.run_campaign(root, config, 'invalid-output')
    assert not (root / 'runs').exists()


def test_output_root_cannot_be_a_file(framework):
    root, config, _, _ = framework
    config['campaign_output_root'] = str(root / 'seed.py')
    before = sha256(root / 'seed.py')
    with pytest.raises(ValueError, match='must be a directory'):
        campaign.run_campaign(root, config, 'file-output')
    assert sha256(root / 'seed.py') == before
