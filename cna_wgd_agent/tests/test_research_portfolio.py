"""Research-library provenance and campaign wiring, without live model calls."""
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.research_portfolio import load_method_library, RESEARCH_PORTFOLIO_PROMPT, PORTFOLIO_SELECTION_RULES
from test_copykat_campaign_flow import framework


LIBRARY = Path(__file__).resolve().parents[1] / 'docs/CNA_METHOD_LIBRARY_20260927.json'


def test_primary_library_distinguishes_methods_agents_and_input_limits():
    library = load_method_library(LIBRARY)
    assert len([c for c in library['cards'] if c['kind'] == 'cna_method']) == 8
    assert len([c for c in library['cards'] if c['kind'] == 'research_agent']) == 2
    assert all(c['inspected_scope'] and c['transfer_limits'] for c in library['cards'])


@pytest.mark.parametrize('damage', ['duplicate', 'missing_scope', 'non_https', 'oversized'])
def test_invalid_library_is_not_frozen_as_inspected_evidence(tmp_path, damage):
    library = load_method_library(LIBRARY)
    if damage == 'duplicate': library['cards'].append(library['cards'][0])
    elif damage == 'missing_scope': library['cards'][0].pop('inspected_scope')
    elif damage == 'non_https': library['cards'][0]['url'] = 'file:///private'
    else: library['cards'][0]['mechanism'] = 'x' * 1501
    path = tmp_path / 'cards.json'; path.write_text(json.dumps(library))
    with pytest.raises(ValueError): load_method_library(path)


def test_campaign_research_sees_full_library_and_manager_uses_portfolio(framework, monkeypatch):
    root, config, _, _ = framework
    package = {'method_library': load_method_library(LIBRARY)}
    monkeypatch.setattr(campaign, 'load_research', lambda _: (package, []))
    original = campaign.DeepAgentsWorker.run
    captures = []
    def run(self, role, prompt, *args, **kwargs):
        captures.append((role, prompt, kwargs.get('evidence')))
        return original(self, role, prompt, *args, **kwargs)
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    campaign.run_campaign(root, config, 'portfolio-test')
    research = [r for r in captures if r[0] == 'researcher']
    assert len(research) == 1
    expected=RESEARCH_PORTFOLIO_PROMPT.replace('bounded five-round research agenda', f"bounded {config['max_rounds']}-round research agenda").replace('outside the five-round budget', f"outside the {config['max_rounds']}-round budget")
    assert research[0][1].startswith(expected)
    assert f"permits only {config['max_rounds']} research round" in research[0][1]
    assert 'Authoritative task contract:' in research[0][1]
    assert 'reference_mask' in research[0][1]
    assert 'real_macro_auc_improvement' in research[0][1]
    assert research[0][2] == package
    managers = [r for r in captures if r[0] == 'experiment_manager']
    assert managers and all(PORTFOLIO_SELECTION_RULES in row[1] for row in managers)
