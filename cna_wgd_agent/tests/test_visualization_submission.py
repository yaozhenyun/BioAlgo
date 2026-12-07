import json
import pytest
from bioalgo.visualization_contract import CONTRACT_VERSION, NARRATIVE_SECTIONS
from bioalgo.visualization_submission import validate_visualization_narrative, narrative_sections_for_packet

PACKET = json.dumps({'figure_contract_version': CONTRACT_VERSION})

def narrative(sections=NARRATIVE_SECTIONS):
    return "\n\n".join('## '+name+'\nNo measured data are available for this fixture; no performance claim.' for name in sections)

def test_fixed_narrative_requires_all_ordered_nonempty_sections():
    validate_visualization_narrative(narrative(), PACKET)
    for text in [narrative(NARRATIVE_SECTIONS[:-1]), narrative(tuple(reversed(NARRATIVE_SECTIONS))),
                 narrative()+"\n"+narrative(NARRATIVE_SECTIONS[:1]),
                 narrative().replace('No measured data are available for this fixture; no performance claim.', '', 1)]:
        with pytest.raises(ValueError): validate_visualization_narrative(text, PACKET)

def test_legacy_packet_preserves_previous_contract_but_unknown_version_fails():
    validate_visualization_narrative('Historical prose.', '{}')
    with pytest.raises(ValueError): narrative_sections_for_packet('{"figure_contract_version":"unknown"}')
