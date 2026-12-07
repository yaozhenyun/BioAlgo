import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('spatch_prepare', Path(__file__).resolve().parents[1] / 'scripts/prepare_spatch_sparse_observations.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def panel():
    sources = [{'share_id': str(i), 'source_sha256': 'source' + str(i), 'membership_sha256': 'qc100' + str(i)} for i in range(4)]
    aggregates = [{**source, 'width_um': width, 'grid_plan_sha256': 'plan', 'status': 'verified'}
                  for source in sources for width in (16, 32)]
    return {'datasets': sources}, {'datasets': aggregates}


def test_matching_panel_and_both_resolutions():
    grids, aggregates = panel()
    module.validate_panel_sources(grids, aggregates, 'plan')


@pytest.mark.parametrize('field,value', [('membership_sha256', 'old-source-qc'), ('source_sha256', 'other-source'),
                                       ('grid_plan_sha256', 'other-plan'), ('status', 'partial')])
def test_cannot_mix_old_aggregate_into_new_qc_panel(field, value):
    grids, aggregates = panel()
    aggregates['datasets'][0][field] = value
    with pytest.raises(ValueError, match='provenance'):
        module.validate_panel_sources(grids, aggregates, 'plan')


def test_duplicate_resolution_cannot_hide_missing_input():
    grids, aggregates = panel()
    aggregates['datasets'][0] = dict(aggregates['datasets'][1])
    with pytest.raises(ValueError, match='distinct aggregate'):
        module.validate_panel_sources(grids, aggregates, 'plan')
