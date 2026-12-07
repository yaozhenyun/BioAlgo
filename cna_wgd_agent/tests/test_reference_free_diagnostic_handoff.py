"""Mock execution integration: no candidates, containers, arrays or providers."""
import json
from copy import deepcopy

import pytest

from bioalgo import copykat_capabilities as capabilities, copykat_native, real_execution
from bioalgo.copykat_multimodal import real_feedback_view


def record(**values):
    return '[bioalgo-diagnostic] ' + json.dumps(values) + '\n'


@pytest.mark.parametrize('mode', ['valid', 'duplicate', 'hostile', 'missing'])
@pytest.mark.parametrize('application_status', ['completed', 'failed'])
def test_reference_free_diagnostics_reach_feedback_without_changing_scores(
        tmp_path, monkeypatch, mode, application_status):
    original = tmp_path / 'observations.json'
    original.write_text('{}')
    log = tmp_path / 'process.log'
    baseline = dict(stage='baseline', mechanism_id=2, reference_count=100, genes=700)
    smoothing = dict(stage='smoothing', mean_own_weight=0.6, median_neighbors=4)
    text = record(**baseline) + record(**smoothing)
    if mode == 'duplicate':
        text += record(**{**baseline, 'reference_count': 101})
    elif mode == 'hostile':
        text += record(stage='baseline', mechanism_id=3, median='SECRET_HOST_PATH')
        text += '[bioalgo-diagnostic] ' + 'SECRET_HOST_PATH' * 100 + '\n'
        text += 'raw SECRET_HOST_PATH patient matrix\n'
    elif mode == 'missing':
        text = ''
    log.write_text(text)
    case = dict(id='206003-empirical_nb-cna', family='empirical_nb', scenario='cna',
                seed=206003, observation_manifest=str(original),
                truth_manifest='not-opened', baseline='not-opened')
    calls = {'apply': 0, 'score': 0, 'timeout': []}
    def view(source, output, **kwargs):
        assert kwargs == {'reference_mode': 'inferred'}
        output.mkdir(parents=True)
        target = output / 'manifest.json'
        target.write_text('{}')
        return str(target)
    def apply(*args, **kwargs):
        calls['apply'] += 1
        calls['timeout'].append(kwargs['timeout'])
        return dict(status=application_status, prediction='not-opened',
                    reason='mock failure' if application_status == 'failed' else None,
                    job={'log_path': str(log), 'exit_code': 0 if application_status == 'completed' else 1})
    measured = dict(candidate={'PCC': .61, 'Macro_AUC': .71},
                    CopyKAT={'PCC': .6, 'Macro_AUC': .7},
                    full_coverage=1., domain_coverage=1.,
                    negative_rmse=None, negative_altered_fraction=None)
    def score(*args):
        calls['score'] += 1
        return deepcopy(measured)
    monkeypatch.setattr(capabilities, 'prepare_capability_view', view)
    monkeypatch.setattr(real_execution, 'apply_candidate', apply)
    monkeypatch.setattr(copykat_native, 'score_simulation', score)
    result = capabilities.evaluate_reference_free(
        tmp_path, {'cases': [case]}, {'id': 'mock'}, tmp_path / 'evaluation',
        image='not-run', limits={}, timeout=7)
    assert calls == {'apply': 1, 'score': int(application_status == 'completed'), 'timeout': [7]}
    row = result['rows'][0]
    diag = row['mechanism_diagnostics']
    assert diag['provenance'] == 'candidate_self_reported'
    if mode == 'missing':
        assert diag['status'] == 'missing' and diag['stages'] == []
    else:
        assert diag['status'] == 'observed'
        assert smoothing in diag['stages']
        if mode == 'duplicate':
            assert not any(r['stage'] == 'baseline' for r in diag['stages'])
            assert diag['rejection_reasons']['duplicate_identity'] == 2
            assert diag['collection_status'] == 'ambiguous_records_rejected'
        else:
            assert baseline in diag['stages']
        if mode == 'hostile':
            assert diag['rejection_reasons']['invalid_schema'] == 1
            assert diag['rejection_reasons']['oversized_line'] == 1
    without = {k: v for k, v in row.items() if k != 'mechanism_diagnostics'}
    unchanged = capabilities.summarize_reference_rows([without], [case['id']])
    assert result['checks'] == unchanged['checks']
    assert result['status'] == unchanged['status']
    if application_status == 'completed':
        assert row['candidate'] == measured['candidate']
    else:
        assert 'candidate' not in row and not result['checks']['execution']
    safe = real_feedback_view({'reference_capability': result})['reference_capability']
    delivered = safe['by_seed']['206003'][0]['mechanism_diagnostics'][0]
    assert delivered == {'seed': 206003, **diag}
    serialized = json.dumps(safe)
    assert 'SECRET_HOST_PATH' not in serialized
    assert str(tmp_path) not in serialized
    assert 'mock failure' not in serialized
