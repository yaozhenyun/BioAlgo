import hashlib

from bioalgo import copykat_campaign
from bioalgo.analysis_change_facts import _paired_wgd_partition


def make_case(tmp_path):
    observation = tmp_path / 'observation.json'
    observation.write_text('{}')
    return dict(id='development-world', split='development', seed=7, family='empirical_nb',
                stratum='distributional', reference_mode='supplied', wgd_regime='none',
                observation_manifest=str(observation),
                observation_sha256=hashlib.sha256(observation.read_bytes()).hexdigest(),
                truth_manifest=str(tmp_path / 'this-is-not-mounted.json'))


def test_pre_review_probe_binds_failure_from_actual_entry_point(tmp_path, monkeypatch):
    case = make_case(tmp_path)
    source = {'id': 'current-round', 'code_sha256': 'a' * 64}
    called = []

    def fake_application(observation, candidate, output, **options):
        called.append(observation)
        assert candidate == source
        assert options['timeout'] == 60
        output.mkdir()
        (output / 'application.json').write_text('{"status":"failed"}')
        log = output / 'probe.log'
        log.write_text("Traceback (most recent call last):\nAttributeError: '_profile_pool'\n")
        return {'status': 'failed', 'observation_manifest_sha256': case['observation_sha256'],
                'candidate_sha256': source['code_sha256'], 'input_sha256': 'b' * 64,
                'job': {'status': 'failed', 'exit_code': 1, 'log_path': str(log)}}

    monkeypatch.setattr(copykat_campaign, 'apply_candidate', fake_application)
    for split in ('qualification', 'development'):
        folder = tmp_path / split
        description = copykat_campaign.review_execution_probe(
            {'split': split, 'cases': [case]}, source, folder, image='fixture', limits={}, timeout=60)
        if split == 'qualification':
            assert description['status'] == 'not_run' and not folder.exists()
        else:
            assert description['status'] == 'failed'
            assert description['return_code'] == 1 and "_profile_pool" in description['candidate_log_excerpt']
            assert description['observation_manifest_sha256'] == case['observation_sha256']
            assert description['truth_mounted'] is False
    assert [str(x) for x in called] == [case['observation_manifest']]


def feedback(tag, matched, changed_truth=None):
    identity = {'candidate_id': tag, 'code_sha256': hashlib.sha256(tag.encode()).hexdigest()}
    by_reference = {}
    cases = []
    for ref in ('supplied', 'inferred'):
        finite = int(matched and ref == 'supplied')
        row = {'truth_clones': 2, 'matched_clones': finite, 'finite_probabilities': finite,
               'status': 'evaluated',
               'clones': [{'truth_clone_id': i, 'predicted_clone_id': 0 if i == 2 and finite else None}
                          for i in (1, 2)]}
        by_reference[ref] = {'worlds_planned': 1, 'clones_planned': 2, 'clones_scored': finite,
                             'clone_match_precision': float(finite)}
        cases.append({'domain': 'wgd', 'case_id': 'paired-'+ref, 'status': 'evaluated',
                      'reference_mode': ref, 'identity': {'candidate_sha256': identity['code_sha256'],
                          'observation_sha256': 'c' * 64, 'truth_sha256': changed_truth or 'd' * 64},
                      'clone_partition': {'status': 'evaluated', 'predicted_clones': [{}],
                          'truth_clones': [{'truth_clone_id': 1, 'eligible_pure_spots': 10},
                                          {'truth_clone_id': 2, 'eligible_pure_spots': 4}],
                          'eligible_spots': 14, 'assigned_callable_spots': 11},
                      'wgd': row, 'normal_reference': {'status': 'evaluated', 'selected_spots': 2 if ref == 'supplied' else 0}})
    return {'measurement_identity': identity,
            'wgd': {'policy': {'clone_match_iou_min': 0.5}, 'target_unit': 'clone',
                    'metrics': {'worlds_planned': len(cases)}, 'by_reference': by_reference},
            'stepwise_diagnostics': {'source': 'evaluator_computed', 'phase': 'development',
                    'status': 'complete', 'used_for_acceptance': False,
                    'identity': {'candidate_id': identity['candidate_id'], 'candidate_sha256': identity['code_sha256']},
                    'cases': cases}}


def test_paired_wgd_keeps_reference_deficits_bound():
    parent = feedback('parent', False)
    current = feedback('current', True)
    observed = _paired_wgd_partition(parent, current)
    assert observed['status'] == 'paired'
    assert observed['by_reference']['supplied']['current']['smallest_matched_clones'] == 1
    assert observed['by_reference']['inferred']['current']['empty_reference_worlds'] == 1
    assert observed['by_reference']['inferred']['current']['finite_matched_probabilities'] == 0
    assert _paired_wgd_partition(parent, feedback('current', True, 'e'*64))['status'] == 'unavailable'
    assert _paired_wgd_partition(parent, {})['status'] == 'unavailable'
