import json
from copy import deepcopy
from pathlib import Path
import pytest

from bioalgo.campaign_feedback import encode_feedback, with_generation_failure, validate_submission,parent_decision_summary,decision_summary
from bioalgo.provider import ProviderError


def test_large_logs_preserve_every_numeric_measurement_and_gate():
    feedback = {'gates': {'qualified': False, 'checks': {'real_pcc': False}},
                'development': [{'family': 'empirical_nb', 'scenario': str(i),
                    'planned': 2, 'metrics': {'mean': i / 100, 'defined': 2},
                    'log': 'head' + 'x' * 9000 + 'root cause'} for i in range(20)],
                'real_public_selection': {'candidate': {'PCC': .13}, 'CopyKAT': {'PCC': .14}}}
    encoded = encode_feedback(feedback, 14000)
    assert len(encoded) <= 14000
    result = json.loads(encoded)
    assert result['gates'] == feedback['gates']
    assert result['real_public_selection'] == feedback['real_public_selection']
    assert len(result['development']) == 20
    for expected, observed in zip(feedback['development'], result['development']):
        assert observed['metrics'] == expected['metrics']
        assert observed['planned'] == expected['planned']
        assert observed['log'].endswith('root cause')
    assert len(feedback['development'][0]['log']) > 9000


def test_oversize_numeric_evidence_is_rejected_instead_of_silently_dropped():
    with pytest.raises(ValueError, match='dropping measured evidence'):
        encode_feedback({'measurements': list(range(10000))}, 1000)


def test_unicode_interpretation_cannot_exceed_worker_byte_limit():
    feedback={'measurements':list(range(1000)),
              'analyst_interpretation':{'status':'unverified','text':'解释'*50000}}
    assert len(json.dumps(feedback,ensure_ascii=False))<220000
    encoded=encode_feedback(feedback,220000)
    assert len(encoded.encode('utf-8'))<=256000
    parsed=json.loads(encoded)
    assert parsed['measurements']==feedback['measurements']
    assert parsed['feedback_summary']['diagnostics_are_excerpts'] is True


def test_repeated_transport_failures_keep_science_without_recursive_growth():
    original = {'gates': {'qualified': False}, 'analysis': 'scientific analysis'}
    feedback = original
    for i in range(100):
        feedback = with_generation_failure(feedback, ProviderError('timeout', 'timed out'))
    assert feedback['gates'] == original['gates']
    assert feedback['analysis'] == original['analysis']
    assert feedback['model_generation_failure']['consecutive_failures'] == 100
    assert len(json.dumps(feedback)) < 1000
    assert 'model_generation_failure' not in original


def test_submission_contract_failure_is_retryable_but_system_failure_is_not():
    def malformed(result):
        json.loads('{invalid')
    with pytest.raises(ProviderError) as error:
        validate_submission({}, [], lambda *_: None, malformed)
    assert error.value.category == 'model_output'
    def infrastructure_error(result):
        raise OSError('storage unavailable')
    with pytest.raises(OSError):
        validate_submission({}, [], lambda *_: None, infrastructure_error)


def test_multi_seed_parent_preview_keeps_checks_and_separate_full_evidence():
    summary={'per_seed':{str(seed):{'qualified':False,'checks':{'PCC':False},
        'simulation_improvements':{'PCC':-.1},'policy':{'repeated_policy':'x'*6000}}
        for seed in (1,2,3)}}
    preview=json.loads(parent_decision_summary(summary))
    for seed in summary['per_seed']:
        assert preview['per_seed'][seed]['checks']=={'PCC':False}
        assert preview['per_seed'][seed]['simulation_improvements']=={'PCC':-.1}
    assert json.loads(encode_feedback(summary,120000))==summary
    assert preview['evidence_navigation']['file'] == 'parent_summary.json'


def _four_patient_failure_feedback():
    # Real stopped-run shape: nine unscorable sections, one scored patient,
    # 60 reference-free coverage failures, and three separate simulation seeds.
    return json.loads((Path(__file__).parent / 'fixtures' /
                       'cohort_feedback_four_patient_failures.json').read_text())


def _restore_preview(value, original):
    from bioalgo.feedback_preview import REF_KEY
    from bioalgo.util import stable_hash
    if isinstance(value, dict) and REF_KEY in value:
        ref = value[REF_KEY]
        selected = original
        for token in ref["pointer"].split("/")[1:]:
            key = token.replace("~1", "/").replace("~0", "~")
            selected = selected[int(key)] if isinstance(selected, list) else selected[key]
        assert stable_hash(selected) == ref["sha256"]
        assert ref["complete_value_in_preview"] is False
        return selected
    if isinstance(value, dict):
        return {k: _restore_preview(v, original) for k, v in value.items() if k != "evidence_navigation"}
    if isinstance(value, list):
        return [_restore_preview(v, original) for v in value]
    return value


def test_saved_four_patient_failure_reaches_review_and_developer_without_losing_evidence():
    from bioalgo.copykat_campaign import developer_request_prompt
    feedback = _four_patient_failure_feedback()
    original = deepcopy(feedback)
    text = decision_summary(feedback)
    assert len(text.encode("utf-8")) <= 12000
    preview = json.loads(text)
    assert preview["measurement_identity"] == feedback["measurement_identity"]
    assert preview['gates']['checks'] == feedback['gates']['checks']
    restored = _restore_preview(preview, feedback)
    for key in ("gates", "input_semantics", "real_public_selection", "measurement_identity"):
        assert restored[key] == feedback[key]
    parent = dict(gate_checks=feedback['gates']['checks'], per_seed=feedback['gates']['per_seed'],
                  real=feedback['real_public_selection'])
    assert _restore_preview(json.loads(parent_decision_summary(parent)), parent) == parent
    prompt = developer_request_prompt('Original contract', parent, {'summary': {'status': 'seed'}}, feedback)
    assert len(prompt) <= 40000
    assert text in prompt
    assert feedback == original


def test_four_patient_preview_keeps_consumed_validation_and_different_seed_verdicts():
    feedback = _four_patient_failure_feedback()
    feedback['consumed_validation'] = {'gates': deepcopy(feedback['gates'])}
    seed = next(iter(feedback['gates']['per_seed']))
    checks = feedback['gates']['per_seed'][seed]['checks']
    changed_key = next(key for key in checks if key.startswith('real_'))
    checks[changed_key] = not feedback['gates']['checks'][changed_key]
    feedback['model_generation_failure'] = {'category': 'timeout', 'reason': 'diagnostic ' * 1000,
                                          'consecutive_failures': 3}
    original = deepcopy(feedback)
    text = decision_summary(feedback)
    assert len(text.encode("utf-8")) <= 12000
    preview = _restore_preview(json.loads(text), feedback)
    assert preview["gates"] == feedback["gates"]
    assert preview["consumed_validation"] == feedback["consumed_validation"]
    assert preview["model_generation_failure"] == feedback["model_generation_failure"]
    assert feedback == original


def test_other_campaign_versions_receive_same_bounded_evidence_routing():
    feedback = _four_patient_failure_feedback()
    feedback['gates']['policy']['version'] = 'copykat-p2-p6-multimodal-2'
    text = decision_summary(feedback)
    assert len(text.encode("utf-8")) <= 12000
    assert _restore_preview(json.loads(text), feedback)["gates"] == feedback["gates"]


def test_many_supplemental_regions_and_unicode_never_change_thresholds_or_identities():
    feedback = _four_patient_failure_feedback()
    feedback["supplemental_real_development"] = {
        "status": "partial", "regions": [
            {"id": f"region-{i}", "PCC": i/1000, "threshold": .005, "qualified": False,
             "diagnostic": "测量 " * 200} for i in range(100)]}
    original = deepcopy(feedback)
    text = decision_summary(feedback)
    assert len(text.encode("utf-8")) <= 12000
    preview = json.loads(text)
    assert preview["measurement_identity"] == feedback["measurement_identity"]
    assert _restore_preview(preview, feedback)["supplemental_real_development"] == feedback["supplemental_real_development"]
    assert decision_summary(feedback) == text
    assert feedback == original
