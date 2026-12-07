"""Create the four-patient suite plan; score/freeze only after CopyKAT completes."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.copykat_cohort import cohort_policy
from bioalgo.copykat_real_suite import AGGREGATION, load_real_suite
from bioalgo.util import read_json, sha256, write_json


def main():
    plan_path = ROOT / 'configs/real_benchmark_p2_p5_p6_p9_plan.json'
    input_path = ROOT / 'configs/real_benchmark_p2_p5_p6_p9_inputs.json'
    if plan_path.exists() or input_path.exists():
        raise FileExistsError('Use fresh plan/input destinations')
    previous = load_real_suite(ROOT, 'configs/real_benchmark_p2_p6_suite.json')
    inputs = read_json(ROOT / 'configs/real_benchmark_p2_p6_inputs.json')
    old_cases = {case['section_id']: case for case in inputs['datasets']}
    old_patients = {patient['id']: patient for patient in previous['patients']}
    scope = ('Four public development patients, equal section profiles then equal patient weighting. '
        'P2/P5/P9 FACETS remain provisional. All CopyKAT-retained tissue fixed before candidate evaluation. '
        'No prediction-derived tumor filtering, unseen-patient, spot DNA, absolute-copy or WGD truth claim.')
    plan = dict(aggregation=AGGREGATION, required_patients=['P2', 'P5', 'P6', 'P9'],
        protocol=str(input_path.relative_to(ROOT)), scope=scope, patients=[], sections=[])
    datasets = []
    for patient in plan['required_patients']:
        if patient in old_patients:
            plan['patients'].append({key: old_patients[patient][key] for key in
                                    ('id', 'scientific_status', 'formal_ground_truth_accepted', 'scope')})
            for section in previous['sections']:
                if section['patient_id'] != patient:
                    continue
                datasets.append(old_cases[section['id']])
                plan['sections'].append({key: (str(Path(section[key]).relative_to(ROOT))
                    if key in ('observation', 'domain') else section[key]) for key in ('id', 'patient_id', 'observation', 'domain')})
        else:
            plan['patients'].append(dict(id=patient, scientific_status='provisional_not_accepted_ground_truth',
                formal_ground_truth_accepted=False,
                scope='Exploratory patient-level bulk FACETS concordance, all retained tissue and three equally weighted sections; '
                    'fit uncertainty retained, not independent validation or spot/absolute-copy/WGD truth.'))
            catalog = read_json(ROOT / f'data/st_cnabench/observations/{patient}/catalog.json')
            assert catalog['status'] == 'verified' and len(catalog['sections']) == 3
            for section in catalog['sections']:
                assert sha256(ROOT / section['manifest']) == section['manifest_sha256']
                datasets.append(dict(id=section['id'], patient_id=patient, section_id=section['section_id'],
                    observation=section['manifest'], evaluations=[{'task': task} for task in inputs['required_tasks']]))
                plan['sections'].append(dict(id=section['section_id'], patient_id=patient, observation=section['manifest'],
                    truth=section['truth'], source_run=section['copykat_run'], scope=plan['patients'][-1]['scope']))
    inputs.update(scope=scope, datasets=datasets)
    write_json(input_path, inputs)
    write_json(plan_path, plan)
    write_json(ROOT / 'reports/four-patient-prospective-policy-20261008.json', dict(
        status='fixed_before_new_baseline_scores_and_candidate_measurements', policy=cohort_policy(),
        plan_sha256=sha256(plan_path), input_protocol_sha256=sha256(input_path),
        criteria_sha256=sha256(ROOT / 'docs/ACCEPTANCE_FOUR_PATIENTS_20261008.md'),
        candidate_inference_started=False, new_baseline_scoring_started=False,
        baseline_freeze_pending=['P5', 'P9']))
    print(json.dumps(dict(status='planned', patients=plan['required_patients'], sections=len(datasets))))


if __name__ == '__main__':
    main()
