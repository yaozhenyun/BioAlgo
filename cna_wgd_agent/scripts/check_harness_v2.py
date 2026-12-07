"""Read-only configuration/data preflight; never calls a model or algorithm."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import yaml
from bioalgo.campaign_limits import campaign_limits
from bioalgo.copykat_capabilities import inspect_image_alignment
from bioalgo.copykat_multimodal import VERSION, SEARCH_MERIT_VERSION, multimodal_policy
from bioalgo.copykat_cohort import VERSION as COHORT_VERSION, cohort_policy
from bioalgo.copykat_real_suite import load_real_suite, real_suite_readiness
from bioalgo.execution import validate_execution_limits
from bioalgo.real_execution import validate_candidates
from bioalgo.util import sha256, write_json


def inspect(config_path):
    config_path = (ROOT / config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if config.get('campaign_version') not in (VERSION, COHORT_VERSION) or config.get('resolved_search_merit_version') != SEARCH_MERIT_VERSION:
        raise ValueError('Expected the versioned multimodal campaign and search merit')
    if config.get('execution_backend') != 'container' or config.get('allow_local_execution') is not False:
        raise ValueError('Docker-only candidate execution required')
    budgets = campaign_limits(config)
    limits = validate_execution_limits(config['candidate_execution_limits'])
    seed = validate_candidates(ROOT, [config['seed_candidate']])[0]
    if seed['io_contract'] != 'npz_multimodal_v2':
        raise ValueError('Seed must be evaluated under the new input transport')
    maximum = config.get('maximum_dense_entries', 80_000_000)
    if type(maximum) is not int or not 0 < maximum <= 80_000_000:
        raise ValueError('Invalid explicit dense preparation entry ceiling')
    suite = load_real_suite(ROOT, config['real_suite'])
    policy = cohort_policy() if config['campaign_version'] == COHORT_VERSION else multimodal_policy()
    if config['campaign_version'] == COHORT_VERSION:
        from collections import Counter
        if dict(Counter(row['patient_id'] for row in suite['sections'])) != policy['real_section_counts']:
            raise ValueError('Missing or additional sections in four-patient suite')
        if type(config.get('max_rounds')) is not int or not 1 <= config['max_rounds'] <= 5:
            raise ValueError('Four-patient campaign requires at most five rounds')
    if (ROOT / config['real_protocol']).resolve() != Path(suite['protocol']):
        raise ValueError('Configured protocol differs from immutable suite')
    image_checks = {row['id']: inspect_image_alignment(row['observation']) for row in suite['sections']}
    for path in [config['development_panel'], *config.get('regression_panels', [])]:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(path)
    return {'status':'inputs_and_configuration_verified', 'config':str(config_path), 'config_sha256':sha256(config_path),
        'policy':policy, 'real_suite':real_suite_readiness(ROOT, config['real_suite']),
        'image_alignment':image_checks, 'candidate_execution_limits':limits,
        'maximum_dense_entries':maximum, 'role_budgets':budgets['role_budgets'],
        'seed_code_sha256':seed['code_sha256'], 'inference_launched':False, 'model_calls':0,
        'not_checked':['Docker runtime/image availability on the eventual execution host',
                       'Full fixed simulation panel payload hashes (checked by run preflight)',
                       'New candidate scientific performance or H&E benefit'],
        'scope':'Source alignment and immutable baseline/configuration integrity only; no dense RNA allocation, '
                'candidate inference, model requests or qualification claim'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/copykat_autonomous.yaml')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output.exists():
        raise FileExistsError('Use a fresh preflight output')
    result = inspect(args.config)
    write_json(output, result)
    print(json.dumps({key:result[key] for key in ('status','config_sha256','inference_launched','model_calls')}, indent=2))
