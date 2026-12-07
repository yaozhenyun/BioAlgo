"""Read-only readiness verification, explicitly forbidding historical run reads."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import yaml
from bioalgo.copykat_panel import checked_panel
from bioalgo.copykat_real import checked_domain
from bioalgo.copykat_research import load_research
from bioalgo.observations import ObservationReader
from bioalgo.real_execution import validate_candidates
from bioalgo.simulation_reference import load_reference
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/copykat_autonomous.yaml')
    parser.add_argument('--report', help='Optional fresh report path relative to project root')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text())
    checking = True
    def audit(event, arguments):
        if checking and event in {'open', 'os.listdir', 'os.scandir'} and arguments:
            value = arguments[0]
            if isinstance(value, (str, bytes)):
                parts = Path(os.fsdecode(value)).absolute().parts
                if 'runs' in parts:
                    raise RuntimeError('Historical runs dependency detected: ' + os.fsdecode(value))
    sys.addaudithook(audit)
    panels = []
    for name in [config['development_panel'], *config.get('regression_panels', [])]:
        print('Verifying full frozen panel: ' + name, flush=True)
        panel = checked_panel(ROOT / name)
        panels.append({'path': name, 'cases': len(panel['cases']), 'seeds': panel['seeds']})
    print('Verifying real patients, baselines, reference and research inputs', flush=True)
    suite_summary = None
    if config.get('real_suite'):
        from bioalgo.copykat_real_suite import load_real_suite
        suite = load_real_suite(ROOT, config['real_suite'])
        suite_summary = {'patients': [p['id'] for p in suite['patients']],
                         'sections': [s['id'] for s in suite['sections']],
                         'manifest_sha256': sha256(suite['manifest'])}
        p6 = next(s for s in suite['sections'] if s['patient_id'] == 'P6')
        _, domain = checked_domain(p6['domain'])
        for section in suite['sections']:
            with ObservationReader(section['observation']) as obs:
                if obs.shape[0] <= 0 or obs.shape[1] <= 0:
                    raise ValueError('Empty retained real observation')
    else:
        _, domain = checked_domain(ROOT / config['real_domain'])
    with ObservationReader(domain['observation']) as obs:
        shape = list(obs.shape)
    native = Path(domain['baseline_manifest'])
    metadata = json.loads(native.read_text())
    if sha256(native.parent / metadata['arrays_file']) != metadata['arrays_sha256']:
        raise ValueError('P6 native baseline changed')
    load_reference(ROOT / config['profile'])
    load_research(ROOT / config['research_package'])
    validate_candidates(ROOT, [config['seed_candidate']])
    report = {'status': 'passed', 'panels': panels, 'P6_shape': shape,
              'CopyKAT': domain['CopyKAT'], 'historical_runs_reads': 0,
              'real_suite': suite_summary,
              'model_requests': 0, 'baseline_reruns': 0,
              'scope': 'Full panel receipt/hash verification and retained-input checks; no algorithm execution.'}
    checking = False
    if args.report:
        target = ROOT / args.report
        if target.exists():
            raise FileExistsError('Fresh verification report required')
        write_json(target, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
