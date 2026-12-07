"""Collect measured evidence and freeze implementation; never invent pass results."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.orchestrator import snapshot_code
from bioalgo.util import sha256, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--tests',type=Path,required=True)
    p.add_argument('--integration-tests',type=Path,required=True)
    a=p.parse_args()
    run=a.run.resolve()
    result_path=run/'summary.json'
    if result_path.exists(): raise FileExistsError(result_path)
    validation=json.loads((run/'validation/validation.json').read_text())
    harness=json.loads((run/'harness-final-check/result.json').read_text())
    container=json.loads((run/'copykat-cna/container-terminal.json').read_text())[0]
    tests=ET.parse(a.tests).getroot()
    suites=list(tests.iter('testsuite'))
    test_result={key:sum(int(s.get(key,0)) for s in suites) for key in ['tests','failures','errors','skipped']}
    integration=ET.parse(a.integration_tests).getroot()
    integration_result={key:sum(int(s.get(key,0)) for s in integration.iter('testsuite'))
                        for key in ['tests','failures','errors','skipped']}
    assert validation['completed'] and validation['all_distribution_screens_passed']
    assert container['State']['ExitCode']==0 and not container['State']['OOMKilled']
    assert (run/'copykat-cna/output/inference_completed.txt').read_text().strip()=='completed'
    assert not any(row['failure'] for row in harness['rows'])
    assert test_result['failures']==0 and test_result['errors']==0
    assert integration_result['failures']==0 and integration_result['errors']==0
    snapshot_code(ROOT,run)
    extra=run/'implementation_support'
    extra.mkdir()
    sources=[ROOT/'docs/SIMULATOR_V2.md',ROOT/'tests/test_simulation_human.py',
             *sorted((ROOT/'scripts').glob('*simulation*')),
             ROOT/'scripts/run_copykat_simulation.R',ROOT/'scripts/prepare_copykat_simulation.py']
    # Deduplicate paths already matched by the explicit simulator glob.
    for source in dict.fromkeys(sources):
        if source.is_file(): shutil.copyfile(source,extra/source.name)
    checks={'worlds':len(validation['worlds']),'normal_predictive_qc':validation['normal_predictive_qc'],
            'exact_wgd_observation_equivalence':validation['nonidentifiable_pair']['exact_public_array_equality'],
            'official_copykat':pd.read_csv(run/'copykat-cna/output/compatibility.tsv',sep='\t').iloc[0].to_dict(),
            'official_copykat_exit_code':container['State']['ExitCode'],
            'harness_prediction_rows':len(harness['rows']),'harness_failures':0,'test_report':test_result,
            'integration_recheck':integration_result}
    evidence=['validation/validation.json','harness-final-check/result.json','copykat-cna/protocol.json',
              'copykat-cna/container-terminal.json','copykat-cna/output/compatibility.tsv',
              'simulation_qc.png','simulation_qc.pdf','code_snapshot/manifest.json']
    summary={'status':'completed','checks':checks,'evidence_sha256':{name:sha256(run/name) for name in evidence},
             'test_report_sha256':sha256(a.tests),
             'integration_report_sha256':sha256(a.integration_tests),
             'regression_note':'An earlier broad test invocation had 47 passes and one code-fingerprint mismatch because source was edited during a resume test. The exact failed test was rerun with source frozen; no protection was removed.',
             'scope':'Empirical matrix simulation and compatibility; no universal realism or algorithm superiority claim',
             'historical_runs_modified':False,'llm_calls_required':False}
    write_json(result_path,summary)
    shutil.copyfile(ROOT/'docs/SIMULATOR_V2.md',run/'REPORT.md')
    print(json.dumps({'status':'completed','summary':str(result_path),'checks':checks}))


if __name__=='__main__': main()
