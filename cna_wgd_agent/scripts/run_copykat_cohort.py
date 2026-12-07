"""Run fresh prepared patient sections once, then verify official outputs.

One section container at a time; no restart, retries or DNA mounted in inference.
Existing execution receipts are rejected even if their recorded process exited.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from bioalgo.observations import ObservationReader
from bioalgo.util import sha256, write_json
from summarize_copykat_p2 import canonical_spot


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def verify(root, execution):
    destination = root / 'review'
    destination.mkdir(exist_ok=False)
    summaries = []
    for entry in execution['sections']:
        run, section = Path(entry['run_directory']), entry['section_id']
        protocol = json.loads((run / 'protocol.json').read_text())
        assert sha256(run / 'protocol.json') == entry['protocol_sha256']
        container = json.loads((run / 'container-terminal.json').read_text())[0]
        state = container['State']
        assert state['ExitCode'] == 0 and not state['OOMKilled'] and not state['Running']
        assert container['Image'] == protocol['image']
        assert container['HostConfig']['NetworkMode'] == 'none'
        assert {m['Destination'] for m in container['Mounts']} <= {'/input', '/work', '/tmp'}
        assert protocol['dna_given_to_inference'] is False
        assert sha256(protocol['observation']) == protocol['observation_sha256']
        for name, digest in protocol['input_files'].items():
            assert sha256(run / 'input' / name) == digest
        out = run / 'output'
        assert (out / 'inference_completed.txt').read_text().strip() == 'completed'
        with ObservationReader(protocol['observation']) as reader:
            spots = reader.axes['spot_ids'].astype(str)
            genes = set(reader.axes['gene_ids'].astype(str))
            assert not reader.axes['reference_mask'].any()
        raw = pd.read_csv(out / f'{section}_copykat_raw_results_gene_by_cell.txt', sep='\t')
        columns = list(raw.columns[7:])
        kept = [canonical_spot(c, set(spots)) for c in columns]
        assert len(kept) == len(set(kept)) > 0
        assert raw.ensembl_gene_id.is_unique and set(raw.ensembl_gene_id) <= genes
        scores = raw[columns].to_numpy(float)
        assert np.isfinite(scores).all()
        # The frozen native reader requires original spot identifiers; do not
        # silently drop columns transformed by R's make.names.
        assert columns == kept, 'Raw matrix changed spot identifiers'
        profile = pd.read_csv(out / 'profile_native_all_retained_tissue.tsv', sep='\t')
        assert list(profile.ensembl_gene_id) == list(raw.ensembl_gene_id)
        assert np.allclose(profile.CN_Score, scores.mean(axis=1), rtol=1e-8, atol=1e-10)
        assert (profile.N_Called == len(kept)).all() and (profile.N_Eligible == len(spots)).all()
        assert (out / 'called_spots.txt').read_text().splitlines() == kept
        assert set((out / 'filtered_spots.txt').read_text().splitlines()) == set(spots) - set(kept)
        prediction = pd.read_csv(out / f'{section}_copykat_prediction.txt', sep='\t', dtype=str)
        predicted_ids = [canonical_spot(s, set(spots)) for s in prediction['cell.names']]
        assert len(predicted_ids) == len(set(predicted_ids))
        bins = 0
        for chunk in pd.read_csv(out / f'{section}_copykat_final_results_bin_by_cell.txt', sep='\t', chunksize=512):
            returned = [canonical_spot(s, set(spots)) for s in chunk.columns[3:]]
            assert len(returned) == len(set(returned)) and set(returned) == set(kept)
            assert np.isfinite(chunk.to_numpy(float)).all()
            bins += len(chunk)
        assert bins > 0
        summaries.append(dict(section_id=section, input_spots=len(spots), retained_spots=len(kept),
            input_genes=len(genes), retained_genes=len(raw), final_genomic_bins=bins,
            label_counts=prediction['copykat.pred'].value_counts().to_dict(),
            profile_roundtrip_matches_raw_mean=True, all_raw_and_final_values_finite=True,
            container_exit_code=0, OOMKilled=False,
            output_files={p.name: dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in sorted(out.iterdir()) if p.is_file()}))
    result = dict(status='verified_completed', sections=summaries, method='unchanged official CopyKAT 1.2.5',
        dna_accuracy_evaluated=False, external_normal_labels_supplied=False, missing_spots_zero_imputed=False,
        signal_units='CopyKAT_native_centered_log_Freeman_Tukey_not_log2_ratio_or_integer_CN')
    write_json(destination / 'verification.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'sections'}), flush=True)


def run_patient(root):
    root = root.resolve()
    assert root.is_relative_to(ROOT / 'runs')
    prepared = json.loads((root / 'preparation.json').read_text())
    assert prepared['status'] == 'verified' and len(prepared['sections']) == 3
    assert len({s['patient_id'] for s in prepared['sections']}) == 1
    assert not (root / 'execution.json').exists(), 'Existing execution requires review; never restart implicitly'
    for section in prepared['sections']:
        run = (ROOT / section['copykat_run']).resolve()
        assert run.parent == root
        protocol = json.loads((run / 'protocol.json').read_text())
        assert not (run / 'output').exists() and protocol['dna_given_to_inference'] is False
        assert {p.name for p in (run / 'input').iterdir()} == set(protocol['input_files'])
        for name, digest in protocol['input_files'].items():
            assert sha256(run / 'input' / name) == digest
        assert subprocess.check_output(['docker', 'image', 'inspect', protocol['image'], '--format', '{{.Id}}'], text=True).strip() == protocol['image']
    launcher = ROOT / 'scripts/launch_copykat_p6.sh'
    shutil.copyfile(launcher, root / 'launch_copykat_p6.used.sh')
    shutil.copyfile(Path(__file__), root / 'run_copykat_cohort.used.py')
    state = dict(status='running', pid=os.getpid(), started_at_utc=now(), inference='official CopyKAT 1.2.5',
        launcher_sha256=sha256(launcher), sections=[])
    write_json(root / 'execution.json', state)
    for section in prepared['sections']:
        run = (ROOT / section['copykat_run']).resolve()
        name = root.name + '-' + run.name
        item = dict(section_id=section['section_id'], run_directory=str(run), container=name,
            status='running', started_at_utc=now(), protocol_sha256=sha256(run / 'protocol.json'))
        state['sections'].append(item)
        write_json(root / 'execution.json', state)
        print('Starting ' + item['section_id'] + ' in ' + name, flush=True)
        result = subprocess.run(['bash', str(launcher), str(run), name], cwd=ROOT)
        terminal = run / 'container-terminal.json'
        container_state = json.loads(terminal.read_text())[0]['State'] if terminal.exists() else {}
        completed = (result.returncode == 0 and container_state.get('ExitCode') == 0
            and not container_state.get('OOMKilled') and (run / 'output/inference_completed.txt').exists())
        item.update(status='completed' if completed else 'failed', completed_at_utc=now(),
            launcher_exit_code=result.returncode, container_state=container_state)
        write_json(root / 'execution.json', state)
        print(json.dumps(item), flush=True)
        if not completed:
            state.update(status='failed', completed_at_utc=now())
            write_json(root / 'execution.json', state)
            raise RuntimeError('CopyKAT failed; inspect terminal evidence before any new attempt')
    state.update(status='completed', completed_at_utc=now())
    write_json(root / 'execution.json', state)
    verify(root, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True, action='append')
    args = parser.parse_args()
    with (ROOT / 'runs/copykat-cohort.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for root in args.run_root:
            run_patient(root)
