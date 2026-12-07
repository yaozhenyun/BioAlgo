"""Durable stages and raw-output scoring for autonomous algorithm development.

This module does not generate or edit candidate code. Models create revisions;
trusted execution and evaluators provide the feedback and immutable evidence.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import time

import numpy as np

from .util import read_json, sha256, stable_hash, write_json, redact
from .execution import TERMINAL_JOB_STATES, UnresolvedJobError


@contextmanager
def exclusive_run(folder):
    import fcntl
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This autonomous run already has a live supervisor') from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class Journal:
    """Stage receipts bind exact inputs and every returned artifact.

    Incomplete attempts remain evidence. Ordinary retries get a fresh directory.
    Explicitly resumable batches reuse their directory so completed child stages
    retain their receipts. An unresolved external job prevents either action.
    """
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _require_terminal_jobs(target, name):
        for path in target.rglob('job.json'):
            job = read_json(path)
            if job.get('status') not in TERMINAL_JOB_STATES:
                raise UnresolvedJobError(job, 'Unresolved candidate job in ' + name +
                    '; terminal status must be verified before retry or completion: ' + str(path))

    @staticmethod
    def _append_evidence(target, stem, value):
        """Preserve evidence from each interrupted execution of an attempt."""
        path = target / (stem + '.json')
        index = 1
        while path.exists():
            path = target / f'{stem}-{index:03d}.json'
            index += 1
        write_json(path, value)

    def stage(self, name, inputs, operation, *, resume_incomplete=False):
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in name):
            raise ValueError('Unsafe stage name')
        stage = self.folder / name
        stage.mkdir(exist_ok=True)
        key = stable_hash(inputs)
        receipt = stage / 'complete.json'
        if receipt.exists():
            saved = read_json(receipt)
            if saved['inputs_sha256'] != key:
                raise ValueError('Stage inputs changed: ' + name)
            for relative, digest in saved['files'].items():
                path = stage / relative
                if not path.is_file() or sha256(path) != digest:
                    raise ValueError('Stage artifact changed: ' + name + '/' + relative)
            return saved['result']
        attempts = sorted(stage.glob('attempt-*'))
        # Unsupervised jobs must not be launched again as an implicit retry.
        for attempt in attempts:
            self._require_terminal_jobs(attempt, name)
        if resume_incomplete and attempts:
            target = attempts[-1]
            if read_json(target / 'started.json')['inputs_sha256'] != key:
                raise ValueError('Incomplete stage inputs changed: ' + name)
            event = target / f'resumed-{len(list(target.glob("resumed-*.json"))):03d}.json'
            write_json(event, {'inputs_sha256': key, 'resumed': time.time()})
        else:
            target = stage / f'attempt-{len(attempts):03d}'
            target.mkdir()
            write_json(target / 'started.json', {'inputs_sha256': key, 'started': time.time()})
        print(json.dumps({'stage': name, 'status': 'running', 'attempt': target.name,
                          'resumed': bool(resume_incomplete and attempts)}), flush=True)
        try:
            result = operation(target)
            # An observation timeout must never seal a still-running directory.
            self._require_terminal_jobs(target, name)
            self._append_evidence(target, 'result', result)
            files = {str(p.relative_to(stage)): sha256(p) for p in sorted(target.rglob('*'))
                     if p.is_file() and p.name != '.supervisor.lock'}
            value = {'inputs_sha256': key, 'result': result, 'files': files}
            temporary = stage / 'complete.tmp'
            write_json(temporary, value)
            temporary.replace(receipt)
            print(json.dumps({'stage': name, 'status': 'completed'}), flush=True)
            return result
        except Exception as exc:
            self._append_evidence(target, 'failure', {'type': type(exc).__name__, 'reason': redact(exc)})
            raise


def run_simulation_batch(root, candidates, folder, *, seeds, scenarios, split,
                         image, timeout=120, execution_limits=None, spots=96, genes=600,
                         simulation_profile=None, simulation_family='empirical_nb'):
    """Run every method/world and recompute scores from saved predictions.

    Performance comparisons use the strong baseline's fixed call domain. A new
    candidate cannot improve by dropping difficult baseline-called entries.
    Original full-domain coverage is retained alongside that comparison.
    """
    from .real_execution import apply_candidate
    from .simulation import generate_world
    from .reference import run_reference, load_arrays
    from .evaluators import evaluate_bundle, e1
    from .live_sparse import simulation_prediction_view
    folder = Path(folder)
    simulator_binding = None
    if simulation_profile is not None:
        from .simulation_reference import load_reference, VERSION
        from .simulation_human import generate_human_world, FAMILIES
        if simulation_family not in FAMILIES:
            raise ValueError('Unknown empirical simulation family')
        profile_path = Path(root) / simulation_profile
        if profile_path.is_dir(): profile_path /= 'manifest.json'
        # Verify all fitted files before looking up reusable stage receipts.
        _, panel, _, _ = load_reference(profile_path)
        simulator_binding = {'version': VERSION, 'family': simulation_family,
            'profile_sha256': sha256(profile_path), 'real_gene_count': len(panel),
            'generator_sha256': sha256(Path(__file__).with_name('simulation_human.py')),
            'reference_loader_sha256': sha256(Path(__file__).with_name('simulation_reference.py')),
            'evaluator_files_sha256': {p.name: sha256(p) for p in sorted((Path(__file__).parent/'evaluators').glob('*.py'))}}
    journal = Journal(folder / 'cases')
    if candidates[0]['id'] != 'pooled-v4-1':
        raise ValueError('The frozen strong baseline must be the first method')
    rows = []
    for index, (seed, scenario) in enumerate((s, q) for s in seeds for q in scenarios):
        def execute(out, seed=seed, scenario=scenario):
            if simulator_binding is None:
                world = generate_world(out / 'world', seed, scenario, split=split, n_spots=spots, n_genes=genes)
            else:
                world = generate_human_world(out / 'world', profile_path, seed=seed, scenario=scenario,
                    family=simulation_family, split=split, n_spots=spots)
            reference = run_reference(world['observation_manifest'], out / 'reference', 'rna')
            predictions = {'rna-reference': reference}
            failures, artifacts = {}, {}
            for candidate in candidates:
                app = apply_candidate(world['observation_manifest'], candidate, out / candidate['id'],
                    image=image, timeout=timeout, execution_limits=execution_limits)
                if app['status'] != 'completed':
                    failures[candidate['id']] = app.get('reason', 'Candidate execution ' + app['status'])
                    log_path = app.get('job', {}).get('log_path')
                    if log_path and Path(log_path).is_file():
                        with Path(log_path).open('rb') as log:
                            log.seek(max(0, Path(log_path).stat().st_size - 3000))
                            excerpt = redact(log.read().decode('utf-8', errors='replace'))
                        # Only synthetic development executions can enter this
                        # path; patient arrays/logs are never sent to workers.
                        failures[candidate['id']] += '\nSynthetic execution log:\n' + excerpt
                    artifacts[candidate['id']] = app
                    continue
                pred = app['prediction']
                if candidate['io_contract'] == 'bioalgo_csr_v1':
                    pred = simulation_prediction_view(world['observation_manifest'], pred,
                        out / (candidate['id'] + '-scoring'), candidate['id'])
                predictions[candidate['id']] = pred
                artifacts[candidate['id']] = app
            observation_meta, obs = load_arrays(world['observation_manifest'])
            _, truth = load_arrays(world['truth_manifest'])
            domain = None
            if candidates[0]['id'] in predictions:
                baseline_meta, baseline_pred = load_arrays(predictions[candidates[0]['id']])
                from .binning import is_binned_prediction, bounded_gene_prediction_view
                if is_binned_prediction(baseline_meta):
                    if observation_meta.get("origin") != "simulation" or observation_meta.get("real_data"):
                        raise ValueError("Gene-domain scoring projection is restricted to bounded simulations")
                    baseline_pred = bounded_gene_prediction_view(baseline_meta, baseline_pred, obs, max_entries=8_000_000)
                domain = baseline_pred['callable_mask'] & obs['count_mask']
            results = []
            for name in ['rna-reference', *[c['id'] for c in candidates]]:
                failure = failures.get(name)
                metric = {}
                covered = False
                if name in predictions:
                    pred = predictions[name]
                    # Never trust candidate-written metrics or a previous summary.
                    metric = evaluate_bundle(world['observation_manifest'], world['truth_manifest'], pred)['E1']
                    prediction_meta, arrays = load_arrays(pred)
                    from .binning import is_binned_prediction, bounded_gene_prediction_view
                    if is_binned_prediction(prediction_meta):
                        if observation_meta.get("origin") != "simulation" or observation_meta.get("real_data"):
                            raise ValueError("Gene-domain scoring projection is restricted to bounded simulations")
                        arrays = bounded_gene_prediction_view(prediction_meta, arrays, obs, max_entries=8_000_000)
                    covered = bool(domain is not None and domain.any() and
                                   arrays['callable_mask'][domain].all())
                    if covered:
                        fixed = e1.evaluate(truth['relative_signal'], arrays['relative_cna'], obs['chromosomes'],
                            obs['starts'], obs['ends'], domain, threshold=.25, truth_mask=domain)
                        metric.update({k: v for k, v in fixed.items()
                                       if k not in {'coverage', 'n_eligible', 'n_callable'}})
                    else:
                        failure = failure or 'Does not cover the frozen strong-baseline call domain'
                results.append({'candidate': name, 'seed': seed, 'scenario': scenario, 'failure': failure,
                    'E1': metric, 'baseline_domain_covered': covered,
                    'baseline_domain_sha256': stable_hash(np.flatnonzero(domain).tolist()) if domain is not None else None,
                    'prediction': predictions.get(name), 'application': artifacts.get(name),
                    'observation_manifest': world['observation_manifest'], 'truth_manifest': world['truth_manifest']})
            return results
        inputs = {'seed': seed, 'scenario': scenario, 'split': split,
            'candidates': candidates, 'image': image, 'limits': execution_limits, 'spots': spots, 'genes': genes}
        if simulator_binding is not None:
            inputs.update(simulator=simulator_binding, genes=simulator_binding['real_gene_count'])
        rows.extend(journal.stage(f'world-{index:03d}', inputs, execute))
        write_json(folder / 'rows.json', rows)
    return {'rows': rows, 'seeds': seeds, 'scenarios': scenarios, 'split': split,
            'simulator': simulator_binding or {'version': '0.1.0', 'family': 'cna_wgd_extension'},
            'performance_domain': 'Strong baseline call mask frozen independently of each proposed candidate',
            'rows_file': str(folder / 'rows.json')}


def compact_feedback(batch):
    """Aggregate development evidence without exposing observations or truth."""
    rows = batch['rows']
    result = []
    for name in dict.fromkeys(r['candidate'] for r in rows):
        for scenario in batch['scenarios']:
            selected = [r for r in rows if r['candidate'] == name and r['scenario'] == scenario]
            stats = {}
            for key in ('rmse', 'gain_f1', 'loss_f1', 'coverage', 'predicted_events'):
                values = [r.get('E1', {}).get(key) for r in selected]
                valid = [v for v in values if isinstance(v, (int, float)) and np.isfinite(v)]
                stats[key] = {'mean': float(np.mean(valid)) if valid else None, 'defined': len(valid)}
            result.append({'method': name, 'scenario': scenario, 'planned': len(selected), 'metrics': stats,
                'failures': [r['failure'] for r in selected if r['failure']]})
    return result
