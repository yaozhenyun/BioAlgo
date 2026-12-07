"""Independently reread an autonomous release; never execute candidate or model.

All reconstructed profiles, scores and audit reports go to a fresh --output
directory. Source runs, their raw predictions, and production code are read-only.
Pending/partial runs fail explicitly. This audit does not create a release.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import zipfile

# Imports must not write caches into the currently frozen production package.
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from bioalgo.autonomous_gates import DEFAULT_SCENARIOS, assess_real, assess_simulation, validate_policy
from bioalgo.autonomous_semantics import ATOL, tied_coordinate_probes
from bioalgo.evaluators import e1, validate_bundle
from bioalgo.orchestrator import code_digest
from bioalgo.paths import resolve_artifact
from bioalgo.real_benchmark import evaluate_cna_profile, export_profile
from bioalgo.real_execution import verify_frozen
from bioalgo.reference import load_arrays
from bioalgo.util import read_json, sha256, stable_hash, write_json


INPUT_KEYS = {'counts', 'count_mask', 'reference_mask', 'chromosomes', 'starts', 'ends',
              'gene_ids', 'spot_ids', 'section_ids'}
STRONG = 'pooled-v4-1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equivalent(actual, expected, context='value', atol=1e-10):
    """Compare nested numerical evidence without silently ignoring missing keys."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), context + ': dictionary keys differ')
        for key in expected:
            equivalent(actual[key], expected[key], context + '.' + key, atol)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), context + ': list size differs')
        for index, (left, right) in enumerate(zip(actual, expected)):
            equivalent(left, right, f'{context}[{index}]', atol)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
                and math.isfinite(actual) and math.isfinite(expected)
                and math.isclose(actual, expected, abs_tol=atol, rel_tol=1e-10), context + ': numbers differ')
    else:
        require(actual == expected, context + ': values differ')


class Audit:
    def __init__(self, root, run, output):
        self.root, self.run, self.output = root, run, output
        self.files, self.stages, self.zip_cache = {}, {}, {}
        self.checks = {}

    def path(self, value, *, base=None, inside_run=False):
        path = resolve_artifact(value, root=self.root, base=base).resolve()
        if inside_run:
            require(path.is_relative_to(self.run), 'Run artifact points outside the source run: ' + str(path))
        return path

    def file(self, path, expected=None):
        path = self.path(path)
        require(path.is_file(), 'Missing required evidence: ' + str(path))
        if str(path) not in self.files:
            self.files[str(path)] = sha256(path)
        digest = self.files[str(path)]
        if expected is not None:
            require(digest == expected, 'Evidence hash mismatch: ' + str(path))
        return digest

    def stage(self, name, inputs=None):
        directory = self.run / 'stages' / name
        receipt_path = directory / 'complete.json'
        self.file(receipt_path)
        receipt = read_json(receipt_path)
        if inputs is not None:
            require(receipt['inputs_sha256'] == stable_hash(inputs), 'Stage input identity differs: ' + name)
        files = receipt['files']
        require(isinstance(files, dict) and bool(files), 'Missing stage artifact inventory: ' + name)
        result_paths, start_paths = [], []
        for relative, digest in files.items():
            path = self.path(relative, base=directory)
            require(path.is_relative_to(directory), 'Journal artifact path escapes stage')
            self.file(path, digest)
            parts = Path(relative).parts
            if len(parts) == 2 and parts[0].startswith('attempt-'):
                if parts[1] == 'result.json':
                    result_paths.append(path)
                elif parts[1] == 'started.json':
                    start_paths.append(path)
        require(len(result_paths) == len(start_paths) == 1, 'Ambiguous complete attempt: ' + name)
        require(read_json(result_paths[0]) == receipt['result'], 'Journal result differs from attempt: ' + name)
        started = read_json(start_paths[0])
        require(started['inputs_sha256'] == receipt['inputs_sha256'], 'Stage start binding differs: ' + name)
        self.stages[name] = {'receipt_sha256': sha256(receipt_path), 'files': len(files),
                             'directory': str(result_paths[0].parent), 'started': started['started']}
        print(json.dumps({'audit_stage_verified': name, 'files': len(files)}), flush=True)
        return receipt['result']

    def arrays_file(self, manifest):
        manifest = self.path(manifest)
        self.file(manifest)
        metadata = read_json(manifest)
        path = self.path(metadata['arrays_file'], base=manifest.parent)
        require(path.is_relative_to(manifest.parent), 'Array artifact escapes manifest directory')
        self.file(path, metadata.get('arrays_sha256'))
        return path

    def zip_members(self, path, keys):
        path = self.path(path)
        cache_key = (str(path), tuple(sorted(keys)))
        if cache_key not in self.zip_cache:
            result = {}
            with zipfile.ZipFile(path) as archive:
                require(len(archive.namelist()) == len(set(archive.namelist())), 'Duplicate NPZ members')
                for key in keys:
                    digest = hashlib.sha256()
                    with archive.open(key + '.npy') as member:
                        for chunk in iter(lambda: member.read(1024 * 1024), b''):
                            digest.update(chunk)
                    result[key] = digest.hexdigest()
            self.zip_cache[cache_key] = result
        return self.zip_cache[cache_key]

    def verify_job(self, job, candidate, image, observation=None, prediction=None):
        require(job.get('status') == 'completed' and job.get('exit_code') == 0, 'Candidate job did not complete')
        spec = job['spec']
        require(spec['environment']['kind'] == 'docker' and spec['environment']['image'] == image,
                'Execution is not in the frozen Docker image')
        command = job['command']
        require('--network' in command and command[command.index('--network') + 1] == 'none'
                and '--read-only' in command and '--cap-drop' in command
                and command[command.index('--cap-drop') + 1] == 'ALL', 'Recorded sandbox isolation differs')
        require('--security-opt' in command and command[command.index('--security-opt') + 1] == 'no-new-privileges'
                and '--user' in command and command[command.index('--user') + 1].split(':')[0] != '0',
                'Recorded candidate privileges differ')
        workspace = self.path(spec['workspace'], inside_run=True)
        require({p.name for p in workspace.iterdir()} == {'candidate.py', 'input.npz'},
                'Unexpected files mounted in candidate workspace')
        self.file(workspace / 'candidate.py', candidate['code_sha256'])
        require(spec['script'] == 'candidate.py' and spec['args'] ==
                ['--input', '{workspace}/input.npz', '--output', '{output}/predictions.npz', *candidate['arguments']],
                'Execution arguments differ from frozen candidate')
        require({r['path'] for r in spec['source_files']} == {'candidate.py', 'input.npz'}, 'Source inventory differs')
        for entry in spec['source_files']:
            self.file(workspace / entry['path'], entry['sha256'])
        with zipfile.ZipFile(workspace / 'input.npz') as archive:
            require(set(archive.namelist()) == {key + '.npy' for key in INPUT_KEYS}, 'Unapproved candidate input fields')
        raw_dir = self.path(job['output_dir'], inside_run=True)
        self.file(raw_dir.parent / 'job.json')
        require(read_json(raw_dir.parent / 'job.json') == job, 'Returned job and saved job receipt differ')
        raw = raw_dir / 'predictions.npz'
        matches = [r for r in job['artifacts'] if self.path(r['path']) == raw]
        require(len(matches) == 1, 'Raw candidate output missing from job inventory')
        self.file(raw, matches[0]['sha256'])
        if observation is not None:
            obs_arrays = self.arrays_file(observation)
            require(self.zip_members(obs_arrays, INPUT_KEYS) == self.zip_members(workspace / 'input.npz', INPUT_KEYS),
                    'Candidate did not receive the complete frozen observation fields')
        if prediction is not None:
            pred_arrays = self.arrays_file(prediction)
            require(self.zip_members(raw, {'relative_cna', 'callable_mask'}) ==
                    self.zip_members(pred_arrays, {'relative_cna', 'callable_mask'}),
                    'Saved prediction differs from raw candidate output; possible postprocessing')
        return raw

    def provenance(self, release, status, baseline, candidate):
        """Verify the local worker ancestry and API ledger, not remote attestation."""
        ledger_path = self.run / 'model_requests.jsonl'
        self.file(ledger_path)
        records = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
        starts, ends, usage = {}, {}, {}
        for record in records:
            event = record.get('event')
            require(event in {'request_start', 'request_end', 'retry_scheduled'}, 'Unexpected API ledger event')
            if event == 'request_start':
                identity = record.get('request_id')
                require(isinstance(identity, str) and identity and identity not in starts, 'Duplicate/missing API request ID')
                require(isinstance(record.get('timestamp'), (int, float)) and math.isfinite(record['timestamp']),
                        'API request lacks a valid start time')
                starts[identity] = record
            elif event == 'request_end':
                identity = record.get('request_id')
                require(identity in starts and identity not in ends and record.get('role') == starts[identity].get('role'),
                        'API completion lacks a unique matching start/role')
                require(record.get('completion') in {'received', 'unknown', 'not_sent'}, 'Unknown API completion state')
                ends[identity] = record
                for key, value in record.get('usage', {}).items():
                    if isinstance(value, (int, float)):
                        usage[key] = usage.get(key, 0) + value
            else:
                require(record.get('after_request_id') in starts, 'Retry lacks its original API request')
        require(starts, 'No real model requests were saved')
        unknown = [identity for identity in starts if identity not in ends or ends[identity]['completion'] == 'unknown']
        for summary in (release['provider'], status['provider']):
            require(summary['request_count'] == len(starts) and summary['request_limit'] is None,
                    'API ledger count or unlimited-request policy differs from published summary')
            equivalent(summary['reported_token_usage'], usage, 'reported API token usage')
            require(summary['unknown_completion'] == unknown, 'Unknown API completions were removed or changed')

        attempts = []
        stage_roles = {'research': 'researcher', 'capability': 'capability'}
        for stage_dir in sorted((self.run / 'stages').iterdir()):
            name = stage_dir.name
            match = re.fullmatch(r'round-(\d+)-(develop|review|analysis)', name)
            role = stage_roles.get(name)
            if match:
                role = {'develop': 'developer', 'review': 'code_reviewer', 'analysis': 'performance_analyst'}[match[2]]
            if role is None:
                continue
            for started_path in sorted(stage_dir.glob('attempt-*/started.json')):
                self.file(started_path)
                started = read_json(started_path)
                require(isinstance(started.get('started'), (int, float)), 'Worker attempt lacks a start time')
                attempts.append({'name': name, 'role': role, 'path': started_path.parent,
                                 'started': started['started'], 'requests': []})
        attempts.sort(key=lambda attempt: attempt['started'])
        require(attempts and len({a['started'] for a in attempts}) == len(attempts), 'Ambiguous model-stage times')
        for identity, request in starts.items():
            matching = [attempt for attempt in attempts if attempt['started'] <= request['timestamp']]
            require(matching, 'API request precedes every model stage')
            attempt = matching[-1]
            role = request.get('role')
            require(role == attempt['role'] or (attempt['role'] == 'capability' and isinstance(role, str)
                    and role.startswith('capability_')), 'API role/time does not match its worker attempt')
            attempt['requests'].append(identity)
        verified_workers = {}
        for attempt in attempts:
            name, directory, role = attempt['name'], attempt['path'], attempt['role']
            complete = self.run / 'stages' / name / 'complete.json'
            for failure in directory.glob('failure*.json'):
                self.file(failure)
            if role == 'capability':
                if complete.is_file():
                    self.stage(name)
                continue
            results = list(directory.glob('workers/session_*/worker_result.json'))
            if not results:
                # Failed calls and partial workspaces remain visible; they are
                # never promoted to model-generated candidate revisions.
                continue
            require(len(results) == 1, 'Ambiguous worker result within a single attempt')
            self.file(results[0])
            worker = read_json(results[0])
            require(self.path(worker['workspace'], inside_run=True) == results[0].parent,
                    'Worker workspace does not match its saved result')
            require(worker['audit']['requests_used'] == len(attempt['requests']) and attempt['requests'],
                    'Worker requests_used differs from all API attempts including retries')
            require(any(identity in ends and ends[identity].get('category') is None
                        and ends[identity]['completion'] == 'received' for identity in attempt['requests']),
                    'Worker artifact has no successful API completion in its time window')
            bindings = worker['audit'].get('effective_model_bindings', [])
            require(bindings and all(binding.get('role') == role and binding.get('backend') in {'native', 'json_action'}
                    for binding in bindings), 'Worker binding backend/role differs')
            tool_audit_path = results[0].parent / 'tool_audit.json'
            self.file(tool_audit_path)
            require(read_json(tool_audit_path) == bindings, 'Worker tool audit differs from worker result')
            require(all(not ({'execute', 'task'} & set(binding.get('tools', []))) for binding in bindings),
                    'Worker exposed forbidden execution/delegation tools')
            if role == 'developer':
                require(any({'write_file', 'edit_file'} & set(binding.get('returned_tools', [])) for binding in bindings),
                        'Developer candidate has no recorded file-writing action')
            for artifact in worker['artifacts']:
                self.file(self.path(artifact['path'], inside_run=True), artifact['sha256'])
            if complete.is_file():
                completed_worker = self.stage(name)
                if self.path(completed_worker['workspace']) == results[0].parent:
                    equivalent(worker, completed_worker, 'completed model worker')
                    verified_workers[name] = worker

        predecessor, seen, lineage = baseline, {baseline['code_sha256']}, []
        for number in range(1, release['rounds'] + 1):
            tag = f'round-{number:03d}'
            failure_path, candidate_path = (self.run / (tag + suffix) for suffix in ('-generation-failed.json', '-candidate.json'))
            feedback_path = self.run / (tag + '-feedback.json')
            self.file(feedback_path)
            if failure_path.is_file():
                self.file(failure_path)
                failure = read_json(failure_path)
                require(not candidate_path.exists() and tag + '-develop' not in verified_workers,
                        'Generation failure was also promoted to a candidate')
                require(failure['predecessor'] == predecessor and failure['incomplete_worker_artifacts_ignored'] is True
                        and failure['scientific_feedback'] == read_json(feedback_path)
                        and failure['scientific_feedback_sha256'] == stable_hash(failure['scientific_feedback']),
                        'Generation failure changed its predecessor/scientific feedback')
                lineage.append({'round': number, 'status': 'generation_failed', 'parent_sha256': predecessor['code_sha256']})
                continue
            self.file(candidate_path)
            record = read_json(candidate_path)
            current = record['candidate']
            worker = verified_workers.get(tag + '-develop')
            require(worker is not None and record['worker_result'] == worker, 'Candidate lacks its completed live developer worker')
            source = self.path(current['code_artifact'], inside_run=True)
            require(source == self.path(worker['workspace']) / 'candidate.py'
                    and current['id'] == f'api-r{number:03d}' and current['origin'] == 'runtime_api_generated'
                    and current['io_contract'] == 'npz_v1' and current['arguments'] == [], 'Candidate provenance identity differs')
            self.file(source, current['code_sha256'])
            require(record['parent_sha256'] == predecessor['code_sha256'], 'Candidate parent hash chain is broken')
            # Unchanged attempts can be saved as failed development evidence;
            # they must not be mistaken for a scientifically accepted revision.
            if current['code_sha256'] in seen:
                require(record['syntax'].get('passed') is False and number != release['rounds'],
                        'Repeated candidate bytes were accepted for qualification')
            seen.add(current['code_sha256'])
            lineage.append({'round': number, 'status': 'model_generated', 'candidate_sha256': current['code_sha256'],
                            'parent_sha256': predecessor['code_sha256'], 'workspace': worker['workspace']})
            predecessor = current
        require(predecessor == candidate, 'Released candidate is not the end of the recorded model ancestry')
        require('research' in verified_workers, 'Missing completed live research stage')
        require(self.stages['baseline-source']['started'] < min(record['timestamp'] for record in starts.values()),
                'Model calls began before the baseline was frozen')
        self.checks['provenance'] = {'status': 'passed', 'lineage': lineage, 'requests': len(starts),
            'reported_token_usage': usage, 'unknown_completion': unknown, 'verified_workers': len(verified_workers),
            'attempts': [{'stage': attempt['name'], 'directory': str(attempt['path']),
                          'requests': len(attempt['requests'])} for attempt in attempts],
            'scope': 'Trusted local harness API role/time/count, file-tool and original-hash consistency; '
                     'no full response reconstruction or external cryptographic attestation'}

    def release_verification(self, tag, freeze, configuration, release, image):
        """Recheck the package's saved rerun, including its raw input/output."""
        candidate = freeze['candidate']
        batch = self.stage(tag + '-validation', freeze)
        rows = read_json(self.path(batch['rows_file'], inside_run=True))
        selection = {'seed': freeze['seeds'][0], 'scenario': 'cna'}
        selected = [row for row in rows if row['candidate'] == candidate['id']
                    and all(row[key] == value for key, value in selection.items())]
        require(len(selected) == 1 and selected[0]['failure'] is None, 'Release verification lacks its fixed validation case')
        row = selected[0]
        observation = self.path(row['observation_manifest'], inside_run=True)
        original_prediction = self.path(row['prediction'], inside_run=True)
        receipt_path = self.run / 'stages' / (tag + '-validation') / 'complete.json'
        package = self.run / 'release/candidate.py'
        expected = {'candidate': candidate, 'model_generated_sha256': freeze['model_generated_sha256'],
            'packaged_candidate': {'path': str(package), 'sha256': self.file(package, candidate['code_sha256'])},
            'validation_receipt': {'path': str(receipt_path), 'sha256': self.file(receipt_path)},
            'selection': selection, 'original_row_sha256': stable_hash(row),
            'observation_manifest': {'path': str(observation), 'sha256': self.file(observation)},
            'original_prediction': {'path': str(original_prediction), 'sha256': self.file(original_prediction)},
            'image': image, 'execution_limits': configuration['config']['execution_limits'],
            'timeout_seconds': configuration['config'].get('candidate_timeout_seconds', 180),
            'comparison_policy': {'absolute_tolerance': ATOL, 'relative_tolerance': 0,
                                  'mask_ids_dtype_shape_and_inputs': 'exact'}}
        name = tag + '-release-verification'
        link = release.get('verification', {})
        saved_receipt = self.run / 'stages' / name / 'complete.json'
        require(link.get('stage') == name and self.path(link.get('receipt', ''), inside_run=True) == saved_receipt,
                'Release does not bind its automatic package-verification stage')
        self.file(saved_receipt, link.get('sha256'))
        require(isinstance(link.get('sha256'), str) and len(link['sha256']) == 64, 'Missing package-verification receipt digest')
        verified = self.stage(name, expected)
        directory = Path(self.stages[name]['directory'])
        require(read_json(directory / 'inputs.json') == expected, 'Package-verification saved inputs differ')
        require(verified.get('status') == 'verified', 'Automatic package verification did not finish')
        equivalent(verified.get('inputs'), expected, 'release verification inputs')
        source = self.path(candidate['code_artifact'], inside_run=True)
        require(verified.get('source_candidate') == {'path': str(source), 'sha256': self.file(source, candidate['code_sha256'])},
                'Package rerun does not bind the original model artifact')
        comparison = self.package_execution(row['application'], verified['application'], candidate,
            image, observation, expected['execution_limits'], expected['timeout_seconds'])
        equivalent(verified['comparison'], comparison, 'package rerun comparison')
        self.checks['release_verification'] = {'status': 'passed', 'receipt_sha256': self.file(saved_receipt),
            'candidate_sha256': candidate['code_sha256'], 'selection': selection, 'comparison': comparison,
            'raw_output_recomputed': True, 'candidate_executions_by_this_audit': 0}
        return verified

    def package_execution(self, original_app, replay_app, candidate, image, observation, limits, timeout):
        """Inspect two persisted executions; never infer or qualify a candidate."""
        original_raw = self.application(original_app, candidate, image, observation, limits)
        rerun_raw = self.application(replay_app, candidate, image, observation, limits)
        require(original_app['job']['spec']['timeout'] == replay_app['job']['spec']['timeout'] == timeout,
                'Package rerun changed its frozen timeout')
        original_input = self.path(original_app['job']['spec']['workspace']) / 'input.npz'
        rerun_input = self.path(replay_app['job']['spec']['workspace']) / 'input.npz'

        def arrays(path):
            with np.load(path, allow_pickle=False) as archive:
                return {key: archive[key] for key in archive.files}

        def exact(left, right, context, numeric_tolerance=0):
            require(set(left) == set(right), context + ': array keys differ')
            for key in left:
                a, b = left[key], right[key]
                require(a.dtype == b.dtype and a.shape == b.shape, context + '/' + key + ': dtype or shape differs')
                if numeric_tolerance and a.dtype.kind in 'fc' and key in {
                        'relative_cna', 'tumor_score', 'clone_profiles', 'wgd_score'}:
                    equal = np.allclose(a, b, atol=numeric_tolerance, rtol=0, equal_nan=True)
                else:
                    equal = np.array_equal(a, b, equal_nan=True) if a.dtype.kind in 'fc' else np.array_equal(a, b)
                require(equal, context + '/' + key + ': saved values differ')

        original_arrays, rerun_arrays = arrays(original_input), arrays(rerun_input)
        exact(original_arrays, rerun_arrays, 'package rerun input')
        original_output, rerun_output = arrays(original_raw), arrays(rerun_raw)
        for output in (original_output, rerun_output):
            signal, calls = output['relative_cna'], output['callable_mask']
            require(calls.dtype == bool and signal.dtype.kind in 'fiu'
                    and signal.shape == calls.shape == original_arrays['counts'].shape
                    and np.isfinite(signal[calls]).all(), 'Package rerun output schema or called values are invalid')
        exact(original_output, rerun_output, 'package rerun raw output', ATOL)
        exact(arrays(self.arrays_file(original_app['prediction'])),
              arrays(self.arrays_file(replay_app['prediction'])), 'package rerun canonical output', ATOL)
        positive_domain = original_arrays['count_mask'] & (original_arrays['counts'] > 0)
        positive = int(np.count_nonzero(positive_domain))
        called = int(np.count_nonzero(original_output['callable_mask']))
        positive_called = int(np.count_nonzero(positive_domain & original_output['callable_mask']))
        require(positive > 0 and called > 0 and positive_called > 0,
                'Package rerun is vacuous: requires called predictions on observed positive counts')
        return {'equality': 'same_arrays_with_numeric_tolerance', 'absolute_tolerance': ATOL,
            'relative_tolerance': 0, 'input_keys': sorted(original_arrays),
            'output_keys': sorted(original_output), 'shape': list(original_arrays['counts'].shape),
            'observed_positive_entries': positive, 'observed_positive_called_entries': positive_called,
            'called_entries': called}

    def application(self, app, candidate, image, observation, limits):
        self.path(app['prediction'], inside_run=True)
        require(app['status'] == 'completed' and app['candidate_sha256'] == candidate['code_sha256']
                and app['candidate_origin'] == candidate['origin'] and app['io_contract'] == 'npz_v1'
                and app['candidate_arguments'] == candidate['arguments'] and app['api_calls'] == 0
                and app.get('image') == image,
                'Application identity/status differs')
        require(app.get('execution_limits') == limits, 'Application execution envelope differs')
        environment = app['job']['spec']['environment']
        require(all(environment.get(key) == limits[key] for key in ('memory_limit', 'cpu_limit')),
                'Job environment differs from frozen execution envelope')
        command = app['job']['command']
        for flag, value in (('--memory', limits['memory_limit']), ('--cpus', str(limits['cpu_limit']))):
            require(flag in command and command[command.index(flag) + 1] == value,
                    'Docker command differs from frozen resource envelope: ' + flag)
        require(app['observation_manifest_sha256'] == self.file(observation), 'Application observation changed')
        raw = self.verify_job(app['job'], candidate, image, observation, app['prediction'])
        require(app['input_sha256'] == self.file(self.path(app['job']['spec']['workspace']) / 'input.npz'),
                'Application input hash differs')
        return raw

    def simulation(self, tag, freeze, configuration, frozen):
        candidate, baseline = freeze['candidate'], freeze['baseline']
        batch = self.stage(tag + '-validation', freeze)
        seeds, scenarios = freeze['seeds'], freeze['scenarios']
        require(len(seeds) == 10 and len(set(seeds)) == 10 and set(scenarios) == set(DEFAULT_SCENARIOS)
                and len(scenarios) == 7, 'Qualification requires exactly ten seeds and seven scenarios')
        require(batch['seeds'] == seeds and batch['scenarios'] == scenarios and batch['split'] == 'evaluation',
                'Validation batch identities differ from freeze')
        rows_file = self.path(batch['rows_file'], inside_run=True)
        self.file(rows_file)
        rows = read_json(rows_file)
        equivalent(rows, batch['rows'], 'full validation rows')
        methods = ['rna-reference', STRONG, candidate['id']]
        expected = {(method, seed, scenario) for seed in seeds for scenario in scenarios for method in methods}
        keys = [(r['candidate'], r['seed'], r['scenario']) for r in rows]
        require(len(rows) == 210 and set(keys) == expected and all(n == 1 for n in Counter(keys).values()),
                'Validation must contain exactly 70 worlds times three distinct methods')
        index = {key: row for key, row in zip(keys, rows)}
        recalculated = []
        for number, (seed, scenario) in enumerate((s, q) for s in seeds for q in scenarios):
            selected = [index[(method, seed, scenario)] for method in methods]
            obs_path = self.path(selected[0]['observation_manifest'], inside_run=True)
            truth_path = self.path(selected[0]['truth_manifest'], inside_run=True)
            require(all(self.path(r['observation_manifest']) == obs_path and self.path(r['truth_manifest']) == truth_path
                        for r in selected), 'Methods do not share the same world/truth')
            self.arrays_file(obs_path)
            self.arrays_file(truth_path)
            truth_metadata = read_json(truth_path)
            require(truth_metadata['seed'] == seed and truth_metadata['scenario'] == scenario
                    and truth_metadata['split'] == 'evaluation', 'World truth identity differs')
            _, observation = load_arrays(obs_path)
            _, truth = load_arrays(truth_path)
            require(observation['counts'].shape == (96, 600), 'Unexpected frozen simulation dimensions')
            _, strong_prediction = load_arrays(selected[1]['prediction'])
            domain = strong_prediction['callable_mask'] & observation['count_mask']
            require(domain.any(), 'Empty strong baseline domain')
            domain_hash = stable_hash(np.flatnonzero(domain).tolist())
            for row in selected:
                name = row['candidate']
                require(row['failure'] is None, 'Saved validation contains a candidate failure')
                self.path(row['prediction'], inside_run=True)
                if name != 'rna-reference':
                    descriptor = baseline if name == STRONG else candidate
                    self.application(row['application'], descriptor, frozen['protocol']['image'], obs_path,
                                     configuration['config']['execution_limits'])
                else:
                    self.arrays_file(row['prediction'])
                _, checked_obs, _, prediction, _, checked_truth = validate_bundle(obs_path, row['prediction'], truth_path)
                covered = bool(prediction['callable_mask'][domain].all())
                require(covered and row['baseline_domain_covered'] is True and row['baseline_domain_sha256'] == domain_hash,
                        'Strong baseline call domain was dropped or changed')
                metric = e1.evaluate(checked_truth['relative_signal'], prediction['relative_cna'], checked_obs['chromosomes'],
                    checked_obs['starts'], checked_obs['ends'], prediction['callable_mask'], threshold=.25,
                    truth_mask=checked_obs['count_mask'])
                fixed = e1.evaluate(truth['relative_signal'], prediction['relative_cna'], observation['chromosomes'],
                    observation['starts'], observation['ends'], domain, threshold=.25, truth_mask=domain)
                metric.update({key: value for key, value in fixed.items() if key not in {'coverage', 'n_eligible', 'n_callable'}})
                equivalent(metric, row['E1'], f'{seed}/{scenario}/{name}/E1')
                recalculated.append(dict(row, E1=metric))
            print(json.dumps({'simulation_world_recomputed': number + 1, 'total': 70}), flush=True)
        gate = assess_simulation(recalculated, candidate['id'], seeds, scenarios, freeze['policy'])
        require(gate['qualified'] is True, 'Raw-prediction simulation gate did not qualify')
        write_json(self.output / 'simulation_rows_recomputed.json', recalculated)
        write_json(self.output / 'simulation_gate_recomputed.json', gate)
        self.checks['simulation'] = {'status': 'passed', 'worlds': 70, 'rows': 210,
                                    'all_E1_fields_recomputed': True, 'gate': gate}
        return gate

    def semantics(self, tag, candidate, image):
        result = self.stage(tag + '-semantics', {'candidate': candidate})
        directory = Path(self.stages[tag + '-semantics']['directory']) / 'audit'
        require(read_json(directory / 'result.json') == result, 'Semantics stage differs from actual audit')
        require(result['status'] == 'passed' and result['truth_used'] is False and result['api_calls'] == 0
                and result['candidate_sha256'] == candidate['code_sha256'], 'Semantics identity/status differs')
        names = {'original', 'zero-depth', 'permuted', 'masked-zero', 'masked-large', 'all-zero',
                 'tied-starts', 'tied-starts-permuted', 'tied-intervals', 'tied-intervals-permuted',
                 'no-reference', 'single-reference'}
        require(result.get('schema_version') == '1.2' and set(result['cases']) == names,
                'All twelve NPZ semantic probes including reference-edge and tied coordinates are required; legacy audits are incomplete')
        arrays, predictions = {}, {}
        for name in sorted(names):
            case = result['cases'][name]
            require(case['status'] == 'completed' and case['candidate_sha256'] == candidate['code_sha256']
                    and case['truth_used'] is False and case['api_calls'] == 0, 'Semantic probe failed or used other source')
            case_path = directory / name / 'case.json'
            self.file(case_path, case['case_sha256'])
            equivalent({k: v for k, v in case.items() if k != 'case_sha256'}, read_json(case_path), 'probe case')
            raw = self.verify_job(case['job'], candidate, image)
            with np.load(directory / name / 'workspace/input.npz', allow_pickle=False) as data:
                arrays[name] = {key: data[key] for key in data.files}
            with np.load(raw, allow_pickle=False) as data:
                predictions[name] = data['relative_cna'], data['callable_mask']
            signal, calls = predictions[name]
            require(calls.dtype == bool and signal.shape == calls.shape == arrays[name]['counts'].shape
                    and np.isfinite(signal[calls]).all(), 'Invalid semantic probe output')
            positive_rows = ((arrays[name]['counts'] > 0) & arrays[name]['count_mask']).any(axis=1)
            require(case['reference_spots'] == int(arrays[name]['reference_mask'].sum())
                    and case['positive_depth_reference_spots'] == int((arrays[name]['reference_mask'] & positive_rows).sum()),
                    'Semantic reference-count receipt differs')
        original = arrays['original']
        positive_rows = ((original['counts'] > 0) & original['count_mask']).any(axis=1)
        supplied_positive = np.flatnonzero(original['reference_mask'] & positive_rows)
        require(len(supplied_positive) > 0, 'Reference-edge probes lack a supplied positive-depth reference')
        single_reference = int(supplied_positive[0])
        reference_metadata = {'single_reference_row': single_reference,
            'source_reference_spots': int(original['reference_mask'].sum()),
            'source_positive_depth_reference_spots': len(supplied_positive),
            'scope': 'RNA-only reference scarcity robustness; no accuracy claim',
            'truth_used': False, 'accuracy_evaluated': False}
        equivalent(result['reference_edge_probes'], reference_metadata, 'reference-edge construction')
        tied_cases, expected_tied_order, expected_tied_metadata = tied_coordinate_probes(original)
        equivalent(result['tied_coordinate_probes'], expected_tied_metadata, 'tied coordinate construction')
        tied_order_path = directory / 'tied_gene_permutation.npy'
        self.file(tied_order_path, result['tied_gene_permutation_sha256'])
        tied_order = np.load(tied_order_path, allow_pickle=False)
        require(np.array_equal(tied_order, expected_tied_order), 'Tied-coordinate order does not reverse the tied pairs')
        sources = [self.path(path) for path in result['source_files'] if str(path).endswith('manifest.json')]
        require(len(sources) == 1 and read_json(sources[0]).get('origin') == 'simulation',
                'Semantic probes lack a unique simulation source')
        require(self.zip_members(self.arrays_file(sources[0]), INPUT_KEYS) ==
                self.zip_members(directory / 'original/workspace/input.npz', INPUT_KEYS),
                'Semantic original input differs from its frozen simulation source')
        order = np.load(directory / 'gene_permutation.npy', allow_pickle=False)
        require(len(order) == original['counts'].shape[1] and set(order.tolist()) == set(range(len(order)))
                and not np.array_equal(order, np.arange(len(order))), 'Invalid/vacuous permutation probe')
        for name in names:
            probe = arrays[name]
            for key in INPUT_KEYS:
                if name in tied_cases:
                    require(np.array_equal(probe[key], tied_cases[name][key]),
                            'Tied semantic probe differs: ' + name + '/' + key)
                    continue
                expected = original[key].copy()
                if name == 'permuted':
                    if key in {'counts', 'count_mask'}:
                        expected = expected[:, order]
                    elif key in {'chromosomes', 'starts', 'ends', 'gene_ids'}:
                        expected = expected[order]
                elif name == 'zero-depth' and key == 'counts':
                    expected[result['zeroed_rows']] = 0
                elif name == 'all-zero' and key == 'counts':
                    expected[:] = 0
                elif name in {'no-reference', 'single-reference'} and key == 'reference_mask':
                    expected[:] = False
                    if name == 'single-reference':
                        expected[single_reference] = True
                elif name in {'masked-zero', 'masked-large'}:
                    expected_mask = original['count_mask'].copy()
                    expected_mask[:, ::7] = False
                    if key == 'count_mask':
                        expected = expected_mask
                    elif key == 'counts':
                        expected[~expected_mask] = 0 if name == 'masked-zero' else 1_000_000
                require(np.array_equal(probe[key], expected), 'Semantic probe mutation differs: ' + name + '/' + key)
        zero_rows = result['zeroed_rows']
        require(zero_rows and ((original['counts'][zero_rows] > 0) & original['count_mask'][zero_rows]).any(),
                'Zero-depth probe did not zero an observed positive row')
        def same(left, right):
            common = left[1] & right[1]
            return bool(common.any() and np.array_equal(left[1], right[1]) and
                        np.allclose(left[0][common], right[0][common], atol=1e-6, rtol=0))
        inverse = np.argsort(order)
        permuted = predictions['permuted']
        checks = {
            'zero_depth_abstention': not predictions['zero-depth'][1][zero_rows].any(),
            'all_zero_input_abstention': not predictions['all-zero'][1].any(),
            'gene_permutation_equivariance': same(predictions['original'], (permuted[0][:, inverse], permuted[1][:, inverse])),
            'masked_count_invariance': same(predictions['masked-zero'], predictions['masked-large']),
            'masked_entries_uncallable': all(not predictions[name][1][~arrays[name]['count_mask']].any()
                                             for name in ('masked-zero', 'masked-large'))}
        tied_inverse = np.argsort(tied_order)
        for name, check in [('tied-starts', 'tied_start_permutation_equivariance'),
                             ('tied-intervals', 'tied_interval_permutation_equivariance')]:
            transformed = predictions[name + '-permuted']
            checks[check] = same(predictions[name], (transformed[0][:, tied_inverse], transformed[1][:, tied_inverse]))
        reference_results = {}
        for name, check in [('no-reference', 'no_reference_valid_output'),
                             ('single-reference', 'single_reference_valid_output')]:
            probe = arrays[name]
            calls = predictions[name][1]
            positive_rows = ((probe['counts'] > 0) & probe['count_mask']).any(axis=1)
            called = int(calls.sum())
            missing, zero = int(calls[~probe['count_mask']].sum()), int(calls[~positive_rows].sum())
            valid = missing == 0 and zero == 0
            detail = {'status': 'passed' if valid else 'failed',
                'reference_spots': int(probe['reference_mask'].sum()),
                'positive_depth_reference_spots': int((probe['reference_mask'] & positive_rows).sum()),
                'called_entries': called, 'called_unassayed_entries': missing,
                'called_entries_in_zero_depth_rows': zero,
                'behaviour': ('valid_inference' if called else 'explicit_abstention') if valid else 'invalid_output'}
            equivalent(result['checks'][check], detail, 'reference-edge raw-output check')
            checks[check] = valid
            reference_results[name] = detail
        for path, digest in result['source_files'].items():
            self.file(path, digest)
        require(all(checks.values()) and all(c['status'] == 'passed' for c in result['checks'].values()),
                'Raw semantic outputs fail one or more checks')
        self.checks['semantics'] = {'status': 'passed', 'recomputed_checks': checks, 'probes': len(names),
                                    'reference_edge_results': reference_results, 'reference_edge_accuracy_evaluated': False}
        return result

    def real(self, tag, candidate, baseline, frozen, configuration):
        case, = frozen['protocol']['datasets']
        truth = next(item['truth'] for item in case['evaluations'] if item['task'] == 'cna_profile')
        base = self.stage('baseline-real', {'baseline': baseline, 'protocol': frozen})
        proposed = self.stage(tag + '-real', {'candidate': candidate, 'protocol': frozen})
        stored = self.stage(tag + '-real-score', {'candidate': candidate, 'baseline': baseline,
                                                 'profiles': [base['profile'], proposed['profile']]})
        base_score = self.stage('baseline-real-score', {'profile': base['profile'], 'truth': truth})
        profiles = {}
        for descriptor, application in ((baseline, base), (candidate, proposed)):
            self.application(application, descriptor, frozen['protocol']['image'], case['observation'],
                             configuration['config']['execution_limits'])
            destination = self.output / 'real_profiles' / descriptor['id']
            regenerated = export_profile(case['observation'], application['prediction'], destination,
                                         patient_id=case['patient_id'], section_id=case['section_id'])
            original_path = self.path(application['profile'], inside_run=True)
            original = read_json(original_path)
            equivalent(regenerated, original, descriptor['id'] + '/profile')
            self.file(original_path.parent / original['profile'], original['sha256'])
            require(sha256(destination / 'profile.tsv') == original['sha256'], 'Raw prediction reaggregation changed profile')
            profiles[descriptor['id']] = str(destination / 'profile.json')
        rescored = evaluate_cna_profile(self.root, profiles, truth, self.output / 'real_score',
                                       bin_size=stored['report']['bin_size'])
        rescored_base = evaluate_cna_profile(self.root, {STRONG: profiles[STRONG]}, truth, self.output / 'real_baseline_score',
                                            bin_size=base_score['report']['bin_size'])
        original_report = json.loads(json.dumps(stored['report']))
        for profile in original_report['profiles'].values():
            profile.pop('_profile_manifest', None)
        equivalent(rescored, original_report, 'recomputed real report', atol=1e-9)
        equivalent(rescored_base, base_score['report'], 'recomputed baseline report', atol=1e-9)
        original_score_dir = Path(self.stages[tag + '-real-score']['directory']) / 'score'
        def frame(directory):
            return pd.read_csv(directory / 'aligned_cn.tsv', sep='\t', float_precision='round_trip')
        joint, base_aligned = frame(self.output / 'real_score'), frame(self.output / 'real_baseline_score')
        pd.testing.assert_frame_equal(joint, frame(original_score_dir), check_exact=False, rtol=0, atol=1e-12)
        pd.testing.assert_frame_equal(base_aligned, frame(self.path(base_score['directory'])), check_exact=False, rtol=0, atol=1e-12)
        coordinate_keys = ['Chromosome', 'Start', 'End']
        if not all(k in joint and k in base_aligned for k in coordinate_keys):
            coordinate_keys = ['Bin_ID'] if 'Bin_ID' in joint else ['bin_id']
        def identities(data):
            ids = [tuple(str(x) for x in row) for row in data[coordinate_keys].itertuples(index=False, name=None)]
            require(len(ids) == len(set(ids)), 'Duplicate DNA-aligned bins')
            return sorted(ids)
        base_ids, shared_ids = identities(base_aligned), identities(joint)
        covers, coverage = True, {}
        baseline_genes = None
        for method in (STRONG, candidate['id']):
            metadata = read_json(profiles[method])
            table = pd.read_csv(Path(profiles[method]).parent / metadata['profile'], sep='\t')
            require(table['ID'].is_unique, 'Duplicate gene identifiers in real profile')
            if baseline_genes is None:
                baseline_genes = table['ID'].astype(str).tolist()
            table = table.set_index(table['ID'].astype(str)).reindex(baseline_genes)
            require(not table['N_Called'].isna().any(), 'Candidate drops a baseline profile gene')
            coverage[method] = float(table['N_Called'].sum() / (len(baseline_genes) * metadata['spots_eligible']))
        with np.load(self.arrays_file(base['prediction']), allow_pickle=False) as old:
            old_calls = old['callable_mask']
        with np.load(self.arrays_file(proposed['prediction']), allow_pickle=False) as new:
            new_calls = new['callable_mask']
        covers = bool(old_calls.shape == new_calls.shape and new_calls[old_calls].all())
        domain = {'baseline_bin_count': len(base_ids), 'shared_bin_count': len(shared_ids),
                  'baseline_bins_sha256': stable_hash(base_ids), 'shared_bins_sha256': stable_hash(shared_ids),
                  'candidate_covers_baseline_domain': bool(covers and base_ids == shared_ids),
                  'baseline_profile_call_coverage': coverage[STRONG], 'candidate_profile_call_coverage': coverage[candidate['id']]}
        equivalent(domain, stored['domain'], 'real domain')
        gate = assess_real(rescored, candidate['id'], STRONG, configuration['policy'], domain_evidence=domain)
        equivalent(gate, stored['gate'], 'real gate', atol=1e-9)
        require(gate['qualified'] is True, 'Raw-profile real DNA gate did not qualify')
        # Independently recalculate the three deciding statistics from aligned
        # scores, in addition to rerunning the pinned native mapping/evaluator.
        independent = []
        for method in (STRONG, candidate['id']):
            prediction = joint[method + '_CN_Score'].to_numpy(float)
            pcc = float(np.corrcoef(joint.GT_Score, prediction)[0, 1])
            values = {'PCC': pcc}
            for label, sign, metric in ((1, 1, 'Gain_AUC'), (-1, -1, 'Loss_AUC')):
                positive = joint.GT_Event.to_numpy() == label
                n_pos, n_neg = int(positive.sum()), int((~positive).sum())
                require(n_pos > 0 and n_neg > 0, 'Undefined binary AUC label domain')
                ranks = pd.Series(sign * prediction).rank(method='average').to_numpy()
                values[metric] = float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
            for metric, value in values.items():
                recorded = [r['Value'] for r in rescored['metrics'] if r['Method'] == method and r['Metric'] == metric
                            and r['Level'] == 'CN_Profile']
                require(len(recorded) == 1 and math.isclose(value, recorded[0], rel_tol=0, abs_tol=1e-9),
                        'Independent DNA statistic differs')
                independent.append({'method': method, 'metric': metric, 'value': value, 'recorded': recorded[0]})
        write_json(self.output / 'real_gate_recomputed.json', gate)
        write_json(self.output / 'real_independent_statistics.json', independent)
        self.checks['real'] = {'status': 'passed', 'gate': gate, 'profile_hashes': {k: read_json(v)['sha256'] for k, v in profiles.items()},
                               'independent_deciding_statistics': independent, 'raw_baseline_call_domain_covered': covers}
        return gate

    def execute(self):
        release_dir = self.run / 'release'
        status_path = self.run / 'autonomous_status.json'
        status = read_json(status_path) if status_path.is_file() else {}
        require((release_dir / 'release.json').is_file(),
                'No completed release exists; pending/running/partial run cannot qualify (run status: ' + str(status.get('status')) + ')')
        self.file(release_dir / 'release.json')
        release = read_json(release_dir / 'release.json')
        require(release.get('status') == status.get('status') == 'qualified'
                and release.get('manual_candidate_postprocessing') is False
                and release.get('source_run') == self.run.name, 'Source run/release is not qualified')
        for name, digest in release['files'].items():
            self.file(self.path(name, base=release_dir), digest)
        require({'candidate.py', 'candidate.json', 'design.md', 'qualification.json', 'README.md'} <= set(release['files']),
                'Incomplete release artifact inventory')
        round_number = release['rounds']
        require(type(round_number) is int and round_number > 0, 'Invalid release round')
        tag = f'round-{round_number:03d}'
        configuration = read_json(self.run / 'configuration.json')
        self.file(self.run / 'configuration.json')
        require(configuration['mode'] == 'autonomous' and configuration['config']['candidate_io_contract'] == 'npz_v1'
                and configuration['config']['execution_backend'] == 'container'
                and not configuration['config'].get('allow_local_execution'), 'Not a Docker autonomous NPZ run')
        policy = validate_policy(configuration['policy'])
        require(policy == validate_policy(configuration['config'].get('qualification')), 'Frozen policy/configuration differ')
        require(configuration['code_digest'] == code_digest(), 'Production evaluator differs from run snapshot; do not audit with changed code')
        snapshot = self.stage('snapshot', configuration)
        snapshot_meta = read_json(self.path(snapshot['manifest'], inside_run=True))
        require(snapshot_meta['code_digest'] == configuration['code_digest'], 'Snapshot code identity differs')
        freeze_result = self.stage(tag + '-freeze')
        freeze_path = self.path(freeze_result['freeze'], inside_run=True)
        freeze = read_json(freeze_path)
        require(freeze['policy'] == policy and freeze['code_digest'] == configuration['code_digest'], 'Qualification freeze differs')
        require(freeze['seeds'] == [100003 + round_number * 10000 + 37 * i for i in range(10)],
                'Validation seeds differ from the frozen autonomous schedule')
        self.stage(tag + '-freeze', freeze)
        baseline = self.stage('baseline-source')
        require(baseline == freeze['baseline'] and baseline['id'] == STRONG
                and baseline['code_sha256'] == configuration['config']['baseline']['code_sha256'], 'Predeclared strong baseline differs')
        candidate = freeze['candidate']
        require(candidate['id'] == f'api-r{round_number:03d}' and candidate['origin'] == 'runtime_api_generated'
                and candidate['io_contract'] == 'npz_v1' and candidate['code_sha256'] != baseline['code_sha256'],
                'Candidate is not a distinct model-generated revision')
        worker = self.stage(tag + '-develop')
        workspace = self.path(worker['workspace'], inside_run=True)
        require(workspace == self.path(release['source_workspace']) and self.path(candidate['code_artifact']) == workspace / 'candidate.py',
                'Worker and freeze source identity differ')
        require(any(r.get('role') == 'developer' and r.get('backend') in {'native', 'json_action'}
                    for r in worker.get('audit', {}).get('effective_model_bindings', [])), 'Missing live developer binding audit')
        for name in ('candidate.py', 'design.md'):
            records = [r for r in worker['artifacts'] if self.path(r['path']) == workspace / name]
            require(len(records) == 1, 'Worker original artifact is not uniquely recorded')
            original_hash = self.file(workspace / name, records[0]['sha256'])
            self.file(release_dir / name, original_hash)
        digest = self.file(workspace / 'candidate.py')
        require(digest == candidate['code_sha256'] == freeze['model_generated_sha256'] == release['candidate_sha256'],
                'Worker/freeze/release code hashes differ')
        released_candidate = read_json(release_dir / 'candidate.json')
        require(released_candidate == dict(candidate, code_artifact=str(release_dir / 'candidate.py')), 'Released candidate descriptor differs')
        review = self.stage(tag + '-review')
        review_doc = read_json(self.path(review['workspace'], inside_run=True) / 'review.json')
        require(review_doc.get('blockers') == [] and isinstance(review_doc.get('recommendations'), list), 'Code review has unresolved blockers')
        frozen = self.stage('real-protocol')
        verify_frozen(frozen)
        require(stable_hash(frozen) == freeze['real_protocol_sha256'], 'Real benchmark protocol differs from candidate freeze')
        require(self.stages['baseline-source']['started'] < self.stages[tag + '-develop']['started']
                < self.stages[tag + '-freeze']['started'], 'Baseline/model/freeze temporal order differs')
        for prior in range(1, round_number):
            previous = self.run / 'stages' / f'round-{prior:03d}-freeze' / 'complete.json'
            if previous.is_file():
                saved = read_json(read_json(previous)['result']['freeze'])
                require(not set(saved['seeds']) & set(freeze['seeds']), 'Qualification reuses consumed validation seeds')
        self.checks['identity'] = {'status': 'passed', 'candidate_sha256': digest, 'baseline_sha256': baseline['code_sha256'],
                                   'round': round_number, 'code_digest': configuration['code_digest'], 'manual_candidate_postprocessing': False}
        self.provenance(release, status, baseline, candidate)
        simulation_gate = self.simulation(tag, freeze, configuration, frozen)
        require(self.stages[tag + '-freeze']['started'] < self.stages[tag + '-validation']['started'], 'Validation began before freeze')
        semantics = self.semantics(tag, candidate, frozen['protocol']['image'])
        real_gate = self.real(tag, candidate, baseline, frozen, configuration)
        qualification = read_json(release_dir / 'qualification.json')
        require(qualification['candidate_sha256'] == digest and qualification['policy'] == policy
                and qualification['manual_candidate_postprocessing'] is False, 'Qualification identity differs')
        equivalent(qualification['simulation'], simulation_gate, 'published simulation gate')
        equivalent(qualification['semantics'], semantics, 'published semantics')
        equivalent(qualification['real'], real_gate, 'published real gate', atol=1e-9)
        self.release_verification(tag, freeze, configuration, release, frozen['protocol']['image'])
        # No verifier operation changes source evidence; recheck all receipt
        # endpoints and the source/code freeze after the potentially long reads.
        verify_frozen(frozen)
        for path, evidence_digest in self.files.items():
            require(sha256(path) == evidence_digest, 'Run evidence changed during the audit: ' + path)
        return {'status': 'verified', 'qualified': True, 'checks': self.checks,
                'candidate_sha256': digest, 'simulation_worlds': 70, 'simulation_rows': 210,
                'scope': 'Independent reread/recomputation of this release, using its unchanged frozen evaluators; not independent patient validation',
                'limitations': ['One simulation family and one repeatedly selected public patient',
                    'Local receipts are provenance consistency evidence, not external cryptographic attestation',
                    'No new candidate inference or model requests; no historical WGD or absolute copy-number validation']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Existing autonomous source run directory')
    parser.add_argument('--output', type=Path, required=True, help='New audit directory outside the source run')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    root, run, output = args.root.resolve(), args.run.resolve(), args.output.resolve()
    if output == run or output.is_relative_to(run) or output.is_relative_to(root / 'src'):
        parser.error('Audit output must not be inside the source run or production src')
    output.mkdir(parents=True, exist_ok=False)
    audit = Audit(root, run, output)
    try:
        result = audit.execute()
    except Exception as exc:
        result = {'status': 'failed', 'qualified': False, 'error_type': type(exc).__name__, 'reason': str(exc),
                  'checks_completed': audit.checks, 'scope': 'No qualification can be inferred from an incomplete or failed audit'}
    result.update(source_run=str(run), script_sha256=sha256(Path(__file__)), model_calls=0, candidate_executions=0,
                  source_files_modified=False, verified_source_files=len(audit.files), verified_stages=audit.stages)
    write_json(output / 'source_hashes.json', audit.files)
    write_json(output / 'result.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result['status'] == 'verified' else 1


if __name__ == '__main__':
    raise SystemExit(main())
