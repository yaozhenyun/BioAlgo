"""Immutable multi-patient bulk concordance, retaining all section-level evidence.

Patients are separate gates. Sections are repeated samples, not independent
patients. No RNA-derived tumor selection or per-spot DNA labels are introduced.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd

from .copykat_native import freeze_native
from .copykat_protocol import native_metrics
from .copykat_real import checked_domain, freeze_real_domain, score_real
from .real_benchmark import checked_facets_truth
from .util import sha256, write_json, redact

KIND = 'frozen_copykat_real_suite_v1'
AGGREGATION = 'equal_section_mean_on_frozen_common_bins_v1'
METRICS = ('PCC', 'Gain_AUC', 'Loss_AUC', 'Macro_AUC')
BIN_KEYS = ('BinID', 'Chromosome', 'Start', 'End', 'GT_Event', 'GT_Score')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _path(root, value):
    root = Path(root).resolve()
    result = (root / value).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Real suite artifact escapes project: ' + str(value))
    return result


def _relative(root, path):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def _frame(path):
    frame = pd.read_csv(path, sep='\t', dtype={'Chromosome': str, 'BinID': str}, float_precision='round_trip')
    if frame.empty or not frame.BinID.is_unique:
        raise ValueError('Real suite requires nonempty unique genomic bins')
    return frame


def aggregate_sections(frames, *, candidate=False):
    """Equal weight per section on their pre-existing bin intersection.

    The intersection and order depend only on frozen baseline domains. At score
    time the caller first proves each candidate has exactly those section bins.
    """
    frames = list(frames)
    if not frames:
        raise ValueError('Patient has no sections')
    common = set.intersection(*(set(frame.BinID) for frame in frames))
    if not common:
        raise ValueError('Patient sections have no common frozen bins')
    order = frames[0].loc[frames[0].BinID.isin(common), 'BinID'].tolist()
    aligned = [frame.set_index('BinID').loc[order].reset_index() for frame in frames]
    result = aligned[0][list(BIN_KEYS)].copy()
    for frame in aligned[1:]:
        for key in BIN_KEYS:
            if not np.array_equal(frame[key].to_numpy(), result[key].to_numpy()):
                raise ValueError('Patient sections disagree on matched DNA bin: ' + key)
    for column in ['CopyKAT_CN_Score'] + (['Candidate_CN_Score'] if candidate else []):
        values = np.stack([frame[column].to_numpy(float) for frame in aligned])
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite patient aggregate input')
        result[column] = values.mean(axis=0)
    return result


def _metrics(frame, method):
    return native_metrics(frame.GT_Score.to_numpy(), frame.GT_Event.to_numpy(), frame[method + '_CN_Score'].to_numpy())


def _check_metrics(expected, observed):
    for key in METRICS:
        a, b = expected[key], observed[key]
        if (a is None) != (b is None) or (a is not None and not np.isclose(a, b, rtol=0, atol=1e-12)):
            raise ValueError('Frozen patient CopyKAT metric changed: ' + key)


def _validate_spec(spec):
    if spec.get('kind') != KIND or spec.get('aggregation') != AGGREGATION:
        raise ValueError('Unknown real suite schema or aggregation')
    sections, patients = spec.get('sections', []), spec.get('patients', [])
    if not sections or not patients or len({s['id'] for s in sections}) != len(sections):
        raise ValueError('Empty or duplicate real suite sections')
    if len({p['id'] for p in patients}) != len(patients):
        raise ValueError('Duplicate real suite patients')
    if set(spec.get('required_patients', [])) != {p['id'] for p in patients}:
        raise ValueError('Real suite omits a required patient')
    if {s['patient_id'] for s in sections} != {p['id'] for p in patients}:
        raise ValueError('Real suite patient/section membership differs')
    if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', item['id']) for item in [*sections, *patients]):
        raise ValueError('Unsafe real suite patient/section identifier')
    for patient in patients:
        expected = [s['id'] for s in sections if s['patient_id'] == patient['id']]
        if patient['sections'] != expected:
            raise ValueError('Patient section order or membership differs')


def real_suite_readiness(root, suite_path):
    """Read-only integrity preflight; missing baselines never acquire fake scores."""
    root, suite_path = Path(root).resolve(), _path(root, suite_path)
    status = {'status': 'blocked', 'ready': False, 'patients': {}, 'sections': {}, 'blockers': []}
    try:
        spec = _read(suite_path)
        _validate_spec(spec)
        if sha256(_path(root, spec['protocol'])) != spec['protocol_sha256']:
            raise ValueError('Real suite input protocol changed')
    except (OSError, ValueError, KeyError) as exc:
        status['blockers'].append(str(exc))
        return status
    domain_meta = {}
    for section in spec['sections']:
        sid = section['id']
        try:
            observation, domain = _path(root, section['observation']), _path(root, section['domain'])
            if sha256(observation) != section['observation_sha256'] or sha256(domain) != section['domain_sha256']:
                raise ValueError('Frozen observation/domain manifest changed')
            _, meta = checked_domain(domain)
            if Path(meta['observation']).resolve() != observation:
                raise ValueError('Domain observation does not match declared section')
            tm, _ = checked_facets_truth(meta['truth_manifest'], require_minor=False)
            om = _read(observation)
            if tm['patient_id'] != section['patient_id'] or tm['dataset_id'] != om['id']:
                raise ValueError('Patient/section matched DNA provenance differs')
            if tm.get('observation_manifest_sha256', sha256(observation)) != sha256(observation):
                raise ValueError('DNA provenance binds another observation')
            domain_meta[sid] = meta
            domain_meta[sid]['scientific_status'] = tm.get('scientific_status', '')
            status['sections'][sid] = {'status': 'ready', 'domain': section['domain'], 'CopyKAT': meta['CopyKAT']}
        except (OSError, ValueError, KeyError) as exc:
            message = sid + ': ' + str(exc)
            status['sections'][sid] = {'status': 'blocked', 'reason': message}
            status['blockers'].append(message)
    for patient in spec['patients']:
        pid = patient['id']
        try:
            manifest = _path(root, patient['frozen_manifest'])
            if sha256(manifest) != patient['frozen_manifest_sha256']:
                raise ValueError('Frozen patient manifest changed')
            pm = _read(manifest)
            if pm['patient_id'] != pid or pm['sections'] != patient['sections'] or pm['aggregation'] != AGGREGATION:
                raise ValueError('Frozen patient identity or aggregation differs')
            for key in ('scientific_status', 'formal_ground_truth_accepted', 'scope'):
                if pm[key] != patient[key]:
                    raise ValueError('Frozen patient scientific scope changed')
            for name, digest in pm['files'].items():
                file = (manifest.parent / name).resolve()
                if not file.is_relative_to(manifest.parent) or sha256(file) != digest:
                    raise ValueError('Frozen patient artifact changed')
            for sid in patient['sections']:
                section = next(s for s in spec['sections'] if s['id'] == sid)
                if sid not in domain_meta or pm['domain_sha256'][sid] != section['domain_sha256']:
                    raise ValueError('Patient aggregate is missing a verified section')
                if 'provisional' in domain_meta[sid]['scientific_status'] and patient['formal_ground_truth_accepted']:
                    raise ValueError('Provisional DNA cannot become accepted ground truth')
            frames = [_frame(_path(root, next(s['domain'] for s in spec['sections'] if s['id'] == sid)).parent / 'baseline_bins.tsv') for sid in patient['sections']]
            actual = aggregate_sections(frames)
            frozen = _frame(manifest.parent / 'baseline_bins.tsv')
            for key in (*BIN_KEYS, 'CopyKAT_CN_Score'):
                if not np.array_equal(actual[key].to_numpy(), frozen[key].to_numpy()):
                    raise ValueError('Patient aggregate changed: ' + key)
            _check_metrics(pm['CopyKAT'], _metrics(actual, 'CopyKAT'))
            status['patients'][pid] = {'status': 'ready', 'CopyKAT': pm['CopyKAT'], 'bins': len(frozen),
                'scientific_status': patient['scientific_status'], 'scope': patient['scope']}
        except (OSError, ValueError, KeyError) as exc:
            message = pid + ': ' + str(exc)
            status['patients'][pid] = {'status': 'blocked', 'reason': message}
            status['blockers'].append(message)
    status['ready'] = not status['blockers']
    status['status'] = 'ready' if status['ready'] else 'blocked'
    status['suite_sha256'] = sha256(suite_path)
    return status


def load_real_suite(root, suite_path, *, require_ready=True):
    root = Path(root).resolve()
    path = _path(root, suite_path)
    spec = _read(path)
    _validate_spec(spec)
    if require_ready:
        readiness = real_suite_readiness(root, path)
        if not readiness['ready']:
            raise ValueError('Real suite not ready: ' + '; '.join(readiness['blockers']))
    result = dict(spec)
    result['manifest'] = str(path)
    result['protocol'] = str(_path(root, spec['protocol']))
    result['sections'] = [{**section, **{key: str(_path(root, section[key])) for key in ('observation', 'domain')}} for section in spec['sections']]
    result['patients'] = [{**patient, 'frozen_manifest': str(_path(root, patient['frozen_manifest']))} for patient in spec['patients']]
    return result


def _score_patient(patient, sections, target):
    """Aggregate complete section evidence on the immutable patient domain."""
    pm = _read(patient['frozen_manifest'])
    aligned = aggregate_sections([_frame(item['aligned_cn_tsv']) for item in sections], candidate=True)
    frozen = _frame(Path(patient['frozen_manifest']).parent / 'baseline_bins.tsv')
    for key in (*BIN_KEYS, 'CopyKAT_CN_Score'):
        if not np.array_equal(aligned[key].to_numpy(), frozen[key].to_numpy()):
            raise ValueError('Candidate comparison changes frozen patient bins: ' + key)
    copykat = _metrics(aligned, 'CopyKAT')
    _check_metrics(pm['CopyKAT'], copykat)
    target.mkdir(parents=True)
    aligned.to_csv(target / 'aligned_cn.tsv', sep='\t', index=False)
    item = {'status': 'completed', 'candidate': _metrics(aligned, 'Candidate'), 'CopyKAT': copykat,
        'fixed_domain_verified': True, 'domain_coverage': 1.,
        'full_coverage': float(min(s['full_coverage'] for s in sections)),
        'coverage_policy': 'minimum section full coverage; fixed-domain coverage is mandatory for every section',
        'bins': len(aligned), 'sections': patient['sections'], 'n_independent_patients': 1,
        'aggregation': AGGREGATION, 'scientific_status': patient['scientific_status'],
        'formal_ground_truth_accepted': patient['formal_ground_truth_accepted'], 'scope': patient['scope'],
        'aligned_cn_tsv': str(target / 'aligned_cn.tsv'), 'frozen_manifest_sha256': sha256(patient['frozen_manifest'])}
    write_json(target / 'result.json', item)
    return item


def score_real_suite(root, suite_path, predictions, output):
    """Score every declared section, then one bulk profile per patient.

    ``predictions`` maps section IDs (not sample IDs) to prediction manifests.
    Dropped sections, genes or retained spots are errors, never implicit skips.
    """
    spec = load_real_suite(root, suite_path)
    if set(predictions) != {s['id'] for s in spec['sections']}:
        raise ValueError('Real suite predictions must cover every section exactly once')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {'status': 'completed', 'suite_sha256': sha256(spec['manifest']), 'aggregation': AGGREGATION,
              'sections': {}, 'patients': {}, 'scope': spec['scope'], 'fixed_domain_verified': True}
    for section in spec['sections']:
        sid = section['id']
        target = output / 'sections' / sid
        section_result = score_real(root, section['domain'], predictions[sid], target)
        result['sections'][sid] = {**section_result, 'patient_id': section['patient_id'],
            'observation': section['observation'], 'domain': section['domain'],
            'prediction': str(Path(predictions[sid]).resolve()), 'aligned_cn_tsv': str(target / 'aligned_cn.tsv')}
    for patient in spec['patients']:
        pid = patient['id']
        sections = [result['sections'][sid] for sid in patient['sections']]
        result['patients'][pid] = _score_patient(patient, sections, output / 'patients' / pid)
    write_json(output / 'result.json', result)
    return result


def score_partial_real_suite(root, suite_path, predictions, output):
    """Retain valid sections from an incomplete round without weakening gates.

    Only completed applications should appear in ``predictions``. Absent and
    rejected sections receive failure records, never scores. A patient's bulk
    score requires every frozen section; other complete patients remain usable.
    The strict ``score_real_suite`` API continues to require the full inventory.
    """
    spec = load_real_suite(root, suite_path)
    expected = {s['id'] for s in spec['sections']}
    if set(predictions) - expected:
        raise ValueError('Partial real suite contains foreign sections')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {'status': 'partial', 'suite_sha256': sha256(spec['manifest']), 'aggregation': AGGREGATION,
              'sections': {}, 'patients': {}, 'scope': spec['scope'], 'fixed_domain_verified': False}
    for section in spec['sections']:
        sid, target = section['id'], output / 'sections' / section['id']
        identity = {key: section[key] for key in ('patient_id', 'observation', 'domain')}
        if sid not in predictions:
            item = {'status': 'failed', 'reason': 'No completed section prediction supplied', **identity}
        else:
            prediction = str(Path(predictions[sid]).resolve())
            try:
                measured = score_real(root, section['domain'], prediction, target)
                if measured.get('status') != 'completed':
                    raise ValueError('Section scoring did not complete')
                item = {**measured, **identity, 'prediction': prediction,
                        'aligned_cn_tsv': str(target / 'aligned_cn.tsv')}
            except (OSError, ValueError, KeyError) as exc:
                item = {'status': 'rejected_output', 'reason': redact(exc), **identity, 'prediction': prediction}
        result['sections'][sid] = item
        # Keep any files already produced by a rejected scoring attempt.
        write_json(target / 'result.json', item)
    for patient in spec['patients']:
        pid, target = patient['id'], output / 'patients' / patient['id']
        failed = [sid for sid in patient['sections'] if result['sections'][sid]['status'] != 'completed']
        identity = {key: patient[key] for key in ('sections', 'scope', 'scientific_status', 'formal_ground_truth_accepted')}
        if failed:
            item = {'status': 'failed', 'reason': 'Incomplete patient section evidence', 'failed_sections': failed, **identity}
        else:
            try:
                item = _score_patient(patient, [result['sections'][sid] for sid in patient['sections']], target)
            except (OSError, ValueError, KeyError) as exc:
                item = {'status': 'failed', 'reason': redact(exc), **identity}
        result['patients'][pid] = item
        write_json(target / 'result.json', item)
    completed = all(item['status'] == 'completed' for item in result['sections'].values()) and all(
        item['status'] == 'completed' for item in result['patients'].values())
    result.update(status='completed' if completed else 'partial', fixed_domain_verified=completed)
    write_json(output / 'result.json', result)
    return result


def freeze_real_suite(root, plan_path, suite_path, assets):
    """Freeze already completed official outputs. Never executes inference.

    All outputs are new; an existing destination is rejected. P6's historical
    source domain is reused byte-for-byte. P2 execution and review receipts are
    checked before importing native values from its three finished containers.
    """
    root = Path(root).resolve()
    plan = _read(_path(root, plan_path))
    suite_path, assets = _path(root, suite_path), _path(root, assets)
    if suite_path.exists() or assets.exists():
        raise FileExistsError('Use a fresh suite manifest and asset directory')
    if plan.get('aggregation') != AGGREGATION:
        raise ValueError('Unapproved patient aggregation')
    assets.mkdir(parents=True)
    suite = {key: plan[key] for key in ('aggregation', 'required_patients', 'scope', 'protocol')}
    suite.update(kind=KIND, sections=[], patients=[], plan_sha256=sha256(_path(root, plan_path)), inference_reruns=0)
    suite['protocol_sha256'] = sha256(_path(root, plan['protocol']))
    for section in plan['sections']:
        sid, observation = section['id'], _path(root, section['observation'])
        if section.get('domain'):
            domain = _path(root, section['domain'])
            checked_domain(domain)
        else:
            run = _path(root, section['source_run'])
            execution_path, verification_path = run.parent / 'execution.json', run.parent / 'review/verification.json'
            execution, verification = _read(execution_path), _read(verification_path)
            if execution['status'] != 'completed' or verification['status'] != 'verified_completed':
                raise ValueError('P2 official CopyKAT run is not verified completed')
            evidence = next(s for s in execution['sections'] if s['section_id'] == sid)
            reviewed = next(s for s in verification['sections'] if s['section_id'] == sid)
            if evidence['status'] != 'completed' or evidence['protocol_sha256'] != sha256(run / 'protocol.json'):
                raise ValueError('CopyKAT execution provenance differs')
            protocol = _read(run / 'protocol.json')
            if protocol['section_id'] != sid or protocol['dna_given_to_inference']:
                raise ValueError('CopyKAT section identity or isolation differs')
            raw = sid + '_copykat_raw_results_gene_by_cell.txt'
            for name in (raw, 'inference_completed.txt', 'called_spots.txt', 'profile_native_all_retained_tissue.tsv'):
                if sha256(run / 'output' / name) != reviewed['output_files'][name]['sha256']:
                    raise ValueError('Reviewed CopyKAT source changed: ' + name)
            target = assets / 'sections' / sid
            # P2 axes already use canonical Ensembl IDs. freeze_native verifies
            # every raw gene and spot against the frozen observation axes.
            baseline = freeze_native(run, observation, target / 'native')
            truth = _path(root, section['truth'])
            tm, _ = checked_facets_truth(truth, require_minor=False)
            if tm['patient_id'] != section['patient_id'] or tm['observation_manifest_sha256'] != sha256(observation):
                raise ValueError('CopyKAT source/DNA pairing differs')
            domain = Path(freeze_real_domain(root, observation, baseline, truth, target / 'domain',
                scope=section['scope'], portable=True))
            evidence_out = target / 'evidence'
            evidence_out.mkdir()
            for label, path in [('protocol.json', run / 'protocol.json'), ('container-terminal.json', run / 'container-terminal.json'),
                                ('execution.json', execution_path), ('verification.json', verification_path)]:
                shutil.copyfile(path, evidence_out / label)
            write_json(evidence_out / 'manifest.json', {'source_run': section['source_run'], 'inference_reruns': 0,
                'files': {p.name: sha256(p) for p in evidence_out.iterdir()}})
        suite['sections'].append({'id': sid, 'dataset_id': _read(observation)['id'], 'patient_id': section['patient_id'],
            'observation': _relative(root, observation), 'observation_sha256': sha256(observation),
            'domain': _relative(root, domain), 'domain_sha256': sha256(domain)})
    for patient in plan['patients']:
        pid = patient['id']
        sections = [s for s in suite['sections'] if s['patient_id'] == pid]
        if not sections:
            raise ValueError('Patient has no prepared sections')
        aggregate = aggregate_sections([_frame(_path(root, s['domain']).parent / 'baseline_bins.tsv') for s in sections])
        target = assets / 'patients' / pid
        target.mkdir(parents=True)
        aggregate.to_csv(target / 'baseline_bins.tsv', sep='\t', index=False)
        manifest = write_json(target / 'manifest.json', {'kind': 'frozen_copykat_patient_domain_v1', 'patient_id': pid,
            'aggregation': AGGREGATION, 'sections': [s['id'] for s in sections], 'CopyKAT': _metrics(aggregate, 'CopyKAT'),
            'bins': len(aggregate), 'domain_sha256': {s['id']: s['domain_sha256'] for s in sections},
            'files': {'baseline_bins.tsv': sha256(target / 'baseline_bins.tsv')},
            'scope': patient['scope'], 'scientific_status': patient['scientific_status'],
            'formal_ground_truth_accepted': patient['formal_ground_truth_accepted']})
        suite['patients'].append({**patient, 'sections': [s['id'] for s in sections],
            'frozen_manifest': _relative(root, manifest), 'frozen_manifest_sha256': sha256(manifest)})
    _validate_spec(suite)
    write_json(suite_path, suite)
    readiness = real_suite_readiness(root, suite_path)
    write_json(assets / 'readiness.json', readiness)
    if not readiness['ready']:
        raise ValueError('Frozen suite failed replay: ' + '; '.join(readiness['blockers']))
    return {'status': 'completed', 'suite': str(suite_path), 'inference_reruns': 0, 'readiness': readiness}
