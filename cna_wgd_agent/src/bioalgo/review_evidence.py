"""Bind strict review claims to source and finite, current-session probes.

This module does not execute source or judge biological merit. In particular,
an executed model-authored probe proves neither its relevance nor a universal
claim. The controller separates unresolved opinions from actionable review
items so that a resource guess cannot silently become an implementation order.
Legacy callers opt out by not calling this validator.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import re
from .engineering_limits import ceiling, unrestricted


REVIEW_EVIDENCE_INSTRUCTIONS = (
    'Submit only blockers, recommendations, and optional unverified_opinions lists. '
    'Each item has id, kind, claim, source:{name,sha256,start,end}, reason, limits. '
    'id must match [A-Za-z][A-Za-z0-9_-]{0,47}; all IDs must differ. '
    'source.name is an initial Python file without a leading slash; copy its exact SHA '
    'from the controller source bindings. start/end are inclusive 1-based integer line '
    'numbers spanning at most 120 existing lines. claim/reason/limits must be nonempty '
    'strings (at most 2400/2400/1200 UTF-8 bytes). Each list allows at most 24 items. '
    'Do not add severity, evidence, verdict, or other undeclared item fields. '
    'Use kind=source_violation only for an explicit source/contract defect or materially '
    'different unresolved implementations; cite exact bound source lines and explain the defect. '
    'For a branch-dependent claim, establish that its input preconditions are reachable under the supplied '
    'controller input-domain policy; unestablished or rejected input combinations remain hypotheses. '
    'A source citation is an opinion, not proof. For a behavioral_counterexample used as a '
    'blocker or concrete correction, first use probe_source on the bound source, invoking an '
    'actual module function (directly or via a single-assignment alias) with a small synthetic example. Add '
    'probe:{number,evidence_sha256,scalars:{returned_field:exact_value}} from that completed '
    'current-session result. This establishes only the finite observation; state its limits. '
    'Unexecuted scale/branch/normalization claims are hypotheses, not technical corrections. '
    'Use kind=resource_risk or hypothesis for uncertain RSS/peak overlap, performance, or '
    'causal predictions; these are separated into unverified_opinions and cannot veto or '
    'become implementation instructions. Historical RSS plus an array-size estimate does '
    'not prove OOM. Do not add free-form verdict/action fields or claim that a probe proves '
    'universal invariance, actual large-input memory, or benchmark success.'
)


def review_evidence_instructions():
    """Describe the active engineering mode without changing evidence requirements."""
    if not unrestricted():
        return REVIEW_EVIDENCE_INSTRUCTIONS
    return REVIEW_EVIDENCE_INSTRUCTIONS.replace(
        'numbers spanning at most 120 existing lines.',
        'numbers selecting existing lines. Cite a focused supporting span.').replace(
        'strings (at most 2400/2400/1200 UTF-8 bytes). Each list allows at most 24 items.',
        'strings. There is no local narrative-length or finding-count quota.')

LIMITATIONS = (
    'Source-cited items remain model opinions. Probe receipts establish source identity, '
    'execution and exact finite scalar observations only. A syntactic module call does '
    'not prove that a returned scalar depends on it, that a claimed cause is correct, '
    'or that an example generalizes. Unverified opinions are not required corrections '
    'and cannot establish scientific gates or resource failure.'
)
_KINDS = {'source_violation', 'behavioral_counterexample', 'resource_risk', 'hypothesis'}
_OPINIONS = {'resource_risk', 'hypothesis'}
_FIELDS = {'id', 'kind', 'claim', 'source', 'reason', 'limits'}
_SHA = re.compile(r'[0-9a-f]{64}')


class ReviewEvidenceError(ValueError):
    """Bounded correction message with no unapproved file contents."""

    def __init__(self, message, errors=None, expected_sources=None):
        super().__init__(message)
        self.errors = errors or []
        self.expected_sources = expected_sources or []


def _fail(message):
    raise ReviewEvidenceError(message)


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _text(value, label, limit):
    if not isinstance(value, str) or not value.strip() or len(value.encode('utf-8')) > ceiling(limit):
        _fail(f'{label} must be nonempty text of at most {limit} bytes')
    return value


def _digest(value, label):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        _fail(f'{label} must be a SHA256')
    return value


def _same(a, b):
    """Do not accept bool/int or int/float substitutions in cited evidence."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _read(path, root, limit):
    """Only controller-derived paths under this worker's evidence directory."""
    path, root = Path(path), Path(root)
    try:
        path.relative_to(root)
    except ValueError:
        _fail('Probe artifact is outside this session')
    if root.is_symlink() or root.parent.is_symlink():
        _fail('Probe evidence root cannot be a symbolic link')
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            _fail('Probe artifacts cannot be symbolic links')
    try:
        if not path.is_file() or not 0 < path.stat().st_size <= ceiling(limit):
            _fail('Probe artifact missing or outside size limit')
        with path.open('rb') as stream:
            raw = stream.read() if unrestricted() else stream.read(limit + 1)
    except OSError:
        _fail('Probe artifact is unavailable')
    if len(raw) > ceiling(limit):
        _fail('Probe artifact exceeds size limit')
    return raw


def _json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                _fail('Probe JSON has duplicate keys')
            result[key] = value
        return result

    def invalid(_):
        _fail('Probe JSON has nonfinite values')

    try:
        value = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        _fail('Probe artifact is not valid bounded JSON')
    if not isinstance(value, dict):
        _fail('Probe artifact must be an object')
    return value


def _source(reference, source_files):
    if not isinstance(reference, dict) or set(reference) != {'name', 'sha256', 'start', 'end'}:
        _fail('source requires name, sha256, start, end')
    name = reference['name']
    if not isinstance(name, str) or name not in source_files or not name.endswith('.py'):
        _fail('source must name an approved initial Python file')
    source = source_files[name]
    if not isinstance(source, str) or not 0 < len(source.encode('utf-8')) <= ceiling(256_000):
        _fail('Approved source must contain 1..256000 UTF-8 bytes')
    digest = _hash(source.encode('utf-8'))
    # Identity and span syntax are independent once the approved bounded source
    # resolves. Report both in one correction; never repair either model field.
    errors, expected = [], []
    try:
        received = _digest(reference['sha256'], 'source.sha256')
    except ReviewEvidenceError as exc:
        errors.append(str(exc))
    else:
        if received != digest:
            errors.append('Review source SHA differs from the initial source')
    if errors:
        expected = [{'name': name, 'sha256': digest}]
    start, end = reference['start'], reference['end']
    lines = source.splitlines(keepends=True)
    if (type(start) is not int or type(end) is not int or
            not 1 <= start <= end <= len(lines) or end - start >= ceiling(120)):
        errors.append(f'Source span must select 1..120 existing lines; this file has {len(lines)} lines. '
                      'Choose a focused supporting span, not the whole function.')
    if errors:
        raise ReviewEvidenceError('; '.join(errors), expected_sources=expected)
    return source, {'source_name': name, 'source_sha256': digest,
                    'line_start': start, 'line_end': end,
                    'source_span_sha256': _hash(''.join(lines[start - 1:end]).encode('utf-8'))}


def _probe(reference, source_ref, source, audit, worker_directory, image):
    if not isinstance(reference, dict) or set(reference) != {'number', 'evidence_sha256', 'scalars'}:
        _fail('probe requires number, evidence_sha256, scalars')
    number = reference['number']
    if type(number) is not int or not 1 <= number <= ceiling(2):
        _fail('Probe number must be 1 or 2')
    evidence_sha = _digest(reference['evidence_sha256'], 'probe.evidence_sha256')
    records = [record for entry in audit if isinstance(entry, dict)
               for record in entry.get('source_probes', [])
               if isinstance(record, dict) and type(record.get('probe_number')) is int
               and record['probe_number'] == number]
    if len(records) != 1:
        _fail('Probe must identify one current-session controller record')
    record = records[0]
    directory = Path(worker_directory).resolve()
    root = directory.parent / 'source-probe-evidence' / directory.name
    output = root / f'probe-{number:03d}'
    receipt = output / 'evidence.json'
    if record.get('evidence_path') != str(receipt):
        _fail('Probe receipt belongs to a different session or path')
    raw = _read(receipt, root, 32_000)
    if record.get('evidence_sha256') != evidence_sha or _hash(raw) != evidence_sha:
        _fail('Probe receipt SHA mismatch')
    evidence = _json(raw)
    # The registry is populated by the controller, outside the model filesystem.
    if any(not _same(value, record.get(key)) for key, value in evidence.items()):
        _fail('Probe receipt differs from the controller record')
    if (record.get('accepted') is not True or evidence.get('status') != 'completed'
            or evidence.get('job_status') != 'completed' or type(evidence.get('exit_code')) is not int
            or evidence['exit_code'] != 0):
        _fail('A behavioral correction requires a completed successful probe')
    if (record.get('source_name') != source_ref['name'] or
            evidence.get('source_sha256') != source_ref['sha256']):
        _fail('Probe source differs from the cited initial source')
    if (not isinstance(image, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', image)
            or evidence.get('image') != image):
        _fail('Probe image differs from the pinned controller image')
    source_raw = _read(output / 'input/source.py', root, 256_000)
    probe_raw = _read(output / 'input/model_probe.py', root, 12_000)
    if source_raw != source.encode('utf-8') or _hash(probe_raw) != evidence.get('probe_sha256'):
        _fail('Probe source or probe code changed')
    result_raw = _read(output / 'jobs/probe/output/probe_result.json', root, 4096)
    if _hash(result_raw) != evidence.get('result_sha256'):
        _fail('Probe scalar result SHA mismatch')
    result = _json(result_raw)
    fields = evidence.get('expected_fields')
    if (not isinstance(fields, list) or not 1 <= len(fields) <= ceiling(24)
            or any(not isinstance(k, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,47}', k) for k in fields)
            or len(set(fields)) != len(fields) or set(result) != set(fields)
            or not _same(result, evidence.get('scalars'))):
        _fail('Probe result fields differ from the controller receipt')
    for value in result.values():
        if type(value) is not bool and (type(value) not in (int, float)
                or not math.isfinite(value) or abs(value) > 1e100):
            _fail('Probe results must be finite numerical or boolean scalars')
    claims = reference['scalars']
    if (not isinstance(claims, dict) or not claims or not set(claims) <= set(result)
            or any(not _same(value, result[key]) for key, value in claims.items())):
        _fail('Cited scalar value or type differs from the executed probe')
    # This is deliberately only a necessary syntax guard. Dead-code calls or
    # unrelated calls can still exist; no dataflow/causal proof is claimed.
    try:
        tree, source_tree = ast.parse(probe_raw), ast.parse(source)
        definitions = {node.name for node in source_tree.body
                       if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        stores = [node.id for node in ast.walk(tree)
                  if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)]
        aliases = {node.targets[0].id: (node.value.attr, node.lineno) for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name) and stores.count(node.targets[0].id) == 1
                   and isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name)
                   and node.value.value.id == 'module' and node.value.attr in definitions}
        calls = sorted({node.func.attr for node in ast.walk(tree)
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == 'module'
                        and node.func.attr in definitions}
                       | {aliases[node.func.id][0] for node in ast.walk(tree)
                          if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                          and node.func.id in aliases and node.lineno > aliases[node.func.id][1]})
    except (SyntaxError, UnicodeError):
        _fail('Probe source or code no longer parses')
    if not calls:
        _fail('Behavioral evidence needs a direct bound module function call or single-assignment alias; pure formula probes remain hypotheses')
    job = _json(_read(output / 'jobs/probe/job.json', root, 128_000))
    fingerprint = evidence.get('job_fingerprint')
    spec = job.get('spec')
    environment = spec.get('environment') if isinstance(spec, dict) else None
    if (not isinstance(spec, dict) or not isinstance(environment, dict) or job.get('status') != 'completed'
            or type(job.get('exit_code')) is not int or job['exit_code'] != 0
            or job.get('fingerprint') != fingerprint
            or _hash(json.dumps(spec, sort_keys=True).encode()) != fingerprint
            or environment.get('image') != image or environment.get('kind') != 'docker'):
        _fail('Probe execution record differs from its completed receipt')
    return {'basis': 'executed_finite_probe_not_causal_proof', 'probe_number': number,
            'evidence_sha256': evidence_sha, 'result_sha256': evidence['result_sha256'],
            'probe_sha256': evidence['probe_sha256'], 'job_fingerprint': fingerprint,
            'image': image, 'observed_scalars': dict(claims),
            'syntactic_module_calls': calls}


def validate_review_evidence(document, *, source_files, audit, worker_directory, image=None):
    """Return a controller-rendered strict review; never execute code.

    ``source_files`` is the immutable initial-file mapping, ``audit`` is this
    live worker's controller-owned audit, and ``worker_directory``/``image``
    are controller arguments, never model choices. Returned documents can be
    revalidated with the same arguments; controller annotations must match.
    Raising ReviewEvidenceError leaves the draft correctable in-session.
    """
    if (not isinstance(document, dict) or not {'blockers', 'recommendations'} <= set(document)
            or set(document) - {'blockers', 'recommendations', 'unverified_opinions', 'controller_evidence'}):
        _fail('Review requires only blockers, recommendations, optional unverified_opinions')
    if not isinstance(source_files, dict) or not isinstance(audit, list):
        _fail('Controller source mapping and current-session audit are required')
    rendered = {'blockers': [], 'recommendations': [], 'unverified_opinions': []}
    seen, annotations, errors = set(), {}, []
    expected_sources = {}
    for section in rendered:
        items = document.get(section, [])
        if not isinstance(items, list) or len(items) > ceiling(24):
            errors.append({'path': '/' + section, 'reason': 'Each review list must contain at most 24 items'})
            continue
        for index, item in enumerate(items):
            try:
                if not isinstance(item, dict) or not _FIELDS <= set(item) or set(item) - _FIELDS - {'probe'}:
                    missing = sorted(_FIELDS - set(item)) if isinstance(item, dict) else sorted(_FIELDS)
                    extra = [str(key)[:80] for key in list(item)[:16] if key not in _FIELDS | {'probe'}] if isinstance(item, dict) else []
                    _fail('Each item requires id, kind, claim, source, reason, limits, and optional probe; '
                          f'missing={missing}, unexpected={extra}')
                identifier = item['id']
                if not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,47}', identifier):
                    _fail('Review item id must be a short unique identifier')
                if identifier in seen:
                    _fail('Review item IDs must be unique')
                seen.add(identifier)
                kind = item['kind']
                if not isinstance(kind, str) or kind not in _KINDS:
                    _fail('Unknown review claim kind')
                _text(item['claim'], 'claim', 2400)
                _text(item['reason'], 'reason', 2400)
                _text(item['limits'], 'limits', 1200)
                source, binding = _source(item['source'], source_files)
                if kind == 'behavioral_counterexample':
                    if section == 'unverified_opinions':
                        _fail('Use hypothesis for unverified behavioral opinions')
                    binding.update(_probe(item.get('probe'), item['source'], source, audit, worker_directory, image))
                elif 'probe' in item:
                    _fail('Only behavioral_counterexample items can cite a probe')
                elif kind in _OPINIONS:
                    binding['basis'] = 'unverified_opinion_not_required_correction'
                else:
                    if section == 'unverified_opinions':
                        _fail('Use hypothesis for an unresolved source interpretation')
                    binding['basis'] = 'source_cited_model_opinion_not_proof'
                destination = 'unverified_opinions' if kind in _OPINIONS else section
                # JSON copy avoids an alias from the caller mutating a validated item.
                rendered[destination].append(json.loads(json.dumps(item, allow_nan=False)))
                annotations[identifier] = binding
            except ReviewEvidenceError as exc:
                errors.append({'path': f'/{section}/{index}', 'reason': str(exc)})
                for binding in exc.expected_sources:
                    expected_sources[binding['name']] = binding['sha256']
    if errors:
        # No partial acceptance, dropped finding, repaired citation or model decision.
        # All independent items are checked before returning a bounded correction.
        message = '; '.join(e['path'] + ': ' + e['reason'] for e in errors)
        if expected_sources:
            # Deduplicate across findings and put the actionable identity before
            # the per-item list so the existing correction prompt preserves it.
            bindings = [{'name': name, 'sha256': digest}
                        for name, digest in sorted(expected_sources.items())]
            message = ('Expected initial source bindings (validation data): '
                       + json.dumps(bindings, ensure_ascii=True, separators=(',', ':'))
                       + '. ' + message)
        raise ReviewEvidenceError(message, errors)
    rendered['controller_evidence'] = {'schema_version': 1, 'items': annotations, 'limitations': LIMITATIONS}
    if ('controller_evidence' in document
            and not _same(document['controller_evidence'], rendered['controller_evidence'])):
        _fail('Controller review evidence annotations changed')
    return rendered
