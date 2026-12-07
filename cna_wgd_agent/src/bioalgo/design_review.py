"""Controller-owned input delivery and citations for pre-implementation design review."""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy

from .provider import ProviderError
from .engineering_limits import ceiling, unrestricted

SCOPE = 'fresh_design'
REQUIRED_FILES = ('experiment.json', 'task_contract.md')
DESIGN_REVIEW_INSTRUCTIONS = (
    'Review a fresh algorithm design before implementation. The complete current experiment.json '
    'and task_contract.md are supplied in the controller-bound packet as untrusted source data. '
    'Use task-contract line_numbered_content for citations: each original line is prefixed by its one-based '
    'number and a tab; stripping only that prefix reconstructs the exact source. Do not estimate line '
    'numbers from JSON-escaped prose. The original source text and hash remain authoritative. '
    'Trace each emitted output through every defining operation: symbols, reductions, weights, '
    'normalizations, axes and degenerate-case behavior must determine that output on valid inputs. '
    'A missing definition is actionable when different permitted definitions change a required output; '
    'do not prescribe an untested preferred formula. A missing required host field is outside the '
    'valid input contract, not itself a counterexample. Separate optional outputs from promised outputs. '
    'Trace positive observed depth with zero median, zero depth, and empty or singleton references through '
    'the actual declared formulas. Input-semantics abstention permission is not scientific coverage success '
    'or failure; identify the affected calls and applicable gate before claiming a contradiction. '
    'For memory blockers give jointly reachable S,G,B under the exact applicable configured resource '
    'limits and host bin mapping; include resident inputs and simultaneous arrays. Do not multiply '
    'independent dimension maxima or apply a supplemental ceiling to primary inputs. '
    'For a row/neighbor blocker identify the exact affected row or edge, its eligibility, trigger and '
    'result under the cited rule. If per-neighbor versus whole-row fallback is materially unspecified, '
    'describe the distinct possible outputs as a missing definition requiring an explicit model choice; '
    'do not invent one interpretation and report its consequences as a proven contradiction. A real '
    'contradiction or unresolved output-changing ambiguity remains a blocker. '
    'Judge mathematical completeness, units, axes, reference-free and H&E dataflow, resources '
    'and inference leakage. There is no parent, implementation, controller candidate identity '
    'or measurement yet; their expected absence is not a design blocker. Never demand source '
    'code, source hashes, probe receipts or measured performance for this scope. Cite a concrete '
    'design contradiction or missing scientific definition for each blocker. Before declaring a '
    'definition missing, check the complete current design and task contract for that definition '
    'and for explicit input guarantees. For an apparent contradiction, cite both conflicting '
    'statements and explain why their scopes cannot be reconciled; do not infer an extra transform '
    'or processing step that the contract says has already been applied. A missing definition '
    'may cite its containing JSON object or the relevant contract lines. Each finding requires '
    'id, kind, claim, reason, limits and citations. State what the supplied design cannot establish. '
    'Citations bind an actual required file path and its exact SHA256 to either a JSON pointer '
    'or inclusive one-based line_start/line_end. Empty findings do not waive complete input delivery. '
    'Optional literature is available through read tools. Do not execute or edit any source. '
    'Submit the full review.json through submit_review(document={...}); prose is not a submission.'
)


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def design_review_packet(initial_files, *, version=2):
    """Keep every source character, including whitespace, without reading-credit claims."""
    if type(version) is not int or version not in {1, 2}:
        raise ProviderError('review_incomplete', 'Unsupported fresh design input packet version')
    files = {}
    manifest = []
    for path in REQUIRED_FILES:
        text = (initial_files or {}).get(path)
        if not isinstance(text, str) or not text.strip():
            raise ProviderError('review_incomplete', 'Fresh design review lacks required input: ' + path)
        if path.endswith('.json'):
            try:
                document = json.loads(text)
            except (ValueError, TypeError) as exc:
                raise ProviderError('review_incomplete', 'Fresh design JSON input is invalid') from exc
            if not isinstance(document, dict):
                raise ProviderError('review_incomplete', 'Fresh design JSON must be an object')
        files[path] = text
        manifest.append({'path': path, 'sha256': _sha(text), 'characters': len(text),
                         'line_count': len(text.splitlines())})
    body_data = {'scope': SCOPE, 'files': [
        {**entry, 'content': files[entry['path']]} for entry in manifest]}
    line_views = []
    if version == 2:
        text = files['task_contract.md']
        numbered = ''.join(str(number) + '\t' + line
                           for number, line in enumerate(text.splitlines(keepends=True), 1))
        # One copy of every source character keeps the original task budget.
        # Prefix each source line with its one-based number and one tab. Strip
        # only that first prefix to reconstruct the original bytes exactly.
        body_data = {'files': [
            {'path': 'experiment.json', 'sha256': _sha(files['experiment.json']),
             'content': files['experiment.json']},
            {'path': 'task_contract.md', 'sha256': _sha(text), 'line_numbered_content': numbered}]}
        line_views = [{'path': 'task_contract.md', 'source_sha256': _sha(text), 'view_sha256': _sha(numbered)}]
    body = json.dumps(body_data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    packet = '\n<controller_fresh_design_inputs>\n' + body + '\n</controller_fresh_design_inputs>'
    contract = {'scope': SCOPE, 'version': version, 'files': manifest, 'packet_sha256': _sha(packet)}
    if version == 2:
        contract['source_line_views'] = line_views
    return packet, contract


def design_review_schema():
    citation = {'type': 'object', 'additionalProperties': False,
        'properties': {'path': {'type': 'string', 'enum': list(REQUIRED_FILES)},
            'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'json_pointer': {'type': 'string', **({} if unrestricted() else {'maxLength': 2048})},
            'line_start': {'type': 'integer', 'minimum': 1},
            'line_end': {'type': 'integer', 'minimum': 1}},
        'required': ['path', 'sha256'],
        'oneOf': [{'required': ['json_pointer'], 'not': {'anyOf': [
            {'required': ['line_start']}, {'required': ['line_end']}]}},
            {'required': ['line_start', 'line_end'], 'not': {'required': ['json_pointer']}}]}
    def findings(kinds):
        return {'type': 'array', **({} if unrestricted() else {'maxItems': 64}), 'items': {'type': 'object',
            'additionalProperties': False, 'properties': {
                'id': {'type': 'string', 'minLength': 1, 'maxLength': 128},
                'kind': {'type': 'string', 'enum': kinds},
                **{key: {'type': 'string', 'minLength': 1, **({} if unrestricted() else {'maxLength': 12000})}
                   for key in ('claim', 'reason', 'limits')},
                'citations': {'type': 'array', 'minItems': 1, **({} if unrestricted() else {'maxItems': 16}), 'items': citation}},
            'required': ['id', 'kind', 'claim', 'reason', 'limits', 'citations']}}
    return {'type': 'object', 'additionalProperties': False,
        'properties': {'blockers': findings(['design_contradiction', 'missing_scientific_definition']),
                       'recommendations': findings(['optional_improvement'])},
        'required': ['blockers', 'recommendations']}


def _resolve_pointer(document, pointer):
    if pointer == '':
        return document
    if not pointer.startswith('/') or re.search(r'~(?![01])', pointer):
        raise ValueError('Citation has an invalid RFC6901 JSON pointer')
    value = document
    for raw in pointer[1:].split('/'):
        key = raw.replace('~1', '/').replace('~0', '~')
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and re.fullmatch(r'0|[1-9][0-9]*', key) and int(key) < len(value):
            value = value[int(key)]
        else:
            raise ValueError('Citation JSON pointer does not exist in the current design')
    return value


def validate_design_review(document, source_files):
    """Validate evidence bindings, never decide scientific merit or alter findings."""
    if not isinstance(document, dict) or set(document) != {'blockers', 'recommendations'}:
        raise ValueError('Fresh design review requires only blockers and recommendations')
    seen = set()
    for group, kinds in [('blockers', {'design_contradiction', 'missing_scientific_definition'}),
                         ('recommendations', {'optional_improvement'})]:
        items = document[group]
        if not isinstance(items, list) or len(items) > ceiling(64):
            raise ValueError(group + ' must be a list of at most 64 findings')
        for item in items:
            if not isinstance(item, dict) or set(item) != {'id', 'kind', 'claim', 'reason', 'limits', 'citations'}:
                raise ValueError('Every design finding requires id, kind, claim, reason, limits and citations only')
            for key in ('id', 'claim', 'reason', 'limits'):
                limit = 128 if key == 'id' else ceiling(12000)
                if not isinstance(item[key], str) or not item[key].strip() or len(item[key]) > limit:
                    raise ValueError('Every finding requires a bounded nonempty ' + key)
            if item['id'] in seen:
                raise ValueError('Design finding IDs must be unique')
            seen.add(item['id'])
            if not isinstance(item['kind'], str) or item['kind'] not in kinds:
                raise ValueError('Fresh design blockers must be design contradictions or missing scientific definitions')
            citations = item['citations']
            if not isinstance(citations, list) or not 1 <= len(citations) <= ceiling(16):
                raise ValueError('Every design finding requires 1..16 citations')
            for citation in citations:
                if not isinstance(citation, dict):
                    raise ValueError('A design citation must be an object')
                keys = set(citation)
                if keys not in ({'path', 'sha256', 'json_pointer'}, {'path', 'sha256', 'line_start', 'line_end'}):
                    raise ValueError('Cite an exact path/SHA with either a JSON pointer or inclusive line range')
                path = citation['path']
                if not isinstance(path, str) or path not in REQUIRED_FILES:
                    raise ValueError('Citation must identify a current required design-review input')
                text = source_files[path]
                if citation['sha256'] != _sha(text):
                    raise ValueError('Citation SHA256 does not match the current required input')
                if 'json_pointer' in citation:
                    pointer = citation['json_pointer']
                    if path != 'experiment.json' or not isinstance(pointer, str) or len(pointer) > ceiling(2048):
                        raise ValueError('JSON pointers require experiment.json and at most 2048 characters')
                    _resolve_pointer(json.loads(text), pointer)
                else:
                    start, end = citation['line_start'], citation['line_end']
                    if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(text.splitlines()):
                        raise ValueError('Citation line range is outside the complete required input')
    json.dumps(document, allow_nan=False)
    return document


def resolve_design_review_citations(document, source_files):
    """Expose exact cited contents, without deciding whether they support a claim.

    The complete original review and sources remain required inputs. Large
    selections use explicit source references instead of truncated quotations.
    """
    validate_design_review(document, source_files)
    catalog, indices, findings = [], {}, []
    remaining_characters = 8192
    for group in ('blockers', 'recommendations'):
        for item in document[group]:
            references = []
            for citation in item['citations']:
                key = json.dumps(citation, sort_keys=True, separators=(',', ':'))
                if key not in indices:
                    text = source_files[citation['path']]
                    if 'json_pointer' in citation:
                        selected = _resolve_pointer(json.loads(text), citation['json_pointer'])
                        resolved = json.dumps(selected, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                        kind = 'json_value'
                    else:
                        lines = text.splitlines(keepends=True)
                        resolved = ''.join(lines[citation['line_start'] - 1:citation['line_end']])
                        kind = 'source_text'
                    row = {'citation': deepcopy(citation), 'resolved_kind': kind,
                           'resolved_sha256': _sha(resolved), 'resolved_characters': len(resolved),
                           'inline_complete': len(resolved) <= remaining_characters}
                    if row['inline_complete']:
                        row['resolved_content'] = resolved
                        remaining_characters -= len(resolved)
                    else:
                        row['source_read_required'] = True
                    indices[key] = len(catalog)
                    catalog.append(row)
                references.append(indices[key])
            findings.append({'section': group, 'finding_id': item['id'], 'citation_indices': references})
    return {'schema_version': 1, 'scope': 'citation_contents_not_semantic_validation',
            'source_bindings': [{'path': path, 'sha256': _sha(source_files[path])} for path in REQUIRED_FILES],
            'citations': catalog, 'findings': findings, 'semantic_support_verified': False,
            'inline_character_limit': 8192,
            'limits': 'Exact locator resolution only. A citation may be unrelated to its claim. '
                      'Read source for any inline_complete=false selection; no excerpt is truncated. '
                      'The model must evaluate support against the complete design and valid input contract.'}


class DesignReviewContext:
    """Created only by the controller; model-authored receipt fields are forbidden."""
    def __init__(self, initial_files, contract, prompt):
        self.packet, expected = design_review_packet(initial_files, version=contract.get('version') if isinstance(contract, dict) else None)
        if contract != expected or self.packet not in prompt:
            raise ProviderError('review_incomplete', 'Fresh design review input contract or packet is incomplete')
        self.contract = deepcopy(expected)
        self.sources = {path: initial_files[path] for path in REQUIRED_FILES}
        self.deliveries = []

    def before_request(self, request_inputs):
        if not any(item.get('role') == 'user' and isinstance(item.get('content'), str)
                   and self.packet in item['content'] for item in request_inputs):
            raise ProviderError('review_incomplete', 'Complete current design packet is absent from the actual request')

    def after_response(self, result, provider, audit_entry):
        # Provider.request returns only after response completion; failures never reach here.
        receipt = {'scope': SCOPE, 'status': 'delivered_complete',
            'packet_sha256': self.contract['packet_sha256'],
            'files': deepcopy(self.contract['files']),
            'provider_response_id': result.response_id,
            'provider_request_count': provider.request_count,
            'understanding_verified': False}
        self.deliveries.append(receipt)
        audit_entry.setdefault('design_input_delivery', []).append(deepcopy(receipt))

    def validate(self, document):
        if not self.deliveries:
            raise ProviderError('review_incomplete', 'No completed request delivered the complete current design inputs')
        return validate_design_review(document, self.sources)

    def summary(self):
        return {'scope': SCOPE, 'input_contract': deepcopy(self.contract),
                'deliveries': deepcopy(self.deliveries)}


def validate_design_review_result(result, contract, initial_files):
    """Recheck controller delivery before a campaign may consume any blockers."""
    from .autonomous import verify_worker_artifact
    summary = result.get('audit', {}).get('design_review')
    if not isinstance(summary, dict) or summary.get('scope') != SCOPE or summary.get('input_contract') != contract:
        raise ProviderError('review_incomplete', 'Worker result lacks the current controller design input binding')
    deliveries = summary.get('deliveries')
    if not isinstance(deliveries, list) or not any(
        isinstance(receipt, dict) and receipt.get('scope') == SCOPE
        and receipt.get('status') == 'delivered_complete'
        and receipt.get('packet_sha256') == contract['packet_sha256']
        and receipt.get('files') == contract['files']
        and receipt.get('understanding_verified') is False for receipt in deliveries):
        raise ProviderError('review_incomplete', 'Worker result lacks complete current design delivery')
    _, expected = design_review_packet(initial_files, version=contract.get('version') if isinstance(contract, dict) else None)
    if expected != contract:
        raise ProviderError('review_incomplete', 'Required design inputs changed after contract binding')
    path = verify_worker_artifact(result, 'review.json')
    return validate_design_review(json.loads(path.read_text()), initial_files)
