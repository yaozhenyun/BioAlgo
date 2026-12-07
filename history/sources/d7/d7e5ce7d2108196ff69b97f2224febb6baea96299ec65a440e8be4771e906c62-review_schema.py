"""Expose review input structure to the model; runtime evidence checks remain authoritative."""

from .engineering_limits import unrestricted

def review_document_schema(source_files):
    source = {
        'type': 'object', 'additionalProperties': False,
        'required': ['name', 'sha256', 'start', 'end'],
        'properties': {
            'name': {'type': 'string', 'enum': sorted(source_files)},
            'sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
            'start': {'type': 'integer', 'minimum': 1},
            'end': {'type': 'integer', 'minimum': 1,
                    'description': ('Inclusive end; start <= end <= file line count. Cite a focused span.' if unrestricted() else 'Inclusive end; start <= end <= file line count, end-start <= 119. Cite a focused span.')},
        },
    }
    item = {
        'type': 'object', 'additionalProperties': False,
        'required': ['id', 'kind', 'claim', 'source', 'reason', 'limits'],
        'properties': {
            'id': {'type': 'string', 'pattern': '^[A-Za-z][A-Za-z0-9_-]{0,47}$'},
            'kind': {'type': 'string', 'enum': ['source_violation', 'behavioral_counterexample', 'resource_risk', 'hypothesis']},
            'source': source,
            'probe': {
                'type': 'object', 'additionalProperties': False,
                'required': ['number', 'evidence_sha256', 'scalars'],
                'properties': {
                    'number': {'type': 'integer', 'minimum': 1, **({} if unrestricted() else {'maximum': 2})},
                    'evidence_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                    'scalars': {'type': 'object', 'description': 'Exact finite scalar values from the current-session probe receipt.'},
                },
                'description': 'Required only for behavioral_counterexample; forbidden for other kinds.',
            },
        },
    }
    for key, limit in [('claim', 2400), ('reason', 2400), ('limits', 1200)]:
        item['properties'][key] = {
            'type': 'string', 'minLength': 1, **({} if unrestricted() else {'maxLength': limit}),
            'description': ('Nonempty text; no local byte quota.' if unrestricted() else f'Nonempty text; runtime limit is {limit} UTF-8 bytes.'),
        }
    return {
        'type': 'object', 'additionalProperties': False,
        'required': ['blockers', 'recommendations'],
        'properties': {name: {'type': 'array', **({} if unrestricted() else {'maxItems': 24}), 'items': item}
                       for name in ['blockers', 'recommendations', 'unverified_opinions']},
    }
