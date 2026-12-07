"""Evidence-bound local usability reviews, separate from imported paper scores."""
import json
import math
import re

import pandas as pd

from .real_benchmark import file_hash
from .util import stable_hash


def add_usability(row, entry, base, methods, protocol):
    """Add one global metric after study-balanced runtime and RAM ranking."""
    row['scope'] = 'practical_applicability'
    if entry.get('unavailable_reason'):
        row.update(status='blocked', task_scores=None, task_ranks=None,
                   reason='Usability unavailable: ' + str(entry['unavailable_reason']))
        return
    path = (base / entry['path']).resolve()
    if file_hash(path) != entry['sha256']:
        raise ValueError('Usability manifest hash mismatch')
    review = json.loads(path.read_text())
    if review.get('schema_version') != '1.0' or review.get('origin') != 'local_review':
        raise ValueError('Local usability requires a local_review; published scores cannot be transferred')
    if review.get('comparison_protocol_sha256') != stable_hash(protocol):
        raise ValueError('Usability comparison protocol mismatch')
    if any(not isinstance(review.get(key), str) or not review[key].strip()
           for key in ('reviewer', 'reviewed_at', 'rubric')):
        raise ValueError('Usability reviewer, date and explicit rubric required')
    scale = review.get('score_range')
    if (not isinstance(scale, list) or len(scale) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in scale)
            or scale[0] >= scale[1] or review.get('higher_is_better') is not True):
        raise ValueError('Finite increasing score_range and higher_is_better=true required')
    assessments = review.get('assessments')
    if not isinstance(assessments, dict) or set(assessments) != set(methods):
        raise ValueError('Usability must retain exactly the declared method panel')
    scores, missing, evidence = {}, {}, {}
    for method, assessment in assessments.items():
        if not isinstance(assessment, dict):
            raise ValueError('Usability assessment must be an object')
        score = assessment.get('score')
        if score is None:
            if not isinstance(assessment.get('unavailable_reason'), str) or not assessment['unavailable_reason'].strip():
                raise ValueError('Missing usability score requires a reason')
            missing[method] = assessment['unavailable_reason']
            continue
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not scale[0] <= score <= scale[1]:
            raise ValueError('Usability score outside declared finite range')
        identity = assessment.get('candidate_identity', {})
        if (not isinstance(identity, dict) or set(identity) != {'candidate_sha256', 'candidate_arguments', 'execution_environment'}
                or not re.fullmatch('[0-9a-f]{64}', str(identity.get('candidate_sha256', '')))
                or not isinstance(identity.get('candidate_arguments'), list)
                or not all(isinstance(v, str) for v in identity['candidate_arguments'])
                or not isinstance(identity.get('execution_environment'), str) or not identity['execution_environment']):
            raise ValueError('Usability must bind code hash, arguments and execution environment')
        refs = assessment.get('evidence')
        if not isinstance(refs, list) or not refs:
            raise ValueError('Scored usability needs hashed review evidence')
        evidence[method] = []
        for ref in refs:
            artifact = (path.parent / ref['path']).resolve()
            if file_hash(artifact) != ref['sha256']:
                raise ValueError('Usability evidence hash mismatch')
            evidence[method].append({'path': str(artifact), 'sha256': ref['sha256']})
        scores[method] = float(score)
    # Reports were validated by the parent ranking function. Recheck their hash
    # before consulting identity; never apply a review to a different build.
    for report in row['reports']:
        report_path = base / report['path']
        if file_hash(report_path) != report['sha256']:
            raise ValueError('Resource report changed during usability validation')
        resource = json.loads(report_path.read_text())
        for method in scores:
            metadata = resource.get('provenance', {}).get(method, {}).get('metadata')
            if metadata is None:
                raise ValueError('Resource measurement lacks usability candidate identity')
            identity = assessments[method]['candidate_identity']
            if any(metadata.get(key) != value for key, value in identity.items()):
                raise ValueError('Usability candidate identity differs from resource measurement')
    row['usability'] = {'path': str(path), 'sha256': entry['sha256'],
                        'reviewer': review['reviewer'], 'reviewed_at': review['reviewed_at'],
                        'rubric': review['rubric'], 'score_range': scale,
                        'raw_scores': scores, 'missing': missing, 'evidence': evidence,
                        'origin': 'local_review', 'candidate_identities': {
                            m: assessments[m]['candidate_identity'] for m in scores}}
    if missing:
        row.update(status='blocked', task_scores=None, task_ranks=None,
                   reason='Incomplete usability review; no imputation or reduced method panel')
        return
    if row['task_scores'] is None:
        return  # Missing resource study or N=1 still blocks the composite.
    ranks = pd.Series(scores).reindex(methods).rank(ascending=False, method='average')
    normalized = 1 - (ranks - 1) / (len(methods) - 1)
    row['metrics']['usability/composite_score'] = {
        'metric_ranks': ranks.to_dict(), 'normalized_scores': normalized.to_dict(),
        'lower_is_better': False, 'aggregation': 'One global review, no per-dataset replication'}
    combined = pd.DataFrame([value['normalized_scores'] for value in row['metrics'].values()]).mean()
    row.update(task_scores=combined.to_dict(), task_ranks=combined.rank(ascending=False, method='average').to_dict())
    row['usability']['limitation'] = 'Subjective rubric-based review; hashes bind evidence, not its quality. Not biological accuracy.'
