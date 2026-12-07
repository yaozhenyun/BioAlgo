"""Persist fixed measurements by method, data, execution contract and evaluator.

Only controller-owned metric/receipt bundles are reusable. No model output or
fresh qualification data is a cache authority. A hit never becomes a new timing.
"""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import fcntl
import hashlib
import json
import os
import re
import time

from .util import read_json, sha256, stable_hash, write_json

SCIENCE_FIELDS = (
    'campaign_version','execution_backend','allow_local_execution',
    'development_panel','regression_panels','real_suite','real_domain','real_protocol',
    'profile','candidate_image','candidate_timeout_seconds','candidate_execution_limits',
    'maximum_dense_entries','supplemental_real','output_resolution','genes_per_bin',
    'wgd_task','wgd_assets',
)
SCIENCE_MODULES = (
    'contracts','artifact_storage','wgd_simulation','wgd_task','evaluators',
    'live','autonomous_release','copykat_release','copykat_capabilities',
)
FIXED_SUFFIXES = (
    'semantics','ambiguity','development','reference-free','real','real-score',
    'supplemental-real','supplemental-copykat','wgd',
)
PREPARATION_STAGES = (
    'semantic-input','real-inputs','supplemental-real-inputs',
    'supplemental-copykat-inputs','wgd-development-panel',
)


def method_identity(candidate):
    code = Path(candidate['code_artifact'])
    if sha256(code) != candidate['code_sha256']:
        raise ValueError('Fixed measurement source changed')
    return {k: candidate[k] for k in ('code_sha256','origin','io_contract','arguments',
            'output_resolution','genes_per_bin') if k in candidate}


def evaluation_identity(root, configuration, seal_files):
    root = Path(root).resolve()
    sources, data = {}, {}
    explicit = {str((root/configuration[k]).resolve()) for k in
        ('development_panel','real_suite','real_domain','real_protocol')
        if isinstance(configuration.get(k),str)}
    explicit.update(str((root/v).resolve()) for v in configuration.get('regression_panels',[]))
    if configuration.get('profile'):
        explicit.add(str((root/configuration['profile']/'manifest.json').resolve()))
    for path, digest in seal_files.items():
        p = Path(path).resolve()
        if str(p) in explicit:
            data[str(p)] = digest
        if p.is_relative_to(root):
            relative = p.relative_to(root)
            if relative.parts[0] in ('src','scripts'):
                sources[str(relative)] = digest
            elif relative.parts[0] in ('data','benchmarks','configs'):
                data[str(p)] = digest
        elif '/runtime/assets/' in str(p) and '/qualification_' not in str(p):
            data[str(p)] = digest
    effective = configuration.get('effective_workflow_sources', {})
    modules = effective.get('modules', {})
    for name in SCIENCE_MODULES:
        row = modules.get('bioalgo.' + name)
        if row:
            sources['effective:bioalgo.' + name] = row['sha256']
    # Fail closed on changed inputs even if a key would otherwise miss the cache.
    for path, digest in data.items():
        if sha256(path) != digest:
            raise ValueError('Fixed evaluation data differs from launch binding')
    for relative,digest in sources.items():
        if not relative.startswith('effective:') and sha256(root/relative) != digest:
            raise ValueError('Fixed evaluation implementation differs from launch binding')
    return {'schema':1,'configuration':{k:configuration[k] for k in SCIENCE_FIELDS if k in configuration},
            'data':data,'implementation':sources}


def _safe_tag(tag):
    if not isinstance(tag,str) or not re.fullmatch(r'(?:seed|round-[0-9]{3,})',tag):
        raise ValueError('Invalid fixed measurement tag')
    return tag


def _record(path, expected_sha=None):
    path = Path(path).resolve()
    if path.is_symlink():
        raise ValueError('Indirect fixed measurement record')
    raw = path.read_bytes()
    record_digest = hashlib.sha256(raw).hexdigest()
    expected = expected_sha or path.with_suffix('.sha256').read_text().strip()
    if record_digest != expected:
        raise ValueError('Fixed measurement record integrity failure')
    record = json.loads(raw)
    if record.get('schema') != 1 or stable_hash(record['identity']) != record['key']:
        raise ValueError('Invalid fixed measurement identity')
    origin = record['origin']
    method_identity(origin['candidate'])
    from .autonomy_seal import verify_events
    from .copykat_release_scope import sealed_stage_receipt
    events = verify_events(origin['folder'])
    for name,digest in record['receipts'].items():
        p = Path(origin['folder'])/'stages'/name/'complete.json'
        if sha256(p) != digest:
            raise ValueError('Fixed measurement receipt changed')
        sealed_stage_receipt(origin['folder'],name,events)
    for path,digest in record.get('source_files',{}).items():
        if sha256(path) != digest:
            raise ValueError('Fixed measurement source evidence changed')
    if record.get('payload_stage'):
        result = sealed_stage_receipt(origin['folder'],record['payload_stage'],events)['result']
        if stable_hash(result) != stable_hash(record['payload']):
            raise ValueError('Fixed measurement payload differs from sealed result')
    return record,record_digest


class FixedEvaluationStore:
    def __init__(self, directory, identity):
        self.root = Path(directory).resolve()
        self.identity = deepcopy(identity)
        self.root.mkdir(parents=True,exist_ok=True)

    def key(self,candidate,*,scope='development',extra=None):
        identity={'evaluation':self.identity,'method':method_identity(candidate),
                  'scope':scope,'extra':extra}
        return stable_hash(identity),identity

    @contextmanager
    def locked(self,key):
        if not re.fullmatch('[0-9a-f]{64}',key):
            raise ValueError('Invalid fixed measurement key')
        with (self.root/(key+'.lock')).open('a+b') as stream:
            fcntl.flock(stream,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(stream,fcntl.LOCK_UN)

    def lookup(self,key):
        path = self.root/(key+'.json')
        if not path.exists():
            return None
        record,digest = _record(path)
        if record['key'] != key:
            raise ValueError('Fixed measurement key mismatch')
        return record,{'path':str(path),'sha256':digest,'key':key}

    def publish(self,key,identity,payload,folder,tag,candidate,*,payload_stage=None,
                extra_stages=(),source_files=None):
        folder=Path(folder).resolve();tag=_safe_tag(tag)
        from .autonomy_seal import verify_events
        from .copykat_release_scope import sealed_stage_receipt
        events=verify_events(folder)
        names=[*PREPARATION_STAGES,*[tag+'-'+s for s in FIXED_SUFFIXES],*extra_stages]
        if payload_stage:names.append(payload_stage)
        receipts={}
        for name in dict.fromkeys(names):
            p=folder/'stages'/name/'complete.json'
            if p.is_file():
                sealed_stage_receipt(folder,name,events)
                receipts[name]=sha256(p)
        if payload_stage and payload_stage not in receipts:
            raise ValueError('Fixed result lacks sealed publication')
        if not receipts:
            raise ValueError('No fixed measurements to save')
        record={'schema':1,'key':key,'identity':identity,
                'origin':{'folder':str(folder),'tag':tag,'candidate':deepcopy(candidate)},
                'recorded_unix':time.time(),'payload':deepcopy(payload),
                'payload_stage':payload_stage,'receipts':receipts,
                'source_files':dict(source_files or {}),
                'timing_scope':'Original execution timings; cache reuse is not a new runtime measurement'}
        path=self.root/(key+'.json')
        raw=json.dumps(record,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')
        with path.open('xb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        digest=hashlib.sha256(raw).hexdigest()
        with path.with_suffix('.sha256').open('x') as stream:
            stream.write(digest+'\n');stream.flush();os.fsync(stream.fileno())
        path.chmod(0o444);path.with_suffix('.sha256').chmod(0o444)
        return record,{'path':str(path),'sha256':digest,'key':key}


def bind_run_result(folder,tag,binding,*,reused):
    path=Path(folder)/'fixed-evaluations'/(_safe_tag(tag)+'.json')
    write_json(path,{'record':binding,'reused':bool(reused),
                    'timing_scope':'Original execution timing only; no new timing on reuse'})
    return path


def fixed_origin(folder,tag,candidate,*,root=None):
    """Resolve an independently verified original fixed measurement, if reused."""
    folder=Path(folder).resolve()
    path=folder/'fixed-evaluations'/(_safe_tag(tag)+'.json')
    if not path.exists():
        return folder,tag,candidate
    binding=read_json(path)['record']
    record,_=_record(binding['path'],binding['sha256'])
    if record['identity']['method'] != method_identity(candidate):
        raise ValueError('Fixed result method differs from delivered candidate')
    if root is not None:
        current_seal=read_json(folder/'campaign-seal.json')
        current_identity=evaluation_identity(root,current_seal['configuration'],current_seal['files'])
        if current_identity != record['identity']['evaluation']:
            raise ValueError('Fixed result data or evaluator differs from current qualification')
    source=record['origin']
    return Path(source['folder']),source['tag'],source['candidate']


def measurement_inputs(record):
    """Use the original sealed input preparation for cached measurement consumers.

    Run-specific prepared hashes include their artifact locations. Rebinding old
    scores to newly prepared paths would erase provenance or fail their guards.
    Measurement lookup/publication has already verified the retained artifacts;
    check each preparation receipt again before loading its original result.
    """
    result = {}
    for name in ('real-inputs', 'supplemental-real-inputs', 'supplemental-copykat-inputs'):
        digest = record['receipts'].get(name)
        if digest is None:
            continue
        path = Path(record['origin']['folder'])/'stages'/name/'complete.json'
        if sha256(path) != digest:
            raise ValueError('Fixed presentation preparation receipt changed')
        result[name] = deepcopy(read_json(path)['result'])
    return result
