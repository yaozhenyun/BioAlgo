"""Bind release evidence to the sealed campaign's exact evaluation scope.

These checks use existing receipts only. Within-run separation and a single
qualification attempt do not establish that a seed was unused in older runs.
"""
from pathlib import Path
import re

from .autonomous_release import check_stage_receipt
from .copykat_panel import checked_panel
from .copykat_protocol import FAMILIES, SCENARIOS
from .paths import resolve_artifact
from .util import read_json, sha256, stable_hash


def sealed_stage_receipt(folder, name, events):
    """Require one ordered event pair, its receipt hash and archived result."""
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError('Unsafe release evidence stage name')
    started = [e for e in events if e['event'] == 'stage_started' and e['payload'].get('name') == name]
    completed = [e for e in events if e['event'] == 'stage_completed' and e['payload'].get('name') == name]
    if (len(started) != 1 or len(completed) != 1
            or started[0]['sequence'] >= completed[0]['sequence']):
        raise ValueError('Release evidence lacks unique ordered sealed stage events: ' + name)
    path = Path(folder) / 'stages' / name / 'complete.json'
    if not path.is_file() or sha256(path) != completed[0]['payload'].get('receipt_sha256'):
        raise ValueError('Release evidence receipt differs from sealed completion: ' + name)
    receipt = check_stage_receipt(path)
    # Journal writes the final operation result beside started.json. Nested
    # scientific result.json files must not substitute for this record.
    results = []
    for relative in receipt['files']:
        parts = Path(relative).parts
        if len(parts) != 2 or not re.fullmatch(r'attempt-[0-9]+', parts[0]):
            continue
        match = re.fullmatch(r'result(?:-([0-9]+))?\.json', parts[1])
        if match:
            results.append((parts[0], int(match[1] or 0), relative))
    if not results or len({row[0] for row in results}) != 1:
        raise ValueError('Release evidence lacks a unique archived result attempt: ' + name)
    final = max(results, key=lambda row: row[1])
    if stable_hash(read_json(path.parent / final[2])) != stable_hash(receipt['result']):
        raise ValueError('Release evidence receipt result differs from archived result: ' + name)
    started_path = final[0] + '/started.json'
    if (started_path not in receipt['files']
            or read_json(path.parent / started_path).get('inputs_sha256') != receipt['inputs_sha256']):
        raise ValueError('Release evidence input binding differs from archived start: ' + name)
    return receipt


def sealed_real_observation(folder, events):
    receipt = sealed_stage_receipt(folder, 'real-inputs', events)
    protocol = resolve_artifact(receipt['result']['protocol']).resolve()
    stage = (Path(folder) / 'stages' / 'real-inputs').resolve()
    if (not protocol.is_relative_to(stage)
            or receipt['files'].get(str(protocol.relative_to(stage))) != sha256(protocol)):
        raise ValueError('Prepared real protocol is not a sealed stage artifact')
    return resolve_artifact(read_json(protocol)['datasets'][0]['observation'], base=protocol.parent).resolve()


def _seeds(value, label):
    if (not isinstance(value, list) or not value
            or any(type(s) is not int or s < 0 for s in value) or len(set(value)) != len(value)):
        raise ValueError('Invalid distinct release panel seeds: ' + label)
    return value


def _cases(panel, label):
    seeds = _seeds(panel['seeds'], label)
    expected = {(f, s, q) for f in FAMILIES for s in seeds for q in SCENARIOS}
    cases = {(c['family'], c['seed'], c['scenario']): c for c in panel['cases']}
    if (panel.get('kind') != 'copykat_v2_panel' or len(cases) != len(panel['cases'])
            or set(cases) != expected):
        raise ValueError('Incomplete, extra or duplicate release panel cases: ' + label)
    return cases


def _check_batch(batch, seeds, cases, split, label):
    if _seeds(batch['seeds'], label) != seeds or batch.get('split') != split:
        raise ValueError('Evaluated release seeds or split differ from sealed panel: ' + label)
    rows = batch['rows']
    keys = [(r['family'], r['seed'], r['scenario']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(cases):
        raise ValueError('Evaluated release cases differ from exact sealed panel: ' + label)
    for row, key in zip(rows, keys):
        case = cases[key]
        for field, digest in (('observation_manifest', 'observation_sha256'),
                              ('truth_manifest', 'truth_sha256'), ('baseline', 'baseline_sha256')):
            actual = resolve_artifact(row[field]).resolve()
            expected = resolve_artifact(case[field]).resolve()
            if actual != expected or sha256(actual) != case[digest]:
                raise ValueError('Evaluated release case binding differs from sealed panel: ' + label + '/' + field)


def verify_panel_scope(root, folder, tag, candidate, development, validation, events):
    """Derive the complete development union and sole qualification from seal."""
    root, folder = Path(root).resolve(), Path(folder).resolve()
    seal = read_json(folder / 'campaign-seal.json')
    config = seal['configuration']
    paths = [root / config['development_panel'], *[root / p for p in config.get('regression_panels', [])]]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError('Duplicate configured development panel')
    dev_seeds, dev_cases = [], {}
    for index, path in enumerate(paths):
        path = path.resolve()
        if seal['files'].get(str(path)) != sha256(path):
            raise ValueError('Development panel is absent from or differs from launch seal')
        panel = checked_panel(path)
        if (index == 0 and panel.get('split') != 'development') or panel.get('split') not in {'development', 'evaluation'}:
            raise ValueError('Invalid frozen development/regression panel split')
        cases = _cases(panel, str(path))
        if set(dev_seeds).intersection(panel['seeds']) or set(dev_cases).intersection(cases):
            raise ValueError('Duplicate seed or world across frozen development panels')
        dev_seeds.extend(panel['seeds'])
        dev_cases.update(cases)
    seed = config.get('qualification_seed', 406007)
    if type(seed) is not int or seed < 0 or seed in dev_seeds:
        raise ValueError('Qualification seed is not distinct from sealed development panels')
    name = tag + '-qualification-panel'
    qualification_events = [e for e in events if e['event'] in {'stage_started', 'stage_completed'}
                            and re.fullmatch(r'round-[0-9]+-qualification-panel', e['payload'].get('name', ''))]
    if len(qualification_events) != 2 or any(e['payload']['name'] != name for e in qualification_events):
        raise ValueError('Release requires exactly one qualification-panel stage in this campaign')
    directories = [p for p in (folder / 'stages').glob('round-*-qualification-panel')
                   if re.fullmatch(r'round-[0-9]+-qualification-panel', p.name)]
    stage = folder / 'stages' / name
    attempts = list(stage.glob('attempt-*'))
    if (directories != [stage] or attempts != [stage / 'attempt-000']
            or any((stage / 'attempt-000').glob('resumed-*.json'))):
        raise ValueError('Release requires exactly one qualification-panel attempt')
    receipt = sealed_stage_receipt(folder, name, events)
    if receipt['inputs_sha256'] != stable_hash({'seed': seed, 'candidate_sha256': candidate['code_sha256']}):
        raise ValueError('Qualification-panel inputs differ from frozen seed or candidate')
    manifest = stage / 'attempt-000' / 'panel' / 'manifest.json'
    if receipt['files'].get(str(manifest.relative_to(stage))) != sha256(manifest):
        raise ValueError('Qualification panel manifest is not bound by its stage receipt')
    panel = checked_panel(manifest)
    if stable_hash(panel) != stable_hash(receipt['result']):
        raise ValueError('Qualification-panel receipt differs from its checked manifest')
    if panel.get('seeds') != [seed] or panel.get('split') != 'evaluation':
        raise ValueError('Qualification panel differs from frozen seed or evaluation split')
    val_cases = _cases(panel, name)
    _check_batch(development, dev_seeds, dev_cases, 'development', 'development')
    _check_batch(validation, [seed], val_cases, 'evaluation', 'qualification')
    return {'development_seeds': dev_seeds, 'qualification_seeds': [seed],
            'development_worlds': len(dev_cases), 'qualification_worlds': len(val_cases),
            'qualification_attempts': 1,
            'freshness_scope': 'Disjoint from this sealed development union; one qualification attempt in this run. '
                               'Absence of consumption in earlier campaigns requires a separate historical audit.'}
