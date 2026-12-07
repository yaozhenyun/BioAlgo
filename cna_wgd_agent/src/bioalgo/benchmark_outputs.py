"""Validate optional candidate outputs and attach host-owned sample provenance.

No truth enters these exporters. Candidates emit predictions, not authoritative
sample identity, calibration IDs or evidence of an independent DNA assay.
"""
from pathlib import Path

import pandas as pd

from .observations import ObservationReader
from .util import read_json, redact, sha256, write_json

OUTPUT_TASKS = {
    'tumor_labels': ('tumor_normal',),
    'clone_labels': ('subclone_detection_in_slice', 'subclone_detection_organ'),
    'segments': ('segmentation_accuracy', 'cna_resolution'),
    'clone_profiles': ('subclone_genomic_profile', 'clonal_evolution'),
}
OPTIONAL_TASKS = {task for tasks in OUTPUT_TASKS.values() for task in tasks}
FIELDS = {
    'tumor_labels': {'file', 'sha256', 'label_definition'},
    'clone_labels': {'file', 'sha256', 'label_definition'},
    'segments': {'file', 'sha256', 'analysis_unit', 'event_definition'},
    'clone_profiles': {'file', 'sha256', 'clone_definition', 'binning_provenance', 'signal_units'},
}

OPTIONAL_OUTPUT_CONTRACT = '''
Optional scientific outputs (emit only if justified by your method; do not invent unsupported calls):
Write benchmark_outputs.json beside the output NPZ, or inside the CSR output directory.
Its exact schema is {"schema_version":"1.0","outputs":{KIND:SPEC,...}}. All TSV files must be
inside that output directory; SPEC always includes file (relative .tsv path) and sha256.
Supported KINDs and additional required SPEC fields:
- tumor_labels or clone_labels: label_definition; TSV columns Barcodes,Label. Use actual input spot_ids.
  Tumor labels are 0/1; -1, unknown, Unassigned or an omitted row means uncalled. Clone IDs are strings.
- segments: analysis_unit (sample/section/spot), event_definition; TSV Unit,Chromosome,Start,End.
  Only called CNA events, not raw gene intervals or smoothing windows. Half-open nonoverlapping
  intervals within each unit. Spot units use actual spot_ids; section units use actual section_ids;
  sample units use the literal __sample__. The host maps selected sample/section units to dataset ID.
- clone_profiles: clone_definition, binning_provenance, signal_units=log2_relative_expression;
  TSV BinID,Clone_ID,Chromosome,Start,End,CN_Score. Complete nonoverlapping genomic bins per clone;
  do not impute missing clone/bin values to neutral or claim absolute copy ratios.
Do not put patient identity, calibration IDs, truth, WGD, allele evidence or DNA labels in SPEC.
The host attaches observation provenance and excludes supplied calibration labels from assessment.
Omitted outputs remain explicitly unsupported; their absence never authorizes fabricated values.
'''


def checked_table(raw, spec):
    name = spec['file']
    if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError('Prediction table must be relative to candidate output')
    path = (raw / name).resolve()
    if not path.is_relative_to(raw.resolve()) or (raw / name).is_symlink():
        raise ValueError('Prediction table escapes candidate output')
    if path.suffix != '.tsv' or not 0 < path.stat().st_size <= 64 * 1024**2:
        raise ValueError('Prediction table must be nonempty TSV within 64 MiB')
    if sha256(path) != spec['sha256']:
        raise ValueError('Candidate table hash mismatch')
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)


def _labels(frame, ids, kind):
    if set(frame.columns) != {'Barcodes', 'Label'} or frame.Barcodes.duplicated().any():
        raise ValueError('Unique Barcodes/Label table required')
    if not set(frame.Barcodes) <= set(ids) or (frame.Barcodes == '').any():
        raise ValueError('Predicted barcode absent from observation input')
    if kind == 'tumor_labels' and not set(frame.Label) <= {'0', '1', '-1', '', 'unknown', 'Unassigned'}:
        raise ValueError('Tumor labels must be 0/1 or explicitly uncalled')
    return frame


def export_optional_outputs(observation, raw_output, output, *, patient_id, section_id,
                            candidate_sha256, candidate_origin):
    """Return independent per-task export states; absent outputs are unsupported.

    Bad optional output does not suppress a valid core CNA prediction, but must
    fail its own task. Organ labels require multiple input sections. Calibration
    exclusions and sample/build metadata are always supplied by the host.
    """
    raw, output = Path(raw_output).resolve(), Path(output).resolve()
    states = {t: {'status': 'unsupported', 'reason': 'Candidate did not emit this optional output'} for t in OPTIONAL_TASKS}
    sidecar = raw / 'benchmark_outputs.json'
    if not sidecar.exists():
        return states
    output.mkdir(parents=True, exist_ok=False)
    try:
        if sidecar.is_symlink() or sidecar.stat().st_size > 1024**2:
            raise ValueError('Invalid optional-output declaration')
        declaration = read_json(sidecar)
        if (set(declaration) != {'schema_version', 'outputs'} or declaration['schema_version'] != '1.0'
                or not isinstance(declaration['outputs'], dict) or not set(declaration['outputs']) <= set(OUTPUT_TASKS)):
            raise ValueError('Unsupported optional-output schema or fields')
        with ObservationReader(observation) as obs:
            ids = obs.axes['spot_ids'].astype(str)
            sections = obs.axes['section_ids'].astype(str)
            refs = ids[obs.axes['reference_mask']].tolist()
            section_ids = ids[sections == section_id]
            if not len(section_ids):
                raise ValueError('Requested section absent from observation')
            om = obs.manifest
            common = {'dataset_id': om['id'], 'patient_id': patient_id, 'section_id': section_id,
                'genome_build': om['genome_build'], 'interval_convention': '0-based-half-open',
                'observation_manifest_sha256': sha256(obs.path), 'candidate_sha256': candidate_sha256,
                'candidate_origin': candidate_origin, 'candidate_declaration_sha256': sha256(sidecar),
                'information_tier': om['information_tier'],
                'provenance_policy': 'Sample, build, calibration and input IDs from host observation; definitions are candidate claims, not independent truth'}
        for kind, spec in declaration['outputs'].items():
            try:
                if not isinstance(spec, dict) or set(spec) != FIELDS[kind]:
                    raise ValueError('Unexpected output metadata; candidate cannot set host sample identity or truth')
                if any(not isinstance(value, str) or not value.strip() for value in spec.values()):
                    raise ValueError('Output metadata must contain nonempty strings')
                frame = checked_table(raw, spec)
                metadata = common | {'candidate_table_sha256': spec['sha256']}
                if kind.endswith('_labels'):
                    frame = _labels(frame, ids, kind)
                    for task in OUTPUT_TASKS[kind]:
                        if task == 'subclone_detection_organ' and len(set(sections)) < 2:
                            states[task] = {'status': 'unsupported', 'reason': 'Organ assessment requires multiple input sections; one slice is not an organ comparison'}
                            continue
                        selected = ids if task == 'subclone_detection_organ' else section_ids
                        subset = frame[frame.Barcodes.isin(selected)]
                        folder = output / task
                        folder.mkdir()
                        subset.to_csv(folder / 'labels.tsv', sep='\t', index=False)
                        manifest = metadata | {'task': task, 'labels': 'labels.tsv', 'sha256': sha256(folder / 'labels.tsv'),
                            'calibration_ids': refs, 'label_definition': spec['label_definition'],
                            'input_observations': len(selected), 'submitted_observations': len(subset),
                            'missing_prediction_policy': 'Omitted input observations remain uncalled; truth eligibility is resolved only by evaluator'}
                        target = write_json(folder / 'prediction.json', manifest)
                        states[task] = {'status': 'completed', 'manifest': str(target), 'sha256': sha256(target)}
                elif kind == 'segments':
                    from .benchmark_segmentation import _validate
                    if set(frame.columns) != {'Unit', 'Chromosome', 'Start', 'End'}:
                        raise ValueError('Segments require Unit/Chromosome/Start/End')
                    unit = spec['analysis_unit']
                    if unit not in {'sample', 'section', 'spot'}:
                        raise ValueError('Explicit sample, section or spot segment units required')
                    eligible = section_ids.tolist() if unit == 'spot' else [om['id']]
                    supplied_units = ids if unit == 'spot' else sections if unit == 'section' else ['__sample__']
                    if not set(frame.Unit) <= set(supplied_units):
                        raise ValueError('Segment units absent from approved observation scope')
                    if unit == 'section':
                        frame = frame.loc[frame.Unit == section_id].copy()
                    elif unit == 'spot':
                        frame = frame.loc[frame.Unit.isin(section_ids)].copy()
                    if unit != 'spot':
                        frame['Unit'] = om['id']
                    frame[['Start', 'End']] = frame[['Start', 'End']].apply(pd.to_numeric, errors='raise')
                    validated = [_validate(group) for _, group in frame.groupby('Unit')]
                    frame = pd.concat(validated, ignore_index=True) if validated else frame
                    folder = output / 'segments'
                    folder.mkdir()
                    frame.to_csv(folder / 'segments.tsv', sep='\t', index=False)
                    target = write_json(folder / 'prediction.json', metadata | {'segments': 'segments.tsv',
                        'sha256': sha256(folder / 'segments.tsv'), 'segment_kind': 'called_cna_events',
                        'analysis_unit': unit, 'eligible_units': eligible, 'event_definition': spec['event_definition']})
                    for task in OUTPUT_TASKS[kind]:
                        states[task] = ({'status': 'unsupported', 'reason': 'Bulk DNA cannot score spot-level breakpoints'}
                            if task == 'segmentation_accuracy' and unit == 'spot' else
                            {'status': 'completed', 'manifest': str(target), 'sha256': sha256(target)})
                else:
                    from .benchmark_clone_profiles import _read_profile
                    if spec['signal_units'] != 'log2_relative_expression':
                        raise ValueError('RNA-only candidates cannot claim absolute DNA copy-ratio profiles')
                    folder = output / 'clone_profiles'
                    folder.mkdir()
                    frame.to_csv(folder / 'clone_profiles.tsv', sep='\t', index=False)
                    target = write_json(folder / 'prediction.json', metadata | {'clone_profiles': 'clone_profiles.tsv',
                        'sha256': sha256(folder / 'clone_profiles.tsv'), 'signal_units': spec['signal_units'],
                        'clone_definition': spec['clone_definition'], 'binning_provenance': spec['binning_provenance']})
                    _read_profile(target)
                    for task in OUTPUT_TASKS[kind]:
                        states[task] = {'status': 'completed', 'manifest': str(target), 'sha256': sha256(target)}
            except Exception as exc:
                for task in OUTPUT_TASKS[kind]:
                    states[task] = {'status': 'failed', 'reason': redact(exc), 'error_type': type(exc).__name__}
    except Exception as exc:
        states = {t: {'status': 'failed', 'reason': redact(exc), 'error_type': type(exc).__name__} for t in OPTIONAL_TASKS}
    write_json(output / 'exports.json', states)
    return states
