"""Validate small official P6 TAR ranges and bind DNA references to the RNA section."""
import hashlib
from pathlib import Path
import shutil
import tarfile

import yaml
import numpy as np

from .datasets import BENCH_COMMIT, P6_URL, safe_member
from .paths import resolve_artifact
from .observations import ObservationReader
from .real_benchmark import checked_facets_truth
from .util import read_json, sha256, write_json

VCF_MEMBER = 'P6_vis/GT/WES_CNV_FACETS/P6_tumor_vs_P6_normal.vcf'


def verify_observation_views(root, acquisition):
    """Bind both RNA views to the same count source, not just matching ID strings."""
    full = Path(root) / 'data/st_cnabench/observations/P6_vis_rep1_full/manifest.json'
    legacy = Path(root) / 'data/P6_vis_rep1/prepared/manifest.json'
    source_member = 'P6_vis/P6_vis_rep1/filtered_feature_bc_matrix/matrix.mtx.gz'
    full_meta = read_json(full)
    if full_meta.get('source_files', {}).get('matrix.mtx.gz', {}).get('sha256') != acquisition['files'][source_member]['sha256']:
        raise ValueError('Full P6 RNA matrix source differs from paired archive')
    with ObservationReader(full) as complete, ObservationReader(legacy) as old:
        row_index = {str(value): i for i, value in enumerate(complete.axes['spot_ids'])}
        gene_index = {str(value): i for i, value in enumerate(complete.axes['gene_ids'])}
        try:
            rows = np.asarray([row_index[str(v)] for v in old.axes['spot_ids']])
            genes = np.asarray([gene_index[str(v)] for v in old.axes['gene_ids']])
        except KeyError as exc:
            raise ValueError('Legacy P6 is not a subset of the verified source view') from exc
        for key in ('chromosomes', 'starts', 'ends'):
            if not np.array_equal(old.axes[key], complete.axes[key][genes]):
                raise ValueError('Legacy P6 gene coordinates differ from paired source')
        if not np.array_equal(old.axes['reference_mask'], complete.axes['reference_mask'][rows]):
            raise ValueError('Legacy P6 calibration mapping differs')
        for start, stop, block in old.blocks(128):
            selected = rows[start:stop]
            source = complete.read_counts(int(selected.min()), int(selected.max()) + 1)[selected - selected.min()][:, genes]
            if (source != block).nnz:
                raise ValueError('Legacy P6 counts differ from the paired source')
    return {'status': 'verified', 'legacy_is_exact_count_and_axis_subset': True,
            'full_manifest_sha256': sha256(full), 'legacy_manifest_sha256': sha256(legacy),
            'matrix_member_sha256': acquisition['files'][source_member]['sha256']}


def checked_range(directory, entry, archive_size):
    directory = Path(directory)
    record = read_json(directory / 'receipt.json')
    expected_size = 512 + entry['size']
    expected_range = f"bytes {entry['header_offset']}-{entry['header_offset'] + expected_size - 1}/{archive_size}"
    if (record.get('status') != 'downloaded_unvalidated' or record.get('url') != P6_URL
            or record.get('http_status') != 206 or record.get('content_range') != expected_range
            or record.get('range_start') != entry['header_offset'] or record.get('bytes_received') != expected_size):
        raise ValueError('Unverified exact P6 range response')
    path = directory / 'range.bin'
    if path.stat().st_size != expected_size or sha256(path) != record.get('sha256'):
        raise ValueError('P6 range bytes changed')
    raw = path.read_bytes()
    header = tarfile.TarInfo.frombuf(raw[:512], encoding='utf-8', errors='strict')
    safe_member(header.name)
    if not header.isfile() or header.name != entry['name'] or header.size != entry['size']:
        raise ValueError('P6 TAR header does not match inspected member')
    return raw[512:], {'range': str(path.resolve()), 'range_sha256': sha256(path),
                      'receipt': str((directory / 'receipt.json').resolve()), 'receipt_sha256': sha256(directory / 'receipt.json')}


def prepare_p6_small_archive(root, output):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError('Fresh P6 small archive destination required')
    old_base = root / 'data/P6_vis_rep1'
    old_receipt = old_base / 'acquisition.json'
    old = read_json(old_receipt)
    if old.get('status') != 'completed' or old.get('url') != P6_URL or old.get('benchmark_commit') != BENCH_COMMIT:
        raise ValueError('Verified historical archive index required')
    existing = {item['path'].replace('\\', '/').removeprefix('acquired/'): item for item in old['files']}
    pending, files = {}, {}
    entries = [m for m in old['members'] if m['size'] and not m['name'].endswith(('.bam', '.bai'))]
    for entry in entries:
        name = entry['name']
        safe_member(name)
        if name not in existing and entry['size'] > 8 * 1024**2:
            raise ValueError('Member outside explicit small-file scope')
        if name in existing:
            item = existing[name]
            source = resolve_artifact(item['path'], root=root, base=old_base)
            if source.stat().st_size != entry['size'] or sha256(source) != item['sha256']:
                raise ValueError('Historical P6 member changed')
            pending[name] = source
            files[name] = {'bytes': entry['size'], 'sha256': item['sha256'], 'origin': 'verified_existing',
                'source': str(source.resolve()), 'source_receipt_sha256': sha256(old_receipt)}
        else:
            directory = root / ('data/st_cnabench/P6_facets_windows_range_20260924' if name == VCF_MEMBER else
                                f"data/st_cnabench/P6_extra_ranges_20260924/{entry['header_offset']}")
            payload, evidence = checked_range(directory, entry, old['archive_bytes'])
            pending[name] = payload
            files[name] = {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest(),
                           'origin': 'validated_http_range', **evidence}
    output.mkdir(parents=True)
    for name, payload in pending.items():
        target = output / 'raw' / Path(*safe_member(name).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, Path):
            shutil.copyfile(payload, target)
        else:
            target.write_bytes(payload)
        if sha256(target) != files[name]['sha256']:
            raise ValueError('P6 archive member copy mismatch')
    acquisition = {'status': 'verified', 'url': P6_URL, 'benchmark_commit': BENCH_COMMIT,
        'scope': 'All non-BAM/BAI regular members in the inspected P6 demo archive',
        'archive_index_sha256': sha256(old_receipt), 'whole_archive_downloaded': False,
        'files': files, 'file_count': len(files),
        'new_payload_bytes': sum(f['bytes'] for f in files.values() if f['origin'] == 'validated_http_range'),
        'new_range_bytes': sum(f['bytes'] + 512 for f in files.values() if f['origin'] == 'validated_http_range'),
        'excluded': [m for m in old['members'] if m['size'] and m['name'].endswith(('.bam', '.bai'))],
        'limitations': ['Per-member range/header checks and source hashes; no claim of a whole-archive checksum.',
                       'VCF copy states are bulk FACETS estimates, not per-spot truth or historical WGD labels.']}
    write_json(output / 'acquisition.json', acquisition)
    return acquisition


def prepare_p6_facets(root, archive, output):
    root, archive, output = Path(root), Path(archive), Path(output)
    if output.exists():
        raise FileExistsError('Fresh P6 truth destination required')
    acquisition = read_json(archive / 'acquisition.json')
    source = archive / 'raw' / VCF_MEMBER
    if acquisition.get('status') != 'verified' or acquisition.get('url') != P6_URL or sha256(source) != acquisition['files'][VCF_MEMBER]['sha256']:
        raise ValueError('Verified source VCF required')
    views = verify_observation_views(root, acquisition)
    lines = source.read_text().splitlines()
    if '##reference=hg38' not in lines or '##fileformat=VCFv4.2' not in lines:
        raise ValueError('Expected official hg38 FACETS VCF')
    relative = 'configs/examples/cscc_demo/data.yaml'
    config_path = root / f'external/ST-CNABench-{BENCH_COMMIT}' / relative
    upstream = read_json(root / 'data/st_cnabench/upstream.json')
    expected = next(item['sha256'] for item in upstream['files'] if item['path'] == relative)
    if sha256(config_path) != expected:
        raise ValueError('Pinned source pairing configuration changed')
    config = yaml.safe_load(config_path.read_text())['P6_vis_rep1']
    if config['genome'] != 'hg38' or config['raw']['cna_gt'] != '${dataset_root}/raw/' + VCF_MEMBER:
        raise ValueError('Official P6 RNA/DNA pairing differs')
    records, missing_minor, states = 0, 0, {}
    for line in lines:
        if line.startswith('#') or not line:
            continue
        info = dict(item.split('=', 1) for item in line.split('\t')[7].split(';') if '=' in item)
        total = int(info['TCN_EM'])  # Missing total copy states cannot be silently filled.
        states[str(total)] = states.get(str(total), 0) + 1
        missing_minor += info.get('LCN_EM') in (None, '.')
        records += 1
    output.mkdir(parents=True)
    shutil.copyfile(source, output / source.name)
    cases = []
    for dataset, observation in [('P6_vis_rep1', root / 'data/P6_vis_rep1/prepared/manifest.json'),
                                 ('P6_vis_rep1_full', root / 'data/st_cnabench/observations/P6_vis_rep1_full/manifest.json')]:
        om = read_json(observation)
        if om.get('id') != dataset or om.get('genome_build') != 'GRCh38' or not om.get('real_data'):
            raise ValueError('P6 observation identity differs')
        truth = {'kind': 'matched_bulk_dna', 'dataset_id': dataset, 'patient_id': 'P6', 'section_id': 'P6_vis_rep1',
            'genome_build': 'GRCh38', 'interval_convention': '1-based-inclusive', 'facets_vcf': source.name,
            'sha256': sha256(source), 'pairing_source': f'Pinned ST-CNABench {BENCH_COMMIT} {relative} P6_vis_rep1.raw.cna_gt',
            'pairing_configuration_sha256': expected, 'source_member': VCF_MEMBER,
            'source_acquisition': str((archive / 'acquisition.json').resolve()),
            'source_acquisition_sha256': sha256(archive / 'acquisition.json'), 'observation_manifest_sha256': sha256(observation),
            'rna_source_verification': views,
            'reference_scope': 'Matched patient bulk WES-derived FACETS total-copy reference; not per-spot or clone-resolved truth',
            'missing_minor_copy_records': missing_minor, 'total_copy_records': records,
            'limitations': ['DNA reference and spatial RNA are patient matched, not same-cell measurements.',
                'RNA calibration annotations do not become independent tumor labels.',
                'Missing minor-copy values remain unknown; this unfiltered VCF cannot pass the strict CN-LOH gate.',
                'No historical WGD truth available.']}
        path = write_json(output / (dataset + '.truth.json'), truth)
        checked_facets_truth(path, require_minor=False)
        cases.append({'dataset_id': dataset, 'truth': str(path.resolve()), 'truth_sha256': sha256(path),
                      'observation_manifest_sha256': sha256(observation), 'same_physical_section': 'P6_vis_rep1'})
    result = {'status': 'verified', 'cases': cases, 'source_vcf_sha256': sha256(source),
        'total_copy_records': records, 'total_copy_states': states, 'missing_minor_copy_records': missing_minor,
        'scope': 'Two views of one paired P6 section; not two independent subjects', 'wgd_truth_available': False}
    write_json(output / 'catalog.json', result)
    return result
