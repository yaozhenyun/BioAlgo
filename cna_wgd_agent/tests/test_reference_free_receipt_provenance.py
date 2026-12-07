import json
from pathlib import Path
import shutil
import pytest
from bioalgo.reference_free_evidence import verified_case_provenance
from bioalgo.autonomous_release import check_stage_receipt
from bioalgo.util import sha256, write_json


def fixture(root):
    case = {'id': '1-fixture-positive'}
    for field, digest, prefix in (
        ('observation_manifest', 'observation_sha256', 'source'),
        ('truth_manifest', 'truth_sha256', 'truth'),
        ('baseline', 'baseline_sha256', 'baseline'),
    ):
        folder = root / 'attempt-000' / prefix
        folder.mkdir(parents=True)
        arrays = folder / 'arrays.npz'
        arrays.write_bytes(('fixture-' + prefix).encode())
        manifest = write_json(folder / 'manifest.json', {'arrays_file': arrays.name})
        case[field], case[digest] = str(manifest), sha256(manifest)
    receipt = root / 'complete.json'
    write_json(receipt, {'result': case, 'files': {
        str(p.relative_to(root)): sha256(p) for p in root.rglob('*') if p.is_file()
    }})
    return case, receipt, check_stage_receipt(receipt)


def extract(case, receipt, verified, resolve=Path):
    return verified_case_provenance(case, receipt, verified, resolve)


def test_valid_receipt_extracts_six_hashes_without_array_reads(tmp_path, monkeypatch):
    case, receipt, verified = fixture(tmp_path)
    original = Path.open
    def guarded(path, *args, **kwargs):
        assert path.suffix != '.npz', 'must not reread or rehash arrays'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    result = extract(case, receipt, verified)
    assert result['provenance'] == 'verified_panel_receipt'
    assert len([key for key in result if key.endswith('_sha256')]) == 6
    assert '/tmp/' not in json.dumps(result)
    assert result['truth_arrays_sha256'] == verified['files']['attempt-000/truth/arrays.npz']


@pytest.mark.parametrize('mutation', ['missing_array', 'missing_manifest', 'alias', 'escape_entry',
    'absolute_entry', 'bad_digest', 'case_digest', 'outside_manifest'])
def test_incomplete_or_ambiguous_receipt_is_unknown(tmp_path, mutation):
    case, receipt, verified = fixture(tmp_path)
    files = verified['files']
    key = 'attempt-000/truth/arrays.npz'
    if mutation == 'missing_array': files.pop(key)
    elif mutation == 'missing_manifest': files.pop('attempt-000/truth/manifest.json')
    elif mutation == 'alias': files['attempt-000/truth/./arrays.npz'] = files[key]
    elif mutation == 'escape_entry': files['../escape.npz'] = files[key]
    elif mutation == 'absolute_entry': files[str(tmp_path / key)] = files[key]
    elif mutation == 'bad_digest': files[key] = 'invalid'
    elif mutation == 'case_digest': case['truth_sha256'] = '0' * 64
    elif mutation == 'outside_manifest': case['truth_manifest'] = str(tmp_path.parent / 'elsewhere.json')
    assert extract(case, receipt, verified) is None


@pytest.mark.parametrize('meta', [{}, [], {'arrays_file': '../escape.npz'},
    {'arrays_file': '/outside.npz'}, {'arrays_file': 'sub\\escape.npz'},
    {'arrays_file': 'arrays.npz', 'arrays_sha256': '0' * 64}])
def test_unusable_manifest_remains_unknown(tmp_path, meta):
    case, receipt, verified = fixture(tmp_path)
    manifest = Path(case['truth_manifest'])
    write_json(manifest, meta)
    case['truth_sha256'] = sha256(manifest)
    verified['files'][str(manifest.relative_to(tmp_path))] = case['truth_sha256']
    assert extract(case, receipt, verified) is None


def test_relocation_preserves_content_identity(tmp_path):
    old = tmp_path / 'old'
    case, receipt, verified = fixture(old)
    expected = extract(case, receipt, verified)
    new = tmp_path / 'moved'
    shutil.move(old, new)
    relocated = new / 'complete.json'
    verified = check_stage_receipt(relocated)
    result = extract(case, relocated, verified, lambda value: new / Path(value).relative_to(old))
    assert result == expected


def test_symlink_escape_is_unknown_without_reading_target(tmp_path):
    case, receipt, verified = fixture(tmp_path / 'case')
    manifest = Path(case['truth_manifest'])
    target = manifest.parent / 'arrays.npz'
    target.unlink()
    outside = tmp_path / 'outside.npz'
    outside.write_bytes(b'not to be read')
    target.symlink_to(outside)
    assert extract(case, receipt, verified) is None
