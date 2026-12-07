import hashlib
import tarfile

import pytest

from bioalgo.datasets import P6_URL
from bioalgo.p6_truth import checked_range, VCF_MEMBER
from bioalgo.util import write_json


def range_fixture(tmp_path, *, header_name=VCF_MEMBER, header_type=tarfile.REGTYPE):
    payload = b'##fileformat=VCFv4.2\n'
    header = tarfile.TarInfo(header_name)
    header.size = len(payload)
    header.type = header_type
    data = header.tobuf() + payload
    (tmp_path / 'range.bin').write_bytes(data)
    entry = {'name': VCF_MEMBER, 'size': len(payload), 'header_offset': 1536}
    receipt = {'status': 'downloaded_unvalidated', 'url': P6_URL, 'http_status': 206,
        'range_start': 1536, 'bytes_received': len(data),
        'content_range': f'bytes 1536-{1536+len(data)-1}/5609369600', 'sha256': hashlib.sha256(data).hexdigest()}
    write_json(tmp_path / 'receipt.json', receipt)
    return entry, receipt, payload


def test_exact_header_and_range_verified(tmp_path):
    entry, _, payload = range_fixture(tmp_path)
    assert checked_range(tmp_path, entry, 5609369600)[0] == payload


@pytest.mark.parametrize('defect', ['ignored_range', 'wrong_offset', 'truncated', 'wrong_name', 'symlink', 'changed_bytes'])
def test_unverified_member_cannot_become_truth(tmp_path, defect):
    entry, receipt, _ = range_fixture(tmp_path,
        header_name='different.vcf' if defect == 'wrong_name' else VCF_MEMBER,
        header_type=tarfile.SYMTYPE if defect == 'symlink' else tarfile.REGTYPE)
    if defect == 'ignored_range':
        receipt['http_status'] = 200
    elif defect == 'wrong_offset':
        receipt['range_start'] = 0
    elif defect == 'truncated':
        (tmp_path / 'range.bin').write_bytes(b'x')
    elif defect == 'changed_bytes':
        path = tmp_path / 'range.bin'
        data = path.read_bytes()
        path.write_bytes(data[:-1] + b'X')
    write_json(tmp_path / 'receipt.json', receipt)
    with pytest.raises(ValueError):
        checked_range(tmp_path, entry, 5609369600)
