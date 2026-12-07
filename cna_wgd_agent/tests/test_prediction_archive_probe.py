"""Lossless archival must preserve IEEE payloads, not just numeric equality."""
import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from bioalgo.util import read_json, sha256, write_json


def probe_module():
    path = Path(__file__).resolve().parents[1] / 'scripts/probe_hdf5_prediction_archive.py'
    spec = importlib.util.spec_from_file_location('archive_probe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source(tmp_path):
    folder = tmp_path / 'source'
    folder.mkdir()
    # Includes two distinct quiet NaN payloads and signed zero. Nonfinite values
    # are uncalled; compare bytes because numeric equality would miss payloads.
    bits = np.array([0, 0x80000000, 0x7fc00001, 0x7fc00002,
                     0x3f800000, 0xbf800000, 0x7f800000, 0xff800000], dtype='<u4').reshape(2, 4)
    bits.tofile(folder / 'relative_cna.bin')
    np.array([[1, 1, 0, 0], [1, 1, 0, 0]], dtype='u1').tofile(folder / 'callable_mask.bin')
    np.save(folder / 'observation_indices.npy', np.array([0, 2], dtype='<i8'))
    np.save(folder / 'gene_indices.npy', np.array([0, 1, 3, 5], dtype='<i8'))
    files = {p.name: {'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in folder.iterdir()}
    manifest = write_json(folder / 'manifest.json', {'prediction_format': 'bioalgo_relative_cna_v1',
        'shape': [2, 4], 'files': files})
    return manifest, bits


def test_every_ieee_bit_and_index_is_retained(tmp_path, monkeypatch):
    manifest, bits = source(tmp_path)
    before = {p.name: sha256(p) for p in manifest.parent.iterdir()}
    output = tmp_path / 'archive'
    monkeypatch.setattr(sys, 'argv', ['probe', '--source', str(manifest), '--output', str(output)])
    probe_module().main()
    with h5py.File(output / 'prediction.h5', 'r') as handle:
        assert np.array_equal(handle['signal'][:].view('<u4'), bits)
        assert handle['signal'].compression == 'gzip' and handle['signal'].shuffle
        assert handle['signal'].fletcher32
    result = read_json(output / 'result.json')
    assert result['status'] == 'verified_lossless_probe'
    assert result['integrated_with_harness'] is False
    assert {p.name: sha256(p) for p in manifest.parent.iterdir()} == before
    for name in ('observation_indices.npy', 'gene_indices.npy'):
        assert sha256(output / name) == before[name]
    with pytest.raises(FileExistsError):
        probe_module().main()


def test_changed_source_is_rejected_before_archive(tmp_path, monkeypatch):
    manifest, _ = source(tmp_path)
    with (manifest.parent / 'relative_cna.bin').open('r+b') as handle:
        handle.write(b'xxxx')
    output = tmp_path / 'archive'
    monkeypatch.setattr(sys, 'argv', ['probe', '--source', str(manifest), '--output', str(output)])
    with pytest.raises(ValueError, match='Source prediction changed'):
        probe_module().main()
    assert not output.exists()
