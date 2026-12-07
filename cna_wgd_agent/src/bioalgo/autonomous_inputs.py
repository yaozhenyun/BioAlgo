"""Explicit bounded dense view for comparing unchanged legacy NPZ baselines."""
from pathlib import Path
import zipfile
import numpy as np

from .observations import ObservationReader, local_file
from .paths import resolve_artifact
from .util import read_json, sha256, write_json



def _stream_dense_archive(reader, target, axes, *, block_rows=64):
    """Write exact dense counts/masks one CSR row block at a time."""
    total = 0
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                         allowZip64=True) as archive:
        for key, value in axes.items():
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
        for key, dtype in (("counts", np.dtype("int64")), ("count_mask", np.dtype("bool"))):
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array_header_2_0(stream, {"descr": dtype.str,
                    "fortran_order": False, "shape": tuple(reader.shape)})
                if key == "counts":
                    for start, stop, block in reader.blocks(block_rows):
                        dense = block.toarray().astype(dtype, copy=False)
                        stream.write(dense.tobytes(order="C"))
                        total += int(block.sum())
                else:
                    for start in range(0, reader.shape[0], block_rows):
                        stop = min(reader.shape[0], start + block_rows)
                        mask = np.asarray(reader.read_mask(start, stop), dtype=dtype)
                        stream.write(mask.tobytes(order="C"))
    return total


def _verify_dense_archive(reader, target, axes, *, block_rows=64):
    """Independent streamed roundtrip avoids allocating a second count matrix."""
    from .artifact_storage import npz_headers
    headers = npz_headers(target)
    with zipfile.ZipFile(target) as archive:
        for key in ("counts", "count_mask"):
            expected_dtype = np.dtype("int64" if key == "counts" else "bool")
            if headers[key]["shape"] != tuple(reader.shape) or headers[key]["dtype"] != expected_dtype:
                raise ValueError("Dense view changed counts or mask schema")
            with archive.open(key + ".npy") as stream:
                version = np.lib.format.read_magic(stream)
                read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                               else np.lib.format.read_array_header_2_0)
                shape, fortran, dtype = read_header(stream)
                if fortran:
                    raise ValueError("Dense stream must use row-major order")
                for start, stop, block in reader.blocks(block_rows):
                    expected = block.toarray() if key == "counts" else reader.read_mask(start, stop)
                    raw = stream.read((stop - start) * shape[1] * dtype.itemsize)
                    if len(raw) != (stop - start) * shape[1] * dtype.itemsize:
                        raise ValueError("Dense view is truncated")
                    actual = np.frombuffer(raw, dtype=dtype).reshape(stop - start, shape[1])
                    if not np.array_equal(actual, expected):
                        raise ValueError("Dense view did not preserve exact counts/observed mask")
    with np.load(target, allow_pickle=False) as saved:
        for key, value in axes.items():
            if not np.array_equal(saved[key], value):
                raise ValueError("Dense view changed input axes")



def prepare_dense_protocol(root, protocol_path, output, *, maximum_entries=80_000_000,
                           execution_limits=None):
    """Preserve every count/axis; never silently select fewer observations.

    Only explicitly requested autonomous NPZ comparisons use this adapter. The
    general sparse harness still forbids implicit densification. Original input
    and DNA artifacts are unchanged, and the source identity remains the same.
    """
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    path = (root / protocol_path).resolve()
    protocol = read_json(path)
    receipts = []
    for case in protocol['datasets']:
        source = (root / case['observation']).resolve()
        if case.get('identity'):
            raise ValueError('Dense conversion of identity-bound views requires an explicit new identity receipt')
        with ObservationReader(source) as reader:
            count = int(np.prod(reader.shape))
            if count > maximum_entries:
                raise ValueError('Explicit dense comparison entry limit exceeded; use CSR')
            target = output / case['id']
            target.mkdir()
            arrays = {k: reader.axes[k] for k in ('chromosomes', 'starts', 'ends', 'spot_ids',
                      'section_ids', 'gene_ids', 'reference_mask')}
            # Coordinates belong to the canonical host view; the existing
            # candidate whitelist deliberately excludes them at export time.
            arrays['coordinates'] = reader.axes['coordinates']
            total = _stream_dense_archive(reader, target / 'observations.npz', arrays)
            _verify_dense_archive(reader, target / 'observations.npz', arrays)
            from .artifact_storage import deduplicate_artifact
            deduplicate_artifact(target / 'observations.npz')
            meta = dict(reader.manifest)
            if meta.get('image_path'):
                meta['image_path'] = str(resolve_artifact(meta['image_path'], base=source.parent).resolve())
            for key in ('counts_file', 'counts_sha256'):
                meta.pop(key, None)
            meta.update(storage_format='npz', arrays_file='observations.npz',
                        arrays_sha256=sha256(target / 'observations.npz'))
            provenance = {'source_manifest': str(source),
                'source_manifest_sha256': sha256(source), 'shape': list(reader.shape),
                'counts_total': total, 'exact_counts_axes_masks_verified': True,
                'scope': 'Explicit bounded full input conversion for legacy baseline comparison; same physical sample'}
            for key in ('counts_file', 'arrays_file'):
                if key in reader.manifest:
                    artifact = local_file(source.parent, reader.manifest[key])
                    provenance[key + '_sha256'] = sha256(artifact)
            meta['source_files'] = {name: dict(item) for name, item in meta.get('source_files', {}).items()}
            for item in meta['source_files'].values():
                for key in ('name', 'path'):
                    if item.get(key):
                        item[key] = str(resolve_artifact(item[key], base=source.parent).resolve())
            meta['source_files']['autonomous_dense_source_manifest'] = {'name': str(source), 'sha256': sha256(source)}
            meta['selection'] = (meta.get('selection') or '') + '; exact full dense view for explicit legacy comparison'
            case['observation'] = str(write_json(target / 'manifest.json', meta))
            receipts.append(provenance)
    protocol['execution_limits'] = execution_limits or {'cpu_limit': 1, 'memory_limit': '8g'}
    target = write_json(output / 'protocol.json', protocol)
    write_json(output / 'receipt.json', {'source_protocol_sha256': sha256(path),
        'protocol_sha256': sha256(target), 'views': receipts, 'maximum_entries': maximum_entries})
    return {'protocol': str(target), 'receipt': str(output / 'receipt.json')}
