"""Describe paired H&E prediction changes on development data."""
from contextlib import ExitStack
from pathlib import Path
import math
import shutil
import tempfile
import zipfile

import numpy as np

from .artifact_storage import AXIS_KEYS, array_archive_paths, npz_headers
from .binning import BIN_AXIS_KEYS
from .util import sha256

CHUNK = 65536
EPSILON = 1e-6


def _equal_axes(left, right):
    lm, ld, la = left
    rm, rd, ra = right
    if (lm.get('observation_id'), lm.get('output_resolution', 'gene')) != (
            rm.get('observation_id'), rm.get('output_resolution', 'gene')):
        return False
    if la and ra and lm['axes_sha256'] == rm['axes_sha256']:
        return True
    keys = set(AXIS_KEYS)
    if lm.get('output_resolution') == 'bin':
        keys.update(BIN_AXIS_KEYS)
    with np.load(la or ld, allow_pickle=False) as a, np.load(ra or rd, allow_pickle=False) as b:
        return all(np.array_equal(a[key], b[key]) for key in sorted(keys))


def _blocks(archives):
    """Stream matching layouts. Disk-map transposed members when orders differ."""
    members = []
    with ExitStack() as stack:
        for path in archives:
            headers = npz_headers(path)
            archive = stack.enter_context(zipfile.ZipFile(path))
            for key in ('relative_cna', 'callable_mask'):
                h = headers[key]
                allowed_kinds = 'fi' if key == 'relative_cna' else 'b'
                if len(h['shape']) != 2 or h['dtype'].kind not in allowed_kinds:
                    raise ValueError('invalid_prediction_matrix')
                info = archive.getinfo(key + '.npy')
                stream = stack.enter_context(archive.open(info))
                members.append((h, stream, info.file_size - h['nbytes']))
        shapes = {tuple(h['shape']) for h, _, _ in members}
        if len(shapes) != 1:
            raise ValueError('different_prediction_shapes')
        size = math.prod(shapes.pop())
        all_fortran = all(h['fortran'] for h, _, _ in members)
        readers = []
        for h, stream, offset in members:
            if h['fortran'] and not all_fortran and size:
                # Consume the original NPY header as well, so NumPy maps the right strides.
                temp = Path(stack.enter_context(tempfile.TemporaryDirectory())) / 'matrix.npy'
                with temp.open('wb') as f:
                    shutil.copyfileobj(stream, f, length=1024 * 1024)
                matrix = np.load(temp, mmap_mode='r', allow_pickle=False)
                readers.append((matrix, None, None))
            else:
                stream.read(offset)
                readers.append((None, stream, h['dtype']))
        for start in range(0, size, CHUNK):
            n = min(CHUNK, size - start)
            block = tuple(matrix.flat[start:start+n] if matrix is not None
                          else np.frombuffer(stream.read(n*dtype.itemsize), dtype=dtype, count=n)
                          for matrix, stream, dtype in readers)
            yield block


def _state_changes(left, right, threshold):
    # As in the frozen evaluator, both exact threshold values are neutral.
    return int(np.count_nonzero(((left > threshold) != (right > threshold)) |
                                ((left < -threshold) != (right < -threshold))))


def _compare(section, arms):
    with_image, withheld = (arms.get(k, {}) for k in ('with_he', 'without_he'))
    if any(a.get('status') != 'completed' for a in (with_image, withheld)):
        return {'status': 'unavailable', 'reason': 'incomplete_pair'}
    for k in ('candidate_sha256', 'image'):
        if not with_image.get(k) or with_image[k] != withheld.get(k):
            return {'status': 'unavailable', 'reason': 'different_execution_identity'}
    paired = []
    for mode, application in (('with_he', with_image), ('without_he', withheld)):
        expected = sha256(section[mode])
        prediction = array_archive_paths(application['prediction'])
        if (application.get('observation_manifest_sha256') != expected
                or prediction[0].get('observation_manifest_sha256') != expected):
            return {'status': 'unavailable', 'reason': 'different_observation_identity'}
        paired.append(prediction)
    a, b = paired
    if a[0].get('signal_units') != b[0].get('signal_units'):
        return {'status': 'unavailable', 'reason': 'different_signal_units'}
    if not _equal_axes(a, b):
        return {'status': 'unavailable', 'reason': 'different_prediction_axes'}
    threshold = float(a[0]['cna_threshold'])
    if threshold != float(b[0]['cna_threshold']) or not math.isfinite(threshold) or threshold <= 0:
        return {'status': 'unavailable', 'reason': 'different_or_invalid_threshold'}
    both = changed = switched = mask_only_left = mask_only_right = nonfinite = 0
    absolute_sum = maximum = 0.
    for left, lm, right, rm in _blocks([a[1], b[1]]):
        mask_only_left += int(np.count_nonzero(lm & ~rm))
        mask_only_right += int(np.count_nonzero(rm & ~lm))
        common = lm & rm
        valid = common & np.isfinite(left) & np.isfinite(right)
        nonfinite += int(np.count_nonzero(common & ~valid))
        left, right = left[valid].astype(np.float64), right[valid].astype(np.float64)
        difference = np.abs(left - right)
        both += difference.size
        changed += int(np.count_nonzero(difference > EPSILON))
        switched += _state_changes(left, right, threshold)
        absolute_sum += float(difference.sum())
        maximum = max(maximum, float(difference.max(initial=0.)))
    return {'status':'completed', 'common_callable_finite':both,'with_he_only_callable':mask_only_left,
            'without_he_only_callable':mask_only_right,'nonfinite_on_common_mask':nonfinite,
            'changed_above_epsilon':changed,'changed_loss_neutral_gain':switched,'threshold':threshold,
            'mean_absolute_change':absolute_sum/both if both else None,
            'max_absolute_change':maximum if both else None}


def paired_prediction_changes(prepared, applications):
    sections = {}
    for sid, section in prepared['sections'].items():
        if section.get('pair', {}).get('paired_inputs_verified') is not True:
            sections[sid] = {'status':'unavailable','reason':'unverified_input_pair'}
            continue
        try:
            sections[sid] = _compare(section, applications.get(sid, {}))
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
            sections[sid] = {'status':'unavailable','reason':'unreadable_or_unmatched_prediction'}
    return {'scope':'Development diagnostic over paired candidate outputs on common callable entries; patient-level performance is evaluated separately.',
            'absolute_difference_epsilon':EPSILON, 'sections':sections}
