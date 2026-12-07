# Compact scientific artifacts

New candidate predictions use `prediction_layout: npz_shared_axes_v1`. The
prediction directory contains three files:

- `manifest.json`: exact payload and axis hashes, identity, units and provenance.
- `predictions.npz`: unchanged candidate numeric outputs; normally a hard link to
  the completed raw output. Unknown raw fields are filtered into a streamed copy.
- `axes.npz`: the six exact observation axes.

Always pass the manifest to `bioalgo.reference.load_arrays` or
`bioalgo.artifact_storage.open_array_manifest`. The latter is lazy and useful
when only a mask or axis is needed. Both read legacy all-in-one NPZ predictions.
Do not load only `predictions.npz` when axes are needed. Payload and axes are
independently hash-bound; sidecars cannot escape the manifest directory. Numeric
NPY member headers reject object arrays, duplicate fields, excessive expansion
and unexpected members. Release verification checks original raw output hashes,
all recognized output values/dtypes, and observation axis identity. Old/new
prediction layouts can be compared directly by `compare_archives` using their
manifest paths.

All visible files remain regular files. A hard link does not depend on another
pathname remaining present. Completed run artifacts with identical content can
share a run-local `.artifact-cache`; scientific receipts retain their original
paths and unchanged hashes. No history is retroactively rewritten. Unsupported
hard-link filesystems fall back to copies. Do not edit evidence in place.
Archiving with a tool that preserves hard links preserves the space saving;
ordinary independent copies may expand it. Sum unique inodes or use `du` to
measure allocated storage instead of adding all pathname sizes.

Dense candidate input export copies whitelisted NPY streams with a 1 MiB buffer;
it does not load the count matrix. Explicit sparse-to-dense conversion writes
and independently verifies row blocks, with all original counts, axes and masks
retained. This lowers transport/assembly memory; candidate algorithms and exact
scientific scoring still have their own memory requirements.

Round reports retain every case's full metrics, coverage and failure records.
By default detailed matrix/spatial/DNA figures are generated for at most 12
cases selected from input identities and family/scenario/reference groups,
independently of observed scores. Real and simulated cases share this budget.
The report records its render policy; omitted detailed figures are explicitly
marked. `render_round_report(detail_case_limit=None)` regenerates all detailed
figures when needed. Original prediction precision and scoring domains never
change because of visualization sampling.
