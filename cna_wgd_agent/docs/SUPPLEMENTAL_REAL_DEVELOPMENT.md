# Supplemental real development stage

A new multimodal or four-patient campaign can prospectively declare additional
source-verified development data with a separate execution budget:

```yaml
supplemental_real:
  protocol: data/supplemental/fresh-protocol.json
  maximum_dense_entries: 160000000
  candidate_execution_limits:
    memory_limit: 16g
    cpu_limit: 2
  candidate_timeout_seconds: 1800
```

These are illustrative paths. Choose a fresh protocol and an explicit entry
ceiling sufficient for its complete matrices. A larger positive entry ceiling
is permitted; exceeding it fails preparation instead of downsampling. Memory
limits still use the execution backend's validated resource policy. Primary
preparation keeps its existing 80-million-entry ceiling and primary execution
uses its separately declared resources (normally 6g and two CPUs).
Multimodal output archives use a shape-derived budget of the larger of 128 MiB
and nine bytes per input matrix entry plus 16 MiB, bounded by 4 GiB. This permits
complete float64 signals and boolean masks for large supplemental matrices;
primary matrices at or below 80 million entries retain the same numeric budget.
Legacy `npz_v1` retains its original 1 GiB output ceiling.

Do not reuse `research_synthesis` for this new contract. The controller rejects
that combination and requests a fresh synthesis. No old manifest is rewritten.

The preparer verifies original donor/section identities, matched DNA provenance,
all counts, axes and assayed masks. Complete dense views have source and derived
SHA256 bindings and explicit identity-derivation receipts. Their source and
derived artifact inventory is bound into the campaign event chain. Candidate
containers receive only inference inputs, not identities, acquisition metadata,
DNA or host paths. Rows with unavailable geometry retain their real RNA and
`spatial_valid_mask`; coordinate-only probes check that arbitrary placeholders
do not affect the result.

Every candidate that passes mandatory input semantics, including the seed, runs
on all supplemental regions using exactly its primary-stage code bytes. Only
sanitized public summaries enter current feedback, selected-parent feedback,
archive summaries and planning facts. `/supplemental_complete` is a separate
execution/scoring target. It requires successful valid nonempty scoring and
resource evidence for every planned region. Low accuracy or low callability is
reported; neither is compared with an invented supplemental threshold.

The primary four-patient, simulation, reference-free and H&E scientific gates
and search merit are unchanged. Supplemental results remain public development
evidence. Multiple regions from a donor do not create independent patients, and
bulk DNA does not establish spot-level CNA, absolute copy or historical WGD.

A candidate can enter fresh qualification only after primary development gates
and supplemental completion both succeed. Before release, the controller
reopens sealed supplemental preparation and application receipts, verifies
original resource/candidate/source bindings, and independently recomputes scores
from saved predictions. A disagreement, altered receipt or incomplete evidence
prevents release. The recomputed evidence is retained in `qualification.json`.

The controller tests use explicit synthetic orchestration fixtures. They do not
claim that server inputs have been prepared, any model has run, or an algorithm
has met scientific qualification.
