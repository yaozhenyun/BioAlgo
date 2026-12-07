# Real candidate execution and evaluation

`src/bioalgo/real_execution.py` connects a frozen candidate panel to isolated
real-input inference and the existing ST-CNABench task adapters. It makes no
network/model calls and does not download data.

The unified current-input protocol is `configs/real_benchmark_public_complete.json`:
20 GEO sections, the full DNA-paired P6 section, and all 12 QC100 SPATCH views.
Use `benchmark plan --protocol ... --candidates ... --output NEW_DIRECTORY`
to inspect compatibility, missing tasks, repeated section views and prediction
payload sizes without inference. `docs/PUBLIC_BENCHMARK.md` documents the 33-view
scope and the matching opt-in `configs/live_public_benchmark.yaml` configuration.
Prepared inputs and a successful plan are not completed biological evaluations.

## Autonomous live cycle

`configs/first_cycle.yaml` now selects
`real_benchmark_protocol: configs/real_benchmark_p6.json`.
The order in `src/bioalgo/live.py` is:

1. Resolve and hash the real protocol, observation data and supplied references;
   pin its Docker image. This happens before the first model request.
2. Run the existing research and two-branch development cycle. Only simulation
   development feedback is available for repairs. Real reference paths and
   labels are not passed to the developer or its evidence context.
3. Freeze the selected candidate code hashes and evaluate the simulation worlds.
4. Run those same selected candidates on the configured real dataset panel.
   Only whitelisted RNA input files and candidate.py enter each Docker mount.
5. Validate predictions, record resource measurements, export eligible sample
   profiles and invoke the declared task suite. Failed/incompatible methods
   remain in the planned denominator; missing evidence stays blocked.
6. Give the final critic a bounded real-result summary, separately from
   simulation results. Do not repair candidates after seeing these results.

The existing capped P6 input is 2,000 spots by 6,000 genes, with RNA-derived
calibration references. This historical default protocol predates acquisition of
the paired FACETS VCF and measures execution/resources only. New comparisons can
select `configs/real_benchmark_p6_full_dna.json` with CSR candidates to use the
complete P6 input and now-acquired bulk DNA reference. Configuration choice does not make public benchmark
data an unseen test set. Missing tasks produce a partial real report and
`completed_with_failures` in the enclosing live status.

No live model cycle was rerun merely to add this hook. End-to-end mocked-worker
tests verify stage order, critic visibility, no real-result repairs and no
inference replay on resume. They are explicitly orchestration fixtures.

## Explicit candidate panel

The current P6 full-section DNA protocol is `configs/real_benchmark_p6_full_dna.json`;
`configs/real_benchmark_p6_full.json` preserves the earlier pre-DNA plan.
It uses all 3,712 source tissue spots and 19,755 expressed uniquely mapped
autosomal genes, without the old 2,000/6,000 size caps. The original sparse
3,712-by-38,606 matrix and per-feature selection reasons remain available under
`data/st_cnabench/observations/P6_vis_rep1_full/`. Use the CSR candidate contract;
the legacy default NPZ live configuration remains on its original capped view.
The full and capped views are the same P6 sample, not separate biological
replicates. Neither RNA-derived calibration labels nor data completeness supply
independent tumor/CNA truth. See `docs/P6_FULL_INPUT.md`.

The complete prepared GEO input panel is now available as
`configs/real_benchmark_geo_complete.json`: 12 cSCC ST-array sections from four
patients and eight OV sections from eight patients. All 20 original prepared
sections are retained; the protocol does not downsample spots or genes further.
Run it with the same command below, substituting that protocol path and
`configs/candidates_streaming_reference_geo.json` for the engineering panel. It is a
public execution/descriptive panel until matched independent truth is obtained.

Patient identities are bound to observation manifest hashes in
`data/st_cnabench/identities/GEO/catalog.json`. They are recomputed from the
verified official GEO SOFT at freeze time. OV supplementary filename prefixes
such as `Pt1-1` and `Pt1-2` must **not** determine patient identity: GEO titles
identify these as Patient1 and Patient2. cSCC identity uses the explicit
`patient number` characteristic, crosschecked against its ST title.

Protocol cases may include `identity` and `partition` (`development`,
`evaluation`, or `unspecified`). Explicit partitions require source-verified
identity; placing sections of one patient in both development and evaluation
is rejected before Docker or model work. Metadata and identity files join the
frozen hashes and are checked again at completion. This protects declared
protocol partitions; it does not prove a public dataset was never seen in
model training or in an earlier user experiment. Legacy protocols without
identity remain explicitly unverified for partitioning.

Run within WSL from the project directory:

```bash
bash scripts/bioalgo.sh benchmark run-candidates \
  --protocol configs/real_benchmark_spatch_qc100.json \
  --candidates configs/candidates_streaming_reference.json \
  --output runs/CHOOSE-A-NEW-RUN-DIRECTORY
```

All protocol and candidate source paths are absolute or project-relative.
The output directory must be new; interrupted execution is not automatically
replayed. Live-stage recovery uses the existing Store artifact/fingerprint
rules, including raw binary predictions, TSV scores and resource captures.
Protocol files and actual observation/reference data hashes are checked again
at completion. A changed file or evaluator requires a new run.

Candidate entries declare `id`, `code_artifact`, `code_sha256`, `origin`,
`io_contract`, and optional string-list `arguments`. The explicit
`observation_conversion: "npz_to_csr"` permits a CSR candidate to consume existing
NPZ observations through the whitelisted CSR exporter; otherwise this mismatch
remains unsupported. All counts and genomic axes are retained, with no new
subsampling. Only all-assayed masks can use this format; masked observations
cannot silently become zero. Origin is carried into
predictions and resource manifests. Candidate arguments cannot override harness
input/output paths. Supported native pairings are:

| Contract | Observation | Candidate output |
| --- | --- | --- |
| `npz_v1` | Existing dense NPZ | predictions.npz |
| `bioalgo_csr_v1` | Canonical sparse H5AD view or existing NPZ exported as portable CSR | prediction.json plus verified binary arrays |

There is no implicit densification or algorithm replacement. The default live
developer contract remains NPZ. Selecting a CSR dataset for an NPZ candidate
records an unsupported pair, rather than pretending it ran. The explicit CSR
development route below now connects generation, simulation checks and real
execution using one candidate contract.

## Explicit sparse live-development route

`configs/live_sparse_benchmark.yaml` sets
`candidate_io_contract: bioalgo_csr_v1` and freezes the full QC100 Xenium 32um
protocol before model calls. The developer receives the binary input/output
specification in `src/bioalgo/live_sparse.py`, including bounded-memory reads,
hashes, index maps, filtering denominators and the reference-free baseline case.
This is an interface specification, not a supplied algorithm implementation.
Candidate records retain `io_contract` and `observation_conversion: npz_to_csr`;
the latter explicitly converts legacy simulated/GEO counts without dropping
entries or changing missing values to zero. Non-all-assayed masks are rejected.

```bash
bash scripts/bioalgo.sh run --config configs/live_sparse_benchmark.yaml \
  --run-id CHOOSE-A-NEW-LIVE-RUN-ID
```

The same generated candidate first runs on small simulations as portable CSR,
then on real sparse observations in Docker. For the unchanged simulation E1
evaluator only, the host creates a bounded dense scoring view from validated
binary predictions. This view is restricted to simulation-origin NPZ inputs
of at most one million entries. It restores omitted rows/genes as **uncalled**,
preserving the full denominator; it never densifies real inputs or enters the
candidate workspace. Simulation metrics currently score the primary relative
CNA output; optional real task sidecars are evaluated by the real suite.

Both binary outputs and retained index maps participate in stage artifact
hashing, so modified results cannot be silently reused on resume. Frozen real
references are still host-only; only the critic receives real results, after
candidate development ends. The new configuration does not replace historical
runs or the existing NPZ default, and does not establish API-generated success
merely by existing.

The supplied streaming reference panel is a **build-time engineering reference**,
with window 1 and window 9. It is not a published caller, a new runtime model
output, or a substitute for a selected live candidate. The SPATCH protocol uses
the full-tissue QC100 Xenium 32 µm extension, not the paper's exact ROI.

## Report interpretation and current limits

`result.json` retains every planned dataset/method pair, application status and
hash, per-task method inclusion/exclusion, suite hashes, and task-specific
numbers. It never emits an overall accuracy score. `api_calls` is zero because
candidate execution/scoring are deterministic, independent of the model calls
used earlier to develop a candidate.

Automatic exporters support sample CNA profiles, RNA-proxy profiles, published
DNA correlation, normal-control RMSE, measured resources, and optional tumor/
clone labels, called events and clone profiles. The optional families connect
seven further tasks; see `CANDIDATE_BENCHMARK_OUTPUTS.md`. A candidate must actually
emit the outputs; absent outputs remain unsupported and invalid outputs fail
their own tasks. CN-LOH still lacks allele-aware inputs in this RNA-only contract.
Protocols must explicitly account for missing evidence; no silent omission is
permitted. Published normal figure z-scores cannot supply raw RMSE.

GNU time measures the candidate Python process, including input verification,
inference and serialization, excluding host export and container startup.
Failed jobs with valid captures remain visible and are excluded from successful
runtime comparisons. Jobs without valid captures remain in the panel report.
Successful prediction feasibility and exported-profile availability are
distinct from biological correctness. The Python CLI returns code 2 for a
partial report; the Conda shell launcher can surface this as code 1 with a
generic error footer. Neither alone is evidence that candidate execution failed.

## Local execution receipt (2026-09-24)

`runs/benchmark-harness-spatch-qc100-20260924/result.json` records two successful
Docker applications on 49,822 Xenium QC100 32 µm grids and 4,774 mapped genes.
Both retain and call every input entry. Thirteen declared tasks yield two
completed (RNA consensus and resources), three blocked (unavailable matched
evidence), and eight unsupported (missing task-specific outputs/exporters).
There were zero model API calls and no new data downloads in this execution.

| Engineering reference | Candidate seconds | Peak RSS KiB | RNA-consensus PCC | Oracle maximum macro F1 |
| --- | ---: | ---: | ---: | ---: |
| RNAWindow1 | 36.82 | 933180 | 0.0053066895 | 0.3558000340 |
| RNAWindow9 | 37.42 | 933832 | -0.0118216007 | 0.3491058873 |

The scoring intersection covers 3,554 / 7,391 reference bins (48.09%). Code 0
means neutral **or uncertain**. Near-zero correlation does not support good
pattern recovery by these engineering references. These scores do not evaluate
an autonomously generated bioalgo method, independent DNA accuracy, or WGD.
The maximum-F1 threshold sweep is an evaluation oracle, not a fitted deployment
threshold. Its host-side scoring time is separate from the candidate seconds.

The original result SHA256 is
`635c2fff790a70d25a96cc3625db5797220950740d306d7d8974ad0c9be853c3`.
Its exact evaluator source was preserved in the separate
`runs/benchmark-harness-spatch-qc100-20260924-code-receipt/` directory, with every
source file verified against the pre-run hashes. Original artifacts remain
unchanged. Subsequent harness calls now save their own code snapshot at start.
The original aggregate summary used a DNA-specific coverage key; the detailed
RNA result contains the correct 48.09% denominator. Future critic summaries
carry the separately named RNA coverage and oracle policy explicitly.
