# Architecture

Current CopyKAT workflow: `copykat_campaign.py` orchestrates bounded research,
development, review and numerical evaluation. Since 2026-09-30 its fixed inputs
live outside historical `runs/`; `frozen_assets.py` resolves declared legacy path
fields at read time while preserving source manifests and full receipt checks.
See [current project layout](docs/PROJECT_LAYOUT.md). The sections below also
describe earlier MVP modes retained for historical compatibility.

`bioalgo` is a Python CLI. SQLite stores versioned records, validated task dependencies, stage checkpoints and append-only events. Files store count matrices, source caches, code, predictions, full job logs and reports. The project is fresh: no older project database or implementation was imported.

## Separation of responsibilities

- `contracts.py` defines serializable task, candidate, dataset, experiment, review, source and evidence records. Execution status and scientific outcome are separate dimensions. A negative experiment may complete successfully.
- `state.py` validates task graphs before registration, applies legal transitions and checks completion artifacts. Revisions use new IDs. Task dependencies, candidate ancestry and research-loop decisions are separate records.
- `orchestrator.py` runs trusted offline references deterministically. `live.py` orchestrates Planner, Researcher, two Developer designs, frozen numerical evaluation and Critic. `workers.py` holds reusable role configurations; no permanent agent is tied to a task.
- `provider.py` adapts a Responses endpoint to the installed Deep Agents interface. A verified native tool roundtrip is preferred. An explicit JSON-action adapter is independently exercised with protocol fixtures. No scripted reply is substituted in a live run.
- `knowledge.py` implements public metadata discovery, local PDF/URL ingestion, source/evidence records, SQLite FTS and immutable bounded evidence snapshots. Retrieval content is untrusted. Inspected public benchmark results are development evidence, not sealed tests.
- `simulation.py`, `reference.py` and `evaluators/` do not depend on the model provider or Deep Agents SDK. The simulator separates allele/event history, observation generation and evaluation targets.
- `execution.py` manages approved environments and stable jobs. `datasets.py` acquires/prepares/applies real inputs; `baseline.py` conditionally wraps the inspected CopyKAT interface.
- `reporting.py` renders actual numerical PNGs and an artifact-linked HTML report. Image generation, decoding, human review and runtime-model visual inspection are separate recorded events.

## Data boundary

Public simulation observations contain integer gene counts, opaque spot/gene/section IDs, genomic intervals, coordinates, declared reference information, observation masks and declared synthetic morphology when requested. Private artifacts contain clone fractions, allele copies, event histories and evaluation labels. Real observation preparation uses the acquired matrix, pinned gene annotations, image/coordinate transforms and explicitly derived references. It does not invent independent genomic truth.

Runtime candidates receive a freshly exported directory containing only their code and the approved observation fields. The first live comparison is RNA with supplied reference information; coordinates, image features, cell fractions, allele measurements, DNA, scenario metadata and evaluator truth are excluded. Candidate output NPZ files are loaded with `allow_pickle=False`, assigned the original IDs and validated for units, dimensions, masks, alignment and finite callable values. Missing output fields remain unsupported.

Docker jobs receive read-only code/observation mounts and one writable output mount, no private truth mount, no network, a read-only root filesystem, resource limits and a credential-filtered environment. Docker images are built in an explicit separate step and registered by content ID. No dependency installation occurs during evaluation.

Explicitly opted-in local execution uses a filtered subprocess environment, timeouts and descendant termination. It is **not** a sandbox: working directories, Python virtual environments and virtual file tools do not prevent host filesystem/network access. No silent local fallback exists. Offline references are trusted build-time code executed in process; this is not a claim of adversarial sealed isolation.

## Persistence and budgets

Stage keys include input/configuration/code fingerprints; completed stages resume only after artifact hashes validate. A changed artifact or code version requires an explicit new run/revision. Stable external job IDs include code, environment, arguments and input fingerprints. A restarted process with unknown completion is not automatically relaunched. Cooperative cancellation can reach a still-supervised job; stale ownership remains explicit.

Model request starts are persisted before transport, finishes preserve reported usage, returned model and latency, and unfinished requests retain unknown-completion status. A single provider ledger accounts for every actual model request, retry, role and enabled child. Optional external tracing is disabled. No monetary cost is inferred without a pricing configuration.

The default live budget allows eight active tasks, at most two workers, two separate candidates, two repairs per candidate, one evidence-driven replanning decision and 24 requests. Sequential scheduling is permitted within that concurrency ceiling. Detailed repair feedback is development-only. After final evaluation, a revision decision starts a new benchmark/comparison; inspected outcomes cannot remain independent sealed tests.

Missing credentials checkpoint before any model call and can be resolved before resuming the same unchanged run. A capability probe actually attempted and failed is a frozen stage: run `doctor --live` after fixing the provider, then start a new run ID for a fresh budgeted probe. Interruption or scientific failure never becomes scientific support by status alone.

## Scientific scope

See `docs/SIMULATION_SPEC.md` for event arithmetic, count parameterization, reference conditions, morphology assumptions, observation equivalence and source-inspired deviations. E1–E5 are independent evaluation interfaces. Known-array fixtures establish metric implementation behavior; they are not biological validation. Matched scenarios sharing a seed share nuisance draws. Different seeds within one generator do not establish generator-family generalization.

Build-time references estimate relative RNA shifts, tumor scores and data-selected clone profiles. Their thresholds and clustering choices are engineering choices. They do not measure integer copy state, cell fraction, historical WGD or phylogenetic trees. The initial WGD task targets section event history; cohort diagnostics preserve nesting and abstention. Substantive scientific studies require specification review beyond this provisional engineering demonstration.
