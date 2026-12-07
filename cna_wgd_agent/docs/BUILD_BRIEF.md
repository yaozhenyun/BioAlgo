# Build a Task-Driven CNA/WGD Research Agent MVP

You are the lead engineer building a new, executable research-agent system.

## 0. Mission and working mode

Build a task-driven algorithm-development system for joint CNA and WGD inference from spatial transcriptomics and H&E.

Work in the current `cna_wgd_agent` project. Verify the actual working directory before writing. This is a fresh project: do not import the old `cna_agent` database, P1 implementation, historical results, or old role instructions. Preserve unrelated files. Resolve applicable repository instructions, but do not assume that old project restrictions apply here.

Codex is the implementation assistant for this build. The delivered application must run as ordinary Python software using a configurable model API. Runtime must not require Codex CLI, ChatGPT browser automation, or manually copying outputs between chats.

Retain three distinct concepts:
- Development tasks: work such as implementing patch extraction or improving a count model.
- Candidate implementations: competing solutions and their revision histories.
- Evaluation tasks: fixed scientific questions used to assess submitted predictions.

Do not equate one development task with one permanent agent, or one completed task with a supported scientific hypothesis.

Deliver a working vertical slice before expanding the system. Do not deliver only a plan, schemas, TODOs, prompts, or unexecuted code. The goal is a usable research system, not a claim that a superior CNA/WGD method has already been discovered.

## 1. Architecture and implementation priorities

Use Python, a CLI, SQLite for structured state, and ordinary files for large artifacts. No web application, microservices, distributed queue, or external observability account is required.

Prefer Deep Agents as the reusable worker harness for file tools, delegation, context management, and the model/tool loop. Use a deterministic Python orchestrator for task readiness, budgets, job state, candidate promotion, and resume behavior. Inspect current official documentation and the installed interfaces; pin the versions that actually work. Do not invent framework arguments.

Implement four reusable role configurations:
- Planner: task decomposition, dependencies, priority, and bounded replanning.
- Researcher: task-specific literature/code discovery and evidence extraction.
- Developer: competing designs, implementations, and focused repairs.
- Critic/Reporter: interpretation of evaluator outputs and evidence-linked reporting.

Roles are instantiated as needed. The same role can handle many tasks. Ordinary evaluation, file checks, metric calculation, and job polling should not require LLM calls.

Keep the worker implementation replaceable. Keep scientific evaluators independent of the model provider and the worker SDK. Avoid unnecessary abstraction, but do not embed the entire application in one prompt or one agent session.

Create a dedicated project environment. Do not install into Conda base or alter existing scientific environments. Dependency installation in the new environment is authorized. Candidate dependency changes must go through a separate environment-build step, not silently mutate shared environments during evaluation.

Build in this order:
1. Core contracts, state persistence, and executable offline workflow.
2. Source ingestion/retrieval and source-backed simulation specifications.
3. Gene-count simulators and working scientific evaluators.
4. Live model/tool worker and two-candidate development cycle.
5. One real-data intake/application and an external baseline adapter.
6. Integrated report, resume tests, and concise documentation.

A blocked source, dataset, model call, or external dependency must not stop unrelated work. Keep blockage local and explicit.

## 2. Model connection and credentials

Read credentials only from environment variables:
`LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`.

Suggested non-secret defaults:
`LLM_BASE_URL=https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1`
`LLM_MODEL=glm-5.3`

A previous Responses-compatible text request succeeded. Current credentials, model availability, native tool calling, structured outputs, streaming, and vision remain unverified.

Implement a provider adapter and a capability check that actually exercises:
model action request -> harmless local tool execution -> tool-result return -> final model response.

Validate response status and extract assistant-visible text; do not treat reasoning summaries as final task outputs. Retain tool calls through the supported protocol rather than discarding them during text extraction.

Do not assume that a custom Responses endpoint is automatically compatible with every SDK feature. If native tool calling is unavailable, implement an explicit, tested JSON-action adapter or mark the live worker unsupported. Clearly label the adapter/backend used. Never substitute scripted responses and report them as live agent success.

Use bounded timeouts and retries. Distinguish authentication, quota, unsupported capability, network, and model-output errors from algorithm failures. Record request count, reported token usage, returned model identity, and latency. Do not infer monetary cost without an actual pricing configuration.

Never write keys to source, prompts, logs, notebooks, or configuration examples. Redact secrets in exceptions; disable optional external tracing by default. Do not pass model credentials to candidate processes. Only transmit approved task descriptions, code, and bounded summaries; do not upload raw patient data or images without an explicit policy allowing it.

## 3. Task graph, candidate history, and state

Define typed, serializable records for:
`TaskSpec`, `CandidateSpec`, `DatasetSpec`, `ExperimentResult`, `ReviewDecision`, `SourceRecord`, and `EvidenceRecord`.

Each TaskSpec should contain:
- ID, question, parent task, and dependencies;
- input artifacts, output contract, executor role, and evaluation IDs;
- source/evidence references and allowed information tier;
- budget, execution status, scientific outcome, and revision links.

Use separate status dimensions:
- Execution: pending, ready, running, completed, failed, blocked, cancelled.
- Scientific outcome: supported, unsupported, inconclusive, not evaluated.

Negative or inconclusive experiments can complete successfully. Reporting must not wait for positive findings.

The Planner proposes changes; the orchestrator validates them. Detect cycles, missing dependencies, invalid transitions, missing artifacts, and exhausted budgets. A TODO list alone is not a validated task graph.

Represent revisions as new task/candidate versions. Keep the dependency DAG distinct from candidate ancestry and from the outer research loop. Store exactly which code, inputs, configuration, and evaluator version produced each result.

Persist events incrementally. Resume completed stages without blind reruns. Use stable job IDs and artifact validation before treating an interrupted external job as complete or launching it again. Log an interrupted model request as having unknown completion when appropriate; retries may duplicate cost.

Initial configurable limits for the live engineering demonstration:
- 8 active research tasks;
- 2 concurrent workers;
- 2 distinct implementations for the first selected algorithmic subtask;
- 2 repair attempts per candidate;
- 1 evidence-driven replanning round;
- 24 model requests across all roles, subagents, and repairs.

These are adjustable engineering budgets, not scientific standards. On exhaustion, checkpoint and report. Do not weaken the scientific question merely to force a pass, and do not loop indefinitely.

## 4. Expandable knowledge and evidence system

Build an expandable knowledge system, not a closed collection of a few papers. The initial sources below are seeds, not a whitelist. Start fresh without importing the previous project database.

Allow broad discovery across:
- expression-based and spatial CNA inference;
- continuous and discrete states, segmentation, references, mixtures, allele information, and finer copy states;
- WGD biology, historical-event definitions, absolute scale, observation models, and validation;
- H&E representation, registration, pathology features, and multimodal fusion;
- count simulation, spatial organization, tumor evolution, and transcriptional confounding;
- relevant statistical learning, optimization, uncertainty, and identifiability;
- datasets, benchmark protocols, baseline software, and negative results.

Relevant methods need not have CNA in their titles. Broader knowledge does not authorize silently adding new predictor inputs such as matched DNA or allele counts.

Implement three layers:
1. Source registry/cache: papers, supplements, official code, documentation, and dataset records.
2. Structured evidence/method records: claims, assumptions, equations, input requirements, algorithms, parameters, limitations, and precise locators.
3. Task evidence packages: bounded, relevant excerpts and summaries supplied to workers, with links to inspect the underlying context.

Do not impose a small global paper-count limit. Bound individual retrieval rounds, downloads, and prompt context instead. Do not require exhaustive literature review before the first engineering execution.

Support ongoing task-triggered expansion. A source should record why it was added and which decision it informs. Retrieve alternative mechanisms and counterevidence where relevant, not only support for the current candidate. Record unresolved disagreements instead of silently reconciling them.

Use a simple replaceable local index, such as SQLite full-text search, initially. Embeddings/vector search are allowed later when useful, but are not a prerequisite. Do not repeatedly audit the whole corpus.

Implement at least one literature-discovery adapter using a documented public metadata endpoint without requiring another paid key, where accessible. Add direct official-URL ingestion and local PDF ingestion. Check endpoint documentation. A local-only fallback must be labeled offline; fabricated model-generated citations are not search results.

For each source, preserve DOI/identifier, URL, version or commit, access state, inspected scope, and applicable license. Distinguish metadata discovered, abstract inspected, full methods inspected, code inspected, and locally reproduced. Separate author claims, project interpretations, and local experimental findings.

For consequential equations or simulation details, inspect methods, supplements, or code. Preserve normalization and parameterization conventions. Do not turn an abstract or unverified summary into an implementation specification.

Seed sources:
- Local benchmark paper: `sources/papers/s41467-026-77500-5_reference.pdf`
- Benchmark DOI: `10.1038/s41467-026-77500-5`
- Benchmark repository: `https://github.com/YangLabHKUST/ST-CNABench`
- Benchmark documentation lead: `https://cnadocs.readthedocs.io/en/latest/`
- SpaCNA paper: `https://www.nature.com/articles/s41467-026-72284-0`
- SpaCNA repository lead: `https://github.com/XiDsLab/SpaCNA`
- Additional primary WGD, simulation, image, and modeling sources discovered as tasks require.

Verify paper-to-repository links and current redirects; do not identify a repository by package name alone. If the local PDF is absent, record that and try an authorized publisher source. Do not assume conversation attachments are accessible from the local runtime.

Store simulation recipes with explicit provenance labels:
`SOURCE_REPRODUCTION`, `SOURCE_INSPIRED_ADAPTATION`, `PROJECT_EXTENSION`, or `ENGINEERING_FIXTURE`.

Knowledge may grow between rounds. Freeze the evidence snapshot used for each candidate comparison. Do not place private evaluation labels, sealed-case answers, or selected test outcomes in developer-accessible retrieval. Public benchmark cases already inspected are development evidence, not newly sealed independent tests.

Keep infrastructure small; do not artificially restrict scientific coverage.

## 5. Tools, environments, and controlled execution

Reuse framework file reading/editing/search tools. Bind each worker to a unique session and workspace. Check effective tools and permissions rather than assuming an empty configuration disables defaults.

Implement an environment registry and job tools:
`submit_job`, `get_job_status`, `read_job_log`, and `cancel_job`.

Use explicit environment selection, for example `conda run -p <approved_prefix>`, rather than persistent interactive activation. The runtime, not the model, resolves approved environment and workspace IDs to actual paths.

Record interpreter, argument list, working directory, exit code, elapsed time, and artifact paths. Save complete logs and return bounded excerpts. Handle timeouts and descendant-process termination. Use deterministic polling rather than repeated LLM status requests.

Provide a container execution option with resource limits and restricted mounts. Candidate code must not receive evaluation truth, model credentials, or writable access to the evaluator. Read-only truth is still readable: private truth must not be mounted at all.

Candidate execution should not have network access by default. Source retrieval and approved dependency installation use separate controlled steps. Treat downloaded text as untrusted content and do not execute source-bundled code merely because a paper links it. Inspect code and licenses before approved reuse or execution.

Local development execution is permitted only with an explicit opt-in. Document that Conda, subprocesses, virtual paths, and working-directory restrictions are not security sandboxes. Never silently fall back to unrestricted host execution. In local mode, claim only the isolation actually enforced.

Do not send large matrices to the LLM. Provide dataset-summary tools and saved artifact references. A generated PNG, a successfully decoded PNG, human review, and model visual inspection are distinct events. Only report model visual inspection if the configured model endpoint actually supports and receives images.

## 6. Observation and prediction contracts

Define a common observation manifest and PredictionBundle that preserve spot/sample/clone IDs, genomic intervals/build, coordinate units, transforms, information tiers, and missingness masks.

Primary target information is ST counts, genomic annotation, coordinates, and actual H&E when available. Supplied-reference and reference-free operation are separate conditions. Allele-assisted or DNA-assisted inference must be explicitly separate tiers, not hidden additions.

PredictionBundle should allow:
- continuous relative CNA signals and segments;
- optional absolute total/allele copy states;
- tumor scores/labels;
- clone assignments, mixtures, and clone profiles;
- WGD scores/labels and their prediction unit;
- uncertainty, callability, and rejection information.

Unsupported fields must be explicit. Do not force every method into only gain/reference/loss. Do not equate relative RNA shifts with measured integer copy number, or a fitted mixture weight with measured cell fraction without the required model justification.

Do not inherit the old P1 minimum-reference counts, fixed K, state centers, or output guards as universal scientific rules. Candidate requirements must be explicit, justified, and tested. Evaluators validate the declared contract, not one old method's assumptions.

## 7. Simulation module

Implement executable gene-level integer-count simulation, not only prepared log-ratio arrays. Separate biological truth, observation generation, and evaluator targets.

### A. Literature-based recipe: `spacna_like`

Have the Researcher extract the actual inspected SpaCNA simulation logic: spatial layouts, CNA-related count generation, empirical parameter sources, noise/dropout, shared/private events, and tumor-normal mixtures.

Resolve the negative-binomial dispersion convention from the paper/code. Link each implemented component to a source locator. Keep exact-reproduction and reduced smoke configurations separate.

If empirical parameters or code details are unavailable, run a clearly labeled synthetic-parameter fixture or source-inspired adaptation. Do not call that a faithful reproduction.

Explicitly inspect and label truth-assisted adjacency, known clone counts, and other oracle settings. Reproducing an oracle experiment is allowed in a separate diagnostic tier; ordinary candidates must not receive those inputs. A truth-derived graph is not evidence that H&E learned a boundary.

### B. Project extension: `cna_wgd_extension`

Implement a separately documented world/observation model containing:
- absolute nonnegative integer allele copy counts and total copy number;
- a clone/event history with optional WGD;
- doubling of both alleles at WGD;
- subsequent gains, losses, and persistent allele loss unless an explicit event changes it;
- spatial clone layouts, multiple sections where needed, and mixed spots;
- gene-specific baseline expression and dosage response;
- transcriptional programs, cell-state effects, capture variation, and count noise.

Distinguish cell fractions from RNA-contribution weights. Define each target's scale and transformation. Do not pass true cellular mixtures to a predictor that is supposed to infer them.

Do not model WGD solely by multiplying normalized RNA by two. Do not define historical WGD solely from final ploidy. Separate molecule abundance, capture efficiency, and fixed-depth sampling so an accidental library-size difference cannot serve as the label.

Include small configurations for:
- no CNA/no WGD;
- focal and broad CNA without WGD;
- WGD followed by additional CNA;
- low depth, mixed spots, and reference contamination;
- transcriptional changes without genomic changes;
- informative, unrelated, and misregistered morphology;
- depth-matched WGD/non-WGD cases;
- a deliberately nonidentifiable observation condition.

For the nonidentifiable condition, construct equal allowed observations with different latent histories and test prediction consistency, not impossible perfect classification. This challenge defines an information limitation; it must not terminate all other model-development tasks.

Generate morphology through declared noisy phenotype assumptions with nuisance variation and overlapping distributions. Do not copy clone IDs or WGD labels into feature columns. Synthetic morphology vectors are not real H&E. Simple pixel fixtures may test image IO/registration, but are not validated pathology simulations.

Use independent random streams and separate calibration/training, development, and evaluation worlds. Do not leak labels through filenames, IDs, metadata, reference selection, or normalization. Report source parameters supplied as privileged information when applicable.

Start with small repeated-seed smoke runs, not a huge sweep. Different seeds within one generator do not establish generator-family generalization. Keep the simulator extensible to additional literature-derived families.

Store observables and evaluator-only truth separately. Validate event arithmetic, count properties, pairing, and observation boundaries before using recovery scores to compare candidates.

## 8. Real-data module

Implement a dataset registry and fetch/inspect/prepare adapters based on the benchmark paper and ST-CNABench. Preserve accession, study/patient/section identity, platform, availability, reference derivation, matching resolution, and eligible evaluation tasks.

Prioritize these leads:
- cSCC, `GSE144240`, and the official `P6_vis_rep1` processed demo for first intake;
- the registered human Slide-DNA-seq/Slide-seq pair, `PRJNA768453`, for subclone evaluation;
- prostate multi-section data, `EGAS00001006124`, as an access-dependent organ-wide lead.

Register the other paper cohorts without downloading all of them. Verify actual processed files and H&E availability; an accession is not a ready-to-run multimodal package.

Make one bounded acquisition attempt for the official P6 inputs. Inspect package size and contents; selectively acquire required members when possible. Default experimental-data transfer budget is 8 GiB after checking disk space, configurable by the user. Support resumption and record actual bytes. Do not impose the old 1-GiB cap or automatically request a publisher repack.

Do not fetch raw FASTQ/BAM, all nine baseline environments, or large pretrained encoders by default. Record exact missing resources/access requirements without bypassing restrictions. Safely inspect archives and reject traversal paths and untrusted executable serialization.

Separate expression, annotation, coordinates, H&E/transforms, reference-selection labels, and evaluation-only labels/DNA. The paper describes marker/SPACET consensus references for some cohorts; these are not tumor-classification ground truth. Trace the actual package rather than assuming correspondence.

Run supported real-data applications on acquired inputs. Perform genomic scoring only at a justified level. Bulk DNA may support an aggregate comparison; it must not be assigned as identical truth to every spot. Adjacent sections require explicit correspondence and uncertainty. DNA used as an inference prior is not automatically independent evaluation evidence.

If pairing or reference quality is uncertain, retain application results and a precisely labeled exploratory comparison where justified, without claiming independent accuracy. Missing data block only dependent tests. Never replace absent real data/images with synthetic content under a real-data label.

Prefer wrapping inspected ST-CNABench loaders/metrics rather than rewriting its entire pipeline. Pin commits, check licenses, and document any deviations. Add one real external baseline adapter, with execution conditional on its available inputs and approved dependencies.

## 9. Scientific evaluation: four paper tasks plus WGD

Implement five independent evaluator modules. They are evaluation dimensions, not five mandatory sequential development gates. Use known-array tests to make each evaluator executable even when real data or a candidate output is unavailable.

### E1: CNA profile fidelity

Evaluate continuous signal concordance, gain/loss recovery, altered-region overlap, reciprocal-overlap event matching, and boundary error. Add finer copy-state error when output units and truth support it. Evaluate cnLOH only for applicable information/output types.

Preserve the paper's metric definitions in a named reproduction mode. Mark project extensions separately. Paper-style Max F1 is an oracle-threshold diagnostic; also support thresholds chosen on development data and frozen for held-out evaluation.

Report coverage outside common-method intersections as well as matched comparisons. Boundary error must be accompanied by event-matching rate. Constant predictions and undefined correlations remain explicit.

### E2: Tumor classification

Separate reference-free and supplied-reference conditions. Report MCC, F1, sensitivity/specificity, and callable coverage. Preserve pathology, proxy, and derived-label provenance. Do not score calibration labels as independent truth. Spatial coherence is descriptive, not a stand-alone accuracy measure.

### E3: In-slice subclones

Evaluate both label agreement and clone-profile fidelity using ARI/NMI/V-measure, coverage, profile recovery, and branch-discriminative events. Define pure/mixed evaluation units and thresholds before viewing predictions.

Keep known-K oracle and ordinary inference modes separate. Document best-matching versus one-to-one clone matching; do not hide unmatched/extra clones or treat best-matching scores as complete clustering accuracy.

### E4: Organ-wide structure/evolution

Evaluate cross-section clone consistency and profile organization. Real pathology grades are soft references, not observed ancestral relationships. Implement working multi-section consistency metrics and fixture tests.

Quantitative tree metrics require synthetic/independent tree truth, declared rootedness, and an explicit clone-matching procedure. If tree inference is not implemented or justified, report it as unsupported; do not manufacture a tree just to fill the report.

### E5: WGD extension

Explicitly choose the initial target unit: sample/section event status, clone-level WGD history, or mixed-spot WGD prevalence. Preserve these as different fields/tasks and define the target from the simulated history, not the predictor's output.

Report discrimination, sensitivity/specificity, calibration when probabilities exist, and coverage/abstention. Include trivial and library-size-only diagnostic baselines. Use multiple independent worlds/sections for sample-level evaluation; do not count one section's spots as independent patients. Single-class AUC is undefined.

Stratify results by depth, mixtures, transcriptional confounding, morphology assumptions, and identifying information. Real WGD accuracy requires suitable independent WGD evidence; do not invent WGD labels from the CNA benchmark paper.

### Shared evaluation rules

Keep all planned cases, failures, missingness, absent classes, and metric denominators. Missing predictions are not neutral/negative calls. Report conditional accuracy together with coverage and predeclared failure-aware utility when used. Do not create one arbitrary average rank across all five tasks.

Maintain matched RNA-only, RNA-plus-coordinates, and RNA-plus-coordinates-plus-image conditions where the candidate permits them. Keep reference information, tuning budget, and preprocessing matched, or label the difference explicitly.

Add small module evaluations for patch alignment, morphology/edge scores, and graph effects. Define whether the edge target is histology change, clone change, or a CNA-profile discontinuity; these are not interchangeable, especially in mixed spots.

## 10. First candidate-development cycle

Provide simple engineering/reference implementations to validate the infrastructure. Label them as such, not as agent-generated discoveries. Offline fixtures may provide known predictions for metric testing, but must never be presented as inferred results.

The first live cycle must:
1. Have the Planner create a small task graph from the CNA/WGD research goal.
2. Retrieve evidence relevant to one tractable algorithmic subtask.
3. Generate two genuinely separate candidate designs and implementations.
4. Execute both under comparable data, information, and resource conditions.
5. Run the frozen evaluator and save actual predictions.
6. Have the Critic interpret the actual metrics, failure cases, and limits.
7. Record one justified continuation, revision, integration, or stop decision.

Do not select a single candidate solely because it is easiest to code. Do not automatically prefer a larger neural model either. Dependency availability is a feasibility condition to manage, not a substitute for scientific comparison.

Candidate-generated code must actually be written and executed. LLM commentary, hard-coded predictions, and prewritten fixtures are not a live development cycle. Distinguish build-time Codex-authored reference code from runtime API-agent-generated candidates.

Connect the selected local task to end-to-end CNA/WGD objectives. Do not hard-code H&E edge pruning as the only possible multimodal architecture. A useful local score is not proof of downstream benefit; support subsequent integration tests.

WGD simulation and evaluation must work in the MVP even if the first learned candidate does not provide useful WGD predictions. Do not remove WGD merely because relative CNA is easier.

## 11. Harness customization, evaluation control, and human review

Use the SDK as an execution foundation, not an immutable scientific policy. Keep custom behavior in project modules rather than patching site-packages.

Provide independently switchable harness mechanisms:
- a basic worker configuration;
- evidence-preserving context that retains settings, information tiers, failures, and denominators;
- artifact-based completion checks;
- bounded feedback-driven replanning.

Check effective child-agent tools, prompts, budgets, and inherited configuration. Ensure request accounting covers actual child calls. The completion checker controls task registration; a final model message alone cannot mark an experiment successful.

Allow the Researcher to propose simulator/evaluator changes during setup. Freeze versions and configuration before candidate comparison. Changes create a new benchmark version and, where comparisons require it, comparable reruns; do not silently move the target during a run.

Keep development feedback separate from sealed evaluation. Do not give detailed sealed-test failures back to candidate workers and still call the next attempt independent. Local mode cannot claim stronger isolation than it enforces.

Human review should be sparse:
- approve the simulation/evaluation specification before a substantive scientific study;
- approve major new data/dependency permissions;
- inspect selected real-image examples and final biological claims.

Engineering demonstrations may proceed provisionally and must be labeled. Do not request approval after every file edit. Human morphology review is not genomic truth, and LLM critique is not a numerical evaluator.

Record costs and human interventions so harness variants can later be compared under matched budgets. Do not claim harness superiority or autonomous research efficiency from a single demonstration.

## 12. CLI, tests, artifacts, and final acceptance

Implement commands equivalent to:

```bash
python -m bioalgo doctor
python -m bioalgo sources search --query "spatial CNA simulation"
python -m bioalgo demo --offline
python -m bioalgo data fetch --dataset P6_vis_rep1
python -m bioalgo run --config configs/first_cycle.yaml
python -m bioalgo resume --run-id <id>
python -m bioalgo report --run-id <id>
```

`doctor` must distinguish offline package readiness, live API capabilities, scientific environments, and execution-isolation availability. Missing API credentials must not make the offline demo fail.

The offline demo must really generate counts/worlds, execute reference methods, evaluate supported outputs, persist state, and create plots without network or model credentials. Scripted model replies are allowed only as explicitly labeled orchestration fixtures. Validate all five evaluator interfaces on appropriate fixtures; tree inference may remain a separately declared optional capability.

If credentials and an approved backend are available, execute the bounded live two-candidate cycle. If not, report the exact blockage and tested command without claiming live success. After real-data acquisition, attempt the supported preparation/application path rather than stopping at a download manifest.

Test at least:
- task cycles, dependencies, budgets, and resume/idempotency behavior;
- source provenance, retrieval, and absence of fabricated citations;
- ID alignment, intervals, units, and masks;
- known-array metrics, rejected outputs, and absent classes;
- WGD event arithmetic and observation-equivalence cases;
- candidate/evaluator data boundaries and credential filtering;
- actual file editing, process execution, timeout/cancellation, and logs;
- artifact existence, image decoding, and HTML links.

Generate an HTML report containing task dependencies, candidate ancestry, source evidence, per-task results, simulation/real-data separation, failures, cost, and actual PNG figures. Distinguish observed RNA, fitted signals, category calls, and masks. Produce WGD scenario/evaluation plots and real-image overlays when supported. Do not replace numerical results with decorative illustrations or claim unperformed visual review.

Repository deliverables:
- `pyproject.toml` and a tested dependency lock or version record;
- `src/bioalgo/`, `configs/`, and `tests/`;
- `sources/`, `data/`, and `runs/` with sensible ignore rules;
- `README.md`, a concise `ARCHITECTURE.md`, and `BUILD_SUMMARY.md`.

Write all project content, prompts, comments, and reports in English. Use concise operational documentation rather than extensive administrative reports. Preserve useful partial work; a missing dataset must not trigger a complete restart.

In BUILD_SUMMARY.md and the final response, distinguish:
- software actually implemented and exercised;
- source-faithful versus source-inspired/fixture simulation;
- live API-generated candidates versus build-time references;
- real inputs acquired and analyses actually executed;
- implemented evaluators versus scientifically eligible validations;
- known limitations and the single most useful next development step.

Finish with actual output paths, commands, test results, and the HTML report location. Do not invent successful runs, downloads, model capabilities, scientific gains, or independent validation. Do not make another planning session a prerequisite for delivering the working MVP.