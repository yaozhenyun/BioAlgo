# CopyKAT-targeted autonomous campaign: implementation in progress

Historical implementation notes below describe the initial2026-09-25 setup.
For the current five-round limits and later harness changes, see
[COPYKAT_HARNESS_REVISION_20260927_A8.md](COPYKAT_HARNESS_REVISION_20260927_A8.md)
and configs/copykat_autonomous.yaml; the old unbounded-round configuration is
no longer in use. Scientific acceptance and the independence definition remain.

This is the contract for a new campaign, not a claim that it has already run or
produced a superior algorithm. Preserve all previous runs and their protocols.

## Definition of independence

Before the campaign, Codex may implement/test the framework, prepare inputs and
run the fixed baseline. At formal launch, freeze code, role instructions, policy,
reference parameters, source evidence, execution image and resource limits.
After launch, Codex may only observe status and inspect the terminal result.
No operator messages, candidate edits, prompt changes, threshold changes,
predecessor choices or selective restarts are permitted within that claimed run.
A framework failure remains a failed run, not a success repaired invisibly.

Model-controlled decisions must use the predeclared action schema and be recorded
in the journal. Models cannot edit the evaluator, baseline, truth, input datasets,
release verifier or campaign policy. Network recovery is bounded and automated;
it does not permit external scientific guidance. Provenance checks are evidence
of the recorded process, not cryptographic proof against an adversarial operator.

## Roles and experiment management

1. Researcher: literature-backed competing hypotheses, assumptions and failure
   modes. Output a research brief; no predictions or evaluation decisions.
2. Experiment manager: choose a recorded parent and a testable hypothesis from
   the candidate archive. Distinguish correctness repair, mechanism refinement
   and exploration. Never overwrite the best candidate with an unevaluated one.
3. Developer: implement exactly the proposed experiment as candidate code and
   design notes. Has no private expression matrices or DNA labels.
4. Code reviewer: reproducible contract/correctness blockers, no numerical
   certification and no direct candidate edits.
5. Deterministic executor/evaluator: Docker execution, masks/domain checks,
   synthetic truth scoring and aggregate public P6 comparison. Not an LLM role.
6. Performance analyst: diagnose recorded outcomes and uncertainty, separating
   execution bugs from statistical failures. Cannot change acceptance rules.
7. Deterministic release verifier: replay frozen delivery bytes; only actual
   measured gates may declare success. No later manual algorithm polishing.

A failed engineering experiment returns to repair of its own parent; a valid but
worse scientific experiment stays in the archive, while the manager can select
the incumbent or another recorded branch. Repeated equivalent proposals trigger
an automatic alternative-hypothesis decision. Every selection has provenance.

## Fixed scientific objective

`copykat_protocol.py` defines the policy. CopyKAT 1.2.5, pinned official image and
parameters, is the actual comparator. No pooled-v4 proxy is accepted as CopyKAT.
Its native score is not a log2 fold change: use Pearson and signed gain/loss AUC
on identical baseline-owned calls. Do not use cross-method amplitude RMSE/F1.

Both empirical simulator families and all ten v2 scenarios must be represented.
Average each world equally, and require improvement separately in each family:
PCC and mean gain/loss AUC each improve by at least 0.005. Negative controls use
candidate-unit log2 RMSE <=0.20 and altered fraction <=0.10 at fixed |log2|>0.25.
Pure global-WGD ambiguity is a consistency/abstention requirement, not a demand
to infer historical WGD from identical RNA observations.

On P6 matched DNA, PCC and mean gain/loss AUC each improve by at least 0.005;
neither individual AUC may regress. Candidates must cover every CopyKAT-called
comparison entry and >=95% of the full eligible input. Missing baseline cases,
undefined required positive-case metrics or failed execution cannot be dropped.
Normal calibration spots are excluded from the comparison population.

P6 is repeatedly used public benchmark selection, not independent patient
validation. A successful campaign establishes the fixed simulated/P6 objective,
not universal superiority, clinical utility, absolute ploidy or historical WGD.

## Professional workflow references

- [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents): explicit orchestrator/worker and evaluator/optimizer responsibilities, with verifiable feedback rather than unrestricted conversation.
- [Sakana AI Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2): experiment-manager-led search over hypotheses and experimental branches. We borrow this organizational idea; no claim of porting or reproducing its whole system.

## Completion evidence still required

Prelaunch implementation checks on 2026-09-25 now include complete-JSON feedback
with all numerical evidence retained, bounded repeated API-error feedback, and
model-submission validation isolated from source-seal failures. Incomplete
CopyKAT preparation attempts require a fresh Docker terminal-state inspection
before another attempt can launch; missing observation is not terminal evidence.

The frozen P6 scorer has been exercised against the saved a7 prediction in
`runs/copykat-autonomy-preflight-20260925/a7-fixed-domain-check/result.json`.
Both methods use 5338 bins, 2169 retained nonreference spots and 4560 genes.
a7 PCC/Macro AUC are 0.116454/0.631695, versus CopyKAT 0.130675/0.702763;
a7 full eligible coverage is 0.772108. This is a scorer check and a failing
starting point, not a new qualified candidate. CSV round-trip precision is
preserved, and recomputed baseline metrics must match the frozen comparator.

The CLI now routes `mode: copykat_autonomous` to the separate CopyKAT controller.
`configs/copykat_autonomous.yaml` names the official development panel, frozen P6
domain, a7 starting candidate, pinned Docker image and unbounded research rounds.
This configuration is not evidence that a formal campaign has started. The new
manager is tested through the installed DeepAgents graph with fake transport:
it can read the archive and submit a validated experiment, but cannot edit code,
execute a shell, or delegate. Two-round controller fixtures exercise failed-gate
feedback, model-selected parent ancestry, release gating and source-change
rejection. Coupled WGD tests generate genuinely identical public inputs with
different evaluator-only historical labels and reject inconsistent predictions.

The release verifier now checks actual Docker application evidence and recomputes
all development and qualification world metrics plus the fixed P6 comparison.
Delivery replay covers both synthetic families and the full P6 input. A failed
or inconsistent candidate replay returns to measured repair feedback without a
release; provenance corruption remains a terminal infrastructure error. Complete
numeric feedback is available in read-only feedback.json, including consumed
validation and analyst reports. Three valid refinements without improving the
incumbent require a model-proposed exploratory experiment.

The public research package is frozen under
`runs/copykat-autonomy-preflight-20260925/research/manifest.json`; official excerpts
are verified against CopyKAT commit 01924c0999bb660064da8d3e1561615ac6efb76f.
The first combined setup audit, `setup-a1.json` in the same preflight directory,
verified research, simulation reference, real comparator, both Docker images and
the seed code. The development panel was still preparing; credentials were not
present in that process. No model request was made by the setup audit.

Before formal launch, finish the full official panel, resolve the approved
credential loading method, perform the bounded live provider preflight and run
the remaining launch checks. Fixture success is not evidence of an algorithm
beating CopyKAT. The proposed recovery of the user-provided credential from this
task's transcript was rejected by automatic approval review; it requires an
explicit user authorization before that method may be used. No such extraction
or live preflight was executed by the rejected command.

`runs/copykat-autonomy-preflight-20260925/candidate-runtime-a1/result.json`
records an actual Docker run of the unchanged a7 seed on a full v2 CNA world
under the new 6 GiB/2 CPU limits. `check_application` verified the executed code,
input allowlist, container boundary, raw output and canonical prediction. This
is a successful runtime/provenance preflight, not a candidate improvement.

The full v2 input exceeds the old semantic-probe size limit. The controller now
creates a deterministic 48-row public simulation view, retaining all genes and
both supplied-reference/nonreference rows. This view is used only for contract
probes; development, qualification and real metrics still use complete inputs.
The actual Docker audit in `semantics-a2/result.json` passed all input semantics
and both RNA-identical/different-WGD consistency checks on the unchanged seed.
The earlier `semantics-a1` preflight failed manifest validation before any
candidate job; its directory remains preserved.

After a terminal qualified campaign, run `scripts/verify_copykat_delivery.py`
with its `--release` JSON and a fresh `--output` directory. This invokes no LLM,
verifies the original model submission against delivery bytes and the launch
seal/event chain, recomputes all qualification scores, and checks the three
persisted Docker replays. It cannot turn a failing gate into success. The CLI
rejects externally requested resume of a sealed CopyKAT campaign.

All 20 official development cases subsequently completed with process exit 0.
`runs/copykat-autonomy-preflight-20260925/setup-a2.json` reports ready with no
errors after checking the complete panel receipts/file hashes, research, real
domain, simulation reference, images and seed. This readiness result explicitly
records no credential in that preflight process and zero model requests.
The user subsequently authorized credential recovery and use. The live provider
preflight passed with four requests and 4,830 reported tokens.

The first sealed campaign, `autonomous-copykat-20260925-a1`, ran without operator
guidance and terminated during round six planning. It did not qualify an
algorithm. Its terminal report records 159 requests, 2,723,438 reported tokens
and one request with unknown completion. An invalid manager `repair` action
escaped from its submission tool as ValueError rather than a retryable model
submission error. Its artifacts remain unchanged; it must not be resumed or
represented as a successful autonomous run.

After that process exited, the framework was corrected to classify manager
proposal validation failures as model-output errors, without swallowing storage
or provenance failures. Automatic submission retries now receive the rejection
reason. No candidate, data, scoring policy or baseline was changed. Any new
campaign starts from the original configured seed under a fresh run ID and seal.

The current gate and native-score adapter are foundational work. Completion
requires a wired controller, real-data scorer, baseline preparation, autonomous
search/archive and release verification; passing their fixture tests; one formal
unintervened live run; and independent inspection showing the delivered algorithm
actually beats CopyKAT under this unchanged contract. None of those can be
substituted with a compatible input, mock worker, or green gate fixture.

## Bounded framework revision after the operator stopped round 36

The user authorized stopping `autonomous-copykat-20260926-a1` and inspecting
intermediate algorithms after termination to improve the framework. The process
exited 130; no campaign process/container remained. Existing evidence was not
rewritten. Its old status file may still say running because that version did
not catch KeyboardInterrupt. This is an interrupted campaign, not a delivery.

See `COPYKAT_CAMPAIGN_LESSONS_20260926.md` for measured generalization failures
and the historical-feedback defect. The new configuration caps research at five
rounds (framework rejects unlimited runs or bounds above ten), reuses 60 existing
worlds and frozen official CopyKAT outputs, and requires each development seed
to pass. Seeds 306007 and 306108 are consumed regression data, not held-out tests.
It permits one fresh qualification attempt; failure stops for external framework
review. The thresholds and real comparator are unchanged. Fresh qualification
uses seed 406007. Subsequent campaigns must reserve a different fresh seed.

The new starting code is the unchanged, unqualified round-028 model artifact.
This is a declared cross-campaign warm start; it is not an independently developed
from-scratch claim. Prompts now require parent/experiment/implementation consistency
and distinguish causal hypotheses from measured effects. Archived outcomes retain
per-seed failures. Codex may inspect a terminal bounded campaign and improve the
framework before the next launch, but does not guide candidate development inside
an active launch. Stopping at the round bound is a research failure requiring
diagnosis, never an automatic claim of success.

The first bounded launch `autonomous-copykat-bounded-20260926-a1` terminated
before round-one development (exit 2). It used five model requests and 50,910
reported tokens. A residual 5,000-character developer parent-summary limit
rejected the measured 5,545-character multi-seed summary. No new candidate was
developed and this is a framework failure, not a failed scientific experiment.
After termination the developer input was split into a 3,500-character decision
preview and a separate full `parent_summary.json`. The actual archived 62,985-
character feedback was exercised by `check_campaign_feedback_payload.py`; all
per-seed checks and numeric evidence were retained. Historical run artifacts
remain unchanged. The next run uses a fresh ID and the same five-round policy.

The second bounded launch `autonomous-copykat-bounded-20260926-a2` exited 2
after round-one development, semantics, ambiguity, real inference and real
scoring, at the analyst entry point. The campaign supplied `archive.json` but
the worker's analyst input allowlist still rejected it. This is a framework
failure, not a qualified delivery. It used 41 requests and 1,142,991 reported
tokens. After the process terminated, the allowlist and analyst reference
instructions were aligned. Real installed-graph tests cover reading both
archive and feedback in native and JSON-action modes, preserving the input
files and exposing only read tools plus `submit_analysis`; arbitrary initial
files remain rejected before any request. Historical evidence and candidate
code are unchanged. Seed 406007 was not consumed by this failed campaign.

## Terminal a3 diagnosis and next bounded harness

`autonomous-copykat-bounded-20260926-a3` stopped at five rounds with
`not_qualified`, process exit 2. It reported 263 model requests, 9,548,501 input
tokens and 187,798 output tokens (9,736,299 total); 17 requests had unknown
completion, so reported usage need not include their remote work. Only rounds 1
and 3 produced measurements; both regressed against their actual seed parent.
Rounds 2, 4 and 5 were generation, syntax or review failures. Qualification seed
406007 was not consumed. The terminal audit is recorded in the frozen lessons.

The following framework changes were made only after a3 terminated. Candidate
code, CopyKAT results, scientific gates, and historical run evidence were not
edited:

- Five research rounds remain the maximum; two consecutive generation failures
  stop early. Each role invocation shares a request/time budget across automatic
  submission retries. Defaults are researcher 2 requests/180 s, manager 8/300 s,
  developer 24/900 s, reviewer 12/600 s and analyst 12/600 s. A single separately
  budgeted developer/reviewer repair may follow concrete review blockers. It
  remains inside the same research round and the same round deadline.
- Seed assessment and each research round have a 3600 s cooperative deadline;
  the single fresh qualification/release phase has its own 14400 s deadline.
  Remaining time bounds model transport and individual candidate runs. This is
  not an OS watchdog: local tools, DNS or low-level HTTP framing may return after
  a deadline, which is checked before more work starts. Global model request
  limit remains unset; these finite task budgets prevent wasteful retry loops.
- Developer submission checks actual Python syntax/imports inside the model's
  session. Invalid drafts stay editable. Reviewer submission is read-only except
  its validated review artifact; accepted submissions end the role immediately.
  A concrete documentation defect can receive one model-owned correction without
  consuming another scientific round. Codex does not write candidate fixes.
- Measured feedback carries controller IDs and code hashes. The selected parent's
  archive-bound feedback and direct source are distinct from latest-round feedback.
  Controller paired comparisons preserve case IDs, undefined/missing values and
  unchanged CopyKAT measurements. Analyst prose is explicitly an unverified
  interpretation, not a measurement or an experiment identity.
- Read-only JSON queries provide bounded pages with identity fields, exact JSON
  pointers and explicit continuation. Oversized comparison tables split at whole
  case boundaries. Numeric evidence is not silently removed to fit a prompt.
- Candidate diagnostics accept only bounded, allowlisted numeric summaries and
  are labeled self-reported. Execution time, exit status and peak memory are
  separate engineering evidence. Real inference failure is repairable correctness
  failure; low PCC/AUC alone remains a statistical shortfall.

These changes improve the reliability of the development loop; passing harness
tests does not establish a better algorithm. A new sealed launch and unchanged
scientific acceptance plus independent delivery verification are still required.

Prelaunch validation of this revision passed 114 focused provider/stream/reader/
submission/limit tests and 76 integrated campaign/evidence/deadline/release tests
in the WSL Conda environment. These were offline tests, not scientific outcomes.
The reconstructed a3 payload audit at
`runs/copykat-archived-payload-preflight-20260926-a2/result.json` preserved every
scientific number and denominator and confirmed all historical source hashes
unchanged. Enriched full feedback is 143,676-169,420 bytes; comparisons are
217,899-234,701 bytes. Full feedback allows 220,000 characters with an additional
256,000 UTF-8 byte ceiling; prompt previews remain below 14,000 characters.
The 60-case tables require two index pages and exact pointer reads, not whole-file
injection. No model requests or candidate runs were used by this payload audit.

## Terminal a4 planning-interface diagnosis

`autonomous-copykat-bounded-20260926-a4` terminated with exit 2 after two
consecutive generation failures. It used 19 model requests and 193,381 reported
tokens (186,761 input, 6,620 output), with no unknown completions. The seed was
evaluated, but neither manager invocation produced an accepted experiment; no
new developer stage or candidate was reached. Qualification seed 406007 remains
unused. This is a planning-interface failure, not evidence about a new algorithm.

In each round, the first manager submission failed the exact proposal-field
contract. The old tool exposed a generic JSON string rather than the six required
fields. Validation raised an exception and ended the session. An outer retry
then reread evidence until its shared eight-request budget was exhausted. The old
audit did not retain rejected argument shapes, so it cannot establish which
specific fields were missing, extra or nested.

The next revision exposes the six typed top-level experiment arguments directly.
Schema and archive/action rejections return bounded feedback to the same worker
session before any artifact is written. The controller's required-exploration
flag also reaches this validation. Accepted submissions end immediately. The
last two requests in the same eight-request budget are reserved for submission
and correction; read attempts at that point do not execute. Rejected argument
field names, types and digest are retained without copying rationale content to
the audit. Legacy workers keep their original string interface.

`scripts/preflight_copykat_manager.py` reconstructs the first manager task from a
terminated campaign's aggregate inputs and verifies its original stage input
hash. It uses the same current task builder and strict worker, in a fresh output
directory with at most eight requests. It does not rerun CopyKAT or candidates,
read patient arrays, or inject its generated proposal into a formal campaign.
A successful interface preflight is not scientific qualification. After tests
and this preflight, a new sealed campaign is still limited to five rounds and
the unchanged scientific criteria.

The strict manager's 37 installed-graph tests passed in both native and JSON-action
modes, including schema rejection, invalid parent/action, forced exploration,
same-session correction, reserved final requests and budget exhaustion. The 109
shared worker regressions, 68 campaign/budget/archive regressions and the additional
controller-to-tool exploration-flag test also passed (these batches overlap).
The archived input reconstruction matched a4's original stage hash exactly.
The real-model interface preflight at
`runs/copykat-manager-preflight-20260926-live-a1/result.json` passed with seven
requests, one worker session and a validated six-field proposal. It reported
81,637 tokens (80,325 input and 1,312 output), no unknown completions, and all
source evidence hashes unchanged. The submitted preflight proposal is not used
as a campaign instruction or candidate; the next campaign plans independently.

## Terminal a5 diagnosis and submission/plan review revision

`autonomous-copykat-bounded-20260926-a5` terminated at round 2 with
`blocked / role_request_limit`: 68 requests, 2,967,125 input and 92,233 output
tokens (3,059,358 total), with no unknown completions. Only the starting seed
was scientifically evaluated. The new round-2 candidate was submitted but its
reviewer used all 12 requests reading/searching and never submitted a review.
This is an engineering failure, not a measured regression of that candidate.

The first developer session hit the 64-step graph limit after 21 model calls,
despite its 24-call budget. The replacement session lost its editable draft.
The draft had a syntax error and no design document. Strict workers now align
their graph allowance to the active role request budget; they do not increase
the physical model request allowance. A developer receives a closing reminder
with six requests left, and the final three requests are reserved for actual
submission/precheck, a focused model-authored repair, and final submission.
Submission reports all detected draft defects together. `repair_candidate_files`
can apply exact, unique replacements to candidate.py and write design.md in one
tool call after validating the complete edit request. It neither executes nor
automatically repairs the algorithm. Manager, reviewer and analyst reserve their
last two requests for submission/correction, in the same worker session.

Static inspection of the unmeasured round-2 candidate exposed a separate planning
problem: the proposal assumed a parent mechanism that was absent, changed the
aggregation axis during implementation, and predicted over-50% intervention
from an input-local bottom-quartile branch without accounting for ties. Its
unchanged-output claim also ignored shared reference statistics. These are
traceable proposal/implementation inconsistencies, not new performance results.

The manager now receives archive-bound parent source files and an AST function
index. Before coding, the reviewer checks the proposal against the exact selected
parent, its canonical identity and its measured summary. Concrete contradictions
or contract defects can block implementation; uncertain benefit remains advisory
and is decided by experiments. One model-owned proposal revision is allowed by
default (configurable only from zero to two). Selecting another archived parent
rebinds source, identity and feedback before another review. Complete rejected
plans/reviews are preserved as explicitly unimplemented, unscored evidence for
the next round. They never replace measured candidate feedback.

The campaign still has five research rounds, stops after two consecutive
generation failures, and preserves all scientific gates, fixed datasets,
official CopyKAT results and the unused fresh qualification seed. The
pre-implementation review and revision consume the existing role budgets and
the same round deadline; they are not an open-ended repair loop.

`scripts/preflight_copykat_reviewer.py` reconstructs the failed a5 review's exact
original task and verifies its stage input hash. It tests the current strict
reviewer with at most 12 real requests in a fresh directory, without candidate
execution, CopyKAT reruns or patient-array access. A submitted review may contain
blockers: passing this interface preflight is not scientific qualification, and
its review is not injected into the next formal campaign.

The real-model reviewer preflight at
`runs/copykat-reviewer-preflight-20260927-live-a1/result.json` submitted a review
in eight requests: 110,397 input and 9,825 output tokens (120,222 total), no unknown
completions, original source evidence unchanged. It identified a shared-reference
invariance defect, but also repeated historical labels and made unsupported
verification claims from the design document. Submission success therefore does
not certify review accuracy. Strict reviewer instructions now explicitly separate
source facts from author claims and prohibit claiming measurement/provenance
verification without the matching supplied controller evidence. Implementation
reviews also receive the current candidate ID/hash, parent ID/hash and explicit
`not_evaluated_current_submission` status. Numerical acceptance remains entirely
with the deterministic evaluator.

Post-a5 validation passed 149 submission/budget regressions and 16 planning-helper
tests. After the new failure-carry allowlist, its relevant worker subset passed
101 tests. The final reviewer identity and proposal wiring passed 52 tests in
`test_reader_submission_budget.py`, `test_copykat_campaign_flow.py`,
`test_campaign_proposal_review_flow.py` and `test_campaign_proposal_parent_switch.py`.
The remaining feedback/evidence/deadline/protocol/panel/release regression group
passed 81 tests, including all 19 release-budget provenance tests. These batches
overlap; they are not a count of unique tests or scientific experiments. Scientific
protocol, native CopyKAT adapter, real-scoring source and starting-candidate SHA
were independently checked against the a5 seal and remain identical.

## Terminal 2026-09-27 a1 audit and the next bounded campaign

`autonomous-copykat-bounded-20260927-a1` reached its five-round bound and ended
`not_qualified`. Its 243 received model requests used 4,181,591 input and 145,502
output tokens (4,327,093 total), with no unknown completions. All 28 role tasks
submitted. The terminal audit checked 218 sealed files and the 118-event chain;
no qualification stage consumed seed 406007. Role submission/budget handling was
therefore not the limiting defect in this run.

Rounds 1 and 3 improved many scores and public P6, but worsened both 306108
low-depth PCC values and lost the 206003 NB Macro_AUC gate. Round 5 had equal
aggregate scores to its parent; its proposed depth statistic depended on masks
and a shared reference profile, without observed row counts. The scientific
audit is frozen in `COPYKAT_CAMPAIGN_LESSONS_20260927.md`. Equal scores alone are
not evidence of identical output arrays or zero branch activations.

The next framework addresses observed information and reasoning failures:

- `campaign_decision_facts.py` builds read-only scalar tables from controller
  measurements. It distinguishes current, actual parent and CopyKAT values,
  per-seed gate margins, target regressions, and undefined results. It validates
  comparison identity and paired values; it does not change numerical gates.
- A partial AST source index exposes diagnostic emission expressions and
  dictionary definitions without importing or executing candidate code. The
  index does not infer units or runtime coverage. An optional numeric-only
  `intervention` diagnostic can explicitly report zero selection/change and
  its statistic range. This is self-reported evidence, not a new acceptance gate.
- Shared mechanism instructions require source dependency/axis/unit checks,
  row scaling versus global thinning counterfactuals, blend direction and
  reachable control flow. A prose typo with unambiguous implementation is an
  advisory correction; unsupported memory/performance predictions are not
  static correctness failures. The reviewer must justify concrete blockers.
- Accepted proposal and final implementation review notes are preserved in a
  separate, hash-bound `interpretations/` artifact, supplied to the analyst and
  next manager. Rejected or superseded reviews cannot become accepted opinions
  for repaired code. No review prose is promoted into measured feedback.
- The manager may replace an estimator stage instead of repeatedly adjusting
  a scalar. Both decision and analysis instructions distinguish the experiment's
  target prediction from the overall count of improved metrics. Scientific
  mechanism choice and candidate implementation remain model-owned.

The starting candidate for the next campaign is the unchanged, unqualified
incumbent selected by the preceding run's search merit: old round-003, SHA256
`8f187e74132a6315fdb7c43801f08c74516ff8eebabadba7382f164a82158e55`.
It becomes canonical `seed` in the new campaign. Old lessons' `seed` means the
old run's round-028 warm start, not this new identity. `baseline.py` in worker
inputs remains a warm-start reference; official CopyKAT is the sole comparator.
The default stays five rounds, the same request/time allowances, 60 existing
development worlds and cached CopyKAT outputs, untouched scientific gates and
fresh seed 406007. No operator edits or instructions are allowed after launch.

`scripts/preflight_copykat_reasoning.py` supplies the previous terminal round-5
proposal and archive-verified parent to the current reviewer, with compact
controller facts but no post-hoc diagnostic answer. It is a separate bounded
reasoning check, not a new scientific experiment or input to the next campaign.

The real preflight at `runs/copykat-reasoning-preflight-20260927-live-a1` submitted
in 9 requests (184,104 input, 12,135 output, 196,239 total tokens; no unknown
completions; archived source inputs unchanged). It identified the missing direct
row-count dependence and kept prose/RSS corrections advisory. Its reasoning still
overstated how normalized counts scale and overlooked fixed pseudocounts in
upstream reference cleaning. The shared instructions were then clarified to
derive normalization explicitly and condition invariance on fixed derived
quantities. This is a bounded capability observation, not proof of a reliable
reviewer or scientific qualification. Its suggested algorithm is not imported
into the formal run.

Post-a1 offline validation passed batches of 53 fact/evidence/manager tests,
43 review-flow/provenance tests, 93 budget/protocol regressions, five targeted
analyst proposal/readonly tests, and 21 final planning/rule tests. Batches overlap
and must not be summed as unique tests. The science protocol, native CopyKAT
adapter and real scorer still match the previous launch seal; the new warm-start
file is byte-identical to the archived model submission.
The 13 existing campaign-flow tests also passed. Two old proposal-review tests
still assumed that no per-case facts were mounted; their assertion was updated
to verify the supplied fact table's parent ID/SHA, and all four proposal-review
flow tests then passed. No acceptance threshold was changed for a test.
