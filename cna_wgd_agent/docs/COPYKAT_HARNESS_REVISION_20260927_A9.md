# A9 preparation: separate candidate identities in planning

Status: preparation only. No A9 live campaign has been launched and no superiority claim is established.

## Evidence from A8

`autonomous-copykat-bounded-20260927-a8` terminated after five rounds with `not_qualified`.
Rounds 1 and 3 were measured; rounds 2 and 4 failed on model timeouts; round 5
retained proposal-review blockers and was never implemented.

On the unchanged public P6 selection domain, CopyKAT Macro-AUC was
0.7027628722908039, round 1 was 0.6968534709344957, and round 3 was
0.6404295477780609. Neither candidate qualified. The reviewer documented that
the final round-5 proposal attributed a round-3 simulation deficit to the seed,
despite the existing candidate-bound evidence catalog.

The pre-edit terminal integrity audit passed: 233 sealed files, 98 chained
events, 3268 artifact hash checks, and 231 completed persisted jobs. No
qualification stage was started. The independent report is stored outside the
project at `../bioalgo_20260927_a8_integrity_audit.json`. Subsequent framework
edits intentionally differ from A8's live-source seal; preserve its historical
code snapshot, receipts, audit report and outputs.

## Implemented change

`planning_history_context` separates the incumbent ID, latest measured
candidate identity, paired-history identity and latest unmeasured failure.
The manager prompt no longer embeds an unscoped latest numerical summary next
to the incumbent ID. It routes parent-specific claims to
`evidence/<candidate_id>.json`. All full historical facts, comparisons and
analyst reports remain available to the manager. This is context routing, not
automatic parent selection, score editing, or suppression of failed results.

Regression tests exercise a seed incumbent with a worse round-3 measurement
and a later unmeasured round-4 failure, including the actual campaign prompt.
They do not establish that a live model will always interpret evidence correctly.

Explicit socket/transport read timeouts now use the existing one-shot recovery
allowance inside the same graph and role budget. Completed tools are not replayed,
partial response tools are never executed, and unknown remote completions remain
in the ledger. A second interruption cannot create another allowance. Generation
and role deadlines are still excluded. A8's developer generation timeout needs
separate treatment; it is not fixed by this transport change.

Validation in the dedicated WSL Conda environment:

- Planning history, planning start and campaign flow: 25 passed in 195.08 seconds.
- Worker transport recovery: 37 passed in 48.66 seconds, including native and
  JSON-action socket timeout recovery, repeated failure and deadline exclusion.
- Developer initial-source syntax navigation: 4 passed in 4.98 seconds. The
  developer receives a bounded function/class index and initial source SHA,
  with explicit stale-line warnings after edits and no semantic interpretation.
  Tests cover nonexecution, invalid syntax, oversized Unicode indexes and both
  real worker protocol paths. This has not yet proved lower live-model latency.

## Isolated live planning check

`runs/copykat-bound-evidence-preflight-20260927-a9` completed with five requests
and 195517 reported tokens, no unknown completion, and unchanged source/input
bindings. It selected `round-001`, submitted six verified scalar references
and five failed-check targets. The references distinguish the selected parent
from historical seed measurements. No generated artifact is imported into a
formal campaign.

This check exercises identity routing and submission, not scientific quality.
The resulting proposal still adjusts a confidence threshold. Its causal account
of low-depth regressions is a hypothesis, not proved by aggregate comparisons.
The isolated script does not supply the expanded research brief/portfolio used
by the formal campaign, so it cannot establish whether broad-method learning
works. A full handoff check must preserve that context and use the normal
proposal review before implementation. The proposal has not been benchmarked.

## Work still required before a new campaign

- Address the developer generation failure and excessive pre-edit source discovery;
  A8 round 4 made nine completed read/search requests and no edits before its
  tenth request emitted reasoning until the generation deadline.
- Verify source-grounded proposals and broader estimator exploration in isolated
  live interface checks before paying for another full simulation campaign.
- Keep the five-round limit, frozen CopyKAT results, scientific gates and
  operator-independent execution contract unchanged.

The active objective remains an independently generated and independently
verified algorithm superior to CopyKAT, not merely a passing harness test suite.

## Deeper source learning and final preflight outcome

The next configuration now uses `runs/copykat-research-20260927-a9/manifest.json`.
The old A8 package and historical campaign remain untouched. The new package
has 21439 context characters and 17 bound files. The new library is
`docs/CNA_METHOD_LIBRARY_20260927_A9.json`; its companion `.sources.json`
binds the supporting local source bytes. Existing `load_research` verifies
these bindings as part of the ordinary campaign input check.

The library retains eight CNA methods and ERA/AIDE. Three cards now contain
more concrete primary-source mechanisms: CopyKAT cluster-level breakpoint
discovery followed by per-cell estimation; SpaCNA dynamic linear expression
smoothing and segmentation; and XClone count emissions, state-ratio fitting
and HMM iteration. XClone code is cached at fixed author revision
`00147c15f339c1ed44c2340216c94ddc1a97fcdb`, with Apache-2.0 license retained.
It is evidence only, not an installed or executed dependency. Missing modalities,
upstream exposure assumptions, masks, output units and unverified transfer
remain explicit. Source settings are not prescribed candidate parameters.

The paper's tree search and conceptual recombination motivate the portfolio
and archive workflow, but this implementation does not reproduce ERA's PUCT
algorithm or its search scale. A five-round campaign cannot be described as
equivalent to its reported hundreds of candidate expansions.

The shared developer prompt extraction and developer-navigation regression
checks passed: 21 tests in 133.76 seconds. The read-only developer preparation
reconstructed the exact A8 round-4 task fingerprint, with zero model requests.
The isolated live replay used the original approved proposal, parent, research
context and budget; no easier substitute task was introduced.

`runs/copykat-developer-preflight-20260927-a9/result.json` is **failed**, not a
successful generation. It consumed four requests and reported 60074 tokens
from completed responses; the fourth remote completion is unknown, so this is
not a complete token total. The stream emitted 38796 reasoning-summary deltas
and exceeded the 8388608-byte response limit after 577.56 seconds. No edited
candidate or design submission was produced. All bound original inputs and
framework files remained unchanged during the replay. Source navigation did
not resolve the generation problem. Increasing the byte/deadline limits alone
would not establish a fix.

No A9 formal campaign has been started. No scientific qualification is claimed.

The enhanced package was subsequently exercised by an isolated live researcher
at `runs/copykat-research-preflight-20260927-a9`: one request, 11697 reported
tokens, no unknown completion, all ten method/agent card IDs mentioned. It
produced three different routes (DLM, count NB-HMM, shared-breakpoint pooling),
but this is only an interface/source-coverage result. Manual post-terminal
inspection found incomplete recursions labeled complete, unclear normalization
of a gene baseline before library-size multiplication, and an incorrect claim
that zero process variance yields independent latent states. Runtime assurances
were also stronger than the unmeasured estimates warranted. These are unresolved
design issues, not measured algorithm failures. The artifact is not imported
as an approved formal proposal.

The researcher also exceeded its requested 14000-character ceiling (14509).
With the current 10137-character lessons, the old handoff would excerpt the
report. New formal submissions now receive the exact available character
budget and reject oversized reports using the existing bounded submission
retry, rather than accepting a report with its ending cut off. Historical
excerpt behavior remains available for exact old-task replay. Prompt checks now
explicitly cover initialization/update/boundary definitions, exposure units,
variance limits and unmeasured resource estimates. These revisions have not
yet been live-validated as a cure for research-quality errors.

Before a formal restart, verify reliable bounded developer submission and a
scientifically coherent research-to-proposal handoff. The fixed five-round
limit and all scientific acceptance criteria remain unchanged.

Research handoff, portfolio wiring and evidence-flow regression tests passed:
22 tests in 85.43 seconds in the dedicated WSL Conda environment. This includes
the formal campaign path with the new research submission validator and exact
boundary tests preserving the complete synthesis and lessons.
