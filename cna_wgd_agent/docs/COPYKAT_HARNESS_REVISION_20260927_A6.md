# Review submission revision after a5

The a5 formal campaign terminated with exit 2 during round-001 implementation
review. It used 44 physical model requests and 1,122,841 reported tokens, with
no unknown-completion entries. The new candidate was submitted but never
scientifically evaluated. There is no superiority or qualification claim.

Before framework edits, the read-only audit verified 227 launch-bound files,
31 chained events, 13 completed top-level receipts and 1,024 artifact hashes.
All 77 persisted jobs were completed; no Docker container remained running.
No qualification panel had been opened. Evidence is in the external report
`/mnt/d/BioAlgo/bioalgo_20260927_a5_integrity_audit.json`.

## Observations and their limits

The failed reviewer spent ten requests on file access, then called submit_review
on its final two requests. Neither produced review.json. The old tool audit
recorded successful tool invocation without submission validation diagnostics,
so the precise original rejection reasons are unavailable. They must not be
inferred from a later stochastic replay.

An isolated replay using terminal a5 inputs and an intermediate harness revision
completed in 12 requests. Newly recorded diagnostics exposed a SUBMIT_LATER
placeholder followed by malformed nested JSON; the third submission succeeded.
This replay used 281,711 reported tokens, no unknown completions, and preserved
all bound historical inputs. It ran no patient or simulation benchmark. Its
review is not imported into subsequent campaigns.

That replay also illustrates limits of source-bound opinions: one recommendation
assumed stage-only diagnostic aggregation despite the actual (stage, mechanism_id)
identity; another compared 5,338 DNA scoring bins with an input-matrix statistic
cap. Source citations cannot make those interpretations correct. Passing this
interface check proves valid submission, not reliable scientific review.

The unchanged seed still passes the 12 simulation-advantage checks but fails P6
AUC checks: Gain .639775 versus CopyKAT .696261, Loss .699345 versus .709264,
Macro .669560 versus .702763. PCC .226284 exceeds .130675. The a5 candidate
locally modifies null shrinkage; its efficacy remains unknown because review
failed before evaluation. No candidate source has been manually changed.

## Framework changes

- Reviews can be submitted directly as a document object. Legacy JSON-string
  content remains accepted, but exactly one argument representation is allowed.
  Both paths use the same source/probe/claim validation. Invalid arguments are
  bounded, correctable tool results; they cannot register a submission.
- The reviewer-specific finalization instruction requests the full object and
  prohibits placeholders or discarding substantive findings to satisfy format.
  It no longer reuses an analyst prose-report instruction.
- Each validation records acceptance, rejection reason, payload digest and the
  bounded model-authored review. Source mappings expose exact hashes and line
  counts directly on the submission tool; schema span and field limits are
  explicitly stated. No raw patient inputs are added to logs.
- Strict reviewers normally reserve three existing requests for submission and
  correction. A three-request role still permits one initial read/probe and
  reserves two. Role allowances are not increased or renewed.
- Unhandled reviewer/analyst role-budget exhaustion now seals a not-qualified
  terminal outcome with round, failed stage, category and reason. It preserves
  candidate artifacts and cannot imply review approval, run further evaluation,
  or create a release. Earlier bounded generation-failure handling remains.

Five-round maximum, fixed CopyKAT outputs, frozen datasets and science gates,
seed source, source-probe isolation, and the no-mid-run-guidance rule remain.
Final regression and live-interface evidence must be checked before a fresh
formal launch; this document is not evidence that that launch has qualified.

## Final interface validation

The final eight-file regression selection passed 185 tests (WSL Conda, session
2992). It covers strict evidence bindings, legacy/direct object submission,
same-session correction, malformed argument rejection with no accepted file,
small-budget probe access, source-probe failure propagation, transport recovery,
review-note handoff, and campaign termination after reviewer/analyst exhaustion.

`runs/review-submission-live-20260927-a2/result.json` reports a passed isolated
review interface check using 10 requests and 180,823 reported tokens, with one
submission, no validation rejections and no unknown completions. All bound
historical inputs and framework files remained unchanged. It produced no
blockers, four recommendations and two hypotheses; that is not a correctness
certificate. In particular it still treats mechanism_id disambiguation as an
optional concern, and some source_violation labels describe caveats rather than
demonstrated defects. These limitations are retained, not hidden by passing the
interface test. No review output is used as new formal-run guidance.
