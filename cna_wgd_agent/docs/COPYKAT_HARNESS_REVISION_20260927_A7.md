# Lossless feedback paging after a6

a6 terminated after round-001-real-score with `ValueError: Campaign feedback
exceeds context budget without dropping measured evidence`. No analyst stage
started. The campaign used 58 physical model requests and 1,484,823 reported
tokens, with no unknown-completion entries. It did not open qualification.

Before framework edits, a read-only audit verified 228 sealed files, 48 chained
events, 21 completed top-level stage receipts and 2,030 artifact hashes. All 154
persisted jobs were completed and no Docker container remained. External audit:
`/mnt/d/BioAlgo/bioalgo_20260927_a6_integrity_audit.json`.

## Scientific outcome and limit

The round-001 public P6 selection results were PCC .245279, Gain AUC .652891,
Loss AUC .711472 and Macro AUC .682182. Frozen CopyKAT results were .130675,
.696261, .709264 and .702763 respectively. Gain and Macro checks still failed;
the candidate is not qualified. Higher PCC alone is insufficient. The measured
feedback remains in the terminated campaign; no candidate source was edited.

## Root cause and repair

The former full-feedback encoder required one file under 220,000 characters
and 256,000 UTF-8 bytes. Summaries plus per-seed numeric diagnostics exceeded
that ceiling even after shortening diagnostic prose. Paired comparisons had
paging already, but full current/parent feedback did not.

`feedback_paging.py` preserves small documents unchanged. Larger documents move
subtrees to independently bounded JSON files, with SHA256 references and source
pointers. Large arrays and strings split recursively without losing order,
numbers, nulls, empty containers or diagnostic text. Gates and identity stay
directly accessible when small. The packing limit is 220,000 UTF-8 bytes per
file, below the unchanged worker ceiling. Oversized object keys or individual
unsplittable scalars still fail explicitly rather than silently disappearing.

Current feedback, selected-parent feedback and parent summaries now use this
packaging in manager/developer/repair/analyst inputs. Manager and analyst
allowlists accept only their explicit feedback-part filename patterns. Normal
reviewers continue to receive source-bound facts rather than full feedback.
The existing immutable `read_json` reader accesses approved pages, and shared
instructions explain references and ordered array/string parts. Scientific
calculations continue to use original in-memory/archive data, never paged views.

## Validation

- 75 existing and initial paging regression tests passed across feedback,
  evidence flow, campaign control flow and reader request budgets.
- 8 paging tests passed, including lossless Unicode/numeric round trips,
  tamper rejection and installed analyst graphs for both native/json_action
  interfaces reading a page and submitting evidence in the same session.
- One additional large-feedback control-flow test passed through two mocked
  rounds. Its mock qualification is not a scientific result. The first test
  expectation incorrectly required ordinary reviewers to receive full feedback;
  this was corrected to match actual role responsibilities.
- An external prototype regression reproduced the actual a6 old-encoder
  failure and exactly reconstructed that feedback after paging (7 prototype
  tests passed). Prototype tests overlap the above; counts are not additive.

The configured seed, frozen lessons, five-round limit, role/model budgets,
data, comparator cache and qualification rules are unchanged. No previous
campaign will resume. A fresh campaign starts only after launch readiness;
its source/config/prompt state must remain frozen until terminal exit.
