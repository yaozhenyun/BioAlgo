# A16: model-owned review submission recovery

A15 terminated with `not_qualified` after two rounds. Its last implementation
review consumed 12 requests: reading followed by three rejected submissions.
The submissions were a placeholder, a report with a malformed `id` field, and
a corrected report containing a hypothesis citation longer than 120 lines.
The reviewer had identified a possible uninitialized counter but no review
artifact was accepted; the developer therefore received no repair handoff.
The candidate is preserved, not manually repaired.

Before framework edits, the separate A15 terminal audit verified 249 sealed
files, 59 events and 2,112 completed-stage artifact hashes. No qualification
stage ran. See `D:/BioAlgo/bioalgo_20260927_a15_integrity_audit.json`.

Changes:

- Expose nested review item fields, allowed kinds, source binding fields,
  list limits, and citation-span instructions in the model tool schema.
- Preserve this schema across LangChain's tool-call subset conversion, which
  otherwise strips the field's extra schema metadata.
- Validate every independent review item before rejecting a report, returning
  item paths and one error per invalid item. Missing/extra fields and citation
  bounds are actionable. This is not an exhaustive list of all errors within
  each item; further invalid fields may require another correction.
- Never silently drop findings, shorten citations, repair model prose, accept
  partial reports, or promote hypotheses into implementation instructions.
- Replay preflight checks the complete reconstructed task against the archived
  start fingerprint, in addition to preserving historical and framework hashes.

Role budgets, scientific gates, candidate code, CopyKAT caches and frozen data
are unchanged. The new regression uses synthetic source and two mocked requests
to require the model to retain and correct a blocker plus a separate opinion.
Both native and JSON-action paths are exercised. Test verification and live
preflight results are recorded separately; an interface pass is not evidence
of scientific improvement.

Verification: 129 tests passed in the dedicated WSL Conda environment, covering
review evidence, real worker graphs in both transport modes, candidate submission,
reader budgets, review-note routing, and proposal-review campaign flow.

Live A16 review preflight did not pass: 12 requests, 247,022 reported tokens,
one unknown completion. Both submissions omitted `limits` in the blocker.
One also cited a probe that had not run; it was never accepted. Historical
inputs and framework remained unchanged. This is not a successful live recovery.

Follow-up A17 correction: repeat the latest controller validation diagnostic
at the front of the next review request instructions, explicitly requiring
limits on every blocker and forbidding invented probe receipts. Also supply
the existing file inventory to avoid directory-discovery requests. This adds
no scientific findings or candidate edits, changes no budget, and cannot make
an invalid review pass. A fresh preflight is required.

Follow-up verification: 55 related worker/submission/budget tests passed. Live
`runs/copykat-review-preflight-20260928-a17` passed in 10 of 12 requests with
453,596 reported tokens and no unknown completions. Its first submission
missed probe fields; the model corrected the report in the same graph.
The accepted review cites a real current-session isolated probe whose call to
the unchanged candidate's `_depth_shrink` produced `UnboundLocalError` on a
6-by-24 synthetic input. The exception observation is finite; universal and
performance statements remain reviewable model interpretations. Historical
input and framework hashes were unchanged. Neither this review nor its probe
is imported into the next formal campaign.

A15 scientific result remains unsuccessful. Round 1 P6 Macro-AUC was
0.6544648648411004 versus CopyKAT 0.7027628722908039; Gain/Loss AUC also failed.
Seed 306108 simulation PCC margins failed the fixed 0.005 threshold in both
families. These failures are not waived by the interface repair.
