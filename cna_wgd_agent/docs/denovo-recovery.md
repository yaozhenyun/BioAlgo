# Bounded de novo design recovery

A completed initial-design review with unresolved blockers consumes a research
round. If the invocation has rounds remaining, the next round revises the same
launch's most recent rejected design. It receives the complete rejected design,
review and resolved citations, and reuses the hash-bound literature review.
Review history records the actual attempted round and revision. No parent
algorithm or prior campaign measurements are loaded.

A design must have zero review blockers before a developer can run. Rejected
plans remain explicitly unimplemented and unscored; they are never candidate
archive entries or performance measurements. Each exhausted design round writes
round-NNN-fresh-design-rejected.json and a sealed fresh_design_rejected event,
including original artifact bindings and remaining rounds.

max_rounds counts attempted research rounds, including design rejections; it
does not promise that many measured candidates. The existing
proposal_revision_attempts allowance applies within each round. No role request,
submission retry, elapsed-time, or total-round limit is increased. If all rounds
retain blockers, the final result is not_qualified, with zero measured candidates
when no design was implemented.

Only a fully completed, validated rejected design review enables this continuation.
Provider faults, elapsed/request-budget exhaustion, invalid submissions and
changed history artifacts do not trigger a new design round through this path.
History hashes and task-contract identity are checked before the next model call.
Existing failure handling remains in force.

Design and review instructions now explicitly check numerical transform ranges,
eligible numerators/denominators, zero-callable spots, empty clusters and regressions
in the complete revised design. These are model reasoning instructions, not an
automatic theorem checker or a guarantee of future scientific success. Algorithm
choices and all frozen scientific acceptance criteria remain unchanged.

Recovery is inside the same live invocation. This does not add durable restart
after a server process exits. A new invocation still starts with fresh literature
and design. Studio's existing same-process pause/resume semantics are unchanged.
