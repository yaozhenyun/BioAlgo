# Bounded revision after a3 generation failures

A3 stopped not_qualified after two rounds. It did not deliver a new scientifically
evaluated candidate. Its first developer session had edited a draft when a stream
disconnect escaped the provider retry. The old outer retry created a fresh
workspace from the original source, losing that progress while retaining the
already depleted role budget. The final attempt lacked design.md.

Before edits, the terminal run's 225 launch-bound files, 39 chained events, 14
completed stage receipts and 1037 listed artifact hashes were verified. Failed
drafts and all historical run directories remain unchanged.

## Changes

- One shared recovery allowance per model stage can continue a transient
  transport failure inside the same worker graph, workspace and completed tool
  history. It cannot renew requests or time, move between role budget identities,
  execute partial responses, or replenish itself at every model step. Existing
  provider retries still consume the same budget. Authentication, quota, role
  limits, generation/socket deadlines and malformed model actions are not
  eligible. Transport errors escaping this mechanism cannot start a fresh worker.
- submit_candidate accepts optional model-authored design_content. Candidate
  checks and prospective design validation precede an atomic design-file replace;
  it never writes algorithm code. Thus even the last permitted request can
  complete a missing design. Invalid code or failed writes cannot register a
  successful submission. During the final repair phase, only the combined repair
  and submission tools are exposed.
- Strict campaign reviewers bind claims to initial source identities and spans.
  Behavioral counterexamples used as blockers or concrete corrections require
  exact current-session completed source-probe evidence and returned scalars.
  Resource estimates and untested hypotheses are rendered as unverified_opinions,
  outside blocking/correction lists. The handoff states that these are optional
  hypotheses, not required implementation instructions.
- Source citations remain fallible model opinions. A checked probe proves its
  source, execution and finite observations, not universal correctness or causal
  relevance. The source-call syntax check is only a necessary guard; aliases of
  bound functions are supported. This is not a proof system.

## Scope preserved

Maximum five rounds, one proposal revision, one implementation repair, two
consecutive generation failures before stopping, existing role budgets, fixed
CopyKAT outputs, datasets, scientific thresholds, starting source and fresh
qualification protocol remain unchanged. No partial a3 candidate is imported.
New terminal lessons retain the prior scientific tradeoff under exact identities.

The independent run must use a fresh run ID. After launch, source/configuration
freeze and the operator observes lifecycle only until terminal. These repairs
do not establish that an algorithm superior to CopyKAT has been obtained.

## Validation

Offline checks exercise real worker graphs with controlled transport errors,
preserved draft/history, physical request accounting, final-request completion,
negative probe/provenance cases and strict/legacy reviewer separation. Actual
saved Docker evidence was also validated without executing its source again;
all 17 historical preflight files retained their hashes.

scripts/preflight_copykat_recovery.py is an isolated live model interface fixture:
after the model edits a tiny generic source, two explicitly recorded pre-network
faults exercise provider retry exhaustion and same-session recovery. These faults
are not real remote requests, and its outputs never enter a research campaign.
scripts/preflight_copykat_bound_evidence.py --mode source-review checks a real
finite source probe and its strict evidence-linked submission. Live results must
be recorded separately; tests and interface checks are not scientific validation.
