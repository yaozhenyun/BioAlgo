# Bounded bioalgo revision after a2 terminated

This revision changes the framework, not model-produced algorithms or scientific
acceptance. It does not establish that a qualified algorithm has been obtained.

The formal configuration remains limited to five rounds, with at most one plan
revision and one implementation repair per round. Two consecutive generation
failures stop the run. Role request/deadline budgets and the single fresh
qualification attempt remain enforced. After launch, source/configuration freeze;
the operator observes status only until terminal evidence is available.

## Changes and their purpose

- Candidate submission compiles Python without executing it. This catches
  module-level return/break errors before expensive evaluation.
- Model-visible failed execution includes only an allowlisted Python exception
  class and candidate line, with candidate-writable provenance. Raw patient logs
  are not exposed.
- Diagnostic records may use a bounded stable mechanism_id. Collisions and
  collection rejection reasons remain visible instead of silently becoming
  missing data. Diagnostics remain model-authored observations, not ground truth.
- Managers receive current acceptance state and immutable per-candidate facts.
  The strict submission has six experiment fields plus evidence_refs and
  target_checks. Controller validation binds identity, source SHA, JSON pointer,
  exact value and a genuinely failed/unknown selected-parent check. It saves a
  separate experiment-evidence.json alongside the six-field experiment.json.
  This verifies structured citations, not every claim in free text.
- Accepted plan-review suggestions reach the developer and implementation
  reviewer with their proposal and source identity. They remain fallible opinions.
- Only manager/reviewer/analyst may receive probe_source. Each session permits
  two30-second,1GiB,1CPU Docker checks of immutable source on model-authored
  synthetic examples. No patient/benchmark arrays or credentials are mounted.
  Only a bounded flat numeric/bool result is returned; no generic shell/delegation
  is enabled. Unknown job termination stops the workflow.
- Search version shared-observations-once-v2 counts shared P6 and semantic checks
  once, rather than once per simulation seed. Independent simulation checks and
  weakest simulation margin remain. Search ordering is separate from acceptance.
- Standalone delivery verification derives the exact sealed60+20-world scope,
  joins consumed receipts to the event chain, recomputes12 semantic probes and
  both ambiguity families from saved arrays, and checks three saved replay cases.
  Historical seed freshness and manual terminal hardcoding inspection remain
  additional requirements.

The new starting source is the unchanged a2 round-002 selected by the corrected
search ordering. It passes all12 simulation advantage checks but fails P6 AUC.
The terminal diagnosis is in COPYKAT_CAMPAIGN_LESSONS_20260927_A2.md. CopyKAT's
fixed development results are reused; new candidate evaluations do not rerun
CopyKAT. A fresh qualification panel is evaluated only after development passes.

Engineering tests and isolated model-interface preflights are separate from
formal research runs. Preflight proposals are never imported as candidates or
instructions into a formal campaign. A failed preflight requires a framework
fix and fresh output directory, not a concealed continuation of an experiment.
