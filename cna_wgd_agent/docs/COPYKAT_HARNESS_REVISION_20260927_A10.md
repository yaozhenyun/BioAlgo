# A10 developer handoff preparation

No qualified algorithm or formal A10 campaign is claimed.

A9's developer preflight ended without submission after 38796 reasoning-summary
deltas exhausted the response-byte budget. This does not prove that context
routing caused the failure, but it motivates a controlled role-handoff test.

`developer_handoff.py` moves the complete original task and research context
into `development_task.md` and `research_context.md`. Every original initial
file remains byte-for-byte identical. The active developer instruction says
to implement the already approved experiment and read the complete task first;
the broad research agenda remains available on demand. Repair-specific limits
remain explicit in the active prompt. Scientific selection, equations, source
code, evaluator and budgets are not rewritten by the controller.

The formal `model_stage` applies this same transformation to developer stages.
`preflight_copykat_developer.py --focused-handoff` first verifies the original
historical task fingerprint, then records both original and transformed task
hashes. It does not substitute a smaller experiment or import generated code
into the campaign.

Validation: initial suite had 19 passes and one failure exposing repair wording
only available in the routed file. Restoring the important repair constraints
to the active prompt fixed that failure: focused handoff tests and the failed
formal repair-flow test passed (4 tests, 12.89 seconds). Historical task
preparation also passed without model calls.

Live test: `runs/copykat-developer-preflight-20260927-a10`, same A8 round-4
proposal, source, evidence, model, endpoint and 24-request/900-second role
budget. Consult its terminal `result.json`; launch is not proof of submission,
scientific correctness or performance. No operator guidance is sent while it
runs and no generated scientific source is manually edited.

Terminal result: failed after 8 requests, with 121965 reported tokens from
completed requests and one unknown remote completion. The last request spent
548.15 seconds emitting 38860 reasoning-summary deltas before the same
8388608-byte response limit. No changed candidate or design was submitted;
all bound inputs/framework files were unchanged during execution. Context
routing alone did not resolve the failure. A subsequent explicitly recorded
model-transfer preflight uses the same task and budgets, not another identical
GLM retry.
