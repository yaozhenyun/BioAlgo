# A13: explicit development-to-planning clarification

A12 crossed the former stream size limit but still timed out without a candidate.
The new change provides a model-owned alternative to silently changing an
underspecified experiment or producing only a generic transport failure.

The developer may call `request_plan_clarification` alone before its final
submission reserve. It must quote an immutable supplied plan/task/review and
state the implementation conflict and decision needed. Quote matching verifies
provenance only: the claim is not treated as a proven scientific defect. No code
is generated, edited or executed by this tool.

The worker exits with `development_clarification`, not success. The controller
does not restart the same developer submission. Structured details survive in
`model_generation_failure` alongside the prior measured candidate identity and
reach the next planning round. The planner remains responsible for resolving
the claim against the original contract. This consumes an existing campaign
round; five total rounds and the two-consecutive-generation-failure stop remain
unchanged. There is no infinite clarification loop or extra request allowance.

This mechanism cannot interrupt a single model response already stuck in
reasoning. It does not demonstrate that GLM will use the tool, that a plan is
implementable, or that a candidate beats CopyKAT. Those require live evidence.
All original data, baseline caches, acceptance criteria and historical runs
remain unchanged. A13 uses a fresh preflight directory and does not import a
preflight candidate into a formal campaign.

Validation in the dedicated WSL Conda environment: 30 tests passed (125.27 s)
covering the real worker graph, candidate submission and campaign flow; three
handoff tests passed (1.64 s). Native and JSON-action transports both deliver
clarification without accepting a candidate. The campaign fixture verifies that
the next planner receives the details, no same-stage automatic retry occurs,
and repeated clarification stops at the existing two-failure bound without a
release. These fixtures do not establish scientific performance.

A13 live result: failed at generation deadline on request four (603.62 seconds
for that request). The model emitted 41,572 reasoning-summary delta events,
131,075 characters, and 8,980,996 wire bytes without a completed response. No
development_blocker.json, design.md or changed candidate was submitted. Usage
reported for completed requests is 37,016 tokens; one request has unknown usage.
Original files and framework bindings remained unchanged. The clarification
tool was not used, so this experiment does not demonstrate live adoption of the
new feedback route or resolution of the original long-reasoning failure.

Do not repeat the identical historical developer task. It is an engineering
regression case, not the objective. Next validate the current research-to-plan
handoff and a fresh bounded autonomous campaign, preserving all fixed scientific
gates and stopping on its existing failure bounds. A preflight failure must not
be described as a qualified or improved algorithm.
