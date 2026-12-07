# A14: preserve a completed research draft for model-owned submission repair

Formal A13 terminated before candidate development. Two research sessions each
received a completed prose response instead of the required submit_evidence
call. There were six physical requests including capability checks and two
disconnected streams; reported usage is 23,599 tokens with two unknown-usage
requests. Terminal integrity audit verified 249 source/input bindings, 11 events
and 11 completed artifact hashes before this revision. No qualification started.

For a native researcher response containing completed nonempty prose and zero
tool calls, the worker now permits one same-request-loop formatting correction.
The original completed response is appended to history, and the model is asked
to submit its own draft through the existing tool under the original content
limit. The controller does not save prose as an accepted artifact or rewrite
scientific claims. Repeated prose still fails. Partial stream output is never
reused, and no request/deadline budget is reset. Planner and other role behavior
is unchanged.

Tests in WSL Conda: 53 passed in 30.96 seconds covering researcher submission,
character limits, interrupted streams and bounded transport recovery. Tests
verify that the draft reaches the same model history, no artifact exists before
the tool call, repeated prose stops after one correction, and original one-call
submission still works. Scientific performance remains unproven.

The isolated A14 research preflight uses current configured researcher and
provider budgets, the formal synthesis character limit and prompt. It validates
the full report against that limit and records framework hashes. It does not
run a formal campaign, import a candidate or certify mathematical correctness.
