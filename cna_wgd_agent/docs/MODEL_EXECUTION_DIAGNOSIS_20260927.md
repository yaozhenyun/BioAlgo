# Model execution diagnosis

The CNA goal remains unachieved. A developer submission test is an engineering
check, not evidence of scientific superiority.

The authorized provider's read-only `/models` endpoint was queried on
2026-09-27. Its response included `glm-5.3`, `gpt-5.5`, `gpt-5.6-sol`, `gpt-6`
and `gpt-6-astra`, among other model IDs. Availability in this inventory is not
proof of successful tool execution or quality. No credentials were logged.

The current provider implementation already sends Responses `reasoning.effort`
and `max_output_tokens`. Long reasoning streams alone do not establish that
the gateway ignores these controls, and no such gateway diagnosis is claimed.

After the A10 focused-handoff preflight terminates, if GLM still cannot submit,
the next controlled check should preserve the same approved historical task,
source files, scientific criteria and role request/time budget while explicitly
recording a different available model, initially `gpt-6-astra`. Do not change
the model of a running worker or describe a model transfer as a pure prompt
ablation. A completed alternative-model draft must still be checked for faithful
implementation; only a subsequent independent formal campaign can qualify an
algorithm. No preflight candidate may be imported into that campaign.

The A11 GPT-6 Astra request subsequently returned HTTP 403 before any model
output. It is unavailable under the current credential despite the inventory
entry. No alternate route or credential was used to bypass that denial. The
user confirmed continuing with the previously supplied GLM-5.3 credential.

A12 therefore remains on GLM-5.3 and isolates a transport limit instead: SSE
wire overhead is bounded separately from each event. The preflight uses a
16 MiB total stream limit and retains an 8 MiB event limit, 600-second generation
deadline, 900-second role budget and 24-request maximum. Defaults remain at
8 MiB until live evidence supports a change. Only character counts are recorded
for deltas, never their contents. This is not a claim that a larger limit
resolves prolonged reasoning or improves scientific performance.

Streaming decoder, framing limits and bounded transport recovery tests:
56 passed in 37.00 seconds in the dedicated WSL Conda environment.

A12 terminated unsuccessfully on 2026-09-27. GLM-5.3 completed five initial
requests, then the sixth reached the generation deadline after 603.65 seconds.
The failed stream contained 9,226,804 wire bytes and 42,723 reasoning-summary
delta events (131,219 characters), with no completed response. Thus the 16 MiB
wire limit allowed the previous 8 MiB boundary to be crossed but did not resolve
the missing submission. The 24-request role ceiling was not exhausted: six
requests were used. Reported usage is 85,481 tokens; the failed request has
unknown usage and must not be counted as zero. Original inputs and framework
hashes were unchanged. Evidence: runs/copykat-developer-preflight-20260927-a12.

Do not repeat this identical developer preflight or increase its deadline as
though that diagnoses the cause. Next examine plan implementability and an
explicit developer-to-planner clarification path. A historical plan specified
edge-dependent TV penalties while naming the original scalar-penalty Condat
solver without its weighted extension. This is a task-specification question,
not proof of why GLM stalled. The controller must not silently substitute a
different scientific method. Any future clarification or implementation must
remain model-authored, bounded and auditable in a fresh run.
