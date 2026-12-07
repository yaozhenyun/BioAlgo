# Model request failure: gateway recovery added; full live validation still pending

The latest user-authorized changes (Researcher submission, specific SSE
disconnection recovery and optional/unlimited total request counts) are in
[RESEARCHER_OPTIMIZATION.md](RESEARCHER_OPTIMIZATION.md). Historical counts,
limits and outcomes below remain descriptions of their respective runs.

## Latest full-run failure and corrective changes

`live-wsl-20260922-151732` passed its two native capability requests, then the
Planner received HTTP 504 after 61.801 seconds, before SSE headers were opened.
The request used streaming, low effort and 4096 output tokens. This establishes
that the earlier single successful Planner response did not establish service
reliability. A client generation-deadline increase cannot fix a gateway 504.
The university gateway's upstream cause remains unobservable from this client.

Two project recovery defects are now addressed:

1. The production configuration retained zero retries from diagnosis. It now
   explicitly allows two retries for HTTP 502/503/504, with 2/4-second backoff.
   Every attempt consumes the shared request budget, carries the same logical
   request ID and a distinct attempt ID, and retains the previous unknown
   completion. No tools execute from failed/partial responses. Retry scheduling
   is recorded. Authentication, schema errors, incomplete model output and local
   generation deadlines are not covered by this gateway retry rule. Diagnostics
   that explicitly select zero retries retain that behavior.
2. Explicit recovery of an exhausted transient model stage is supported for
   runs created with this code. `resume --retry-failed-model-stages` validates
   unchanged run/stage fingerprints, archives the full failed attempt in
   `stage_attempt_history`, increments the stage attempt, and keeps the same
   request ledger. Completed stages remain artifact-validated and cached. The
   flag does not authorize replaying interrupted running stages, candidate jobs,
   invalid plans, arbitrary errors, or runs created under older code.

The two existing failed live runs remain historical. The new linked launcher
starts `live-wsl-gateway-recovery-20260922-151732`, verifies unchanged scientific
settings, records the parent ledger hash, and subtracts the parent's three
requests from the original 24: **21 requests remain, including retries**.
Its fixed child ID and exclusive directory creation prevent repeated launch
from resetting that allowance. It reads only current-process `LLM_API_KEY`.

Verification: **93 regression tests passed in 133.72 seconds**, plus **3 launcher
tests passed in 5.24 seconds**, in the existing WSL Conda environment. Logs are
`runs/model-request-fix-20260922/gateway_recovery_final_tests.log` and
`runs/model-request-fix-20260922/recovery_launcher_tests.log`. Tests exercise two
transient gateway failures followed by a real Deep Agents artifact submission,
budget exhaustion, nonretryable errors, unchanged fingerprint checks, preserved
failed attempts, and a full fixture cycle that fails at research then resumes
without repeating Planner and produces two candidates with actual test jobs.
These are fault-injected offline checks, not live model acceptance. The parent
ledger hash remained `1c73ae79355f81ec576b166135cb373e31b0d84f99a4f09b0d09db18d7e3018c`.

```bash
bash /mnt/d/BioAlgo/cna_wgd_agent/scripts/start_recovered_cycle.sh
```

If this new-code run later exhausts gateway retries, explicit recovery uses:

```bash
bash /mnt/d/BioAlgo/cna_wgd_agent/scripts/bioalgo.sh resume --run-id live-wsl-gateway-recovery-20260922-151732 --retry-failed-model-stages
```

These changes improve bounded recovery; they cannot guarantee availability of
the external service. No live request was made for this patch. The read-only
launcher preflight confirmed `key_present=false` in the assistant's WSL process.
Computer-use was not used. Never retrieve the key from another shell's history,
environment memory, or files. The launching shell must supply it by inheritance.

The following sections describe earlier attempts and do not override this
latest full-run result.

## Verified direct WSL outcome

The user authorized direct terminal operation and further model calls. The
assistant used the existing key-bearing VS Code WSL terminal to launch the
diagnostic as a child of that shell. No key was read, copied, printed or saved.
Two new requests were appended to the same ledger, under a bounded cumulative
limit of twelve; ten requests are now consumed. Automatic retries remained zero.

The missing configuration was explicit reasoning effort and an output token
budget. [Z.ai's GLM-5.3 documentation](https://docs.z.ai/guides/llm/glm-5.3)
states that reasoning defaults to `max` and supports `low/high/max`; disabling
reasoning is not supported. The project previously sent neither effort nor
token limit. Both direct comparisons used the same model, university endpoint,
frozen task/evidence, Deep Agents worker and `submit_plan` tool, adding Responses
`reasoning={"effort":"low"}` and `max_output_tokens=4096`.

- `e9d98d8e8b954786912643ba8a1fc712`: completed in 56.779 seconds, 49 reasoning
  deltas, 6,604 reported tokens. A completed tool call reached local validation
  but was rejected with ValueError. Its rejected arguments were not retained,
  so the precise first contract violation cannot be reconstructed.
- `cd63106dd3e645e9a12f6fb373dc1bc2`: completed in 17.023 seconds, 4,978 reported
  tokens. The real model-generated plan passed the unchanged frozen DAG,
  role/status/outcome and artifact checks and was written to disk. Server ID:
  `2874c80e-25b6-4798-bbfd-4a5f71a6c096`.

Acceptance record:
`runs/diagnostic-live-wsl-20260922-090019/reasoning-validation/result.json`
reports `representative_role_succeeded=true`, `status=completed`, one new request,
and all three preservation checks true. The plan is under
`reasoning-validation/workers/session_53735353c9984895bb5499e4545b92f8/plan.json`.
The second comparison added safe contract-field diagnostics only; it did not
weaken validation or substitute a fixture. Invalid future plans are still rejected.

This demonstrates recovery with bounded generation controls, not proof of the
university gateway's internal root cause or guaranteed model reliability.
The prior one-tool request still timed out after 305.833 seconds with 11,834
reasoning deltas, so removing directory exploration alone was insufficient.
Four historical unknown completions remain unknown. Total reported diagnostic
usage is 48,199 tokens; these exclude unknown completions. This turn's two
requests reported 11,582 tokens; monetary pricing remains unavailable.

Provider validates and records the new parameters; `run_live` now forwards them
from `configs/first_cycle.yaml`, which selects the verified low/4096 settings.
Other models/configurations retain omitted-parameter behavior. The token limit
also covers reasoning; a future request that exhausts it remains a failure,
never a partial-success artifact. No full candidate development cycle was run.
Scientific data, evaluators, Docker, Conda and the database were not modified.

Final focused WSL Conda regression suite: **70 passed in 39.86 seconds**.
Log: `runs/model-request-fix-20260922/reasoning_control_tests_final.log`.
Coverage includes actual Deep Agents graph execution with protocol fixtures,
reasoning/token parameter forwarding and validation, secret redaction, timeout
classification, stream terminal handling, cumulative budgets, and orchestration.
These tests are separate from the two live API calls described above. A final
parent-file hash check found zero mismatches. The temporary terminal launcher
was removed after execution.

Do not resume the old failed run across changed code fingerprints. A separate
full run, when desired, uses the existing launcher and a fresh ID:

```bash
bash scripts/bioalgo.sh run --config configs/first_cycle.yaml --run-id live-wsl-reasoning-low-20260922
```

Earlier sections below retain the historical diagnostic sequence and describe
the state at those times, not the current acceptance result.

## Latest: directory exploration and reasoning-only generation, seven of eight requests used

The 300-second comparison did not solve the failure. It consumed three requests;
the third received 10,217 reasoning-summary deltas but no terminal response and
failed at 304.879 seconds. Its server request ID is
`4154cfdc-f418-4f40-b9f5-d382b6718dfb`. This is a local generation deadline,
not another 504. Seven diagnostic requests have now been consumed against the
user-approved cumulative limit of eight; three completions remain unknown.

Inspection of its worker audit shows the first response requested `ls, glob,
glob`, the next requested `glob, ls, ls`; the last two directory operations
returned errors. The workspace contains only the audit, with no `plan.json`.
The evidence contains provenance paths, while the Planner has a fresh virtual
workspace. The audit does not retain arguments or error bodies, so it does not
prove which paths failed or why the upstream model kept reasoning.

The Planner now exposes only `submit_plan` through its existing Deep Agents
graph. It receives the same frozen goal and evidence, with explicit instructions
to use embedded context rather than inspect provenance paths. A native Responses
request selects that tool. The local tool validates the existing five-task DAG,
roles, pending status, unevaluated scientific outcome and artifact contract,
rejects duplicate tasks, then writes the actual `plan.json`. Its supported
`return_direct=True` ends the graph without a second model request. Invalid
submissions cannot trigger automatic model repair. Other workers retain their
file tools. This changes the planning interaction, not the scientific question;
it does not substitute a scripted plan or treat partial streamed output as success.

The remaining-request continuation verifies the prior explicit approval for
eight, requires exactly seven recorded requests, appends to the same ledger,
and saves fresh code provenance in `plan-submission/link.json`. It hashes all
prior diagnostic files and parent artifacts. It neither resets the ledger nor
raises the budget. Run once in the existing key-bearing WSL terminal:

```bash
bash /mnt/d/BioAlgo/cna_wgd_agent/scripts/continue_model_diagnostic.sh --use-remaining-budget
```

The assistant's current WSL process still has no `LLM_API_KEY`, verified using
the read-only inspection command. No live request was made for this patch.
Validation: **61 focused offline tests passed** in the existing WSL Conda
environment; see `runs/model-request-fix-20260922/planner_submission_tests.log`.
Offline graph tests validate artifact creation in one request, rejection of
invalid/duplicate plans and prose-only responses, and preservation of ordinary
developer tools. Live service success remains unverified; the upstream may
still fail to produce a completed tool call. No full live cycle was launched.

The sections below are historical and their budgets and verification status
describe the corresponding earlier attempts.

## Earlier finding: local stream generation deadline was too short

The user ran the streaming comparison. Two model requests completed successfully:
`ffe1f991f8754230b2db4742d8c93b48` in 13.820 seconds and
`694b13565cb34e74ad17e758910f1d32` in 2.860 seconds. The third request,
`e2995326c48f4db999c2010ad6f24e21`, opened an SSE response in 3.695 seconds and
received 3,839 events / 830,968 bytes, but the decoder explicitly raised at its
120-second generation-duration check. This was a **local deadline introduced by
the streaming diagnostic**, not another HTTP 504 or a demonstrated socket idle
timeout. Total elapsed time was 123.783 seconds. Server correlation ID:
`89dc1738-26d3-4b33-9f1c-846dcea407c1`.

Fixed the mistaken coupling of socket timeout and generation duration. Provider
now accepts `generation_timeout=300` independently of `timeout=120`, validates
a finite positive generation limit no greater than 600 seconds, and records
both settings. Generation deadlines have a distinct exception class and
`timeout_kind=generation_deadline`. The existing byte limit and socket timeout
remain; deadline checks occur before/after reads, so a blocked socket can still
extend wall time beyond the generation limit. No unlimited timeout is used.

`configs/first_cycle.yaml` explicitly selects streaming, a 120-second socket
timeout, 300-second generation limit, and zero retries through supported project
configuration. The live orchestrator now reads these settings. Model, prompt,
scientific methods and evaluation settings are unchanged. No full live cycle
was launched. Safe event-type counters and tool-name/result-status audit fields
were added to distinguish generation activity and tool errors without logging
content or arguments.

Validation: **48 focused offline regressions passed**, including virtual-clock
reproduction of failure at 120 seconds and success past 120 seconds under the
300-second limit, independent timeout propagation, and offline worker integration.
See `runs/model-request-fix-20260922/generation_timeout_tests.log`.

There is still **no validated plan.json**: the saved workspace contains only the
tool audit. Provider responses completed, but the entire Planner task did not.
The new timeout fix has not yet been tested against the live service. The
generation may still fail or exceed 300 seconds; no service-success claim is made.

All **four original diagnostic requests are consumed**. Existing unknown IDs,
reported token usage (12,773 in this diagnostic ledger), and artifacts remain
unchanged. Earlier sections below describe the historical steps and budgets.

Only if the user explicitly approves four additional requests, run in the
existing key-bearing WSL terminal:

```bash
bash /mnt/d/BioAlgo/cna_wgd_agent/scripts/continue_model_diagnostic.sh --additional-request-budget 4
```

Executing this explicit flag authorizes **four additional requests**, with a
fixed cumulative diagnostic limit of eight. It cannot repeatedly expand that
limit. It appends to the same ledger, records the approval and new code/config
provenance in `generation-timeout-300/link.json`, keeps the original context,
disables retries, and writes a separate result. No existing result is overwritten.
Without the explicit flag, the exhausted four-request budget is not enlarged.
The assistant cannot inherit a key from another terminal and does not extract
credentials from files, histories, or other processes.

Failed run: `live-wsl-20260922-090019`. Inspected its frozen configuration/code,
request ledger, worker tool audit, SQLite stages/events (read-only), and report.

## Confirmed evidence

| Local request ID | Role / attempt | Result | Seconds | Reported tokens |
| --- | --- | --- | --- | --- |
| `b3fadb92e1094dd6b36483ff15a8c57b` | capability_native / 0 | Received tool call | 4.558 | 279 |
| `4ae5a8eadc8c46dba5428c799f621a77` | capability_native / 0 | Received final tool-result acknowledgement | 4.664 | 371 |
| `2f4fae2045ba4ba1b4fcb423b5a19307` | planner / 0 | HTTP **504**, remote completion unknown | 60.226 | Unknown |
| `a054f096baa14ea5896a28df6e3b25d3` | planner / 1 | HTTP **504**, remote completion unknown | 60.171 | Unknown |

The failed task is **planning**, stage **plan**, role **planner**. `capability`
and `evidence` completed. `plan` has one failed stage attempt; event 1240 starts
it, 1241 records failure, and 1244 records the blocked run. The worker audit has
one Planner model binding with seven file tools. The last two requests are two
transport attempts of that one logical action, not separate worker actions.
The original four requests, 650 reported tokens, and two unknown-completion IDs
remain intact. No candidates were generated.

The actual client received HTTP error responses. The old `HTTPError` handler
classified 504 as generic `network`, retried it once, and discarded the exception
chain. This is the confirmed provider defect. The records do **not** demonstrate
a client read timeout: the configured live socket timeout was **120 seconds**.
The identity of the gateway/upstream component producing the approximately
60-second 504 responses is unknown; old response headers, bodies, and exception
chains were not retained. No claim is made that a local timeout increase repairs
this server-side failure. No timeout, endpoint, model, or global proxy setting
was changed.

## Probe versus Planner

Both used the same Provider instance, Python `urllib.request.urlopen`, JSON POST
to `https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1/responses`, model
`glm-5.3`, `stream=false`, `store=false`, and an 8 MiB response limit. The endpoint
and model match the frozen capability fingerprint. Deep Agents/LangChain convert
messages and tools through `ResponsesChatModel`; their OpenAI SDK clients do not
send these requests. There were no SDK retries. Provider retries allowed one
additional attempt.

The in-run probe also used the 120-second timeout (standalone doctor defaults
to 60 seconds). urllib exposes a shared socket timeout for connection/read/write
operations, not independent connect/read/write/pool settings or an overall
generation deadline. The probe used one echo tool followed by its actual tool
result. The Planner supplied its role/harness instructions, frozen evidence,
original task, and seven file tools. Original payload byte counts were not
logged; diagnosis now measures them without saving request bodies.

Historical proxy selection cannot be recovered. Current-process inspection
selects no proxy for this endpoint; that is not evidence about the earlier
key-bearing terminal. No Docker Hub proxy setting was copied to this route.

## Targeted changes

- Provider distinguishes HTTP status errors, socket timeouts (including nested
  `URLError.reason`), TLS, HTTP protocol failures, JSON parsing failures, invalid
  model outputs, network connection failures, and application programming errors.
  HTTP 504 no longer triggers generic network retries or a capability fallback.
  Its remote completion remains unknown; costs are not erased.
- Each new attempt records logical/local request IDs, task/role/stage, exception
  classes and safe stack locations, status/errno, elapsed time, effective socket
  timeout, endpoint host/path, payload byte count, message/tool counts, streaming,
  and credential-free proxy selection. No headers, request bodies, HTTP error
  bodies, exception messages, or stack locals are logged. The original exception
  object/chain is available in memory via `ProviderError.original_exception`,
  with automatic traceback chaining suppressed; it is not serialized to disk.
- A private urllib opener uses the recorded standard proxy-handler configuration,
  avoiding ambiguity from a cached process-global opener. No HTTP SDK, TLS policy,
  or environment setup was changed.
- The unchanged Planner prompt is shared with the diagnostic script. The script
  verifies it against the old snapshot's literal prompt and checks the current
  model/endpoint against the frozen capability fingerprint.

## Tests and remaining action

Executed in the existing WSL Conda environment: **37 passed**:

```bash
python -m pytest -q tests/test_request_diagnostics.py tests/test_provider_execution.py \
  tests/test_integration.py::test_two_candidate_orchestration_with_explicit_protocol_fixture
```

These cover error categories, nested causes, redaction, actual opener timeout
propagation, native and JSON-action protocols, retry/logical-ID accounting,
the four-request ceiling, and worker/orchestrator behavior with offline fixtures.
The fixture test makes no real API calls. Evidence is in
`runs/model-request-fix-20260922/pytest.log` and `inspection.json`.

**Representative Planner after the patch: reproduced, still failed with HTTP
504.** The user executed the diagnostic in the existing key-bearing terminal.
The saved `runs/diagnostic-live-wsl-20260922-090019/result.json` confirms one
request, no retries, and HTTP 504 after **61.557 seconds**, despite the configured
120-second socket timeout. It sent 23,568 bytes, one message and seven tools,
without streaming or an explicitly selected urllib proxy. Local request ID:
`bbf876492db443c1ae953e13e79795a0`. Remote completion and token cost remain unknown;
all parent-run file hashes are unchanged. The corrected diagnostics worked, but
the service failure is not repaired. Conda's final error reports the script's
nonzero exit status; it does not indicate an environment failure.

One of the four permitted new diagnostic requests has been used. Do not delete
the diagnostic directory or reset its ledger to rerun the command. The remaining
three requests have not been used. No full development cycle, candidate run,
Docker change, Conda change, data change, or knowledge-database write was made.

The repeated approximately 60-second HTTP errors are consistent with a gateway
or upstream limit, but the producing component and its underlying cause remain
unidentified. Server-side route/upstream logs are needed to establish that cause.
The local request ID is an application identifier, not a server correlation ID.
Increasing the client's timeout alone cannot prevent a received HTTP 504.
Streaming support and whether it would avoid the failure have not been tested.

Command already executed by the user (do not repeat/reset it):

```bash
bash /mnt/d/BioAlgo/cna_wgd_agent/scripts/diagnose_model_request.sh
```

It created the linked run directory
`runs/diagnostic-live-wsl-20260922-090019/`, reuses the frozen approved evidence and
Planner task, and calls the same Deep Agents worker/Provider path. It disables
automatic retries, skips the echo probe and full development cycle, and caps all
model requests at **four total**, including tool continuations. A text response
alone is insufficient: success requires an actual `plan.json` satisfying the
original dependency/role/artifact contract. The original run's file hashes are
checked afterward. `link.json`, `model_requests.jsonl`, and `result.json` retain
the diagnostic relationship, accounting, and outcome. Reinvoking an existing
diagnostic directory is refused rather than resetting its budget.

Do not resume the old failed run after this code change. Its fingerprint checks
remain enabled and its records have not been rewritten. The linked diagnostic
does not register candidates or advance the original SQLite workflow.

## Controlled streaming comparison prepared

The next diagnostic changes only the request's `stream` field to `true`, keeping
the original Planner task, evidence, model, endpoint, seven file tools, socket
timeout, and native tool protocol. This tests a transport hypothesis; streaming
has **not** been established as a fix for the university endpoint's HTTP 504.
The normal live workflow still defaults to non-streaming.

The bounded decoder follows the [Responses streaming event protocol](https://platform.openai.com/docs/api-reference/responses-streaming):
only a terminal response is passed to the existing response/tool parser. It
retains complete reasoning/tool items and usage. Partial tool arguments, premature
EOF, malformed events, and remote error events cannot become successful output.
The byte limit remains 8 MiB; stream duration is checked between reads against
120 seconds, and a blocking read remains bounded by the 120-second socket
timeout. These are not a strict combined 120-second wall-clock deadline.
The university service's support for this protocol remains to be verified.

Safe observations now include response-header latency, first SSE-event latency,
event/byte counts, and a small allowlist of server/correlation headers. API-key
matches and all authorization/cookie headers are excluded. Bodies, deltas, and
tool arguments are not written to the diagnostic ledger.

Run the following **new** command in the existing key-bearing WSL terminal:

```bash
bash /mnt/d/BioAlgo/cna_wgd_agent/scripts/continue_model_diagnostic.sh
```

This appends to the existing `diagnostic-live-wsl-20260922-090019/model_requests.jsonl`;
the already consumed request counts toward the same four-request limit, leaving
at most three calls including tool continuations. There are no retries or probe
calls. An exclusive Linux file lock prevents concurrent continuation, and the
same streaming comparison cannot be automatically repeated. A damaged ledger
is refused, not repaired/reset. The old result/link files and ledger prefix are
preserved. New code provenance and output go to the `streaming-comparison/`
subdirectory, whose `result.json` requires the original validated Planner artifact
for success. This is not a resume of the old fingerprinted scientific run.

Offline validation: **45 tests passed** (SSE completion/truncation, tool protocol,
safe headers, partial-stream unknown completion, and shared-budget preservation,
plus the existing provider/worker regressions). Results are saved in
`runs/model-request-fix-20260922/streaming_tests.log`. Current-session API-key
availability is false, so the assistant cannot perform this live comparison;
no secrets are read from files or other processes.
