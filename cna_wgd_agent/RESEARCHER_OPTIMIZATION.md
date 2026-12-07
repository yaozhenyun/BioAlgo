# Researcher submission, stream recovery and optional request ceilings

The user authorized removing the total model-request ceiling. New first-cycle
runs now use `budgets.max_model_requests: null`. `null` means no count ceiling;
zero still means no requests permitted and positive integers retain the prior
finite budget behavior. The default contract remains 24 for other configurations.
Every attempt and reported token count is still recorded, including failed or
unknown completions. No historical configuration or ledger was rewritten.

A counted request is one HTTP attempt to the model, including capability probes,
each worker conversation turn, and transport retries. Local filesystem tools do
not directly consume model requests, but asking the model what to do after a
tool result consumes another request. This project counter is separate from any
provider account quota or pricing; removing it does not remove provider limits.

The original Researcher spent four successful responses exploring a fresh
virtual workspace; two directory operations failed. Its next stream ended after
72.961 seconds and 221 events without a terminal response, leaving no evidence
artifact. The local stack identified EOF in `read_response_stream`, not a local
generation deadline. The failed run remains
`live-wsl-gateway-recovery-20260922-151732`.

## Changes

- Researcher retains its Deep Agents graph and the complete frozen evidence
  context, but exposes only `submit_evidence(content)`. The model synthesizes
  that evidence, cites provided IDs/locators, and reports gaps. Provenance paths
  are explicitly not mounted files. The local tool writes `evidence.md` and
  ends the graph without directory exploration or a closing model request.
  Empty and oversized artifacts are rejected. This is artifact completion,
  not verification of scientific truth or citation correctness. Developer
  filesystem tools remain available.
- EOF, incomplete HTTP reads and connection resets during SSE decoding become
  `StreamDisconnected`, still classified as protocol failures and unknown
  remote completions. With `retry_stream_disconnects: true`, the provider
  retries the same logical input using its existing two-retry ceiling and
  backoff. Partial deltas or tool items are discarded and never executed.
  Malformed JSON, remote error events, invalid terminal envelopes, premature
  `[DONE]`, byte-limit errors and local generation deadlines are not silently
  reclassified as recoverable disconnections.
- Explicit same-code stage recovery accepts only recorded transient gateway
  errors or the new specific disconnection marker, preserving failed-attempt
  history. Other protocol failures remain ineligible. Changed code fingerprints
  and interrupted running stages still cannot be bypassed.

The total count is unlimited, but retries per request (2), socket timeout (120
seconds), stream generation deadline (300 seconds), response byte bound (8 MiB),
worker graph steps (32), candidate repairs (2), and output tokens per model
response (4096) remain bounded. The token cap includes reasoning; exhaustion is
not accepted as a complete response. These controls address different failure
modes and are independently configurable where supported.

## Launch and verification

### Latest Planner result and correction

The previously launched `live-wsl-optimized-evidence-20260922` is now blocked
with `model_output`, after three completed requests and 5408 reported tokens.
Its total request limit is null and no completions are unknown. The submitted
plan omitted research and supplied incorrect output contracts; no candidate
was generated. This is a local plan-validation failure, not a request-count cap.

The Planner tool now exposes five-item cardinality, approved task IDs and the
artifact contract in its JSON schema. The original deterministic validator
still checks roles, dependencies, outcomes and input restrictions. Invalid
plans receive public-contract feedback for at most two correction requests;
each uses the same Provider ledger and budget. No plan artifact is written
until the entire proposal passes. The native protocol preserves function-call
IDs and reasoning items; the JSON-action backend carries equivalent feedback.
Network failures retain the separate bounded transport retry policy.

The historical launcher below is single-use and its run already exists. After
code changes, use the standard CLI with a fresh ID, from a process that inherits
LLM_API_KEY:

```bash
bash /mnt/d/BioAlgo/cna_wgd_agent/scripts/bioalgo.sh run --config /mnt/d/BioAlgo/cna_wgd_agent/configs/first_cycle.yaml
```

The assistant's current WSL and Windows processes do not inherit the key; no
live request has been made for this Planner correction. Offline regression
fixtures must not be represented as a successful live algorithm run.

Planner correction verification: 46 tests passed in 54.38 seconds in the
dedicated WSL Conda environment (`test_planner_submission`,
`test_gateway_recovery`, `test_researcher_optimization`, `test_integration`).
These include invalid-then-valid correction and repeated-invalid termination
for both native and JSON-action transports, request/token accounting, no
premature artifact writes, gateway recovery and the fixture integration cycle.

### Historical launch and verification

Changed code requires a new linked run. This launcher preserves the prior run,
records its ledger hash and explicit unlimited-count authorization, verifies
that scientific settings are unchanged, and refuses duplicate starts:

```bash
bash /mnt/d/BioAlgo/cna_wgd_agent/scripts/start_recovered_cycle.sh --optimized
```

New run ID: `live-wsl-optimized-evidence-20260922`. This option supersedes the
earlier remaining-21 budget only for this newly authorized run; the old records
retain their original limits. Credentials must be inherited as `LLM_API_KEY`;
computer-use and key recovery from other processes are not used.

Tests use the installed WSL Conda runtime and actual Deep Agents graph with
explicit protocol fixtures. They verify direct artifact submission, native and
JSON-action compatibility, no execution of partial tool calls, bounded retries
with an unlimited total, persisted accounting beyond 24 calls, rejection of
other protocol failures and invalid artifacts, stage recovery and unchanged
scientific settings. Offline tests do not establish live-service reliability.

Results: 107 main regression tests passed in 140.67 seconds; after adding three
more recovery/launcher cases, the targeted 19-test suite passed in 13.85 seconds
(16 cases overlap the main suite). Logs are
`runs/model-request-fix-20260922/researcher_optimization_tests.log` and
`runs/model-request-fix-20260922/optimized_recovery_tests.log`.
The linked-launch preflight confirmed both limits are null and the current
assistant WSL process has no key. No live API request was made for this patch.
