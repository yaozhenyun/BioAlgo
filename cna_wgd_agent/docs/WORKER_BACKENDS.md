# Worker and execution backends

Runtime uses ordinary Python and the configured model API. Codex is not a runtime dependency.
The implementation was checked against the installed Deep Agents **0.7.15**, LangChain
**1.4.2**, and langchain-core **1.6.3** signatures. Dependency versions are pinned by the project.

The [official customization documentation](https://docs.langchain.com/oss/python/deepagents/customization),
[profiles documentation](https://docs.langchain.com/oss/python/deepagents/profiles), and
[filesystem backend documentation](https://docs.langchain.com/oss/python/deepagents/backends)
were inspected for model injection, virtual filesystem tools and default subagent behavior.
No site-packages changes are required.

## Connection and accounting

`Provider` reads only `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`. The non-secret
defaults are `https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1` and `glm-5.3`.
Only set the key in your own process environment. Do not put it in YAML or source files.
Tracing is disabled. No raw patient matrices or images are sent by the worker adapter.

`Provider.capability_check()` performs a two-request local echo round trip through the
Responses endpoint. It validates status, native function arguments, call IDs, the actual
local result, and the returned final text. Reasoning summaries never become final outputs.
Raw protocol items are retained across native tool turns. Native tool support, vision,
streaming and structured output are separate capabilities; the last three remain untested.

If native function calls are rejected or ignored, a separate JSON-action round trip can
verify `json_action`. This adapter requests exactly one JSON tool action or final object,
executes the requested framework tool, and returns its result in the next request. Invalid
JSON and unknown tools fail explicitly. It is not reported as native tool support.

Both adapters drive the same Deep Agents loop and file tools. Tests use clearly labeled
protocol fixtures and actually exercise file writes, edits and searches. They do not
establish that any live endpoint supports these capabilities.

One `Provider` instance must be shared by every role in a run. Its append-only, flushed
JSONL ledger counts every request attempt, including probes and retries, before network
dispatch. The default limit is 24 across all roles. Reported usage, returned model identity,
latency and error category are recorded without prompts, response bodies or credentials.
Authentication, quota, unsupported capability, network, malformed model output and budget
errors are distinct. Only network failures retry (default once, configurable up to three).
Network failure and a start event without completion are explicitly unknown completion;
retrying may duplicate remote work/cost. No monetary estimate is invented.

## Reusable workers and switches

`DeepAgentsWorker(provider, backend="native", evidence_context=True,
artifact_completion=True).run(role, prompt, workspace, evidence=None,
required_artifacts=(), initial_files=None)` returns a `WorkerResult` with final text,
unique session directory, checksummed requested artifacts, backend and effective tool audit.
Roles are `planner`, `researcher`, `developer`, and `critic` (`reporter` is an alias).
Use `initial_files` to carry approved prior candidate code into a repair session.

Deep Agents supplies `ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep`, planning
and context management. An explicitly registered harness profile disables the implicit
general-purpose child and excludes `task`/`execute`; every model binding audits effective
tools and rejects either tool if it reappears. A bare `subagents=[]` is insufficient.
The initial MVP delegates roles through the deterministic orchestrator, with no hidden
SDK subagent requests. Future explicit children must share the same Provider ledger and
receive separately approved workspaces/tools; enabling SDK defaults is not supported.

Evidence-preserving instructions and artifact completion checking can be switched
independently. Turning off artifact checks does not authorize the orchestrator to register
missing scientific outputs as successful. Feedback/replanning limits belong to the
deterministic orchestrator. Framework recursion and request limits bound the worker loop.
File path restrictions are not an operating-system security sandbox.

## Approved environments and durable jobs

`EnvironmentRegistry` resolves approved IDs to fixed `EnvironmentSpec` objects. The model
cannot select arbitrary host interpreter paths. A candidate dependency change is a
separate, reviewed environment build; job submission never invokes pip/conda installation.

`JobRunner` exposes `submit_job`, `get_job_status`, `read_job_log`, `cancel_job`, and deterministic
`wait`. A content/specification fingerprint gives the default stable job ID. Completed
jobs are reused only after validating artifact hashes. Reusing an explicit ID with changed
code, inputs, arguments or environment is rejected. An interrupted supervisor yields
`unknown_after_restart`, never an automatic duplicate execution. An independent CLI checks
the supervisor's process-start identity and can request cooperative cancellation through a
per-job marker without signaling an unverified PID. Inspect a stale job's persisted
PID/container and artifacts before deliberately scheduling a replacement job.

The candidate workspace must contain **only approved code and observation inputs**.
Do not place evaluation truth under any filename in that workspace. Symbolic links and
obvious private evaluation subdirectories are rejected as defense in depth, not as a
complete data-classification mechanism. The orchestrator exports observations separately.

`submit_job(environment_id, workspace, script, args, expected_artifacts, job_id, timeout)`
runs a Python script relative to the approved workspace. Argument placeholders
`{workspace}` and `{output}` are resolved by the runtime. Expected artifacts are relative
to the per-job output directory. Metadata records exact command, interpreter/environment,
working directory, source/input hashes, exit code, elapsed time, log path and output hashes.
Complete stdout/stderr logs are saved; tools return bounded tails (8 KiB default, 64 KiB max).

The default execution environment is a prebuilt Docker image. Docker uses no network,
read-only source/input mounts and root filesystem, one CPU, 1 GiB memory, a 64-process limit,
no Linux capabilities and no-new-privileges. Only a separate output directory is writable.
Private truth and the evaluator are never mounted. Images are not pulled at job runtime.
The image build in `container/Dockerfile` is a separate authorized dependency step.
Docker availability and an approved built image are prerequisites, not presumed successes.

Host execution requires explicit `--allow-local-execution`. It uses an approved interpreter,
Python isolated mode and a minimal environment allowlist without model/cloud credentials.
It **does not prevent arbitrary host filesystem/network access** and must not be described
as sealed evaluation or a security sandbox. Docker failures never silently select host mode.
Timeout/cancellation terminates process groups on POSIX and kernel Job Objects on Windows;
tests verify that spawned child processes cannot write their delayed marker afterward.

## Validation status

The checked-in tests exercise mocked native and JSON-action protocol loops, actual framework
file editing/search, shared budgets, credential filtering, local process artifacts/logs,
timeout/cancellation descendants, private-input rejection, and stable-job recovery.
Live endpoint success is reported only from a real capability check. Missing `LLM_API_KEY`
blocks only live work. Docker execution remains unverified when Docker is absent.
