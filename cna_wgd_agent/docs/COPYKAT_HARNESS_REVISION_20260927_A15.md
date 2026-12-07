# A15: model-owned length correction before research artifact acceptance

A14 completed one GLM-5.3 request (11,953 reported tokens, no unknown completion)
and invoked submit_evidence, but its 14,790-character report exceeded the actual
13,774-character research handoff capacity. No scientific qualification occurred.
The A14 same-response prose correction was not needed in that request, so this
does not prove the model adopted that correction path.

Formal research and the isolated preflight now pass the same controller-derived
character limit into the research worker. The submission tool rejects an empty
or oversized report before writing evidence.md and returns the measured length,
limit and a request to remove repetition while retaining definitions, citations
and limitations. The original model-authored draft remains in the same tool
history. Only the model can submit the revision. No controller truncation or
rewriting occurs. The final handoff validator remains as defense in depth.

Rejected submissions no longer force a fresh researcher session. The worker
continues until a validated submission or its unchanged request/time budget;
repeated invalid output cannot increase the four-request, 300-second role
allowance. Planner, developer and scientific acceptance policy are unchanged.
This corrects artifact delivery, not mathematical validity or algorithm quality.

Validation: 36 WSL Conda tests passed in 128.83 seconds, including real worker
tool history, no-write-before-acceptance, same-workspace model revision, shared
role request exhaustion, handoff bounds and complete bounded campaign fixtures.

A15 isolated live preflight exited 0: 13,140 characters accepted against the
13,774-character limit; two physical requests, one disconnected stream with
unknown usage, 11,772 reported tokens. Framework bindings remained unchanged.
The successful response submitted directly, so this validates ordinary delivery
and handoff under the new code, not observed live use of the length-repair path.
Its report is not imported into a formal campaign. Post-terminal reading still
finds unverified mathematical claims (for example an update labeled NB EM without
showing that it optimizes the NB objective) and a misspelled method-card ID. These
remain model claims for the existing planner/reviewer checks, not certified
scientific recipes or demonstrated improvement.

The next fresh formal run uses the current code and unchanged five-round
configuration, original A2 seed, fixed data and CopyKAT outputs. A13's setup
audit remains evidence for those unchanged inputs; run_campaign revalidates all
inputs at startup and creates a new seal. No preflight candidate or edited
research artifact is supplied as a replacement for its own research stage.
