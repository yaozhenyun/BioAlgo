# Robust campaigns, compact artifacts and independent algorithm origins

This revision runs only on the server at `/opt/bioalgo`. It does not start a paid algorithm search by installation. Official CopyKAT preprocessing of the new nine real regions is a separate requested baseline job.

## Entry points

The existing default algorithm origin remains `parent`. `bioalgo run --route parent|denovo|both` can override `algorithm_route`. The server runtime provides `server-parent-v4.yaml`, `server-denovo-v1.yaml`, and `server-dual-v1.yaml`. Each requires a fresh run ID. Each new configuration explicitly requires the frozen supplemental CopyKAT manifest, and refuses to start if the baseline is missing or corrupted.

```bash
bash /opt/bioalgo/runtime/bioalgo.sh run --config /opt/bioalgo/runtime/server-parent-v4.yaml --run-id UNIQUE-PARENT
bash /opt/bioalgo/runtime/bioalgo.sh run --config /opt/bioalgo/runtime/server-denovo-v1.yaml --run-id UNIQUE-DENOVO
bash /opt/bioalgo/runtime/bioalgo.sh run --config /opt/bioalgo/runtime/server-dual-v1.yaml --run-id UNIQUE-DUAL
```

These are launch examples, not evidence that a campaign was run. New qualification seed IDs must be reviewed for prior consumption before a future launch. The two configured lanes use distinct seeds and must also be disjoint from development seeds. Repeated real patients are public development data, never unseen-patient validation.

## Origin and roles

Parent route: unchanged seed loading, fresh seed measurement, researcher synthesis, manager-selected parent, proposal review, developer, implementation review, measurement, analyst, and bounded repair/refinement. Old configurations continue to work.

De novo route: suppress `seed_candidate`, `lessons_file` and `research_synthesis` before reading inputs. Freeze a fresh public primary-literature catalog; the model roles do not have unrestricted network access. A general researcher supplies the scientific task overview. A new literature researcher inspects the frozen source packet/cards and separates paper-reported evidence, procedure and limitations. An idea generator proposes at least three alternatives, chooses one, and specifies objective, units, ordered estimator, reference-free behavior, H&E dataflow, uncertainty and memory. A reviewer checks that plan before a developer starts from an empty file. The first candidate is `round-001`, has no parent, and is immediately eligible for the full normal qualification/release checks. Subsequent rounds use the existing manager loop within this independent archive. The five-round cap counts the first fresh candidate; there is no additional imported seed.

The initial design and every implementation remain original sealed model submissions. Controller code supplies interfaces and validators, not an algorithm. No first-launch failure can silently reuse an old candidate. Publication venue is contextual metadata; unreported impact factors or venue-based accuracy claims are prohibited. Abstract-only evidence cannot establish unreported methods. `literature_catalog` can name a previously frozen verified catalog for reproducible/offline inputs; the algorithm and design are still generated afresh for each launch.

`both` starts two independent processes, archives, logs, provider budgets and release decisions. One lane's failure does not stop the other. The aggregate configuration explicitly splits CPU/RAM/workers and requires distinct qualification seeds. A result in one lane never qualifies the other. Existing run folders are not resumed or overwritten.

## Context robustness

Decision summaries have a deterministic 12000-character ceiling and preserve candidate identity and acceptance checks. Large nested evidence becomes an explicit file/JSON-pointer reference with digest and omission counts. Full evidence remains available via read-only navigation. Developer tasks stay in files instead of concatenating giant prompt bodies. Proposal reviewers also receive the full paged parent feedback.

Before model requests, a conservative 180000-Unicode-character serialized-input ceiling is enforced. This is a transmission guard, not an exact model token count. Old tool results may be moved losslessly to hash-bound `context-history` files; task/system/tool-call identities and current errors remain. The reader follows those files when needed. There is no extra summarization model call and no replenished request budget. Context integrity or capacity failures are operational failures, not failed scientific proposals. All roles retain finite request/time budgets and explicit final-submission reserves.

## Supplemental acceptance

The original four-patient, simulation, reference-free and H&E thresholds are unchanged. The optional prospective `supplemental_real.copykat_baseline` adds a separate immutable official CopyKAT comparison over nine GRCh37 regions in five patients. Each region uses its own bulk-DNA truth and fixed 100 kb CopyKAT domain. Region scores are averaged within patient, then the five patients receive equal weight. Required: all fixed CopyKAT entries covered, at least 95% eligible callability, nonnegative patient-mean PCC and Macro AUC deltas, no patient's PCC/Macro AUC drop greater than 0.02, and no Gain/Loss AUC drop greater than 0.03. Undefined or missing evidence fails closed. No absolute performance floor is added to provisional DNA labels.

The baseline is evaluator-owned and never passed to candidate inference. Baseline and source hashes are checked at launch and independent release recomputation. Supplemental checks enter measured feedback and qualification; failure cannot be hidden by a primary-only pass. Exact policy/version, producer and image provenance are frozen with the baseline. See `supplemental_copykat_hra000437_v1.md`.

## Output and concurrency

See `compact_artifacts.md` for shared prediction axes, exact-byte hardlink deduplication, streamed matrix preparation and legacy-read/replay compatibility. No output values or dtypes are downcast. Default reports render at most 12 prespecified representative cases, while every case's numeric metrics and complete raw predictions remain available for replotting. Filesystem tools must preserve hardlinks when archiving to retain the storage saving.

Independent simulation, reference-free, real-section/image-arm and supplemental-region cases can run concurrently. At most the declared worker count is submitted. Scheduling reserves each container's requested RAM plus an equal host-side allowance, and limits native BLAS threads in the parallel pool. This is a conservative scheduler budget, not an OS hard cap on total host RSS; Docker enforces each container's actual memory/CPU limit. Source order determines returned evidence, regardless of finish order. First errors stop new submissions and drain active cases so terminal receipts survive. Model/review/release stages remain ordered within each lane.

Single-lane server defaults: 8 CPU / 64 GiB scheduler budget, at most 4 primary cases or 2 supplemental regions. Dual defaults: 16 CPU / 128 GiB aggregate, split evenly across independent lanes. No changes to other users' cluster jobs or software are required.
