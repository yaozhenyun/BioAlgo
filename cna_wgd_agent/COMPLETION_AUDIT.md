# Debugging and algorithm delivery audit

This audit concerns the active request to debug the existing WSL project and
deliver a useful algorithm. It does not claim completion of biological WGD
inference or discovery of a superior published method.

| Requirement | Inspected authoritative evidence | Outcome |
|---|---|---|
| Actual model connection and tool round trip | `runs/live-wsl-planner-correction-20260922/capability.json`, request ledger | Two-call native round trip succeeded |
| Full live development cycle, not scripted substitution | Same run's `live_status.json`, worker artifacts, `experiments.json`, `review.json` | Completed, two real API candidates, 36 evaluations, API review |
| Recover transient stream failures without rerunning completed work | Same cumulative request ledger and SQLite stage history; resumed process exited 0 | Failed attempts retained; completed stage artifacts reused |
| User-authorized total request limit removed | `configs/first_cycle.yaml`, actual provider summaries | `max_model_requests: null`; per-request retries remain bounded |
| Invalid planning output does not terminate unnecessarily | Planner schema/correction tests and actual valid plan | Frozen task contract preserved; at most two correction requests |
| Zero-callable development output is not promoted as usable | `development_viability_failure`, development/integration tests | Entire abstention triggers repair; evaluator abstention reporting unchanged |
| Deliver executable improved algorithm | `algorithms/pooled_relative_cna_v4_1/candidate.py`, lineage, frozen copy | API-origin mechanism with explicit engineering repairs; SHA256 matches freeze |
| Independent evidence of useful performance | `runs/pooled-v4-1-assessment-20260922/assessment.json` | All preregistered engineering criteria passed on 70 worlds / 10 new seeds |
| No isolated-metric or abstention shortcut | Same assessment: RMSE, gain/loss F1, mean/minimum coverage, all failures | All gates passed; scenario results and false signals reported |
| Input correctness and original workflow shape | `quality-inputs-v4-1-20260922/result.json`, `quality-small-input-v4-1-20260922/summary.json` | All five input checks passed; seven 48-by-120 jobs succeeded with full coverage |
| Real-data usability without fabricated truth | `real-p6-pooled-v4-1-20260922/application.json` and prediction bundle | 2000-by-6000 public P6 application completed in Docker, 91.5% coverage; accuracy explicitly unsupported |
| Reproducible delivery | Algorithm README, frozen code/plan hashes, assessment JSON/Markdown/HTML/PNG, audit/apply scripts | Commands and artifacts available; applying saved algorithm needs no API |
| Preserve scientific evaluation and execution boundaries | Unchanged evaluator/simulator sources; job records | Docker default retained; no truth or model credential provided to candidates |

Independent evaluation: RMSE 0.254062 vs 0.419107; CNA-containing-world gain F1
0.608011 vs 0.460882; loss F1 0.542908 vs 0.386996; mean coverage 0.996643;
minimum world coverage 0.963333; zero failures. Paired seed-bootstrap RMSE
difference interval [-0.166683, -0.163288]. These results concern the declared
synthetic relative-CNA subtask only. Transcriptional confounding and boundary
resolution remain limitations documented in the report.

Relevant local tests: 46 Planner/provider/researcher/integration checks passed
after the planning fix; 8 development/integration checks passed after the
viability fix; 7 assessment/viability checks passed after adding the independent
assessor (overlapping tests are not counted as new evidence). Runtime checks
above used actual API calls or actual Docker candidate jobs, as labeled.
