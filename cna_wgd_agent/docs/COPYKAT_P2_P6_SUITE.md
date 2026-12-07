# Fixed P2 and P6 real benchmark

`configs/real_benchmark_p2_p6_suite.json` is the frozen suite; its input protocol is
`configs/real_benchmark_p2_p6_inputs.json`. Four sections represent **two patients**:
P2 ST rep1/2/3 and P6 Visium rep1. Candidate execution is sequential by section.

P2's official CopyKAT 1.2.5 outputs already completed on 2026-10-07. The harness
imports the verified raw native gene-by-cell outputs, binds observation hashes,
checks completed container receipts and review hashes, and freezes each domain.
No new CopyKAT inference is necessary. P6's historical native/domain assets and
all earlier run reports remain unchanged.

Each section uses every retained non-reference CopyKAT tissue spot and its fixed
gene domain. P2 has no independent normal/tumor annotations; its all-false input
reference mask means unknown, not all tumor. The suite never selects spots using
the candidate's inferred normal mask, CopyKAT aneuploid labels, or DNA agreement.
For each patient, section profiles receive equal weight on their frozen common
100 kb bins. P2's three replicates therefore cannot outweigh P6 as three patients.
No averaging between patients may hide one failing patient. Per-section metrics,
retention and aligned profiles remain available for diagnosis and plotting.

The frozen P2 aggregate has 8,782 bins (PCC -0.3153018323; gain AUC 0.4082236036;
loss AUC 0.3075701485; macro AUC 0.3578968760). The poor concordance does not
validate the P2 DNA fit: FACETS purity is 0.2755, many segments have TCN=0, and the
reference is explicitly `provisional_low_purity_not_accepted_ground_truth`.
This is an exploratory bulk RNA/DNA agreement gate, never formal per-spot,
absolute-copy, clone, or WGD accuracy. P6 retains its prior 5,338-bin domain (PCC
0.1306750239; macro AUC 0.7027628723). All of these public data are used for
development selection, not independent patient validation.

Read-only verification in the dedicated WSL environment:

```sh
conda run --no-capture-output -n cna_wgd_agent -- python scripts/prepare_copykat_real_suite.py --check
```

`scripts/prepare_copykat_real_suite.py` without `--check` builds a **new** frozen
suite from `configs/real_benchmark_p2_p6_plan.json`; it rejects existing output
paths and never starts inference. Use new `--suite` and `--assets` paths for a new
version. `scripts/audit_copykat_real_suite.py` independently compares every P2
section's frozen PCC/AUC and bin count with the earlier measured primary report.

Runtime API:

- `load_real_suite(root, path, require_ready=True)` returns absolute protocol,
  observation, section-domain and patient-domain paths after integrity checks.
- `real_suite_readiness(root, path)` returns `ready`, per-patient/section status,
  and explicit blockers; unavailable baselines never receive placeholder metrics.
- `score_real_suite(root, path, predictions, output)` requires exactly one
  prediction manifest per section ID. It emits section `aligned_cn.tsv`, patient
  aggregates, and `result.json` with separate P2/P6 metrics and scientific scope.
- `score_partial_real_suite(root, path, predictions, output)` retains valid
  section metrics when other executions fail. A patient receives metrics only
  when all of its required sections remain valid; another complete patient's
  score is retained. Partial results cannot pass the full-suite gate.

The frozen suite uses project-relative paths. New section domains resolve source
paths relative to their own manifests; old P6 relocation wrappers stay intact.
Copy `configs`, `baselines`, required observations/truth and pinned upstream
sources together when moving this project. Earlier `runs` are retained evidence,
but the frozen suite does not require them for future candidate scoring.
