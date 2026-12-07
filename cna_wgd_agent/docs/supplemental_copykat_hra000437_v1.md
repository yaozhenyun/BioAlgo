# HRA000437 official CopyKAT acceptance, version 1

This is a prospective addition to the existing four-patient cSCC acceptance contract. The original primary, simulation, reference-free, H&E and replay gates are retained. The new rule was fixed before evaluating a new candidate under it; historical candidate scores were not used to set the thresholds.

## Population and unit of analysis

Nine source-verified regions from five patients: HCC-1L/T, CHC-1L/T (patient cHC-1), HCC-3L/T, HCC-4L/T and ICC-1L. Each region uses its own adjacent-tissue bulk WES/FACETS DNA reference. Score each region on its frozen CopyKAT domain, average metrics equally across regions of each patient, then average the five patients equally. Do not average profiles across distinct regional DNA truths, and do not treat nine regions as nine independent patients.

## Prespecified acceptance

The machine-readable policy is `configs/supplemental_copykat_hra000437_v1.json`, SHA256 `f6168cdd087d2a551f1b3b56113ff2f1ea41942c68418f00e65466531c1adf8d`.

- Mean patient delta PCC and mean patient delta Macro AUC must each be at least 0.
- Each patient's PCC and Macro AUC may decrease by at most 0.02; Gain and Loss AUC may each decrease by at most 0.03.
- Every region must cover 100% of the fixed, eligible CopyKAT spot/gene domain and at least 95% of all eligible assayed input entries.
- All regions, methods and metrics must be present and finite. Undefined classes or constant-profile PCC are not assigned invented values.
- Existing supplemental execution, source identity, spatial uncertainty invariance, resource measurement and independent recomputation remain required.

These margins support a noninferiority screen on provisional adjacent bulk-DNA references. No new absolute PCC/AUC floor is imposed on this supplementary cohort. Primary cSCC gates continue to demand improvement. This is development evidence, without held-out patient, spot DNA, clone, absolute-copy or historical-WGD claims.

## Official execution and coordinate semantics

CopyKAT 1.2.5 runs unchanged inside the existing pinned image with a verified OCI image identity proof. It receives every input spot and gene as integer counts, Ensembl IDs, spot IDs and sample name, using the same fixed official parameters as the existing section wrapper plus an explicit seed 20261014. It uses automatic normal reference selection. DNA, supplied reference masks, identities, spatial coordinates and H&E are not mounted in the baseline container.

The human CopyKAT argument is the package's `genome=hg20`. Native gene-level scores are associated back to the input Ensembl IDs and their validated GRCh37 coordinates. Official hg20 bin coordinates are never relabeled as hg19, and no approximate coordinate lift-over is used. Both candidate and native scores are mapped on the same verified GRCh37 100 kb reference. Inclusive FACETS POS/END become [POS-1, END). Only autosomes enter scoring. Native CopyKAT scores retain native units; they are not called log2 predictions and amplitude errors are not compared across methods.

The compact frozen domain retains input axes, retained eligible row and gene indices, native mean gene profiles, matched DNA profiles, fixed bins, score and provenance bindings. Candidate results store only scalar comparison evidence; the large raw baseline is not duplicated per algorithm round.

## Resource and observation lifecycle

Start with two jobs at 2 CPUs and 24 GiB per job. Increase to at most four concurrent jobs only after observing resource use. This limits the baseline queue to 8 CPUs and 96 GiB of container RAM. Each job has a 6-hour container timeout; no timeout or failure is relabeled completed. Container IDs, PIDs, image proof, source hashes and terminal status are retained. Explicit `--resume` inspects and attaches to existing containers without starting them again; a partially created or unidentifiable job requires reconciliation.

Run preparation/launch with `scripts/run_supplemental_copykat.py`; freeze completed official evidence with `scripts/freeze_supplemental_copykat.py`. A requested final manifest does not exist until all nine official jobs and fixed-domain checks succeed. Configurations that name a missing or altered manifest fail before model work.


Freezing source validation is scoped to the official R baseline. The original
`source-frozen.json` remains immutable. Every one of its 227 bound source files,
complete protocol and identities is checked against its original hash. Sixteen
scientific source/identity/scoring modules must retain their prepare-time hashes.
The ST-CNABench commit and every Python source hash are checked using the original
bound `upstream.json`; this includes the native bin mapping/intersection code.

The exact old/new SHA256 pairs and review reasons for current engineering changes
are recorded in `source-code-change-approval.json`. The actual changed-file set and
both hashes must match this explicit allowlist exactly. An unknown new file,
unlisted change, deleted module or later modification blocks freezing. This is not
permission for arbitrary future framework changes. Original hash-matching copies
of `contracts.py`, `autonomous_release.py` and `execution.py` additionally bind the
scientifically used observation contract, artifact binding and resource-validation
symbols by AST; observation-contract imports/constants and all classes other than
the separately evolved prediction schema must also remain identical.

The official R wrapper SHA256, complete CopyKAT parameters, execution argv, pinned
OCI identity/proof, mounts/isolation and 24 GiB/2 CPU resource limits are verified.
Source gene coordinates remain GRCh37 and bins remain 100 kb. The original and
current whole-package hashes, precise dependency checks, approval file and freezer
source snapshot are bound into the final immutable manifest. The generic
`verify_frozen` gate for candidate campaigns is unchanged. Runtime library versions
are freeze-time provenance; no missing prepare-time library hashes are invented.
