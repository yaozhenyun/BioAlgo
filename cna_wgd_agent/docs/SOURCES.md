# Source evidence and real-data intake

`sources/index.sqlite` is a fresh SQLite FTS5 registry, not an imported historical database. `SourceRecord` and `EvidenceRecord` preserve identifiers, commit/version, access state, inspection depth, license, reason, decision, precise locators and disagreements. `sources/seed_records.json` records inspected seeds. Additional discovery is open-ended; each round and evidence package is bounded. `SourceRegistry.discover` calls the documented [Europe PMC REST search](https://europepmc.org/RestfulWebService) endpoint with `query`, `format=json`, `resultType=core` and bounded `pageSize`. The executed round returned five real metadata/abstract records; abstracts are not methods specifications. Offline FTS results explicitly identify their retrieval mode. No model-generated citation is treated as a search result.

Direct HTTPS ingestion rejects private-address destinations and redirects; an explicitly verified redirect destination can be ingested separately. Local PDF ingestion extracts page-labeled text but leaves inspection scope at metadata until methods are actually reviewed. Source text is untrusted data, never executable instructions. Evidence packages select public sources/evidence, save hashes, and refuse to overwrite an existing snapshot with changed content. No private truth is indexed. `initial-v2.json` supersedes the initial inspection snapshot after license correction and metric-code inspection; no candidate study used the superseded snapshot.

## Inspected primary sources

| Source | Verified identity and scope | License |
|---|---|---|
| [Benchmark paper](https://doi.org/10.1038/s41467-026-77500-5) | Local 23-page PDF; dataset, reference-selection and evaluation methods inspected; paper links YangLabHKUST/ST-CNABench | CC BY-NC-ND 4.0, local research inspection |
| [ST-CNABench](https://github.com/YangLabHKUST/ST-CNABench) | Commit `e0112d1a67572c95ecc1b227c72de7fef575c070`; README, quickstart, P6 config, CopyKAT wrapper/loader, preparation entry point, annotation and metric code inspected | MIT |
| [SpaCNA paper](https://doi.org/10.1038/s41467-026-72284-0) | Full methods from official Europe PMC fullTextXML `PMC13346761`; code-availability link identifies XiDsLab/SpaCNA | CC BY-NC-ND 4.0, local research inspection |
| [SpaCNA code](https://github.com/XiDsLab/SpaCNA) | Commit `10dfd18158da6c6b0df94f57ad45c8935fdfe91e`; key R scripts inspected; original repository fork relationship visible | MIT |
| [CopyKAT](https://github.com/navinlabcode/copykat) | Linked by benchmark; commit `01924c0999bb660064da8d3e1561615ac6efb76f`; R API, README, DESCRIPTION and Copyright inspected | Custom nonprofit research/education or organizational evaluation terms; redistribution needs approval |

Cached papers/code are local inspection artifacts and ignored by source control. Do not redistribute copyrighted cache contents or assume the benchmark MIT license applies to its dependencies or patient data. Source records preserve the applicable distinctions.

## SpaCNA recipe provenance

The paper describes 400 grid spots, three spatial clone blocks, three segments per autosome, shared/private gain/loss events, empirical normal gene means, and ZINB counts. Gene means change by 0.5 or 1.5 for loss/gain. `utils_codes/hrmf_init.R:34-36,51-53` explicitly uses R `rnbinom(mu=mu,size=1/common_dispersion)`, so variance is `mu + d*mu^2`. In mixture initialization, lines 127-141 scale means by cell component fraction and divide `d` by that fraction before summing components.

The paper's Eq23 instead scales its symbol phi by the fraction; do not silently equate that symbol with the R variable. Automatic dropout also differs in detail: code evaluates its spline at sampled positive count, while the prose describes mean-dependent dropout. The inspected repository lacks a complete benchmark-generation script. Reduced worlds with synthetic baseline means are therefore **SOURCE_INSPIRED_ADAPTATION**, not source reproduction. Paper simulation adjacency uses true clone membership and STARCH receives true K; those belong to oracle diagnostics only. Ordinary predictors receive neither.

The benchmark paper says Max F1 searches all observed thresholds. Public code (`evaluate/utils/metrics.py:49-112`) maximizes three-state macro F1 over gain/loss pairs with a maximum of 200 observed thresholds per sign plus zero. This difference is retained. Function-level metric reproduction is separate from reproducing all 100-kb harmonization and cohort evaluation.

## Acquired P6 data

The [official demo link](https://drive.google.com/file/d/1WvsmmnYYDYwAq87ZdIw50NHOyNNwXhEp/view) resolves to a **5,609,369,600-byte uncompressed TAR**, despite documentation describing a prepared-run layout. Its actual root is `P6_vis`. Disk check found over 316 GB free. HTTP ranges allowed selective acquisition: **21,396,475 bytes** for archive headers and eight selected files, plus the **65,536-byte** initial probe. The 5.58-GB BAM and its index were skipped. VCF and bulk-WES counts were listed but not acquired or supplied to predictors.

Acquired inputs are 10x MTX counts/features/barcodes, tissue positions, true PNG H&E at 2000 x 2000 and 600 x 600, actual scale factors, and marker/SPACET-derived normal-reference labels. `acquisition.json` records member names, byte offsets, sizes, transfers and SHA256; `inspection.json` records actual PNG decoding. No pickle/RDS is loaded. TAR links, devices, absolute/traversal paths and unsupported extended headers are rejected. Partial member downloads resume with byte ranges; completed artifacts require hashes, and corruption blocks rather than silently claiming completion.

`prepare_dataset` aligns by barcodes, retains a declared cap of 2,000 spots and 6,000 expressed annotated genes spread through genomic order, and extracts RGB means/std from actual H&E. The official pinned benchmark hg38 annotation supplies gene intervals. Its Ensembl-style starts are interpreted as one-based inclusive and converted to zero-based half-open; the repository does not state annotation release, so fine-boundary validation remains ineligible. Full-resolution pixel coordinates use the actual `tissue_hires_scalef=1.0`, not a guessed transform. Supplied normal references number 673 in the prepared subset and are calibration labels, not independent classification truth.

`apply_dataset` actually executes all three build-time RNA, spatial and morphology reference methods. It writes prediction manifests under `runs/real_p6/`, plus `data/P6_vis_rep1/application.json` and an actual H&E overlay. This is a descriptive real-data application. No real E1-E5 accuracy is reported because applicable independent truth was not acquired. RGB moments are engineering descriptors, not validated histology representations. PNG acquisition, decoding and overlay generation are recorded separately from human review and runtime model visual inspection, neither of which occurred.

## Cohorts and external baseline

`data/registry.json` preserves cSCC `GSE144240`, spatial DNA/RNA `PRJNA768453`, prostate `EGAS00001006124`, HCC `HRA000437`, ccRCC `EGAD00001008781`/`EGAD00001008029`, OV `GSE288483` with author-controlled WES, and exploratory `HRA011129`. These are access/pairing leads, not assertions that runnable multimodal packages exist. No WGD truth is invented.

The conditional CopyKAT adapter uses a locally authored minimal driver matching the inspected external API, approved R executable/library selection, credential-filtered job execution and saved logs/session info. It omits the benchmark wrapper's fixed-K `cutree`. The upstream `genome="hg20"` option denotes its human hg38 annotation/bin set. It is **blocked on this machine** because Rscript and an approved R package environment are unavailable. No installed environments are mutated and no external-baseline result is claimed. To run it, first build an approved separate R environment containing the pinned CopyKAT commit and declared dependencies, then pass its executable and library to `run_baseline` with explicit local execution opt-in.

The most useful next data step is to inspect the already-listed bulk WES VCF and confirm sample correspondence before a separately labeled aggregate E1 comparison. It must not be assigned as truth to each spot. For independent simulator-family validation, the successful discovery round found STGBench (DOI `10.1093/bib/bbag354`); only its metadata/abstract was inspected, so it is a lead rather than an implemented recipe.
