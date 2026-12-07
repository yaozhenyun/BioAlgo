# WSL migration verification

Migration performed in place on 2026-09-21. Scientific models, simulation distributions,
E1-E5 definitions, truth boundaries, and thresholds were not changed. No paid
development cycle, literature download, or real-data recomputation was performed.

## Verified runtime

| Item | Actual value |
| --- | --- |
| WSL distribution | Ubuntu, WSL 2; Ubuntu 24.04.3 LTS |
| Kernel / ordinary user | 6.6.87.2-microsoft-standard-WSL2 / yun (uid 1000) |
| Project | `/mnt/d/BioAlgo/cna_wgd_agent` (`D:\BioAlgo\cna_wgd_agent`) |
| Existing Linux Conda | `/home/researcher/miniconda3/bin/conda`, 26.1.1 |
| Dedicated environment | `cna_wgd_agent` |
| Prefix | `/home/researcher/miniconda3/envs/cna_wgd_agent` |
| Python | `/home/researcher/miniconda3/envs/cna_wgd_agent/bin/python`, Linux 3.12.14 |

All 84 original pip pins were compatible and preserved, including Deep Agents
0.7.15. No pip dependency deviations were necessary. Python moved from Windows
3.12.7 to Linux 3.12.14, the available 3.12 Conda build. Linux wheels were installed
fresh; Windows executables/site-packages were not copied. Base and unrelated
environments were not modified. No global shell, proxy, mirror, or TLS settings
were changed. WSL emitted a localhost-proxy/NAT startup warning; installation and
offline checks succeeded despite it.

`requirements-linux.lock.txt` is the actual Linux `python -m pip freeze
--exclude-editable` record. The project is installed separately as editable with
its test extra. `environment.yml` has no absolute prefix; the preferred setup
script creates an ownership-marked environment, refuses unrelated existing
environments, and was successfully run twice. The launcher performs no installs.

## Platform changes and preservation

- `paths.py` resolves only path fields: the verified old project prefix maps to
  the current root, and relative backslashes normalize at read time. Foreign
  prefixes, URLs passed as paths, and relative escapes raise explicit errors.
  Manifest loading, artifact hashes, completion checks, report links, source
  checks, dataset fields, and job artifact/log readers use the resolver.
- New stage checksum and job artifact references use project-relative POSIX
  paths where applicable. Raw records and historical manifests are unchanged.
- Opted-in host jobs explicitly select the active Conda prefix with argument-list
  `conda run --no-capture-output -p ... -- ...`. Credentials remain filtered;
  POSIX process groups terminate descendants. Docker remains the default.
- Doctor recognizes Conda environments. Its optional live probe is capped at four
  requests with no retries. Historical report overwrite is refused after code
  changes; `report --output-dir` writes a separate copy. Run fingerprints remain
  enforced; the old Windows scientific run was not resumed.
- SQLite backup used the SQLite backup API after checking that no Windows project
  Python writer was active. Backups and dependency metadata are under
  `runs/wsl_migration_20260921/backups/`.
- All **1,080 historical file hashes** match. Original SQLite rows are retained,
  including 3 runs, 231 records, 734 events, and 168 stages. Knowledge database
  rows are exactly unchanged. The original Windows dependency lock and reports
  retain their provenance. See `preservation.json` in the evidence folder.

## Executed acceptance

Evidence: migration checks (`runs/wsl_migration_20260921/`).

| Check | Result |
| --- | --- |
| Linux Python identity, app/Deep Agents imports, pip check | Passed |
| Full Linux pytest suite | **85 passed**, no skips; 1 existing SciPy sparse-matrix deprecation warning |
| Final report/state tests after report-copy changes | **7 passed** |
| Conda job arguments, filtering, stable identity | Passed |
| Direct and Conda job timeout/cancellation, descendant cleanup | Passed |
| Launcher from `/tmp`, without activation | Passed |
| Current-shell Conda activation | Passed |
| Offline doctor and cached CNA source search | Passed |
| Fresh run `wsl-offline-20260921` | **78 experiments, 0 failures, 0 model requests** |
| Resume | Same experiment records/stage attempts; **156 prediction hashes** unchanged |
| New report | **174 local links**, **4 PNGs** checked |
| Legacy cache reads | 13 source files, 26 worlds, 481 stage artifact paths resolved |
| Existing P6 | 3 saved bundles validated; existing overlay decoded; no rerun |
| Separate legacy report copy | 174 links and 4 PNGs checked; original unchanged |

The initial acceptance script's 120-second resume deadline expired while checking
the mounted-drive artifacts. The script now has a configurable, bounded
600-second default for this filesystem-intensive verification. The retry passed;
no scientific assertion, hash check, or attempt-count assertion was relaxed.
A nested Windows-to-Bash quoting attempt at activation failed; the LF Bash
verification script then exercised activation successfully.

Fresh report: WSL offline report (`runs/wsl-offline-20260921/report.html`).
Read-only legacy compatibility demonstration: separate report copy (`runs/wsl_migration_20260921/legacy_report/report.html`).
Image checks mean decoding/link validation, not human or model visual review.

## Cleanup and readiness

The exact old `/mnt/d/BioAlgo/cna_wgd_agent/.venv` was **deleted**, not renamed.
Both Windows and Linux checks confirm it is absent. Before removal, checks
verified its root, `pyvenv.cfg`, Windows layout, absence of symlinks/junctions or
mounted descendants, no competing Windows project Python process, and independence
of the new Linux interpreter. Dependency metadata for 86 installed Windows
distributions, the original dependency lock, project metadata, and `pyvenv.cfg`
were retained; no credentials were copied. The checked operation removed only
that directory. The mounted-drive safety scan was slow but completed successfully.

After deletion, the Linux `bioalgo` and `deepagents` imports, `python -m pip check`,
and launcher/doctor from `/tmp` all passed. See `venv_deletion.json` and
`post_deletion_doctor.json` in the migration evidence folder.

Offline migration acceptance is successful. Docker CLI/daemon are unavailable
inside WSL, so isolated live candidate execution remains blocked. No Docker
installation, permission changes, or automatic host fallback were performed.
`LLM_API_KEY` is absent in the actual Linux process: live API verification was
**not attempted**. API readiness and Docker readiness are separate from offline
migration readiness. Optional external R baseline execution was not required or
rerun.

## Bash commands

```bash
cd /mnt/d/BioAlgo/cna_wgd_agent
bash scripts/setup_wsl_conda.sh

# Initialize only this shell, then activate the existing environment.
source scripts/conda_common.sh
eval "$("$BIOALGO_CONDA" shell.bash hook)"
conda activate cna_wgd_agent
python -m bioalgo doctor
python -m pytest -q

# Noninteractive commands need no prior activation.
bash scripts/bioalgo.sh sources search --offline --query CNA
bash scripts/bioalgo.sh resume --run-id wsl-offline-20260921
# Choose a new ID if current source code has changed.
bash scripts/bioalgo.sh demo --offline --run-id my-next-offline-run
python scripts/verify_acceptance.py --run-id my-next-offline-run \
  --output-dir runs/my-next-offline-run-acceptance
```

For the next online run, first make the existing Docker service available to WSL
through the user's normal Docker setup. These commands were documented, not
executed as a paid cycle during migration:

```bash
cd /mnt/d/BioAlgo/cna_wgd_agent
bash scripts/bioalgo.sh doctor
bash scripts/bioalgo.sh env build
read -rsp 'LLM API key: ' LLM_API_KEY; printf '\n'
export LLM_API_KEY
export LLM_BASE_URL=https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1
export LLM_MODEL=glm-5.3
bash scripts/bioalgo.sh doctor --live
bash scripts/bioalgo.sh run --config configs/first_cycle.yaml --run-id my-next-online-run
```

The existing `--allow-local-execution` flag remains an explicit host-execution
opt-in, with the documented lack of a security sandbox; it is not a Docker fix.
Never recover credentials from old files or use shell tracing around the key.
