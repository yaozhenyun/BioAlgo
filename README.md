# BioAlgo

BioAlgo is a research multi-agent system that writes and evaluates algorithms for copy-number alteration (CNA), tumour subclone discovery and whole-genome duplication (WGD) in spatial transcriptomics. A parent route revises an existing program. A de novo route starts from a fresh design. Each submits executable code to the same evaluation workflow. BioAlgo Studio lets a researcher follow both routes, compare candidates and inspect spatial evidence.

## Explore the project

| Component | Where to start |
| --- | --- |
| Research agent, worker roles, prompts and command-line interface | [Backend](cna_wgd_agent/README.md) |
| Windows desktop interface, SSH bridge and server-side artifact reader | [BioAlgo Studio](studio/README.md) |
| Round lifecycle, candidate isolation and information boundaries | [Architecture](docs/architecture.md) |
| Simulator, benchmark protocols, CopyKAT comparison and metrics | [Evaluation](docs/evaluation.md) |
| Active v111 implementation and the prepared v112 feedback change | [Release notes](docs/releases.md) |
| Generated candidate code, partition modules and development studies | [Research archive](research/README.md) |
| Versioned controller, workflow and regression-test sources | [Source history](history/README.md) |
| Model request relay, response recovery and image transfers | [Transport](transport/README.md) |

## Try it

On a Linux research machine with Python 3.11 or later, start in `cna_wgd_agent/`. Install the project and inspect the CLI. The commands below do not start a campaign.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m bioalgo --help
python -m pytest -q tests/test_science_metrics.py
```

For a desktop-only check, run `npm test` in `studio/` with Node.js installed. The tests use an in-memory transport. See the Studio guide for the Electron application and SSH setup.

## Research status and data access

The repository contains software, selected generated candidates, release history and aggregate development evidence. Patient inputs, controlled-access data, provider credentials, raw model exchanges and third-party paper archives stay with their owners. Reproducing an original campaign requires the corresponding external inputs, container images and frozen manifests. The engineering checks and development results here do not establish that a candidate has passed independent scientific qualification. [Data and reproducibility](docs/data-and-reproducibility.md)
