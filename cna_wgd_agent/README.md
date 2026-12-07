# BioAlgo research backend

The Python package exposes the `bioalgo` command. It orchestrates literature retrieval, planning, candidate generation, code review, execution, scoring and experimental feedback. This source tree combines the base package with the workflow and transport modules bound by v111. The v112 specialist changes are available separately in the release preview.

| Directory | Contents |
| --- | --- |
| `src/bioalgo/` | CLI, research agents, dataset contracts, simulators, candidate execution, evaluators, reports and visualizations |
| `algorithms/` | Reference implementations, archived seeds and generated candidates |
| `configs/` | Campaign templates, benchmark protocols, patient-level suites and candidate specifications |
| `container/` | Candidate execution and reference-method container definitions |
| `scripts/` | Data acquisition, preparation, validation and benchmark utilities |
| `tests/` | Unit and integration test source |
| `sources/` | Literature-source indexing, provenance and inspection utilities |
| `docs/` | Experimental contracts, methods, release-era technical notes and data preparation guides |

Start with the [installation and CLI example](../README.md#try-it). Use `python -m bioalgo --help` to see the available commands in this snapshot. To inspect the numerical evaluator without credentials, run `python -m pytest -q tests/test_science_metrics.py`. Historical integration tests that load private fixtures or infrastructure require those dependencies. The server controller and the desktop application have separate setup requirements. [Architecture](../docs/architecture.md)
