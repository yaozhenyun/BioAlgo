# Server runtime sources

The server has two layers. The Python package runs the scientific workflow. The Studio controller owns invocations and routes start, status, pause, resume and reset commands via the version-specific engine. A request retains its originating version across pauses and reconnects.

| Directory | Status in this source snapshot |
| --- | --- |
| [active](active) | v111, selected by the original deployment |
| [preview-v112](preview-v112) | Prepared feedback changes with 324 recorded engineering checks |
| [historical index](../history/releases.json) | Version-local controller, workflow and test sources |

Each version has a `source-bindings.json` mapping effective Python modules to published files, published SHA-256 digests and original source digests. Use these maps to see which modules the two versions share. The active package can be inspected directly in [the backend source](../cna_wgd_agent/src/bioalgo).

The original release scripts verify source hashes, locally installed controller profiles, candidate images, scientific asset manifests and the packed Python environment before enabling mutations. This source distribution includes the scripts and configuration templates. Recreating a live deployment requires supplying those external artifacts and generating its own deployment-local bindings and profiles. It does not copy credentials or live job state.
