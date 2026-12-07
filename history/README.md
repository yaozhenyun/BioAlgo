# Historical source index

[releases.json](releases.json) maps dispatcher release identifiers to their version-local workflow modules, controller modules and tests. Each entry maps the original relative filename to a file under `sources/`. Identical published bytes share a single copy. Entries describe files present in the corresponding version directory. Modules inherited from an older release may be absent from its local file list.

The [current backend package](../cna_wgd_agent/src/bioalgo) resolves the v111 workflow and transport bindings into one browsable tree. Use that package for ordinary source inspection. The archive is intended for comparing implementation changes across releases. It omits deployment credentials, per-run state and third-party datasets.
