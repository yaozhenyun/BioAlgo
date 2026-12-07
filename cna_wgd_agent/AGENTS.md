# Runtime

Develop and test this existing project in WSL Linux as the ordinary user, using
the dedicated Linux Conda environment `cna_wgd_agent`. Do not use Windows Python
or install into Conda base or unrelated environments. Noninteractive CLI calls
use `bash scripts/bioalgo.sh ...`; Python/test jobs use the discovered Linux
Conda executable with `conda run --no-capture-output -n cna_wgd_agent -- python ...`.
The launcher resolves its own project root and requires no prior activation.

Keep Docker the default for candidate execution. Host execution still requires
explicit local opt-in; Conda is not a sandbox. Preserve historical evidence and
fingerprints; resolve legacy paths at read time. Use fresh run IDs after code
changes and new output directories for historical report regeneration.
