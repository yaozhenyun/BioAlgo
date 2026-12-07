"""Local acceptance checks on actual saved outputs; no scientific success assertion."""
from __future__ import annotations
import html
import json
from pathlib import Path
import re
import subprocess
import sys
import argparse
from bioalgo.paths import resolve_artifact

from PIL import Image
from bioalgo.contracts import ObservationManifest, PredictionBundle
from bioalgo.evaluators import validate_bundle
from bioalgo.state import Store
from bioalgo.util import read_json, sha256, write_json

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--run-id', required=True, help='Fresh run made with the current code; never resume historical runs')
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--resume-timeout', type=int, default=600, help='Bounded wall time for filesystem hash checks and report regeneration on WSL mounted drives')
args = p.parse_args()
run_id = args.run_id
directory = root / "runs" / run_id
output = args.output_dir.resolve()
output.mkdir(parents=True, exist_ok=True)
predictions = list((directory / "experiments").glob("*/prediction/*"))
before = {str(p): sha256(p) for p in predictions if p.is_file()}
with Store(root / "runs/state.sqlite") as store:
    stages_before = {s["id"]: s["attempts"] for s in store.stages(run_id)}
    experiments_before = store.records(run_id, "experiment")
command = [sys.executable, "-m", "bioalgo", "resume", "--run-id", run_id]
result = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=args.resume_timeout)
if result.returncode:
    raise RuntimeError(result.stdout + result.stderr)
with Store(root / "runs/state.sqlite") as store:
    stages_after = {s["id"]: s["attempts"] for s in store.stages(run_id)}
    experiments_after = store.records(run_id, "experiment")
assert experiments_before == experiments_after
assert stages_before == stages_after
assert all(sha256(path) == digest for path, digest in before.items())
report = directory / "report.html"
contents = report.read_text(encoding="utf-8")
links = re.findall(r"(?:href|src)=[\"']([^\"']+)", contents)
local_links = [html.unescape(x) for x in links if not x.startswith(("https://", "http://", "#"))]
assert all((report.parent / x).resolve().is_file() for x in local_links)
pngs = list((directory / "figures").glob("*.png"))
for png in pngs:
    with Image.open(png) as image:
        image.verify()
worlds = read_json(directory / "worlds.json")["worlds"]
for world in worlds:
    ObservationManifest.model_validate(read_json(world["observation_manifest"]))
for prediction in (directory / "experiments").glob("*/prediction/manifest.json"):
    PredictionBundle.model_validate(read_json(prediction))
actual = read_json(root / "data/P6_vis_rep1/application.json")
ObservationManifest.model_validate(read_json(actual["observation_manifest"]))
for method in actual["predictions"].values():
    PredictionBundle.model_validate(read_json(method["manifest"]))
    validate_bundle(actual["observation_manifest"], method["manifest"])
with Image.open(resolve_artifact(actual["image_overlay"])) as image:
    image.verify()
summary = {"offline_run": run_id, "resume_exit_code": result.returncode,
    "experiment_records_unchanged": experiments_before == experiments_after,
    "stage_attempts_unchanged": stages_before == stages_after,
    "prediction_artifacts_hash_checked": len(before), "html_local_links_checked": len(local_links),
    "pngs_decoded": len(pngs), "real_prediction_bundles_validated": len(actual["predictions"]),
    "real_overlay_decoded": True, "human_review": False, "runtime_model_visual_inspection": False}
write_json(output / "verification.json", summary)
write_json(output / "resume_command.json", json.loads(result.stdout))
print(json.dumps(summary, indent=2))
