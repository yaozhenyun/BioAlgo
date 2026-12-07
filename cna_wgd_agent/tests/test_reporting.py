import html
import json
from pathlib import Path
import re
import pytest

import numpy as np
from PIL import Image

from bioalgo.reference import load_arrays, run_reference
from bioalgo.reporting import build_report
from bioalgo.simulation import generate_world
from bioalgo.state import Store
from bioalgo.util import write_json


def test_report_decoded_images_valid_links_and_unsupported_tumor(tmp_path):
    run_id = "report-fixture"
    run_dir = tmp_path / "runs" / run_id
    world = generate_world(run_dir / "worlds/case-000", 8, "wgd", n_spots=24, n_genes=30)
    world["id"] = "case-000"
    prediction = run_reference(world["observation_manifest"], run_dir / "prediction")
    _, arrays = load_arrays(prediction)
    del arrays["tumor_score"]
    arrays["callable_mask"][:] = False
    arrays["relative_cna"][:] = np.nan
    np.savez_compressed(Path(prediction).parent / "predictions.npz", **arrays)
    write_json(run_dir / "worlds.json", {"worlds": [world]})
    metric_path = write_json(run_dir / "metrics.json", {"E1": {"pearson": None, "coverage": 0}})
    write_json(run_dir / "configuration.json", {"fixture": True})
    (tmp_path / "README.md").write_text("Reporting test fixture.")
    (tmp_path / "BUILD_SUMMARY.md").write_text("No scientific validation.")
    with Store(tmp_path / "runs/state.sqlite") as store:
        store.create_run(run_id, "offline", {}, "fixture")
        store.put(run_id, "experiment", {"id": "fixture-result", "candidate_id": "fixture", "dataset_id": world["id"],
            "execution_status": "completed", "configuration": {"scenario": "wgd"}, "prediction_artifact": prediction,
            "metrics_artifact": str(metric_path), "metrics": {"E1": {"pearson": None}}, "failure": None})
        report = Path(build_report(tmp_path, run_id, store))
    contents = report.read_text(encoding="utf-8")
    assert "not measured integer copy states" in contents
    assert "No image was sent to a model" in contents and "scientific outcome: inconclusive" in contents
    links = re.findall(r"(?:href|src)=[\"']([^\"']+)", contents)
    assert links
    for target in links:
        target = html.unescape(target)
        if not target.startswith(("https://", "http://", "#")):
            assert (report.parent / target).resolve().is_file(), target
    pngs = list((run_dir / "figures").glob("*.png"))
    assert len(pngs) == 3
    for png in pngs:
        with Image.open(png) as image:
            image.verify()
    verification = json.loads((run_dir / "figures/verification.json").read_text())
    assert verification["pngs_decoded"] == 3
    assert not verification["human_review"] and not verification["model_visual_inspection"]
    original = report.read_bytes()
    with pytest.raises(ValueError, match='Historical report'):
        build_report(tmp_path, run_id)
    regenerated = Path(build_report(tmp_path, run_id, output_dir=tmp_path / 'regenerated'))
    assert report.read_bytes() == original
    assert len(list((regenerated.parent / 'figures').glob('*.png'))) == 3
    for target in re.findall(r'(?:href|src)=[\"\x27]([^\"\x27]+)', regenerated.read_text()):
        assert (regenerated.parent / html.unescape(target)).resolve().is_file()
