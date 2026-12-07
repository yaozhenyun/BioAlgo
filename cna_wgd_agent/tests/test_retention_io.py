from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import pytest

from bioalgo import retention_io as rio
from bioalgo.util import stable_hash


def eligible():
    return {"classification": "summary_only_eligible", "retention": "summary_only_eligible",
            "cleanup_allowed": True, "protected_reasons": [], "scientific_qualified": False,
            "basic_qualified": False, "failed_checks": ["real_P2_PCC_floor"]}


def artifact(root, name="stages/round-001-real/attempt-000/prediction/arrays.npz", body=b"derived" * 100):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    return p


def plan(root, **kwargs):
    options = dict(candidate_id="round-001", classification=eligible(), reason="P2 floor failed",
                   artifact_roots=["stages/round-001-real"], minimum_bytes=10,
                   candidate_bindings={"sha256": "c" * 64}, gate_summary={"real_P2_PCC_floor": False})
    options.update(kwargs)
    return rio.build_prune_plan(root, **options)


def resign(value):
    value["plan_sha256"] = stable_hash({k: v for k, v in value.items() if k != "plan_sha256"})
    return value


def test_receipt_precedes_unlink_and_preserves_metadata_and_seal(tmp_path, monkeypatch):
    p = artifact(tmp_path)
    metadata = [artifact(tmp_path, "stages/round-001-real/attempt-000/" + n) for n in
                ("result.json", "candidate.py", "manifest.json", "score.tsv", "process.log", "design.md")]
    seal = tmp_path / "campaign-seal.json"; seal.write_bytes(b"original sealed bytes")
    before = seal.read_bytes()
    original = os.unlink
    def checked(name, *args, **kwargs):
        intents = list((tmp_path / "retention").glob("*.intent.json"))
        assert len(intents) == 1
        evidence = json.loads(intents[0].read_text())["plan"]
        assert evidence["candidate_id"] == "round-001"
        assert evidence["gate_summary"]["real_P2_PCC_floor"] is False
        assert evidence["files"][0]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        return original(name, *args, **kwargs)
    monkeypatch.setattr(rio.os, "unlink", checked)
    result = rio.execute_prune_plan(plan(tmp_path))
    assert result["status"] == "completed" and not p.exists()
    assert all(p.exists() for p in metadata) and seal.read_bytes() == before
    assert Path(result["result_path"]).exists()


@pytest.mark.parametrize("key,value", [("cleanup_allowed", False), ("classification", "basic_qualified"),
    ("retention", "keep_full"), ("protected_reasons", ["active_observer"]),
    ("scientific_qualified", True), ("basic_qualified", True)])
def test_protected_classifications_never_plan_or_execute(tmp_path, key, value):
    p = artifact(tmp_path); classification = eligible(); classification[key] = value
    output = plan(tmp_path, classification=classification)
    assert output["files"] == []
    with pytest.raises(ValueError, match="does not authorize"):
        rio.execute_prune_plan(output)
    assert p.exists()


def test_explicit_protection_and_whitelist(tmp_path):
    keep = artifact(tmp_path, "stages/round-001-real/attempt-000/protected/arrays.npz")
    source = artifact(tmp_path, "stages/round-001-real/attempt-000/identities/source.npz")
    raw_image = artifact(tmp_path, "stages/round-001-real/attempt-000/histology.png")
    figure = artifact(tmp_path, "stages/round-001-real/attempt-000/figures/plot.png")
    copied_input = artifact(tmp_path, "stages/round-001-real/attempt-000/workspace/input.npz")
    small = artifact(tmp_path, "stages/round-001-real/attempt-000/tiny.npy", b"tiny")
    output = plan(tmp_path, protected_paths=[keep.parent])
    assert {r["path"] for r in output["files"]} == {str(p.relative_to(tmp_path)) for p in [figure, copied_input]}
    rio.execute_prune_plan(output)
    assert all(p.exists() for p in [keep, source, raw_image, small])


def test_same_size_modified_artifact_fails_before_any_delete(tmp_path):
    a = artifact(tmp_path); b = artifact(tmp_path, "stages/round-001-real/attempt-000/z.npy")
    output = plan(tmp_path)
    b.write_bytes(b"X" * b.stat().st_size)
    with pytest.raises(ValueError, match="changed since planning"):
        rio.execute_prune_plan(output)
    assert a.exists() and b.exists()
    assert not list((tmp_path / "retention").glob("*.intent.json"))


def test_mutation_after_receipt_is_detected(tmp_path, monkeypatch):
    p = artifact(tmp_path); output = plan(tmp_path); persist = rio._persist_new
    def changed(path, value):
        persist(path, value)
        if path.name.endswith(".intent.json"):
            p.write_bytes(b"X" * p.stat().st_size)
    monkeypatch.setattr(rio, "_persist_new", changed)
    with pytest.raises(ValueError, match="changed before unlink"):
        rio.execute_prune_plan(output)
    assert p.exists()
    final = json.loads(next((tmp_path / "retention").glob("*.result.json")).read_text())
    assert final["status"] == "partial_failure" and final["deleted"] == []


def test_symlink_and_parent_swap_fail_closed(tmp_path):
    run = tmp_path / "run"; run.mkdir(); outside = tmp_path / "outside"; outside.mkdir()
    foreign = artifact(outside)
    p = artifact(run); output = plan(run)
    p.unlink(); p.symlink_to(foreign)
    with pytest.raises(OSError): rio.execute_prune_plan(output)
    assert foreign.exists()
    assert plan(run)["files"] == []
    with pytest.raises(ValueError): plan(run, artifact_roots=[outside])


def test_tampered_plan_cannot_select_source_or_escape(tmp_path):
    p = artifact(tmp_path); output = plan(tmp_path)
    output["reason"] = "changed"
    with pytest.raises(ValueError, match="integrity"):
        rio.execute_prune_plan(output)
    for relative in ["stages/round-001-real/attempt-000/candidate.py", "../outside.npz"]:
        bad = deepcopy(plan(tmp_path)); bad["files"][0]["path"] = relative
        with pytest.raises(ValueError): rio.execute_prune_plan(resign(bad))
    assert p.exists()


def test_cas_cleanup_retains_keep_full_links(tmp_path):
    remove = artifact(tmp_path); digest = hashlib.sha256(remove.read_bytes()).hexdigest()
    cache = tmp_path / ".artifact-cache" / digest[:2] / digest; cache.parent.mkdir(parents=True)
    os.link(remove, cache)
    keep = tmp_path / "stages/round-002-real/attempt-000/arrays.npz"; keep.parent.mkdir(parents=True)
    os.link(remove, keep)
    output = plan(tmp_path)
    assert output["cache_files"] == [] and output["estimated_reclaimed_bytes"] == 0
    rio.execute_prune_plan(output)
    assert not remove.exists() and keep.exists() and cache.exists() and cache.stat().st_nlink == 2


def test_last_link_and_orphan_cas_have_receipts_and_are_deleted(tmp_path):
    p = artifact(tmp_path); digest = hashlib.sha256(p.read_bytes()).hexdigest()
    cache = tmp_path / ".artifact-cache" / digest[:2] / digest; cache.parent.mkdir(parents=True); os.link(p, cache)
    output = plan(tmp_path)
    assert len(output["cache_files"]) == 1
    assert output["estimated_reclaimed_bytes"] == p.stat().st_blocks * 512
    result = rio.execute_prune_plan(output)
    assert not p.exists() and not cache.exists() and len(result["deleted"]) == 2


def test_receipt_failure_prevents_delete(tmp_path, monkeypatch):
    p = artifact(tmp_path)
    def fail(*args, **kwargs): raise OSError("no space for receipt")
    monkeypatch.setattr(rio, "_persist_new", fail)
    with pytest.raises(OSError, match="no space"): rio.execute_prune_plan(plan(tmp_path))
    assert p.exists()


def test_receipt_directory_cannot_escape_through_symlink(tmp_path):
    run = tmp_path / "run"; run.mkdir(); outside = tmp_path / "outside"; outside.mkdir()
    p = artifact(run); (run / "trap").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        rio.execute_prune_plan(plan(run), receipt_dir=run / "trap" / "new")
    assert p.exists() and not (outside / "new").exists()
