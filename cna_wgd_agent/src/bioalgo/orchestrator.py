"""Deterministic scheduling and artifact-based completion for bounded experiments."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from .contracts import Budget, CandidateSpec, DatasetSpec, ExperimentResult, ReviewDecision, TaskSpec
from .state import StateError, Store
from .util import read_json, redact, sha256, stable_hash, utcnow, write_json


def code_digest() -> str:
    root = Path(__file__).parent
    return stable_hash({str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))})


def evaluator_digest() -> str:
    root = Path(__file__).parent / "evaluators"
    return stable_hash({str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))})


def artifact_files(path: Path) -> list[Path]:
    return [p for p in sorted(path.rglob("*")) if p.is_file() and p.suffix in {".json", ".npz", ".png", ".html", ".py", ".md"}]


def new_run_id(mode: str) -> str:
    return f"{mode}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def snapshot_code(root: Path, run_dir: Path):
    target = run_dir / "code_snapshot"
    source = Path(__file__).parent
    for path in source.rglob("*.py"):
        output = target / "bioalgo" / path.relative_to(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output)
    for name in ("pyproject.toml", "requirements.lock.txt", "requirements-linux.lock.txt", "environment.yml"):
        if (root / name).exists():
            shutil.copyfile(root / name, target / name)
    index = {str(p.relative_to(target)): sha256(p) for p in target.rglob("*") if p.is_file()}
    manifest = write_json(target / "manifest.json", {"code_digest": code_digest(), "files": index})
    return {"manifest": str(manifest)}, [p for p in target.rglob("*") if p.is_file()]


def complete_task(store: Store, run_id: str, task_id: str, artifacts: list[Path], outcome="inconclusive"):
    tasks = {t["id"]: t for t in store.records(run_id, "task")}
    if tasks[task_id]["execution_status"] == "completed":
        return
    store.ready_tasks(run_id)
    current = {t["id"]: t for t in store.records(run_id, "task")}[task_id]
    if current["execution_status"] in {"ready", "blocked"}:
        if current["execution_status"] == "blocked":
            store.transition(run_id, task_id, "ready")
        store.transition(run_id, task_id, "running")
    store.transition(run_id, task_id, "completed", outcome=outcome, artifacts=artifacts)


def _offline_tasks() -> list[TaskSpec]:
    rows = [
        ("evidence", "Freeze inspected evidence for this engineering comparison", [], "researcher", []),
        ("worlds", "Generate integer-count worlds with separate event truth", ["evidence"], "deterministic", []),
        ("candidates", "Register build-time reference implementations and information conditions", ["evidence"], "developer", ["E1", "E2", "E3", "E4"]),
        ("experiments", "Measure reference outputs under the frozen evaluators", ["worlds", "candidates"], "deterministic", ["E1", "E2", "E3", "E4", "E5"]),
        ("diagnostics", "Evaluate historical WGD diagnostics and equal-observation consistency", ["worlds", "candidates"], "deterministic", ["E5"]),
        ("review", "Interpret numerical outputs without treating completion as support", ["experiments", "diagnostics"], "critic", []),
        ("report", "Publish an artifact-linked engineering report including failures", ["review"], "deterministic", []),
    ]
    return [TaskSpec(id=i, question=q, dependencies=d, executor_role=r, evaluation_ids=e,
                     output_contract={"requires_artifacts": True}, budget=Budget(max_model_requests=0))
            for i, q, d, r, e in rows]


def freeze_evidence(root: Path, run_dir: Path) -> tuple[dict, list[Path]]:
    """Offline never fetches; only inspected local context enters this frozen package."""
    target = run_dir / "evidence"
    target.mkdir(exist_ok=True)
    package = {"mode": "offline_local_evidence", "created_at": utcnow(), "sources": [], "documents": [],
               "warning": "Public inspected benchmarks are development evidence, not sealed independent tests"}
    try:
        from .knowledge import SourceRegistry
        registry = SourceRegistry(root / "sources")
        frozen = registry.freeze_package("CNA WGD simulation", target / "retrieval.json", max_chars=12000)
        package["retrieval"] = frozen
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        package["retrieval_state"] = redact(exc)
    for name in ("SIMULATION_SPEC.md", "SOURCES.md"):
        file = root / "docs" / name
        if file.exists():
            shutil.copyfile(file, target / name)
            package["documents"].append({"path": name, "sha256": sha256(file)})
    pdf = root / "sources/papers/s41467-026-77500-5_reference.pdf"
    package["local_benchmark"] = {"path": str(pdf), "exists": pdf.is_file(),
                                  "sha256": sha256(pdf) if pdf.is_file() else None}
    write_json(target / "snapshot.json", package)
    return package, artifact_files(target)


def run_offline(root: Path, config: dict | None = None, run_id: str | None = None) -> dict:
    from .simulation import SCENARIOS, generate_nonidentifiable_pair, generate_world
    from .reference import load_arrays, run_reference
    from .evaluators import evaluate_bundle
    import numpy as np

    config = config or {"mode": "offline", "seeds": [137, 281], "methods": ["rna", "spatial", "morphology"],
                        "study_status": "provisional_engineering"}
    run_id = run_id or new_run_id("offline")
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with Store(root / "runs/state.sqlite") as store:
        version = code_digest()
        store.create_run(run_id, "offline", config, version)
        store.register_graph(run_id, _offline_tasks(), Budget(max_model_requests=0))
        store.stage(run_id, "code-snapshot", {"code": version}, lambda: snapshot_code(root, run_dir))
        frozen = write_json(run_dir / "configuration.json", {"config": config, "code_version": version,
                           "evaluator_sha256": evaluator_digest(), "study_status": "provisional_engineering"})
        store.start_task(run_id, "evidence")
        evidence = store.stage(run_id, "evidence", {"code": version}, lambda: freeze_evidence(root, run_dir))
        snapshot = run_dir / "evidence/snapshot.json"
        complete_task(store, run_id, "evidence", [snapshot], "not evaluated")

        def worlds_stage():
            worlds = []
            cases = [(s, "unrelated", "cna_wgd_extension", None, True) for s in config.get("scenarios", SCENARIOS) if s != "nonidentifiable"]
            cases += [("cna", "informative", "cna_wgd_extension", None, True), ("cna", "misregistered", "cna_wgd_extension", None, True),
                      ("mixed", "unrelated", "spacna_like", None, True),
                      ("depth_matched", "unrelated", "cna_wgd_extension", True, True),
                      ("cna", "unrelated", "cna_wgd_extension", None, False)]
            for seed in config.get("seeds", [137, 281]):
                for scenario, morphology, recipe, wgd_history, supplied_reference in cases:
                    case_id = f"case-{len(worlds):03d}"
                    world = generate_world(run_dir / "worlds" / case_id, seed=seed, scenario=scenario,
                                           morphology=morphology, recipe=recipe, split="evaluation", n_spots=48, n_genes=120,
                                           wgd_history=wgd_history, supplied_reference=supplied_reference)
                    world.update(id=case_id, morphology=morphology)
                    worlds.append(world)
            # Calibration is kept separate and is not included in held-out recovery totals.
            calibration = generate_world(run_dir / "calibration" / "case-000", seed=17, scenario="cna",
                                          split="calibration", n_spots=48, n_genes=120)
            development = generate_world(run_dir / "development" / "case-000", seed=41, scenario="cna",
                                          split="development", n_spots=48, n_genes=120)
            pair = generate_nonidentifiable_pair(run_dir / "nonidentifiable", seed=953, n_spots=48, n_genes=120, split="evaluation")
            index = {"worlds": worlds, "calibration": calibration, "development": development, "nonidentifiable_pair": pair,
                     "planned_worlds": len(worlds), "family_generalization": "not tested",
                     "isolation": "trusted build-time references execute in process; no adversarial sealed-isolation claim"}
            path = write_json(run_dir / "worlds.json", index)
            return index, [path, *artifact_files(run_dir / "worlds"), *artifact_files(run_dir / "calibration"),
                           *artifact_files(run_dir / "development"), *artifact_files(run_dir / "nonidentifiable")]

        store.start_task(run_id, "worlds")
        world_index = store.stage(run_id, "worlds", {"config": config, "code": version}, worlds_stage)
        complete_task(store, run_id, "worlds", [run_dir / "worlds.json"], "not evaluated")
        for world in world_index["worlds"]:
            store.put(run_id, "dataset", DatasetSpec(id=world["id"], study="count-world engineering", platform="simulated ST",
                      origin="simulation", availability="prepared", observation_manifest=world["observation_manifest"],
                      reference_derivation="supplied simulated calibration references, contamination explicitly tested" if world.get("reference_condition") != "reference_free" else "none: reference-free condition",
                      matching_resolution="exact simulated IDs", eligible_evaluations=["E1", "E2", "E3", "E4", "E5"],
                      provenance={k: v for k, v in world.items() if k not in {"truth_manifest"}}))

        def candidate_stage():
            folder = run_dir / "candidates"
            folder.mkdir(exist_ok=True)
            code_file = Path(__file__).parent / "reference.py"
            shutil.copyfile(code_file, folder / "reference.py")
            candidates = []
            for method in config.get("methods", ["rna", "spatial", "morphology"]):
                candidate = CandidateSpec(id=f"reference-{method}-v1", name=f"Build-time {method} reference", task_id="candidates",
                    origin="build_time_reference", design={"rna": "Gene-window smoothing of reference-centered RNA",
                    "spatial": "RNA estimate with coordinate-neighbor smoothing", "morphology": "Coordinate smoothing weighted by declared phenotype features"}[method],
                    code_artifact=str(folder / "reference.py"), code_sha256=sha256(code_file), environment_id="project-python",
                    information_tier={"rna": "rna", "spatial": "rna_coordinates",
                                      "morphology": "rna_coordinates_synthetic_features"}[method] + "; reference_condition_per_experiment",
                    supported_outputs=["relative_cna", "tumor_score", "clone_labels", "clone_profiles"],
                    evidence_snapshot=sha256(snapshot), requirements=["integer gene counts", "genomic annotation"], status="registered")
                candidates.append(candidate.model_dump(mode="json"))
            path = write_json(folder / "registry.json", candidates)
            return candidates, [path, folder / "reference.py"]

        store.start_task(run_id, "candidates")
        candidates = store.stage(run_id, "candidates", {"code": version, "methods": config.get("methods")}, candidate_stage)
        for candidate in candidates:
            store.put(run_id, "candidate", candidate)
        complete_task(store, run_id, "candidates", [run_dir / "candidates/registry.json"], "not evaluated")

        store.start_task(run_id, "experiments")
        all_results = []
        for world in world_index["worlds"]:
            for candidate in candidates:
                method = candidate["id"].split("-")[1]
                exp_id = f"{world['id']}-{method}"
                output = run_dir / "experiments" / exp_id
                observation = Path(world["observation_manifest"])
                truth = Path(world["truth_manifest"])
                inputs = {str(p): sha256(p) for p in [observation, observation.parent / "observations.npz", truth, truth.parent / "truth.npz"]}

                def experiment_stage(world=world, candidate=candidate, method=method, exp_id=exp_id, output=output, inputs=inputs):
                    begin = time.monotonic()
                    output.mkdir(parents=True, exist_ok=True)
                    prediction, metrics, failure = None, {}, None
                    try:
                        prediction = run_reference(world["observation_manifest"], output / "prediction", method)
                        metrics = evaluate_bundle(world["observation_manifest"], world["truth_manifest"], prediction)
                    except Exception as exc:
                        failure = redact(exc)
                    metrics_path = write_json(output / "metrics.json", metrics if not failure else {"status": "failed", "error": failure})
                    result = ExperimentResult(id=exp_id, run_id=run_id, task_id="experiments", candidate_id=candidate["id"],
                        dataset_id=world["id"], execution_status="failed" if failure else "completed", scientific_outcome="inconclusive",
                        code_sha256=candidate["code_sha256"], input_sha256=inputs,
                        configuration={"method": method, "scenario": world["scenario"], "seed": world["seed"], "morphology": world["morphology"],
                                       "recipe_provenance": world["recipe_provenance"], "fixed_cna_threshold": .25,
                                       "reference_condition": world.get("reference_condition"), "wgd_history_present": world.get("wgd_history_present")},
                        evaluator_version="bioalgo-0.1.0", evaluator_sha256=evaluator_digest(), evidence_snapshot=sha256(snapshot),
                        prediction_artifact=prediction, metrics_artifact=str(metrics_path), metrics=metrics, failure=failure,
                        elapsed_seconds=time.monotonic() - begin)
                    path = write_json(output / "result.json", result)
                    return result, artifact_files(output)

                result = store.stage(run_id, f"experiment-{exp_id}", {"candidate": candidate, "inputs": inputs, "evaluator": evaluator_digest()}, experiment_stage)
                store.put(run_id, "experiment", result)
                all_results.append(result)
        summary_file = write_json(run_dir / "experiments.json", {"planned": len(world_index["worlds"]) * len(candidates),
                                  "completed": sum(r["execution_status"] == "completed" for r in all_results), "results": all_results})
        complete_task(store, run_id, "experiments", [summary_file])

        def diagnostics_stage():
            from .evaluators.e5 import evaluate_wgd_cohort
            from .morphology import evaluate_morphology_edges, patch_alignment_error
            pair = world_index["nonidentifiable_pair"]
            checks = []
            for candidate in candidates:
                method = candidate["id"].split("-")[1]
                paths = [run_reference(w["observation_manifest"], run_dir / "diagnostics" / method / f"pair-{j}", method) for j, w in enumerate(pair)]
                _, a = load_arrays(paths[0])
                _, b = load_arrays(paths[1])
                checks.append({"candidate": candidate["id"], "equal_relative_predictions": bool(np.array_equal(a["relative_cna"], b["relative_cna"])),
                               "equal_clone_labels": bool(np.array_equal(a["clone_labels"], b["clone_labels"])),
                               "wgd": "unsupported; no impossible classification requirement"})
            observations_equal = sha256(Path(pair[0]["observation_manifest"]).parent / "observations.npz") == sha256(Path(pair[1]["observation_manifest"]).parent / "observations.npz")
            cohort = evaluate_wgd_cohort(world_index["worlds"])
            edge_results = []
            for world in world_index["worlds"]:
                if world["scenario"] != "cna" or world.get("reference_condition") == "reference_free":
                    continue
                _, obs = load_arrays(world["observation_manifest"])
                _, truth = load_arrays(world["truth_manifest"])
                for section in np.unique(obs["section_ids"]):
                    keep = obs["section_ids"] == section
                    for target in ("clone_change", "cna_profile_discontinuity"):
                        metric = evaluate_morphology_edges(obs["coordinates"][keep], obs["morphology_features"][keep],
                            truth_labels=truth["clone_labels"][keep], truth_signal=truth["relative_signal"][keep], target=target)
                        edge_results.append({"world": world["id"], "section": str(section), "morphology": world["morphology"], "metrics": metric})
            landmarks = np.array([[0., 0.], [10., 20.], [100., 80.]])
            affine = np.array([[.5, 0, 3], [0, .5, 7], [0, 0, 1]])
            alignment = patch_alignment_error(landmarks, landmarks * .5 + [3, 7], affine)
            graph_effects = []
            for world in world_index["worlds"]:
                grouped = {r["candidate_id"]: r for r in all_results if r["dataset_id"] == world["id"]}
                base = grouped.get("reference-rna-v1", {}).get("metrics", {}).get("E1", {}).get("rmse")
                for method in ("spatial", "morphology"):
                    score = grouped.get(f"reference-{method}-v1", {}).get("metrics", {}).get("E1", {}).get("rmse")
                    if base is not None and score is not None:
                        graph_effects.append({"world": world["id"], "method": method, "rmse_change_from_rna": score-base,
                                              "reference_condition": world.get("reference_condition"), "morphology_assumption": world["morphology"]})
            result = {"nonidentifiable": {"observations_equal": observations_equal, "different_latent_histories": True, "consistency": checks},
                      "wgd_cohort": cohort, "model_requests": 0, "monetary_cost": None,
                      "module_evaluations": {"alignment_fixture": alignment, "edge_scores": edge_results, "graph_effects": graph_effects,
                                             "note": "Synthetic landmarks/features only. Clone change and CNA discontinuity are separate targets; neither is histology truth."},
                      "scope": "WGD diagnostic baselines and information-limit checks, not a discovered WGD method"}
            path = write_json(run_dir / "diagnostics.json", result)
            return result, [path, *artifact_files(run_dir / "diagnostics")]

        store.start_task(run_id, "diagnostics")
        diagnostics = store.stage(run_id, "diagnostics", {"worlds": world_index, "code": version}, diagnostics_stage)
        complete_task(store, run_id, "diagnostics", [run_dir / "diagnostics.json"])

        def review_stage():
            failures = [r["id"] for r in all_results if r["execution_status"] != "completed"]
            review = ReviewDecision(id="engineering-review-v1", run_id=run_id, action="continue",
                rationale=f"Executed {len(all_results) - len(failures)} of {len(all_results)} planned reference experiments; {len(failures)} failed. "
                "No overall winner is selected across different information tiers. Recovery on synthetic worlds does not validate a new CNA/WGD method. "
                "The equal-observation challenge constrains historical WGD identifiability. Continue with the bounded API-generated two-candidate cycle when credentials and an execution backend are available.",
                experiment_ids=[r["id"] for r in all_results], candidate_ids=[c["id"] for c in candidates],
                evidence_refs=[str(snapshot)], origin="deterministic_engineering",
                human_interventions=["User authorized MVP engineering build and dependency installation; no substantive scientific study approved"])
            path = write_json(run_dir / "review.json", review)
            return review, [path]

        store.start_task(run_id, "review")
        review = store.stage(run_id, "review", {"results": stable_hash(all_results), "diagnostics": diagnostics}, review_stage)
        store.put(run_id, "review", review)
        complete_task(store, run_id, "review", [run_dir / "review.json"])
        from .reporting import build_report
        store.start_task(run_id, "report")
        report = build_report(root, run_id, store)
        complete_task(store, run_id, "report", [Path(report)], "not evaluated")
        store.finish_run(run_id, "completed_with_failures" if any(r["failure"] for r in all_results) else "completed")
        # Refresh after final task status; numerical experiments above are never rerun.
        report = build_report(root, run_id, store)
        return {"run_id": run_id, "status": store.run(run_id)["status"], "report": report,
                "experiments": len(all_results), "failed_experiments": sum(bool(r["failure"]) for r in all_results),
                "model_requests": 0}


def resume_run(root: Path, run_id: str, *, retry_failed_model_stages: bool = False) -> dict:
    with Store(root / "runs/state.sqlite") as store:
        run = store.run(run_id)
    if run["mode"] == "offline":
        return run_offline(root, run["config"], run_id)
    from .live import run_live
    return run_live(root, run["config"], run_id=run_id, retry_failed_model_stages=retry_failed_model_stages)
