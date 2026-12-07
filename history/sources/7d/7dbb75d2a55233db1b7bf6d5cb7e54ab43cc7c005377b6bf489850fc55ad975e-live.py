"""Bounded live two-design cycle. Every implementation must come from the model API."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .contracts import Budget, CandidateSpec, ExperimentResult, ReviewDecision, TaskSpec
from .execution import EnvironmentRegistry, EnvironmentSpec, JobRunner, isolation_status, active_host_environment
from .orchestrator import artifact_files, code_digest, complete_task, evaluator_digest, freeze_evidence, new_run_id, snapshot_code
from .provider import Provider, ProviderError
from .state import StateError, Store
from .util import read_json, redact, sha256, stable_hash, write_json
from .workers import DeepAgentsWorker
from .benchmark_outputs import OPTIONAL_OUTPUT_CONTRACT


CANDIDATE_CONTRACT = """Write candidate.py and design.md. This is an engineering candidate, not a scientific discovery claim.
Implement a standalone Python CLI: candidate.py --input OBSERVATIONS_NPZ --output PREDICTIONS_NPZ.
Only numpy, scipy, scikit-learn and Python standard library are installed. Do not install packages or access network.
Input npz contains integer counts (spots,genes), chromosomes, starts, ends, spot_ids, section_ids, gene_ids,
reference_mask (supplied calibration references; may be contaminated), count_mask.
Genomic coordinates may tie: genes can share a start or the complete start/end interval while their opaque gene_ids differ.
Reordering gene columns together with every gene axis must preserve predictions and callable_mask after inverse reindexing, including tied coordinates.
Gene IDs identify columns; they are not biological labels or encoded genomic positions.
count_mask is boolean with the same shape as counts: True means observed/assayed, False means missing.
An observed zero count is valid data. Ignore missing entries in estimates and mark them uncallable.
This polarity is fixed by the contract; do not infer or automatically reverse it.
reference_mask is boolean with one entry per spot; it is supplied calibration, not independent tumor truth.
The supplied reference_mask may contain zero or only one True entry. State your assumptions for these regimes in design.md and return valid predictions if supported; otherwise explicitly abstain with a valid all-False callable_mask. Do not fabricate normal-reference labels or claim accuracy from input-handling checks.
Use counts/genomic order/reference_mask only for this first tractable subtask: robust relative CNA estimation under transcriptional confounding.
Coordinates/images/alleles/DNA and private truth are not approved inputs for this comparison.
Save np.savez_compressed(output, relative_cna=FLOAT_ARRAY, callable_mask=BOOLEAN_ARRAY) with shapes equal to counts.
relative_cna scale is log2_relative_expression, finite wherever callable. No integer copy-state or historical WGD claim is justified.
Optional tumor_score (spots,) probabilities and clone_labels/profiles may be supplied only if justified; no hardcoded predictions, IDs or dimensions.
Read actual input at runtime with np.load(...,allow_pickle=False); output path is provided by the orchestrator.
Do not import bioalgo or evaluator code. Do not infer scenario or truth from filenames. Avoid global library-depth WGD proxies.
design.md must state mechanism, assumptions, rejection/callability behavior, limitations and how this subtask connects to downstream CNA/WGD inference.
"""


MULTIMODAL_CANDIDATE_CONTRACT = CANDIDATE_CONTRACT.replace(
    'The supplied reference_mask may contain zero or only one True entry. State your assumptions for these regimes in design.md and return valid predictions if supported; otherwise explicitly abstain with a valid all-False callable_mask. Do not fabricate normal-reference labels or claim accuracy from input-handling checks.',
    'The supplied reference_mask is optional calibration. With no supplied normal spots you MUST infer a robust normal/reference expression profile from the observed data and provide useful CNA predictions. With supplied references you MUST also support calibration, including contaminated references. All-abstain output does not pass reference-free accuracy or coverage. Do not fabricate normal labels, use truth, or assume a normal spot is always present. Explain identifiability limits and fallback behavior.').replace(
    'Use counts/genomic order/reference_mask only for this first tractable subtask: robust relative CNA estimation under transcriptional confounding.\nCoordinates/images/alleles/DNA and private truth are not approved inputs for this comparison.',
    'Use counts, genomic order, reference_mask, spatial coordinates and actual H&E when supplied to estimate robust relative CNA.\n'
    'Additional arrays: coordinates (spots,2), image_rgb (height,width,3 uint8 RGB), image_coordinates (spots,2 float x,y in the exported image), image_available (scalar bool), image_mask (spots bool).\n'
    'Absent image: image_available=False, image_rgb.shape=(0,0,3), image_mask all False. The same code MUST work without image. Image coordinates have top-left origin, x right, y down. Never use an unavailable image or fabricate image data from RNA or labels.\n'
    'The harness has already applied source registration and downscaling to a bounded resolution when exporting image_coordinates. These (x,y) values are pixels in the supplied image_rgb; use them directly and do not apply another registration or resize transform. Exploit spatially aligned tissue morphology when available and demonstrate measured gain against the SAME candidate with the H&E arrays withheld, identical RNA/references/coordinates. A branch or changed output alone is not gain.\n'
    'Alleles, DNA, patient annotations, private truth and source filenames are never approved candidate inputs.')


def export_candidate_inputs(observation_manifest: str | Path, workspace: Path, *, io_contract='npz_v1',
                            output_resolution='gene', genes_per_bin=25) -> Path:
    """Export the selected public tier; truth, scenario and labels stay private."""
    from .binning import build_gene_bins, validate_resolution
    validate_resolution(output_resolution, genes_per_bin, io_contract=io_contract)
    from .artifact_storage import array_archive_paths, copy_npz_members, deduplicate_artifact
    manifest, source, _ = array_archive_paths(observation_manifest)
    if manifest.get('storage_format', 'npz') != 'npz':
        raise ValueError('Dense export requires an explicitly prepared NPZ observation')
    allowed = ("counts", "chromosomes", "starts", "ends", "spot_ids", "section_ids", "gene_ids", "reference_mask", "count_mask")
    workspace.mkdir(parents=True, exist_ok=True)
    target = workspace / "input.npz"
    extra = {}
    if io_contract == 'npz_multimodal_v2':
        from .copykat_capabilities import multimodal_arrays
        # The multimodal adapter only reads small spatial axes and bounded RGB;
        # counts remain compressed on disk throughout export.
        with np.load(source, allow_pickle=False) as arrays:
            extra = multimodal_arrays(observation_manifest, arrays)
    elif io_contract != 'npz_v1':
        raise ValueError('Unsupported dense input contract')
    if output_resolution == 'bin':
        with np.load(source, allow_pickle=False) as axes:
            extra.update(build_gene_bins(axes, genes_per_bin))
    copy_npz_members(source, target, allowed, extra=extra)
    deduplicate_artifact(target)
    return target


def assemble_prediction(observation_manifest, raw_npz: Path, output_dir: Path, candidate_id: str,
                        *, origin: str = 'runtime_api_generated', max_archive_bytes: int = 128 * 1024 * 1024,
                        io_contract: str = 'npz_v1', output_resolution: str = 'gene',
                        genes_per_bin: int = 25) -> str:
    from .artifact_storage import (AXIS_KEYS, OUTPUT_KEYS, SHARED_LAYOUT, array_archive_paths,
                                   copy_npz_members, deduplicate_artifact, link_or_copy, npz_headers)
    from .evaluators import validate_bundle
    from .binning import BIN_LAYOUT, build_gene_bins, binning_policy, validate_resolution
    validate_resolution(output_resolution, genes_per_bin, io_contract=io_contract)
    if origin not in {'build_time_reference', 'runtime_api_generated', 'orchestration_fixture', 'external_baseline'}:
        raise ValueError('Unknown prediction origin')
    om, observation_arrays, _ = array_archive_paths(observation_manifest)
    archive_ceiling = 4 * 1024**3 if io_contract == 'npz_multimodal_v2' else 1024**3
    if type(max_archive_bytes) is not int or not 0 < max_archive_bytes <= archive_ceiling:
        raise ValueError('Invalid prediction archive budget')
    raw_npz = Path(raw_npz)
    if raw_npz.stat().st_size > max_archive_bytes:
        raise ValueError("Prediction archive exceeds engineering artifact budget")
    obs_headers, pred_headers = npz_headers(observation_arrays), npz_headers(raw_npz)
    supported = set(pred_headers) & OUTPUT_KEYS
    if not {"relative_cna", "callable_mask"} <= supported:
        raise ValueError("Candidate output missing relative_cna or callable_mask")
    shape = obs_headers["counts"]["shape"]
    bin_axes = {}
    if output_resolution == 'bin':
        if not set(pred_headers) <= OUTPUT_KEYS:
            raise ValueError("Bin candidates emit prediction values only; genomic bin axes are host-owned")
        with np.load(observation_arrays, allow_pickle=False) as observation_axes:
            bin_axes = build_gene_bins(observation_axes, genes_per_bin)
        shape = (shape[0], len(bin_axes["bin_ids"]))
        if (not np.issubdtype(pred_headers["relative_cna"]["dtype"], np.floating)
                or pred_headers["callable_mask"]["dtype"] != np.dtype(bool)):
            raise ValueError("Bin output requires floating relative_cna and boolean callable_mask")
    if pred_headers["relative_cna"]["shape"] != shape or pred_headers["callable_mask"]["shape"] != shape:
        raise ValueError("Candidate array shape mismatch")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical = output_dir / "predictions.npz"
    # Raw candidate bytes are a receipt-bound scientific artifact. Reuse them
    # verbatim when every member is approved; otherwise retain the raw archive
    # and stream only the recognized fields into the canonical view.
    deduplicate_artifact(raw_npz)
    if set(pred_headers) <= OUTPUT_KEYS:
        link_or_copy(raw_npz, canonical)
    else:
        copy_npz_members(raw_npz, canonical, sorted(supported))
    axes = output_dir / "axes.npz"
    copy_npz_members(observation_arrays, axes, sorted(AXIS_KEYS), extra=bin_axes)
    deduplicate_artifact(canonical)
    deduplicate_artifact(axes)
    with np.load(observation_arrays, allow_pickle=False) as obs:
        tier = 'rna_supplied_reference' if np.any(obs['reference_mask']) else 'rna_reference_free'
    if io_contract == 'npz_multimodal_v2' and om.get('morphology_kind') == 'actual_he':
        tier += '_actual_he'
    manifest = {"id": candidate_id, "schema_version": "1.0", "observation_id": om["id"], "arrays_file": canonical.name,
        "observation_manifest": str(Path(observation_manifest).resolve()), "observation_manifest_sha256": sha256(Path(observation_manifest)),
        "prediction_layout": BIN_LAYOUT if output_resolution == "bin" else SHARED_LAYOUT, "arrays_sha256": sha256(canonical),
        "axes_file": axes.name, "axes_sha256": sha256(axes),
        "storage_note": "Lossless raw-output reuse; load manifest and axes together. All candidate values/dtypes retained.",
        "origin": origin, "genome_build": om["genome_build"], "interval_convention": "0-based-half-open",
        "signal_units": "log2_relative_expression", "information_tier": tier, "known_k": False,
        "cna_threshold": .25, "threshold_origin": "frozen before comparison", "wgd_unit": "clone" if "wgd_clone_ids" in supported else "section",
        "unsupported_fields": [field for field in ("absolute_total_copy", "allele_copy", "cell_fractions", "tree", "wgd_score", "tumor_score", "clone_profiles") if field not in supported]}
    if output_resolution == "bin":
        manifest.update(output_resolution="bin", genes_per_bin=genes_per_bin,
                        binning_policy=binning_policy(genes_per_bin))
    target = write_json(output_dir / "manifest.json", manifest)
    # No full observation/prediction matrices are retained from serialization
    # when the existing scientific validator allocates its working arrays.
    validate_bundle(observation_manifest, target)
    return str(target)


def _run_candidate(runner: JobRunner, environment_id: str, candidate: dict, world: dict,
                   output_root: Path, job_id: str, timeout: float) -> tuple[str | None, dict, str | None]:
    from .evaluators import evaluate_bundle
    workspace = output_root / "workspace"
    contract = candidate.get('io_contract', 'npz_v1')
    from .binning import validate_resolution
    validate_resolution(candidate.get('output_resolution', 'gene'), candidate.get('genes_per_bin', 25), io_contract=contract)
    resolution_kwargs = ({'output_resolution': 'bin', 'genes_per_bin': candidate.get('genes_per_bin', 25)}
                         if candidate.get('output_resolution', 'gene') == 'bin' else {})
    if contract == 'bioalgo_csr_v1':
        from .sparse_inputs import export_sparse_candidate_inputs
        if candidate.get('observation_conversion') != 'npz_to_csr':
            raise ValueError('Live CSR simulation requires explicit NPZ-to-CSR conversion')
        input_path = export_sparse_candidate_inputs(world['observation_manifest'], workspace)
        raw_output = '{output}'
        expected = ['prediction.json', 'relative_cna.bin', 'callable_mask.bin', 'observation_indices.npy', 'gene_indices.npy']
    elif contract in {'npz_v1', 'npz_multimodal_v2'}:
        input_path = export_candidate_inputs(world['observation_manifest'], workspace, io_contract=contract, **resolution_kwargs)
        raw_output, expected = '{output}/predictions.npz', ['predictions.npz']
    else:
        raise ValueError('Unsupported live candidate contract')
    shutil.copyfile(candidate["code_artifact"], workspace / "candidate.py")
    if sha256(workspace / 'candidate.py') != candidate['code_sha256']:
        raise ValueError('Candidate changed before execution')
    job = runner.submit_job(environment_id, workspace, "candidate.py",
        args=["--input", "{workspace}/" + input_path.name, "--output", raw_output],
        expected_artifacts=expected, job_id=job_id, timeout=timeout)
    job = runner.wait(job["id"], timeout=timeout + 15)
    if job["status"] != "completed":
        # Logs are operational development feedback only; sealed failures stay out of worker prompts.
        return None, {"job": job}, "Candidate execution " + job["status"]
    try:
        if contract == 'bioalgo_csr_v1':
            from .sparse_predictions import assemble_sparse_prediction
            from .live_sparse import simulation_prediction_view
            sparse, validation = assemble_sparse_prediction(world['observation_manifest'], job['output_dir'],
                output_root / 'sparse_prediction', input_sha256=sha256(input_path),
                candidate_sha256=candidate['code_sha256'], origin=candidate['origin'])
            pred = simulation_prediction_view(world['observation_manifest'], sparse, output_root / 'prediction', candidate['id'])
        else:
            pred = assemble_prediction(world["observation_manifest"], Path(job["output_dir"]) / "predictions.npz", output_root / "prediction", candidate["id"], origin=candidate['origin'], io_contract=contract, **resolution_kwargs)
        metrics = evaluate_bundle(world["observation_manifest"], world["truth_manifest"], pred)
        if contract == 'bioalgo_csr_v1':
            metrics['candidate_io'] = {'contract': contract, 'validation': validation,
                'scope': 'Binary output scored on full simulated axes; omitted entries remain uncalled'}
        return pred, metrics, None
    except Exception as exc:
        return None, {"job": job}, "Rejected output: " + redact(exc)


def planner_prompt() -> str:
    """Shared unchanged approved task for live execution and bounded diagnosis."""
    prompt = 'Write plan.json as {"tasks":[...]} using exactly IDs research, develop-a, develop-b, evaluate, critic. '
    prompt += 'Each task has id, question, dependencies, executor_role (researcher/developer/deterministic/critic), output_contract, evaluation_ids, allowed_information_tier. '
    prompt += 'research depends on planning; each developer depends on research; evaluate depends on both developers; critic depends on evaluate. '
    prompt += 'Goal: compare two different robust relative RNA CNA estimators under transcriptional confounding; historical WGD must remain explicitly unsupported without identifying evidence. Set output_contract={"requires_artifacts":true}. Do not weaken the frozen question.'
    return prompt


def development_viability_failure(metrics: dict) -> str | None:
    """Do not promote an entirely abstaining estimator as a usable candidate.

    Scientific evaluators still accept abstention and report its coverage.
    This is a development selection check, not a scientific support claim.
    """
    e1 = metrics.get('E1', {})
    if not e1.get('n_callable') or e1.get('rmse') is None:
        return ('Development output has no evaluable relative CNA predictions. '
                'Inspect callability and supplied-reference handling; output file existence alone is insufficient.')
    return None


def run_live(root: Path, config: dict, run_id: str | None = None, *, retry_failed_model_stages: bool = False) -> dict:
    from .reporting import build_report
    from .simulation import generate_world
    from .binning_contract import campaign_resolution, bin_candidate_contract
    from .binning import validate_resolution
    resolution = campaign_resolution(config)
    io_contract = config.get('candidate_io_contract', 'npz_v1')
    if io_contract not in {'npz_v1', 'bioalgo_csr_v1'}:
        raise ValueError('candidate_io_contract must be npz_v1 or bioalgo_csr_v1')
    validate_resolution(**resolution, io_contract=io_contract)
    config = dict(config, **resolution)
    run_id = run_id or new_run_id("live")
    folder = root / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    budget = Budget.model_validate(config.get("budgets", {}))
    provider_config = config.get('provider', {})
    provider = Provider(folder / "model_requests.jsonl", request_limit=budget.max_model_requests,
                        timeout=provider_config.get('socket_timeout_seconds', min(120, budget.wall_seconds)),
                        max_retries=provider_config.get('max_retries', 1),
                        streaming=provider_config.get('streaming', False),
                        generation_timeout=provider_config.get('generation_timeout_seconds', 300),
                        reasoning_effort=provider_config.get('reasoning_effort'),
                        max_output_tokens=provider_config.get('max_output_tokens'),
                        retry_http_statuses=provider_config.get('retry_http_statuses', ()),
                        retry_stream_disconnects=provider_config.get('retry_stream_disconnects', False))
    registry = EnvironmentRegistry(root / "configs/environments.json")
    environment_id = config.get("environment_id", "candidate-numpy")
    if config.get("execution_backend") == "local" and config.get("allow_local_execution"):
        environment_id = "project-python"
        registry.register(active_host_environment(environment_id))
    runner = JobRunner(folder / "jobs", registry, allow_local_execution=config.get("allow_local_execution", False))
    with Store(root / "runs/state.sqlite") as store:
        version = code_digest()
        store.create_run(run_id, "live", config, version)
        store.stage(run_id, "code-snapshot", {"code": version}, lambda: snapshot_code(root, folder))
        write_json(folder / "configuration.json", {"config": config, "code_version": version, "evaluator_sha256": evaluator_digest()})
        store.register_graph(run_id, [TaskSpec(id="planning", question="Plan two independent relative-CNA candidate designs and frozen evaluation", executor_role="planner",
                             output_contract={"requires_artifacts": True}, budget=budget)], budget)

        def checkpoint_block(reason: str, category: str) -> dict:
            status = {"run_id": run_id, "status": "blocked", "category": category, "reason": reason,
                      "provider": provider.summary(), "isolation": isolation_status(), "live_candidates_generated": len(store.records(run_id, "candidate")),
                      "scripted_fixture_substitution": False}
            write_json(folder / "live_status.json", status)
            for task in store.records(run_id, "task"):
                if task["execution_status"] in {"pending", "ready", "running"}:
                    store.transition(run_id, task["id"], "blocked")
            store.event(run_id, "live_blocked", status)
            store.finish_run(run_id, "blocked")
            status["report"] = build_report(root, run_id, store)
            return status

        if not provider.configured:
            return checkpoint_block("LLM_API_KEY is missing from this process environment. Offline experiments remain available.", "authentication")
        try:
            environment = registry.resolve(environment_id)
        except ValueError:
            return checkpoint_block("Approved candidate environment is not registered. Run bioalgo env build; or explicitly select --allow-local-execution.", "execution_backend")
        if environment.kind == "docker" and not isolation_status().get("docker_available", False):
            return checkpoint_block("Docker is unavailable. No unrestricted host fallback was attempted.", "execution_backend")
        try:
            candidate_contract = bin_candidate_contract(CANDIDATE_CONTRACT, resolution['genes_per_bin'])
            # Freeze real-data protocol before any model call or candidate development.
            # Truth manifests stay in host evaluator storage, outside worker evidence.
            real_protocol = None
            if config.get('real_benchmark_protocol'):
                from .real_execution import freeze_protocol
                proposed = freeze_protocol(root, config['real_benchmark_protocol'])
                real_protocol = store.stage(run_id, 'real-benchmark-protocol', proposed,
                    lambda: _save_result(folder / 'real_benchmark_protocol.json', proposed))
            capability = store.stage(run_id, "capability", {"model": provider.model, "endpoint": provider.base_url},
                                     lambda: _save_result(folder / "capability.json", provider.capability_check()))
            if not capability.get("supported"):
                return checkpoint_block(capability.get("reason", "Tool capability unavailable") + ". This attempted capability result is frozen; after fixing the provider, use doctor --live and a new run ID to authorize another budgeted probe.", capability.get("category", "unsupported_capability"))
            requested_backend = config.get("worker_backend", "auto")
            if requested_backend not in {"auto", capability["backend"]}:
                return checkpoint_block("Configured worker backend did not pass capability check", "unsupported_capability")
            flags = config.get("harness", {})
            worker = DeepAgentsWorker(provider, capability["backend"], evidence_context=flags.get("evidence_context", True),
                                      artifact_completion=flags.get("artifact_completion", True))
            evidence = store.stage(run_id, "evidence", {"code": version}, lambda: freeze_evidence(root, folder))

            def plan_stage():
                result = worker.run("planner", planner_prompt(), folder / "workers", evidence=evidence, required_artifacts=["plan.json"])
                return asdict(result), artifact_files(Path(result.workspace))

            store.start_task(run_id, "planning")
            plan_result = store.stage(run_id, "plan", {"question": "relative CNA under transcriptional confounding"}, plan_stage,
                                      retry_failed_gateway=retry_failed_model_stages)
            plan_path = Path(plan_result["workspace"]) / "plan.json"
            plan = read_json(plan_path)
            from .planning import validate_plan_document
            proposal = validate_plan_document(plan)
            expected = {"research": ["planning"], "develop-a": ["research"], "develop-b": ["research"], "evaluate": ["develop-a", "develop-b"], "critic": ["evaluate"]}
            if {t.id for t in proposal} != set(expected) or any(set(t.dependencies) != set(expected[t.id]) for t in proposal):
                raise StateError("Planner proposal violates the frozen two-candidate comparison dependencies")
            expected_roles = {"research": "researcher", "develop-a": "developer", "develop-b": "developer", "evaluate": "deterministic", "critic": "critic"}
            for task in proposal:
                if task.executor_role != expected_roles[task.id] or task.execution_status != "pending" or task.scientific_outcome != "not evaluated":
                    raise StateError("Planner cannot override executor roles, execution status or scientific outcome")
                if task.output_contract != {"requires_artifacts": True} or task.input_artifacts:
                    raise StateError("Planner cannot bypass artifact checks or introduce unapproved input files")
                # This bounded task's tier and budget were approved before requesting the plan.
                task.allowed_information_tier = "rna_supplied_reference"
                task.budget = budget
            store.register_graph(run_id, proposal, budget)
            complete_task(store, run_id, "planning", [plan_path], "not evaluated")

            def research_stage():
                result = worker.run("researcher", "Inspect the frozen public evidence package. Write evidence.md distinguishing inspected facts, competing mechanisms, counterevidence, assumptions and unresolved source disagreements for robust relative RNA CNA estimation. No fabricated citations. Propose two distinct statistical approaches without changing simulator/evaluator versions. This comparison permits counts, genomic order and supplied references only: no spatial coordinates, histology, alleles or DNA. Historical WGD and absolute copy number are unsupported; global expression shifts cannot identify WGD in this compositional observation model. Do not propose WGD calls or estimate tumor fractions as identifiable without independent identifying evidence.",
                                    folder / "workers", evidence=evidence, required_artifacts=["evidence.md"])
                return asdict(result), artifact_files(Path(result.workspace))
            store.start_task(run_id, "research")
            researched = store.stage(run_id, "research", {"snapshot": sha256(folder / "evidence/snapshot.json")}, research_stage,
                                     retry_failed_gateway=retry_failed_model_stages)
            research_path = Path(researched["workspace"]) / "evidence.md"
            complete_task(store, run_id, "research", [research_path], "not evaluated")
            task_evidence = research_path.read_text(encoding="utf-8")[:18000]

            def setup_stage():
                development = generate_world(folder / "development" / "case-000", 41, "transcriptional", split="development", n_spots=48, n_genes=120)
                worlds = []
                for seed in config.get("seeds", [137, 281]):
                    for scenario in config.get("scenarios", ["no_cna", "cna", "wgd", "transcriptional"]):
                        item = generate_world(folder / "worlds" / f"case-{len(worlds):03d}", seed, scenario, split="evaluation", n_spots=48, n_genes=120)
                        item["id"] = f"case-{len(worlds):03d}"
                        worlds.append(item)
                index = {"worlds": worlds, "development": development, "benchmark_version": evaluator_digest()}
                path = write_json(folder / "worlds.json", index)
                return index, [path, *artifact_files(folder / "development"), *artifact_files(folder / "worlds")]
            worlds = store.stage(run_id, "worlds", {"config": config, "code": version}, setup_stage)
            selected = []
            previous_design = ""
            for branch in ("a", "b"):
                store.start_task(run_id, "develop-" + branch)
                predecessor, feedback = None, ""
                for revision in range(1, budget.max_repair_attempts + 2):
                    candidate_id = f"api-{branch}-v{revision}"
                    prompt = candidate_contract + "\n" + ("Create the first design." if branch == "a" else "Create a genuinely different design from this previous design, do not copy its mechanism:\n" + previous_design[:6000])
                    if real_protocol is not None:
                        prompt += OPTIONAL_OUTPUT_CONTRACT
                    if feedback:
                        prompt += "\nDevelopment-only feedback from the prior revision:\n" + feedback[:8000]
                    def develop_stage(prompt=prompt, predecessor=predecessor):
                        initial = {"candidate.py": Path(predecessor["code_artifact"]).read_text(encoding="utf-8")} if predecessor else None
                        answer = worker.run("developer", prompt, folder / "workers", evidence=task_evidence,
                                            required_artifacts=["candidate.py", "design.md"], initial_files=initial)
                        return asdict(answer), artifact_files(Path(answer.workspace))
                    answer = store.stage(run_id, "develop-" + candidate_id, {"prompt": prompt, "evidence": stable_hash(task_evidence)}, develop_stage,
                                         retry_failed_gateway=retry_failed_model_stages)
                    code = Path(answer["workspace"]) / "candidate.py"
                    design = (code.parent / "design.md").read_text(encoding="utf-8")
                    if selected and sha256(code) == selected[0]["code_sha256"]:
                        raise StateError("Two candidate implementations are byte-identical")
                    candidate = CandidateSpec(id=candidate_id, name=f"API design {branch}, revision {revision}", task_id="develop-" + branch,
                        revision=revision, revision_of=predecessor["id"] if predecessor else None, origin="runtime_api_generated", design=design,
                        code_artifact=str(code), code_sha256=sha256(code), environment_id=environment_id, information_tier="rna_supplied_reference",
                        io_contract=io_contract, observation_conversion='npz_to_csr' if io_contract == 'bioalgo_csr_v1' else None,
                        **resolution, supported_outputs=["relative_cna"], evidence_snapshot=sha256(folder / "evidence/snapshot.json")).model_dump(mode="json")
                    store.put(run_id, "candidate", candidate)
                    def dev_check(candidate=candidate, candidate_id=candidate_id):
                        prediction, metrics, failure = _run_candidate(runner, environment_id, candidate, worlds["development"], folder / "development_results" / candidate_id,
                                                                     "dev-" + candidate_id, budget.wall_seconds)
                        if not failure:
                            failure = development_viability_failure(metrics)
                        result = {"prediction": prediction, "metrics": metrics, "failure": failure}
                        target = write_json(folder / "development_results" / candidate_id / "result.json", result)
                        return result, [target, *_candidate_prediction_artifacts(target.parent)]
                    checked = store.stage(run_id, "dev-check-" + candidate_id, {"candidate": candidate}, dev_check)
                    if not checked["failure"]:
                        selected.append(candidate)
                        previous_design = design
                        complete_task(store, run_id, "develop-" + branch, [code, code.parent / "design.md"])
                        break
                    feedback = json.dumps(checked)
                    predecessor = candidate
                else:
                    return checkpoint_block("Candidate " + branch + " exhausted bounded repair attempts; development failures saved", "algorithm_execution")

            store.start_task(run_id, "evaluate")
            results = []
            for world in worlds["worlds"]:
                for candidate in selected:
                    exp_id = world["id"] + "-" + candidate["id"]
                    def evaluate_stage(world=world, candidate=candidate, exp_id=exp_id):
                        start = time.monotonic()
                        output = folder / "experiments" / exp_id
                        prediction, metrics, failure = _run_candidate(runner, environment_id, candidate, world, output, exp_id, budget.wall_seconds)
                        metric_path = write_json(output / "metrics.json", metrics)
                        input_paths = [Path(world[k]) for k in ("observation_manifest", "truth_manifest")]
                        input_paths += [input_paths[0].parent / "observations.npz", input_paths[1].parent / "truth.npz"]
                        result = ExperimentResult(id=exp_id, run_id=run_id, task_id="evaluate", candidate_id=candidate["id"], dataset_id=world["id"],
                            execution_status="failed" if failure else "completed", code_sha256=candidate["code_sha256"], input_sha256={str(p): sha256(p) for p in input_paths},
                            configuration={"scenario": world["scenario"], "seed": world["seed"]}, evaluator_version="0.1.0", evaluator_sha256=evaluator_digest(),
                            evidence_snapshot=sha256(folder / "evidence/snapshot.json"), prediction_artifact=prediction, metrics_artifact=str(metric_path), metrics=metrics,
                            failure=failure, elapsed_seconds=time.monotonic()-start)
                        path = write_json(output / "result.json", result)
                        return result, [path, metric_path, *_candidate_prediction_artifacts(output)]
                    result = store.stage(run_id, "eval-" + exp_id, {"candidate": candidate, "world": world, "evaluator": evaluator_digest()}, evaluate_stage)
                    store.put(run_id, "experiment", result)
                    results.append(result)
            summary = write_json(folder / "experiments.json", results)
            real_result = None
            evaluation_artifacts = [summary]
            if real_protocol is not None:
                from .real_execution import run_real_panel
                def real_evaluate_stage():
                    value = run_real_panel(root, real_protocol, selected, folder / 'real_benchmark')
                    # Real outputs also include TSV, GNU time captures and binary CSR
                    # predictions; the legacy simulation artifact suffix filter omits them.
                    return value, [p for p in (folder / 'real_benchmark').rglob('*') if p.is_file()]
                real_result = store.stage(run_id, 'real-benchmark-evaluate',
                    {'protocol': real_protocol, 'candidates': selected}, real_evaluate_stage)
                evaluation_artifacts.append(folder / 'real_benchmark/result.json')
            complete_task(store, run_id, "evaluate", evaluation_artifacts)
            # Only the final critic sees bounded evaluation summaries; candidate revisions are now frozen.
            feedback = []
            for candidate in selected:
                subset = [r for r in results if r["candidate_id"] == candidate["id"]]
                aggregates = {}
                for name in ("rmse", "pearson", "altered_f1", "coverage"):
                    values = [r["metrics"].get("E1", {}).get(name) for r in subset]
                    values = [v for v in values if v is not None]
                    aggregates[name] = {"mean": float(np.mean(values)) if values else None, "defined_worlds": len(values), "planned_worlds": len(subset)}
                feedback.append({"candidate": candidate["id"], "planned": len(subset), "failed": sum(r["failure"] is not None for r in subset),
                    "conditional_E1_world_means": aggregates, "cases": [{"id": r["id"], "scenario": r["configuration"]["scenario"],
                    "failure": r["failure"], "E1": {k: r["metrics"].get("E1", {}).get(k) for k in ("rmse", "pearson", "altered_f1", "coverage", "n_callable", "n_eligible")}}
                    for r in subset], "wgd": "unsupported", "aggregation_note": "World means are descriptive; shared seed nuisance creates paired dependence. No patient accuracy or cross-generator generalization."})
            bounded = json.dumps(feedback)
            if len(bounded) > 20000:
                for item in feedback:
                    item["cases"] = item["cases"][:4]
                    item["case_excerpt_note"] = "First four cases only; aggregates cover all planned worlds"
                bounded = json.dumps(feedback)
            if real_result is not None:
                from .real_execution import critic_summary
                bounded += '\nSeparate frozen real-data benchmark:\n' + json.dumps(critic_summary(real_result))
            def critic_stage():
                prompt = 'Write review.json with action (continue/revise/integrate/stop), rationale, scientific_outcome (supported/unsupported/inconclusive/not evaluated). Interpret actual metrics, failure/coverage denominators and input limits. E1 n_callable and n_eligible count spot-by-gene entries, not spots or independent samples. Undefined Pearson on constant no-CNA truth is expected and is not itself poor performance; use RMSE and false-positive measures there. Do not declare scientific success from execution. Historical WGD remains unsupported by these relative RNA estimators. No sealed-result repair is allowed in this comparison.\n' + bounded
                answer = worker.run("critic", prompt, folder / "workers", evidence=task_evidence, required_artifacts=["review.json"])
                decision = read_json(Path(answer.workspace) / "review.json")
                review = ReviewDecision(id="api-review-v1", run_id=run_id, action=decision["action"], rationale=decision["rationale"],
                    scientific_outcome=decision.get("scientific_outcome", "inconclusive"), experiment_ids=[r["id"] for r in results],
                    candidate_ids=[c["id"] for c in selected], evidence_refs=[str(folder / "evidence/snapshot.json")], origin="runtime_api_critic")
                path = write_json(folder / "review.json", review)
                return review, [path, *artifact_files(Path(answer.workspace))]
            store.start_task(run_id, "critic")
            critic_fingerprint = {"results": stable_hash(results)}
            if real_result is not None:
                critic_fingerprint['real_benchmark'] = stable_hash(real_result)
            review = store.stage(run_id, "critic", critic_fingerprint, critic_stage,
                                 retry_failed_gateway=retry_failed_model_stages)
            store.put(run_id, "review", review)
            complete_task(store, run_id, "critic", [folder / "review.json"], review["scientific_outcome"])
            if flags.get("replanning", True) and review["action"] == "revise" and store.run(run_id)["replans"] == 0:
                store.consume_replan(run_id, [review["id"]], budget.max_replanning_rounds)
                store.event(run_id, "next_cycle_proposal", {"rationale": review["rationale"], "requires_new_benchmark": True,
                            "reason": "Inspected evaluation results cannot remain sealed for a repair"})
            status = {"run_id": run_id, "status": "completed_with_failures" if any(r["failure"] for r in results) else "completed",
                      "provider": provider.summary(), "live_candidates_generated": len(selected), "scripted_fixture_substitution": False}
            if real_result is not None:
                status['real_benchmark'] = {'status': real_result['status'], 'planned_pairs': real_result['planned_pairs'],
                    'completed_pairs': real_result['completed_pairs'], 'result': str(folder / 'real_benchmark/result.json')}
                if real_result['status'] != 'completed':
                    status['status'] = 'completed_with_failures'
            write_json(folder / "live_status.json", status)
            store.finish_run(run_id, status["status"])
            status["report"] = build_report(root, run_id, store)
            return status
        except (ProviderError, StateError, ValueError, OSError, RuntimeError) as exc:
            return checkpoint_block(redact(exc), getattr(exc, "category", "orchestration"))


def _save_result(path: Path, result: dict):
    return result, [write_json(path, result)]


def _candidate_prediction_artifacts(output):
    # Binary buffers and NPY index maps must participate in resume validation.
    return [p for name in ('prediction', 'sparse_prediction')
            for p in sorted((output / name).rglob('*')) if p.is_file()]
