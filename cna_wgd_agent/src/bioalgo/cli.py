"""Command-line entry points; no model call is required for routine operations."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from .util import jsonable, project_root, redact, write_json


def doctor(root: Path, live: bool = False) -> dict:
    from .execution import EnvironmentRegistry, isolation_status
    from .provider import Provider
    packages = {}
    for name in ["bioalgo-cna-wgd", "numpy", "scipy", "scikit-learn", "matplotlib", "pillow", "pydantic", "pypdf", "h5py", "deepagents", "langchain-openai"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {"project": str(root), "python": sys.executable, "python_version": sys.version.split()[0],
        "dedicated_environment": sys.prefix != sys.base_prefix or (Path(sys.prefix) / "conda-meta").is_dir(),
        "platform": sys.platform, "environment_prefix": sys.prefix,
        "offline_package_readiness": {"ready": all(packages.values()), "versions": packages},
        "scientific_environments": EnvironmentRegistry(root / "configs/environments.json").inspect(),
        "execution_isolation": isolation_status(), "disk_free_bytes": shutil.disk_usage(root).free,
        "live_api": {"configured": bool(os.environ.get("LLM_API_KEY")),
                     "capabilities": "untested; use doctor --live" if os.environ.get("LLM_API_KEY") else "blocked: LLM_API_KEY is missing",
                     "credentials_source": "environment only; no values printed"},
        "offline_execution": "trusted build-time references in process; not an untrusted-code sandbox"}
    if live:
        provider = Provider(root / "runs/doctor_model_requests.jsonl", request_limit=4, max_retries=0)
        result["live_api"] = {"capability_check": provider.capability_check(), "accounting": provider.summary()}
    return result


def build_environment(root: Path, image: str, environment_id: str) -> dict:
    """An explicit dependency-build step, never called by candidate evaluation."""
    from .execution import EnvironmentRegistry, EnvironmentSpec, candidate_environment
    docker = shutil.which("docker")
    if not docker:
        return {"status": "blocked", "reason": "Docker executable unavailable; candidate environment was not built"}
    log = root / "runs/environment-build.log"
    command = [docker, "build", "--tag", image, "--file", str(root / "container/Dockerfile"), str(root / "container")]
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, env=candidate_environment(), timeout=900)
    if result.returncode:
        return {"status": "failed", "exit_code": result.returncode, "log": str(log)}
    inspected = subprocess.run([docker, "image", "inspect", image, "--format", "{{.Id}}"], capture_output=True, text=True, check=True, timeout=20)
    pinned = inspected.stdout.strip()
    EnvironmentRegistry(root / "configs/environments.json").register(EnvironmentSpec(environment_id, "docker", image=pinned,
        description="Explicit build of container/Dockerfile; content-addressed local image"))
    status = {"status": "completed", "environment_id": environment_id, "image": pinned, "log": str(log)}
    write_json(root / "runs/environment-build.json", status)
    return status


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bioalgo", description="Task-driven CNA/WGD research engineering")
    p.add_argument("--project", type=Path, help="Existing bioalgo project root (defaults to current project)")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("doctor"); d.add_argument("--live", action="store_true")
    sim = sub.add_parser('simulate', help='Generate empirical human-gene simulation v2')
    sim.add_argument('--profile', type=Path, default=Path('data/simulation_reference_kidney/profile-v2'))
    sim.add_argument('--output', type=Path, required=True)
    sim.add_argument('--seed', type=int, default=20260925)
    sim.add_argument('--scenario', default='mixed')
    sim.add_argument('--family', choices=['empirical_nb','empirical_resample'], default='empirical_nb')
    sim.add_argument('--spots', type=int, default=400)
    sim.add_argument('--sections', type=int, default=2)
    sim.add_argument('--split', choices=['calibration','training','development','evaluation'], default='development')
    sim.add_argument('--reference-free', action='store_true')
    sim.add_argument('--morphology', choices=['unrelated','informative','misregistered'], default='unrelated')
    s = sub.add_parser("sources"); ss = s.add_subparsers(dest="source_command", required=True)
    search = ss.add_parser("search"); search.add_argument("--query", required=True); search.add_argument("--limit", type=int, default=8); search.add_argument("--offline", action="store_true")
    ss.add_parser("seed")
    ingest = ss.add_parser("ingest"); input_group = ingest.add_mutually_exclusive_group(required=True); input_group.add_argument("--url"); input_group.add_argument("--pdf", type=Path); ingest.add_argument("--why", required=True)
    package = ss.add_parser("package"); package.add_argument("--query", required=True); package.add_argument("--output", type=Path, required=True)
    demo = sub.add_parser("demo"); demo.add_argument("--offline", action="store_true", required=True); demo.add_argument("--run-id")
    data = sub.add_parser("data"); ds = data.add_subparsers(dest="data_command", required=True)
    ds.add_parser("list")
    for action in ("fetch", "inspect", "prepare", "apply"):
        item = ds.add_parser(action); item.add_argument("--dataset", default="P6_vis_rep1")
        if action == "fetch": item.add_argument("--max-gib", type=float, default=8)
    run = sub.add_parser("run"); run.add_argument("--config", type=Path, required=True); run.add_argument("--run-id"); run.add_argument("--allow-local-execution", action="store_true")
    run.add_argument("--route", choices=("parent","denovo","both"), help="Independent algorithm origin route; default preserves parent flow")
    resume = sub.add_parser("resume"); resume.add_argument("--run-id", required=True)
    resume.add_argument('--retry-failed-model-stages', action='store_true',
                        help='Explicitly revise failed gateway/disconnected-stream model stages; preserve history and budget')
    report = sub.add_parser("report"); report.add_argument("--run-id", required=True)
    report.add_argument('--output-dir', type=Path, help='New directory for regenerated historical reports')
    env = sub.add_parser("env"); es = env.add_subparsers(dest="env_command", required=True); es.add_parser("list")
    eb = es.add_parser("build"); eb.add_argument("--image", default="bioalgo-candidate:0.1.0"); eb.add_argument("--id", default="candidate-numpy")
    base = sub.add_parser("baseline"); bs = base.add_subparsers(dest="baseline_command", required=True); bs.add_parser("inspect")
    br = bs.add_parser("run"); br.add_argument("--rscript"); br.add_argument("--r-library"); br.add_argument("--allow-local-execution", action="store_true")
    jobs = sub.add_parser("jobs"); js = jobs.add_subparsers(dest="job_command", required=True)
    for command in ("status", "log", "cancel"):
        item = js.add_parser(command); item.add_argument("--run-id", required=True); item.add_argument("--job-id", required=True)
    benchmark = sub.add_parser('benchmark')
    bench_sub = benchmark.add_subparsers(dest='benchmark_command', required=True)
    real_run = bench_sub.add_parser('run-candidates')
    real_run.add_argument('--protocol', type=Path, required=True)
    real_run.add_argument('--candidates', type=Path, required=True, help='Frozen candidate panel JSON list')
    real_run.add_argument('--output', type=Path, required=True)
    plan = bench_sub.add_parser('plan', help='Verify panel inputs and inventory tasks/space without inference')
    plan.add_argument('--protocol', type=Path, required=True)
    plan.add_argument('--candidates', type=Path, required=True)
    plan.add_argument('--output', type=Path, required=True)
    inspect_input = bench_sub.add_parser('inspect-observations')
    inspect_input.add_argument('--observation', type=Path, required=True)
    inspect_input.add_argument('--output', type=Path, required=True)
    inspect_input.add_argument('--block-rows', type=int, default=256)
    sparse_export = bench_sub.add_parser('export-sparse-input')
    sparse_export.add_argument('--observation', type=Path, required=True)
    sparse_export.add_argument('--workspace', type=Path, required=True)
    export = bench_sub.add_parser('export-profile')
    export.add_argument('--observation', type=Path, required=True)
    export.add_argument('--prediction', type=Path, required=True)
    export.add_argument('--patient-id', required=True)
    export.add_argument('--section-id', required=True)
    export.add_argument('--minimum-call-fraction', type=float, default=0.5)
    export.add_argument('--output', type=Path, required=True)
    evaluate = bench_sub.add_parser('cna-profile')
    evaluate.add_argument('--profile', action='append', required=True, help='MethodName=profile.json; repeat for each method')
    evaluate.add_argument('--truth', type=Path, required=True)
    evaluate.add_argument('--bin-size', type=int, default=100000)
    evaluate.add_argument('--output', type=Path, required=True)
    rna_proxy = bench_sub.add_parser('rna-proxy')
    rna_proxy.add_argument('--profile', action='append', required=True, help='MethodName=profile.json')
    rna_proxy.add_argument('--reference', type=Path, required=True)
    rna_proxy.add_argument('--output', type=Path, required=True)
    for command in ('published-dna-correlation', 'normal-rmse', 'published-cn-loh', 'published-mouse-clones'):
        source_eval = bench_sub.add_parser(command)
        source_eval.add_argument('--profile', action='append', required=True, help='MethodName=profile.json')
        source_eval.add_argument('--truth', type=Path, required=True)
        source_eval.add_argument('--minimum-coverage', type=float, default=0.5)
        source_eval.add_argument('--output', type=Path, required=True)
    labels = bench_sub.add_parser('labels')
    labels.add_argument('--task', required=True, choices=['tumor_normal', 'subclone_detection_in_slice', 'subclone_detection_organ'])
    labels.add_argument('--prediction', action='append', required=True, help='MethodName=labels.json')
    labels.add_argument('--truth', type=Path, required=True)
    labels.add_argument('--output', type=Path, required=True)
    labels.add_argument('--spatial-threshold', type=float, help='Distance in declared coordinate units; required for pixels/micrometers')
    labels.add_argument('--seed', type=int, default=0)
    resolution = bench_sub.add_parser('resolution')
    resolution.add_argument('--prediction', action='append', required=True, help='MethodName=segments.json')
    resolution.add_argument('--output', type=Path, required=True)
    efficiency = bench_sub.add_parser('efficiency')
    efficiency.add_argument('--measurement', action='append', required=True, help='MethodName=measurement.json')
    efficiency.add_argument('--output', type=Path, required=True)
    evolution = bench_sub.add_parser('evolution')
    evolution.add_argument('--profile', action='append', required=True, help='MethodName=clone_profiles.json')
    evolution.add_argument('--output', type=Path, required=True)
    evolution.add_argument('--mode', choices=['parsimony', 'subset'], default='parsimony')
    evolution.add_argument('--subset-tolerance', type=float, default=.05)
    loh = bench_sub.add_parser('cn-loh')
    loh.add_argument('--prediction', action='append', required=True, help='MethodName=loh_profile.json')
    loh.add_argument('--truth', type=Path, required=True)
    loh.add_argument('--bin-size', type=int, default=100000)
    loh.add_argument('--output', type=Path, required=True)
    suite = bench_sub.add_parser('suite')
    suite.add_argument('--spec', type=Path, required=True)
    suite.add_argument('--output', type=Path, required=True)
    ranking = bench_sub.add_parser('rank')
    ranking.add_argument('--spec', type=Path, required=True)
    ranking.add_argument('--output', type=Path, required=True)
    focal = bench_sub.add_parser('focal-summary')
    focal.add_argument('--spec', type=Path, required=True)
    focal.add_argument('--output', type=Path, required=True)
    segmentation = bench_sub.add_parser('segmentation')
    segmentation.add_argument('--prediction', action='append', required=True, help='MethodName=segments.json')
    segmentation.add_argument('--truth', type=Path, required=True)
    segmentation.add_argument('--output', type=Path, required=True)
    clones = bench_sub.add_parser('clone-profiles')
    clones.add_argument('--profile', action='append', required=True, help='MethodName=clone_profiles.json')
    clones.add_argument('--truth', type=Path, required=True)
    clones.add_argument('--bin-size', type=int, default=100000)
    clones.add_argument('--gt-log2-threshold', type=float, default=.09)
    clones.add_argument('--output', type=Path, required=True)
    return p


def dispatch(args, root: Path):
    if args.command == 'benchmark':
        if args.benchmark_command == 'plan':
            from .benchmark_plan import plan_benchmark
            return plan_benchmark(root, args.protocol, args.candidates, args.output)
        if args.benchmark_command == 'run-candidates':
            from .real_execution import freeze_protocol, run_real_panel
            return run_real_panel(root, freeze_protocol(root, args.protocol),
                json.loads(args.candidates.read_text()), args.output)
        if args.benchmark_command == 'export-sparse-input':
            from .sparse_inputs import export_sparse_candidate_inputs
            target = export_sparse_candidate_inputs(args.observation, args.workspace)
            return {'status': 'completed', 'input': str(target), 'input_format': 'bioalgo_csr_v1'}
        if args.benchmark_command == 'inspect-observations':
            from .observations import inspect_observations
            return inspect_observations(args.observation, args.output, block_rows=args.block_rows)
        from .real_benchmark import export_profile, evaluate_cna_profile
        if args.benchmark_command == 'suite':
            from .benchmark_suite import run_suite
            return run_suite(root, args.spec, args.output)
        if args.benchmark_command == 'rna-proxy':
            from .benchmark_rna_proxy import evaluate_rna_proxy
            profiles = {}
            for value in args.profile:
                name, path = value.split('=', 1)
                if name in profiles:
                    raise ValueError('Duplicate benchmark method: ' + name)
                profiles[name] = path
            return evaluate_rna_proxy(root, profiles, args.reference, args.output)
        if args.benchmark_command in {'published-dna-correlation', 'normal-rmse', 'published-cn-loh', 'published-mouse-clones'}:
            from .benchmark_published_dna import evaluate_published_dna
            profiles = {}
            for value in args.profile:
                name, path = value.split('=', 1)
                if name in profiles:
                    raise ValueError('Duplicate benchmark method: ' + name)
                profiles[name] = path
            if args.benchmark_command == 'published-cn-loh':
                from .benchmark_published_loh import evaluate_published_loh
                return evaluate_published_loh(root, profiles, args.truth, args.output, minimum_coverage=args.minimum_coverage)
            if args.benchmark_command == 'published-mouse-clones':
                from .benchmark_published_mouse import evaluate_mouse_correlations
                return evaluate_mouse_correlations(root, profiles, args.truth, args.output, minimum_coverage=args.minimum_coverage)
            return evaluate_published_dna(root, profiles, args.truth, args.output,
                normal=args.benchmark_command == 'normal-rmse', minimum_coverage=args.minimum_coverage)
        if args.benchmark_command == 'rank':
            from .benchmark_ranking import rank_benchmark
            return rank_benchmark(args.spec, args.output)
        if args.benchmark_command == 'focal-summary':
            from .benchmark_focal import summarize_focal
            return summarize_focal(args.spec, args.output)
        if args.benchmark_command == 'segmentation':
            from .benchmark_segmentation import evaluate_segmentation
            predictions = {}
            for value in args.prediction:
                name, path = value.split('=', 1)
                if name in predictions:
                    raise ValueError('Duplicate benchmark method: ' + name)
                predictions[name] = path
            return evaluate_segmentation(root, predictions, args.truth, args.output)
        if args.benchmark_command == 'clone-profiles':
            from .benchmark_clone_profiles import evaluate_clone_profiles
            profiles = {}
            for value in args.profile:
                name, path = value.split('=', 1)
                if name in profiles:
                    raise ValueError('Duplicate benchmark method: ' + name)
                profiles[name] = path
            return evaluate_clone_profiles(root, profiles, args.truth, args.output,
                                           bin_size=args.bin_size, gt_log2_threshold=args.gt_log2_threshold)
        if args.benchmark_command == 'cn-loh':
            from .benchmark_loh import evaluate_cn_loh
            predictions = {}
            for value in args.prediction:
                name, path = value.split('=', 1)
                if name in predictions:
                    raise ValueError('Duplicate benchmark method: ' + name)
                predictions[name] = path
            return evaluate_cn_loh(root, predictions, args.truth, args.output, bin_size=args.bin_size)
        if args.benchmark_command == 'evolution':
            from .benchmark_evolution import infer_evolution
            profiles = {}
            for value in args.profile:
                name, path = value.split('=', 1)
                if name in profiles:
                    raise ValueError('Duplicate benchmark method: ' + name)
                profiles[name] = path
            return infer_evolution(root, profiles, args.output, mode=args.mode, subset_tolerance=args.subset_tolerance)
        if args.benchmark_command == 'efficiency':
            from .benchmark_efficiency import evaluate_efficiency
            measurements = {}
            for value in args.measurement:
                name, path = value.split('=', 1)
                if name in measurements:
                    raise ValueError('Duplicate benchmark method: ' + name)
                measurements[name] = path
            return evaluate_efficiency(root, measurements, args.output)
        if args.benchmark_command == 'resolution':
            from .benchmark_resolution import evaluate_resolution
            predictions = {}
            for value in args.prediction:
                name, path = value.split('=', 1)
                if name in predictions:
                    raise ValueError('Duplicate benchmark method: ' + name)
                predictions[name] = path
            return evaluate_resolution(root, predictions, args.output)
        if args.benchmark_command == 'export-profile':
            return export_profile(args.observation, args.prediction, args.output,
                                  patient_id=args.patient_id, section_id=args.section_id,
                                  minimum_call_fraction=args.minimum_call_fraction)
        if args.benchmark_command == 'labels':
            from .benchmark_labels import evaluate_labels
            predictions = {}
            for value in args.prediction:
                name, path = value.split('=', 1)
                if name in predictions:
                    raise ValueError('Duplicate benchmark method: ' + name)
                predictions[name] = path
            return evaluate_labels(root, predictions, args.truth, args.output, task=args.task,
                                   spatial_threshold=args.spatial_threshold, seed=args.seed)
        profiles = {}
        for value in args.profile:
            name, path = value.split('=', 1)
            if name in profiles:
                raise ValueError('Duplicate benchmark method: ' + name)
            profiles[name] = path
        return evaluate_cna_profile(root, profiles, args.truth, args.output, bin_size=args.bin_size)
    if args.command == 'simulate':
        from .simulation_human import generate_human_world
        return generate_human_world(root / args.output, root / args.profile, seed=args.seed,
            scenario=args.scenario, family=args.family, split=args.split, n_spots=args.spots,
            n_sections=args.sections, supplied_reference=not args.reference_free, morphology=args.morphology)
    if args.command == "doctor":
        return doctor(root, args.live)
    if args.command == "sources":
        from .knowledge import SourceRegistry, seed_sources
        if args.source_command == "seed": return seed_sources(root)
        with SourceRegistry(root / "sources") as registry:
            if args.source_command == "search":
                return {"adapter": "offline_local_fts", "results": registry.search(args.query, args.limit)} if args.offline else registry.discover(args.query, args.limit)
            if args.source_command == "ingest":
                return registry.ingest_local_pdf(args.pdf, args.why) if args.pdf else registry.ingest_url(args.url, args.why)
            return registry.freeze_package(args.query, args.output)
    if args.command == "demo":
        from .orchestrator import run_offline
        return run_offline(root, run_id=args.run_id)
    if args.command == "data":
        from . import datasets
        if args.data_command == "list": return datasets.dataset_registry(root)
        if args.data_command == "fetch": return datasets.fetch_dataset(root, args.dataset, max_bytes=int(args.max_gib * 1024**3))
        if args.data_command == "inspect": return datasets.inspect_dataset(root, args.dataset)
        if args.data_command == "prepare": return datasets.prepare_dataset(root, args.dataset)
        return datasets.apply_dataset(root, args.dataset)
    if args.command == "run":
        from .orchestrator import run_offline
        from .live import run_live
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict): raise ValueError("Config must be a YAML mapping")
        if args.allow_local_execution:
            config["allow_local_execution"] = True
            config["execution_backend"] = "local"
        if config.get('mode') == 'copykat_autonomous':
            if args.allow_local_execution:
                raise ValueError('CopyKAT autonomous campaigns require Docker execution')
            if args.route is not None:
                config['algorithm_route']=args.route
            if config.get('algorithm_route')=='both':
                from .dual_campaign import run_dual_campaign
                return run_dual_campaign(root,config,args.run_id)
            from .copykat_campaign import run_campaign
            return run_campaign(root, config, args.run_id)
        if config.get('mode') == 'autonomous':
            from .autonomous import run_autonomous
            return run_autonomous(root, config, args.run_id)
        return run_offline(root, config, args.run_id) if config.get("mode") == "offline" else run_live(root, config, args.run_id)
    if args.command == "resume":
        if (root/'runs'/args.run_id/'campaign-seal.json').exists():
            raise ValueError('Sealed CopyKAT campaigns do not accept external resume; inspect the original process and terminal evidence')
        configuration = root / 'runs' / args.run_id / 'configuration.json'
        if configuration.exists():
            saved = json.loads(configuration.read_text())
            if saved.get('mode') == 'autonomous':
                from .autonomous import run_autonomous
                return run_autonomous(root, saved['config'], args.run_id)
        from .orchestrator import resume_run
        return resume_run(root, args.run_id, retry_failed_model_stages=args.retry_failed_model_stages)
    if args.command == "report":
        from .reporting import build_report
        return {"report": build_report(root, args.run_id, output_dir=args.output_dir)}
    if args.command == "env":
        from .execution import EnvironmentRegistry
        return EnvironmentRegistry(root / "configs/environments.json").inspect() if args.env_command == "list" else build_environment(root, args.image, args.id)
    if args.command == "baseline":
        from .baseline import inspect_baseline, run_baseline
        return inspect_baseline(root) if args.baseline_command == "inspect" else run_baseline(root, rscript=args.rscript, r_library=args.r_library, allow_local_execution=args.allow_local_execution)
    if args.command == "jobs":
        from .execution import EnvironmentRegistry, JobRunner
        runner = JobRunner(root / "runs" / args.run_id / "jobs", EnvironmentRegistry(root / "configs/environments.json"))
        if args.job_command == "status": return runner.get_job_status(args.job_id)
        if args.job_command == "log": return {"log_excerpt": runner.read_job_log(args.job_id)}
        return runner.cancel_job(args.job_id)
    raise ValueError("Unknown command")


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    root = (args.project or project_root()).resolve()
    if not (root / "src/bioalgo").is_dir():
        print(json.dumps({"status": "failed", "reason": "Project root must contain src/bioalgo"}))
        return 2
    try:
        result = dispatch(args, root)
        print(json.dumps(jsonable(result), indent=2, ensure_ascii=False, allow_nan=False))
        if args.command == 'benchmark' and args.benchmark_command in {'suite', 'rank', 'segmentation', 'run-candidates', 'focal-summary'} and result.get('status') != 'completed':
            return 2
        return 2 if isinstance(result, dict) and result.get("status") in {"failed", "blocked", "not_qualified", "partially_qualified", "deadline_exceeded", "launcher_failed"} else 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "category": getattr(exc, "category", type(exc).__name__), "reason": redact(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
