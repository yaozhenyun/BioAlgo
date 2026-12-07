"""Numerical plots and self-contained HTML, with artifact and failure provenance."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .state import Store
from .util import read_json, write_json
from .paths import resolve_artifact


def _pretty(value) -> str:
    return html.escape(json.dumps(value, indent=2, ensure_ascii=False))


def _relative_link(path, report_dir: Path, label=None) -> str:
    path = resolve_artifact(path)
    if not path.exists():
        return html.escape(str(label or path)) + " (missing)"
    relative = Path(os.path.relpath(path, report_dir)).as_posix()
    return f'<a href="{html.escape(relative, quote=True)}">{html.escape(str(label or path.name))}</a>'


def _table(headers, rows):
    return "<div class='table-scroll'><table><thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows) + "</tbody></table></div>"


def _metric_find(metrics: dict, names: tuple[str, ...]):
    for name in names:
        if isinstance(metrics, dict) and name in metrics and isinstance(metrics[name], (int, float)):
            return metrics[name]
    if isinstance(metrics, dict):
        for item in metrics.values():
            if isinstance(item, dict):
                found = _metric_find(item, names)
                if found is not None:
                    return found
    return None


def make_figures(run_dir: Path, results: list[dict], source_dir: Path | None = None) -> list[dict]:
    from .reference import load_arrays
    folder = run_dir / "figures"
    folder.mkdir(exist_ok=True)
    figures = []
    source_dir = source_dir or run_dir
    world_index = read_json(source_dir / "worlds.json") if (source_dir / "worlds.json").exists() else {"worlds": []}
    worlds = {w["id"]: w for w in world_index["worlds"]}
    chosen = next((r for r in results if r.get("prediction_artifact") and r.get("dataset_id") in worlds and r.get("configuration", {}).get("scenario") == "wgd"), None)
    if chosen:
        world = worlds[chosen["dataset_id"]]
        _, observation = load_arrays(world["observation_manifest"])
        prediction_meta, prediction = load_arrays(chosen["prediction_artifact"])
        _, truth = load_arrays(world["truth_manifest"])
        counts = observation["counts"]
        normalized = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1) * 10000)
        from .binning import is_binned_prediction
        binned = is_binned_prediction(prediction_meta)
        truth_display = truth["relative_signal"]
        axis_label = "Genomic gene order"
        observed_title = "Observed RNA: log1p counts / depth x 10,000"
        truth_title = "Evaluator-only expected relative signal (log2)"
        if binned:
            mapping = prediction["gene_to_bin"]
            def summarize_bins(values):
                return np.stack([np.mean(values[:, mapping == index], axis=1)
                                 for index in range(len(prediction["bin_ids"]))], axis=1)
            normalized = summarize_bins(normalized)
            truth_display = summarize_bins(truth_display)
            axis_label = "Genomic bin order (target %s genes/bin)" % prediction_meta["genes_per_bin"]
            observed_title = "Observed RNA bin mean: log1p depth-normalized counts"
            truth_title = "Evaluator-only bin mean expected signal (log2)"
        called = prediction["callable_mask"]
        fitted = np.where(called, prediction["relative_cna"], np.nan)
        finite_fitted = np.abs(fitted[np.isfinite(fitted)])
        limit = max(.5, float(np.quantile(finite_fitted, .97))) if finite_fitted.size else .5
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
        panels = [(normalized, observed_title, "viridis", None),
                  (fitted, "Fitted relative RNA signal (log2)", "coolwarm", limit),
                  (truth_display, truth_title, "coolwarm", limit),
                  (np.where(called, np.where(fitted > .25, 1, np.where(fitted < -.25, -1, 0)), np.nan), "Category calls at frozen +/-0.25; missing = blank", "coolwarm", 1),
                  (prediction["callable_mask"].astype(float), "Callable mask (1 = included)", "Greys", None)]
        for ax, (values, title, cmap, scale) in zip(axes.flat, panels):
            limits = {"vmin": 0, "vmax": 1} if "Callable mask" in title else ({"vmin": -scale, "vmax": scale} if scale else {})
            image = ax.imshow(values, aspect="auto", cmap=cmap, **limits)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel(axis_label)
            ax.set_ylabel("Spot index")
            fig.colorbar(image, ax=ax, shrink=.7)
        ax = axes.flat[-1]
        section = np.unique(observation["section_ids"])[0]
        mask = observation["section_ids"] == section
        if "tumor_score" in prediction:
            points = ax.scatter(*observation["coordinates"][mask].T, c=prediction["tumor_score"][mask], cmap="magma", vmin=0, vmax=1, s=35)
            ax.set_title("One section: engineering tumor score", fontsize=10)
            ax.set_xlabel("x (micrometre)")
            ax.set_ylabel("y (micrometre)")
            fig.colorbar(points, ax=ax, shrink=.7)
        else:
            ax.text(.5, .5, "Tumor scores unsupported\nby this candidate", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
        fig.suptitle("Synthetic WGD + CNA world: distinct observations, fitted outputs and truth", fontsize=13)
        path = folder / "cna_observations_predictions.png"
        fig.savefig(path, dpi=125)
        plt.close(fig)
        figures.append({"path": path, "caption": "Build-time reference inference on a synthetic world. Category calls are RNA thresholds, not measured integer copy states."})
    if worlds:
        scenarios, ploidies, depths, events = [], [], [], []
        for world in worlds.values():
            meta, truth = load_arrays(world["truth_manifest"])
            _, obs = load_arrays(world["observation_manifest"])
            scenarios.append(world["scenario"])
            ploidies.append(float(np.mean(truth["total_copy"][1:])))
            depths.append(float(np.median(obs["counts"].sum(axis=1))))
            events.append(int(np.any(truth["wgd_section"])))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        x = np.arange(len(scenarios))
        colors = ["#a63f58" if event else "#327c90" for event in events]
        axes[0].bar(x, ploidies, color=colors)
        axes[0].set_ylabel("Mean tumor clone final total copies")
        axes[0].set_title("Historical WGD = red; no WGD = blue")
        axes[1].scatter(x, depths, c=colors, s=45)
        axes[1].set_ylabel("Median observed molecules per spot")
        axes[1].set_title("Fixed-depth worlds and low-depth stress case")
        for ax in axes:
            ax.set_xticks(x, scenarios, rotation=90, fontsize=7)
            ax.grid(axis="y", alpha=.15)
        path = folder / "wgd_history_depth.png"
        fig.savefig(path, dpi=125)
        plt.close(fig)
        figures.append({"path": path, "caption": "Generated worlds are the diagnostic units; scenarios sharing a seed have paired nuisance draws. Final ploidy and library depth are shown separately from historical WGD; spots are not independent patients."})
    diagnostic_file = source_dir / "diagnostics.json"
    if diagnostic_file.exists():
        cohort = read_json(diagnostic_file).get("wgd_cohort", {})
        rows = cohort.get("per_world", [])
        if rows:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
            for truth, label, color in ((False, "No historical WGD", "#327c90"), (True, "Historical WGD", "#a63f58")):
                points = [r["library_score"] for r in rows if r["truth"] == truth]
                if points:
                    axes[0].scatter(np.full(len(points), int(truth)) + np.linspace(-.1, .1, len(points)), points, s=32, color=color, label=label)
            axes[0].axhline(.5, color="grey", linestyle="--", linewidth=1)
            axes[0].set_xticks([0, 1], ["No historical WGD", "Historical WGD"])
            axes[0].set_ylabel("Fixed library-depth diagnostic probability")
            axes[0].set_ylim(-.03, 1.03)
            axes[0].set_title("Depth is a diagnostic, not an identifying label")
            names = ["constant_probability_baseline", "library_size_only_diagnostic"]
            labels = ["Constant 0.5", "Library-size-only"]
            aucs = [cohort.get(n, {}).get("auc") for n in names]
            axes[1].bar(range(2), [a if a is not None else 0 for a in aucs], color=["#738b98", "#327c90"])
            axes[1].axhline(.5, color="grey", linestyle="--", linewidth=1)
            axes[1].set_xticks(range(2), labels)
            axes[1].set_ylim(0, 1.08)
            axes[1].set_ylabel("World-level ROC AUC")
            axes[1].set_title("Historical WGD diagnostic discrimination")
            for i, value in enumerate(aucs):
                axes[1].text(i, (value or 0) + .03, f"{value:.3f}" if value is not None else "undefined", ha="center")
            path = folder / "wgd_evaluation.png"
            fig.savefig(path, dpi=125); plt.close(fig)
            figures.append({"path": path, "caption": "E5 uses latent event history and reports all world denominators. Sections are nested; reference candidates abstain from WGD. These diagnostic baselines are not learned biological predictions."})
    if results:
        method_ids = sorted({r["candidate_id"] for r in results})
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        plotted = False
        for i, cid in enumerate(method_ids):
            subset = [r for r in results if r["candidate_id"] == cid]
            values = [_metric_find(r.get("metrics", {}).get("E1", {}), ("pearson", "pearson_r", "correlation")) for r in subset]
            values = [v for v in values if v is not None and np.isfinite(v)]
            if values:
                plotted = True
                axes[0].scatter(np.full(len(values), i) + np.linspace(-.12, .12, len(values)), values, alpha=.7, s=22)
            axes[1].bar(i, sum(r.get("execution_status") == "completed" for r in subset), color="#327c90")
            axes[1].bar(i, sum(r.get("execution_status") != "completed" for r in subset), bottom=sum(r.get("execution_status") == "completed" for r in subset), color="#a63f58")
        if not plotted:
            axes[0].text(.5, .5, "Correlation unavailable; see exact evaluator output", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_ylabel("Conditional E1 signal correlation")
        axes[0].set_ylim(-1.05, 1.05)
        axes[0].set_title("World results; undefined correlations omitted")
        axes[1].set_ylabel("Planned experiments")
        axes[1].set_title("Completed (blue) and failed (red)")
        for ax in axes:
            ax.set_xticks(range(len(method_ids)), [m.replace("reference-", "").replace("-v1", "") for m in method_ids], rotation=15)
        path = folder / "evaluation_coverage.png"
        fig.savefig(path, dpi=125)
        plt.close(fig)
        figures.append({"path": path, "caption": "Matched cases with distinct input conditions. No arbitrary aggregate rank is formed across E1-E5; exact denominators and undefined metrics remain in linked JSON."})
    for figure in figures:
        with Image.open(figure["path"]) as image:
            image.verify()
    write_json(folder / "verification.json", {"pngs_generated": len(figures), "pngs_decoded": len(figures),
                                              "human_review": False, "model_visual_inspection": False})
    return figures


def build_report(root: Path, run_id: str, store: Store | None = None, output_dir: Path | None = None) -> str:
    own_store = store is None
    store = store or Store(root / "runs/state.sqlite")
    try:
        run = store.run(run_id)
        source_directory = root / "runs" / run_id
        directory = output_dir.resolve() if output_dir is not None else source_directory
        from .orchestrator import code_digest
        if directory == source_directory and (directory / 'report.html').exists() and run['code_version'] != code_digest():
            raise ValueError('Historical report is immutable; choose a new --output-dir')
        if output_dir is not None and directory.exists() and any(directory.iterdir()):
            raise ValueError('Report output directory must be new or empty')
        directory.mkdir(parents=True, exist_ok=True)
        tasks = store.records(run_id, "task")
        candidates = store.records(run_id, "candidate")
        results = store.records(run_id, "experiment")
        reviews = store.records(run_id, "review")
        events = store.events(run_id)
        figures = make_figures(directory, results, source_directory)
        parts = ["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
                 "<title>CNA/WGD research engineering report</title><style>body{font:15px/1.55 system-ui,sans-serif;max-width:1240px;margin:38px auto;padding:0 24px;color:#17333f;background:#f7fafb}h1,h2{line-height:1.2}h1{font-size:32px}h2{margin-top:38px}a{color:#126577}table{border-collapse:collapse;width:100%;font-size:13px;background:white}th,td{padding:10px;text-align:left;border-bottom:1px solid #d9e3e8;vertical-align:top}th{background:#e8f0f3}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf2f5;padding:16px;font-size:12px}code{overflow-wrap:anywhere}.badge{display:inline-block;background:#e9dba9;padding:5px 10px;border-radius:5px}.table-scroll{overflow:auto}figure{margin:24px 0;background:white;padding:12px;border:1px solid #dce6ea}img{width:100%;height:auto}figcaption{font-size:13px;color:#456}summary{cursor:pointer;font-weight:600}.cards{display:flex;gap:18px;flex-wrap:wrap}.card{background:white;padding:18px;min-width:150px;border-left:4px solid #327c90}.card strong{font-size:28px;display:block}</style>",
                 "<h1>CNA / WGD research agent</h1><p class='badge'>Provisional engineering demonstration — scientific outcome: inconclusive</p>",
                 f"<p>Run <code>{html.escape(run_id)}</code> · {html.escape(run['mode'])} · {html.escape(run['status'])}</p>",
                 "<p>This report records executable software behavior and numerical results. It does not establish a superior method, independent real WGD accuracy, or autonomous-research efficiency.</p>",
                 f"<div class='cards'><div class='card'><strong>{len(results)}</strong>planned/stored experiments</div><div class='card'><strong>{sum(r['execution_status']=='completed' for r in results)}</strong>completed executions</div><div class='card'><strong>{sum(r['execution_status']!='completed' for r in results)}</strong>failed executions</div></div>"]
        parts.append("<h2>Execution boundaries and claims</h2><p>Offline methods are build-time reference implementations. Synthetic morphology features are not actual H&amp;E. Simulator truth remains outside predictor inputs. Trusted in-process execution and opt-in host subprocesses provide no adversarial security sandbox. No image was sent to a model by this offline workflow.</p>")
        real_path = source_directory / 'real_benchmark/result.json'
        if real_path.is_file():
            real = read_json(real_path)
            parts.append('<h2>Frozen real-data benchmark</h2><p>' + _relative_link(real_path, directory, 'Real benchmark result and provenance') + '</p>')
            parts.append('<p>' + html.escape(real['scope']) + '</p><p>' + html.escape(real['policy']) + '</p>')
            parts.append(_table(['Dataset', 'Method', 'Execution / eligibility', 'Application'], [
                [html.escape(r['dataset']), html.escape(r['method']), html.escape(r['status']),
                 _relative_link(r['application'], directory)] for r in real['applications']]))
            parts.append(_table(['Dataset', 'Task outcomes', 'Report'], [
                [html.escape(d['id']), _pretty(d['counts']), _relative_link(d['suite'], directory)] for d in real['datasets']]))
        parts.append("<h2>Task dependencies</h2>" + _table(["Task / question", "Dependencies", "Role", "Execution", "Scientific outcome"], [
            [html.escape(t["id"] + ": " + t["question"]), html.escape(", ".join(t["dependencies"]) or "none"), html.escape(t["executor_role"]), html.escape(t["execution_status"]), html.escape(t["scientific_outcome"])] for t in tasks]))
        parts.append("<h2>Candidate ancestry and evidence</h2>" + _table(["Candidate", "Origin / ancestor", "Information tier", "Code and evidence"], [
            [html.escape(c["name"]), html.escape(c["origin"] + " / " + str(c.get("revision_of") or "none")), html.escape(c["information_tier"]),
             _relative_link(c["code_artifact"], directory) + "<br><code>" + html.escape(c["code_sha256"][:16]) + "</code>"] for c in candidates]))
        if (source_directory / "evidence/snapshot.json").exists():
            evidence = read_json(source_directory / "evidence/snapshot.json")
            parts.append("<p>" + _relative_link(source_directory / "evidence/snapshot.json", directory, "Frozen evidence snapshot") + "</p><details><summary>Source provenance and inspected scope</summary><pre>" + _pretty(evidence) + "</pre></details>")
            source_entries = evidence.get("retrieval", {}).get("entries", []) if isinstance(evidence.get("retrieval"), dict) else []
            source_rows = []
            for entry in source_entries:
                src = entry["source"]
                url = src.get("url")
                title = f'<a href="{html.escape(url, quote=True)}">{html.escape(src["title"])}</a>' if url and url.startswith("https://") else html.escape(src["title"])
                source_rows.append([title, html.escape(src.get("inspected_scope", "unknown")), html.escape(src.get("license") or "not established"), html.escape(src.get("version") or "not recorded")])
            if source_rows:
                parts.append(_table(["Source", "Inspected scope", "License", "Pinned version"], source_rows))
            for path in sorted((source_directory / "evidence").glob("*.md")):
                parts.append("<p>" + _relative_link(path, directory) + "</p>")
        parts.append("<h2>Numerical outputs</h2>")
        for figure in figures:
            relative = Path(os.path.relpath(figure["path"], directory)).as_posix()
            parts.append(f"<figure><img src='{html.escape(relative, quote=True)}' alt='{html.escape(figure['caption'], quote=True)}'><figcaption>{html.escape(figure['caption'])}</figcaption></figure>")
        parts.append(_table(["Experiment", "Candidate / world", "Status", "Actual outputs"], [
            [html.escape(r["id"]), html.escape(r["candidate_id"] + " / " + r["dataset_id"]), html.escape(r["execution_status"] + (": " + r["failure"] if r.get("failure") else "")),
             _relative_link(r["metrics_artifact"], directory, "E1–E5 metrics") + (" · " + _relative_link(r["prediction_artifact"], directory, "prediction manifest") if r.get("prediction_artifact") else "")] for r in results]))
        for name, title in [("diagnostics.json", "WGD and nonidentifiability"), ("review.json", "Decision and limits"), ("live_status.json", "Live worker capabilities / blockage")]:
            file = source_directory / name
            if file.exists():
                parts.append(f"<h2>{title}</h2><pre>{_pretty(read_json(file))}</pre>")
        parts.append("<h2>Real inputs and external baseline</h2>")
        intake_files = [p for name in ("acquisition.json", "inspection.json", "preparation.json", "application.json") for p in (root / "data").glob("**/" + name)]
        if intake_files:
            for path in sorted(set(intake_files))[:12]:
                parts.append("<details><summary>" + _relative_link(path, directory, str(path.relative_to(root))) + "</summary><pre>" + _pretty(read_json(path)) + "</pre></details>")
        else:
            parts.append("<p>Real-data acquisition/application is not present in this run snapshot. Synthetic experiments above are not real-data accuracy.</p>")
        baseline_status = root / "runs/external_copykat/status.json"
        if baseline_status.exists():
            parts.append("<details><summary>Conditional external CopyKAT adapter</summary><pre>" + _pretty(read_json(baseline_status)) + "</pre></details>")
        for path in sorted((root / "data").glob("**/*overlay.png"))[:4]:
            rel = Path(os.path.relpath(path, directory)).as_posix()
            parts.append(f"<figure><img src='{html.escape(rel, quote=True)}' alt='Real-image registered spot overlay'><figcaption>Acquired image overlay. Registration QC is not genomic accuracy or model visual review.</figcaption></figure>")
        parts.append("<h2>Costs, failures and audit trail</h2><p>Offline model requests: 0. Monetary cost: unavailable without configured pricing. Human intervention: build authorization; substantive simulation review and final biological-claim review remain outstanding.</p>")
        ledger = source_directory / "model_requests.jsonl"
        if ledger.exists():
            records = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
            parts.append("<p>Live request records: " + str(len(records)) + ". Interrupted requests can have unknown completion and retries may duplicate cost.</p><details><summary>Request accounting</summary><pre>" + _pretty(records) + "</pre></details>")
        parts.append("<details><summary>Persistent event log</summary><pre>" + _pretty(events) + "</pre></details>")
        parts.append("<p>" + _relative_link(source_directory / "configuration.json", directory, "Frozen configuration") + " · " + _relative_link(root / "BUILD_SUMMARY.md", directory, "Build summary") + " · " + _relative_link(root / "README.md", directory, "Commands and limitations") + "</p></html>")
        output = directory / "report.html"
        output.write_text("\n".join(parts), encoding="utf-8")
        return str(output)
    finally:
        if own_store:
            store.close()
