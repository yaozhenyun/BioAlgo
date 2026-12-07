"""Small, explicit count-generating worlds with evaluator-only biological truth."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

SIMULATOR_VERSION = "0.1.0"
SCENARIOS = ("no_cna", "cna", "wgd", "low_depth", "mixed", "reference_contamination", "transcriptional", "depth_matched", "nonidentifiable")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def apply_events(alleles: np.ndarray, events: list[dict]) -> np.ndarray:
    """Apply historical events; WGD cannot restore an allele already lost."""
    raw = np.asarray(alleles)
    if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
        raise ValueError("Allele copy counts must be finite integers")
    result = np.asarray(alleles, dtype=np.int64).copy()
    if result.ndim != 2 or result.shape[1] != 2 or np.any(result < 0):
        raise ValueError("Expected nonnegative gene-by-two integer allele copies")
    for event in events:
        kind = event["kind"]
        if kind == "wgd":
            result *= 2
        elif kind in {"gain", "loss", "restore"}:
            start, end = event["start"], event["end"]
            allele = event.get("allele", 0)
            if not (0 <= start < end <= len(result)) or allele not in (0, 1):
                raise ValueError("Invalid event interval or allele")
            value = int(event.get("copies", 1))
            if value < 1:
                raise ValueError("Event copies must be positive")
            if kind == "loss":
                result[start:end, allele] = np.maximum(0, result[start:end, allele] - value)
            elif kind == "gain":
                # Duplication of an existing homolog does not recreate a lost homolog.
                result[start:end, allele] += value * (result[start:end, allele] > 0)
            else:
                result[start:end, allele] += value
        else:
            raise ValueError(f"Unknown event: {kind}")
    return result


def _opaque(rng: np.random.Generator, n: int, prefix: str) -> np.ndarray:
    return np.array([prefix + rng.bytes(8).hex() for _ in range(n)])


def sample_zinb(rng: np.random.Generator, mean, dispersion=.1, dropout=.1):
    """Inspected R convention: size=1/dispersion; Var=mu+dispersion*mu^2.

    Source: XiDsLab/SpaCNA utils_codes/hrmf_init.R, pinned in SIMULATION_SPEC.
    This reproduces a distribution component, not the complete paper simulation.
    """
    mean = np.asarray(mean, float)
    if np.any(mean < 0) or dispersion <= 0 or not 0 <= dropout <= 1:
        raise ValueError("Invalid ZINB parameters")
    size = 1 / dispersion
    counts = rng.negative_binomial(size, size / (size + mean))
    counts[rng.random(mean.shape) < dropout] = 0
    return counts


def sample_spacna_mixture(rng, normal_mean, tumor_mean, alpha, dispersion=.1, dropout=.1):
    """Independent components scale mean by fraction and inverse-size by 1/fraction."""
    if not 0 <= alpha <= 1:
        raise ValueError("Mixture fraction outside [0,1]")
    result = np.zeros_like(np.asarray(normal_mean), dtype=np.int64)
    if alpha < 1:
        result += sample_zinb(rng, (1 - alpha) * np.asarray(normal_mean), dispersion / (1 - alpha), dropout)
    if alpha > 0:
        result += sample_zinb(rng, alpha * np.asarray(tumor_mean), dispersion / alpha, dropout)
    return result


def generate_world(output_dir: Path | str, seed: int, scenario: str = "cna",
                   recipe: str = "cna_wgd_extension", split: str = "development",
                   morphology: str = "unrelated", n_spots: int = 96,
                   n_genes: int = 180, n_sections: int = 2,
                   wgd_history: bool | None = None, supplied_reference: bool = True) -> dict:
    """Write observations and private truth separately; no truth path enters observations.

    Counts use gamma-Poisson intensities followed by fixed-depth multinomial capture.
    Dispersion theta has variance mu + mu**2/theta before depth conditioning.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario}; choose from {SCENARIOS}")
    if recipe not in {"spacna_like", "cna_wgd_extension"}:
        raise ValueError("Unknown simulation recipe")
    if split not in {"calibration", "training", "development", "evaluation"}:
        raise ValueError("Unknown world split")
    if morphology not in {"informative", "unrelated", "misregistered"}:
        raise ValueError("Unknown morphology assumption")
    if n_spots < 24 or n_genes < 30 or not 1 <= n_sections <= n_spots // 12:
        raise ValueError("Smoke worlds need >=24 spots, >=30 genes, >=12 spots per section")
    output_dir = Path(output_dir).resolve()
    public, private = output_dir / "observations", output_dir / "evaluator_only"
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    split_key = {"calibration": 101, "training": 202, "development": 303, "evaluation": 404}[split]
    streams = np.random.SeedSequence([seed, split_key]).spawn(7)
    identity, spatial, biology, states, capture, noise, image = [np.random.default_rng(x) for x in streams]
    spot_ids, gene_ids = _opaque(identity, n_spots, "s"), _opaque(identity, n_genes, "g")
    sections = _opaque(identity, n_sections, "q")
    section_index = np.arange(n_spots) % n_sections
    section_ids = sections[section_index]
    coords = spatial.uniform(0, 1000, (n_spots, 2))
    clone_labels = np.where(coords[:, 0] < 280, 0, np.where(coords[:, 1] < 500, 1, 2))
    # Ensure independent reference candidates in each section, independent of CNA history.
    for j in range(n_sections):
        ix = np.flatnonzero(section_index == j)[:3]
        coords[ix, 0] = spatial.uniform(30, 200, len(ix))
        clone_labels[ix] = 0
    fractions = np.eye(3)[clone_labels]
    mixed = scenario in {"mixed", "low_depth", "reference_contamination"}
    if mixed:
        mixing = spatial.uniform(0.08, 0.4, n_spots)
        fractions = fractions * (1 - mixing[:, None]) + mixing[:, None] / 3
    reference = np.zeros(n_spots, bool)
    for j in range(n_sections):
        eligible = np.flatnonzero((section_index == j) & (clone_labels == 0))
        reference[eligible[:3]] = True
    if scenario == "reference_contamination":
        contaminated = np.flatnonzero(reference)[::2]
        fractions[contaminated] = [0.45, 0.55, 0]
    if not supplied_reference:
        reference[:] = False
    chromosomes = np.array([str(1 + min(5, i * 6 // n_genes)) for i in range(n_genes)])
    starts = np.array([int(np.sum(chromosomes[:i] == chromosomes[i])) * 100_000 for i in range(n_genes)])
    ends = starts + 100_000
    broad = max(3, n_genes // 6)
    focal = max(2, n_genes // 30)
    base = np.ones((n_genes, 2), np.int64)
    shared = []
    if scenario in {"cna", "wgd", "low_depth", "mixed", "reference_contamination", "depth_matched"}:
        shared = [{"kind": "gain", "start": 0, "end": broad, "allele": 0},
                  {"kind": "loss", "start": broad, "end": broad + focal, "allele": 1}]
    history = [[], list(shared), list(shared)]
    has_wgd = scenario == "wgd" if wgd_history is None else bool(wgd_history)
    if has_wgd:
        history[1] += [{"kind": "wgd"}]
        history[2] += [{"kind": "wgd"}]
        if scenario != "nonidentifiable":
            history[1] += [{"kind": "loss", "start": 2 * broad, "end": 3 * broad, "allele": 0}]
            history[2] += [{"kind": "gain", "start": 4 * broad, "end": min(n_genes, 5 * broad), "allele": 1}]
    elif shared:
        history[2] += [{"kind": "loss", "start": 3 * broad, "end": 4 * broad, "allele": 0}]
    alleles = np.stack([apply_events(base, events) for events in history])
    total = alleles.sum(axis=2)
    baseline = biology.lognormal(0.6, 0.65, n_genes)
    response = biology.uniform(0.7, 1.0, n_genes)
    if scenario == "nonidentifiable":
        response[:] = 1.
    dosage = np.maximum(total / 2, 0.025) ** response[None, :]
    # Absolute molecules and cellular fractions determine RNA contribution weights.
    clone_molecules = baseline[None, :] * dosage
    if scenario in {"no_cna", "transcriptional"}:
        clone_molecules[:] = baseline
    clone_mass = clone_molecules.sum(axis=1)
    rna_weights = fractions * clone_mass[None, :]
    rna_weights /= rna_weights.sum(axis=1, keepdims=True)
    biological_molecules = fractions @ clone_molecules
    genomic_prob = biological_molecules / biological_molecules.sum(axis=1, keepdims=True)
    normal_prob = baseline / baseline.sum()
    relative_signal = np.log2(genomic_prob / normal_prob[None, :])
    program = np.zeros((n_spots, n_genes))
    if scenario == "transcriptional":
        program[:, :broad] = 0.9 * (fractions[:, 1] + fractions[:, 2])[:, None]
    state_loading = states.normal(0, 0.04, (2, n_genes))
    state_scores = states.normal(0, 1, (n_spots, 2))
    molecules = biological_molecules * np.exp(program + state_scores @ state_loading)
    capture_efficiency = capture.lognormal(0, 0.2, n_spots)
    capture_prob = molecules * capture_efficiency[:, None]
    capture_prob /= capture_prob.sum(axis=1, keepdims=True)
    theta = 15.0
    noisy = noise.gamma(theta, capture_prob / theta)
    # Declared synthetic independent zero-inflation; rescaling keeps depth independent of history.
    dropout = noise.random((n_spots, n_genes)) < 0.015
    noisy[dropout] = 0
    noisy /= noisy.sum(axis=1, keepdims=True)
    target_depth = 900 if scenario == "low_depth" else 9000
    depths = np.maximum(100, capture.poisson(target_depth, n_spots))
    if recipe == "spacna_like":
        # A reduced, synthetic-parameter adaptation of inspected ZINB components.
        # Conditioning on depth is our extension, not a SpaCNA reproduction.
        sampled = np.zeros((n_spots, n_genes), dtype=np.int64)
        for i in range(n_spots):
            for clone in range(3):
                fraction = fractions[i, clone]
                if fraction:
                    clone_mean = clone_molecules[clone] / baseline.sum() * target_depth
                    clone_mean *= np.exp(program[i] + state_scores[i] @ state_loading) * capture_efficiency[i]
                    sampled[i] += sample_zinb(noise, fraction * clone_mean, .1 / fraction, .1)
        sampled = sampled + (sampled.sum(axis=1) == 0)[:, None]
        noisy = sampled / sampled.sum(axis=1, keepdims=True)
    counts = np.vstack([noise.multinomial(int(d), p) for d, p in zip(depths, noisy)])
    # Phenotype is a noisy dosage burden with independent section and cellular-state nuisance.
    burden = np.mean(np.abs(relative_signal), axis=1)
    features = image.normal(0, 1, (n_spots, 4))
    if morphology in {"informative", "misregistered"}:
        features[:, 0] += 5 * burden
        features[:, 1] += 2 * np.tanh(program.mean(axis=1))
    features[:, 2] += state_scores[:, 0] * 0.5
    features[:, 3] += image.normal(0, 0.3, n_sections)[section_index]
    if morphology == "misregistered":
        features = features[image.permutation(n_spots)]
    observation_id = "obs_" + hashlib.sha256(spot_ids.tobytes() + counts.tobytes() + reference.tobytes()).hexdigest()[:12]
    np.savez_compressed(public / "observations.npz", counts=counts, spot_ids=spot_ids,
                        section_ids=section_ids, gene_ids=gene_ids, chromosomes=chromosomes,
                        starts=starts, ends=ends, coordinates=coords, reference_mask=reference,
                        count_mask=np.ones_like(counts, dtype=bool), morphology_features=features)
    manifest = {"schema_version": "1.0", "id": observation_id, "origin": "simulation",
                "arrays_file": "observations.npz", "genome_build": "synthetic-v1",
                "interval_convention": "0-based-half-open", "coordinate_units": "micrometre",
                "information_tier": "supplied_reference" if supplied_reference else "reference_free", "reference_provenance": "simulated supplied normal calibration spots; potentially contaminated; not independent tumor evaluation labels" if supplied_reference else "none; predictor estimates baseline without supplied normal labels",
                "morphology_kind": "synthetic_features", "morphology_transform": np.eye(3).tolist(),
                "missing_resources": ["actual H&E"], "counts_units": "integer_gene_counts"}
    write_json(public / "manifest.json", manifest)
    clone_profiles = np.log2((clone_molecules / clone_mass[:, None]) / normal_prob[None, :])
    wgd_clones = np.array([any(e["kind"] == "wgd" for e in h) for h in history])
    wgd_sections = np.array([bool(np.any(wgd_clones & (fractions[section_index == j].sum(axis=0) > 0))) for j in range(n_sections)])
    tumor_fraction = fractions[:, 1:].sum(axis=1)
    np.savez_compressed(private / "truth.npz", spot_ids=spot_ids, section_ids=section_ids,
                        gene_ids=gene_ids, chromosomes=chromosomes, starts=starts, ends=ends,
                        relative_signal=relative_signal, allele_copy=alleles, total_copy=total,
                        clone_profiles=clone_profiles, clone_ids=np.arange(3), clone_labels=np.argmax(fractions, axis=1),
                        cell_fractions=fractions, rna_weights=rna_weights, tumor_label=tumor_fraction >= .5,
                        pure_mask=fractions.max(axis=1) >= .8, wgd_clone=wgd_clones,
                        wgd_section_ids=sections, wgd_section=wgd_sections,
                        capture_efficiency=capture_efficiency, gene_dosage_response=response,
                        baseline_expression=baseline, section_index=section_index)
    truth_manifest = {"schema_version": "1.0", "arrays_file": "truth.npz", "observation_id": observation_id,
                      "origin": "simulation", "genome_build": "synthetic-v1", "signal_units": "log2_relative_expression",
                      "simulator_version": SIMULATOR_VERSION, "recipe": recipe,
                      "provenance_label": "SOURCE_INSPIRED_ADAPTATION" if recipe == "spacna_like" else "PROJECT_EXTENSION",
                      "source_locators": ["https://doi.org/10.1038/s41467-026-72284-0; precise component links in docs/SIMULATION_SPEC.md"] if recipe == "spacna_like" else [],
                      "empirical_parameters": False, "scenario": scenario, "split": split, "seed": seed,
                      "morphology_assumption": morphology, "history": history, "clone_parent": [None, 0, 0],
                      "wgd_target_unit": "section", "wgd_definition": "any contributing clone with a historical WGD event",
                      "mixture_truth_units": "cell_fraction", "pure_threshold": .8, "tumor_threshold": .5,
                      "count_model": {"dispersion_size": theta, "variance": "mu + mu^2/theta before conditioning", "depth": "fixed observed multinomial depth independent of WGD", "zero_inflation": .015},
                      "scientific_status": "provisional engineering demonstration; specification requires review before substantive study"}
    if recipe == "spacna_like":
        truth_manifest["source_locators"] = ["spacna-paper: Simulation study, Equations 22-23", "spacna-code: 10dfd18158da6c6b0df94f57ad45c8935fdfe91e/utils_codes/hrmf_init.R lines 34-53 and 127-141"]
        truth_manifest["count_model"] = {"nb_size": "1/dispersion", "dispersion": .1, "variance": "mu + dispersion*mu^2 before dropout", "zero_inflation": .1, "mixture": "independent components: mu*fraction, dispersion/fraction", "depth": "project extension: fixed-depth multinomial resampling after ZINB"}
    write_json(private / "manifest.json", truth_manifest)
    return {"observation_manifest": str(public / "manifest.json"), "truth_manifest": str(private / "manifest.json"),
            "scenario": scenario, "seed": seed, "split": split, "n_spots": n_spots, "n_genes": n_genes,
            "recipe_provenance": truth_manifest["provenance_label"], "reference_condition": manifest["information_tier"],
            "wgd_history_present": bool(wgd_clones.any())}


def generate_nonidentifiable_pair(output_dir: Path | str, seed: int = 3, **kwargs) -> list[dict]:
    """Identical allowed observations, diploid and globally doubled histories.

    This exact coupling defines an information limitation, not a recovery test.
    All homologs double in tumor clones; normal calibration clones stay diploid.
    Uniform dosage response, fixed-depth relative counts and unrelated
    morphology have identical likelihood under either history.
    """
    root = Path(output_dir)
    first = generate_world(root / "world_a", seed, "nonidentifiable", morphology="unrelated", wgd_history=False, **kwargs)
    second = generate_world(root / "world_b", seed, "nonidentifiable", morphology="unrelated", wgd_history=True, **kwargs)
    a, b = Path(first["observation_manifest"]), Path(second["observation_manifest"])
    with np.load(a.parent / "observations.npz", allow_pickle=False) as left, np.load(b.parent / "observations.npz", allow_pickle=False) as right:
        if any(not np.array_equal(left[key], right[key]) for key in left.files):
            raise AssertionError("Observation model failed exact nonidentifiable coupling")
    # The arrays were independently generated and checked equal; normalize ZIP metadata too.
    shutil.copyfile(a, b)
    shutil.copyfile(a.parent / "observations.npz", b.parent / "observations.npz")
    path = Path(second["truth_manifest"])
    truth = json.loads(path.read_text(encoding="utf-8"))
    truth["identifiability"] = "exact equal allowed observation under different historical WGD status"
    write_json(path, truth)
    return [first, second]
