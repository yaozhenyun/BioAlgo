"""Versioned, serializable research contracts; execution is not scientific support."""
from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    schema_version: str = "1.0"


class ExecutionStatus(StrEnum):
    pending = "pending"
    ready = "ready"
    running = "running"
    completed = "completed"
    failed = "failed"
    blocked = "blocked"
    cancelled = "cancelled"


class ScientificOutcome(StrEnum):
    supported = "supported"
    unsupported = "unsupported"
    inconclusive = "inconclusive"
    not_evaluated = "not evaluated"


class Budget(Record):
    max_model_requests: int | None = Field(default=24, ge=0)
    max_active_tasks: int = Field(default=8, ge=1)
    max_concurrent_workers: int = Field(default=2, ge=1, le=16)
    max_repair_attempts: int = Field(default=2, ge=0)
    max_replanning_rounds: int = Field(default=1, ge=0)
    wall_seconds: float = Field(default=120, gt=0)


class TaskSpec(Record):
    id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_.-]+$")
    question: str = Field(min_length=1)
    parent_task: str | None = None
    dependencies: list[str] = Field(default_factory=list)
    input_artifacts: list[str] = Field(default_factory=list)
    output_contract: dict[str, Any] = Field(default_factory=dict)
    executor_role: Literal["planner", "researcher", "developer", "critic", "deterministic"]
    evaluation_ids: list[str] = Field(default_factory=list)
    source_refs: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    allowed_information_tier: str = "rna_coordinates"
    budget: Budget = Field(default_factory=Budget)
    execution_status: ExecutionStatus = ExecutionStatus.pending
    scientific_outcome: ScientificOutcome = ScientificOutcome.not_evaluated
    revision_of: str | None = None
    revision: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def no_self_links(self):
        if self.id in self.dependencies or self.revision_of == self.id or self.parent_task == self.id:
            raise ValueError("A task cannot depend on, parent, or revise itself")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("Duplicate dependencies")
        return self


class CandidateSpec(Record):
    id: str
    name: str
    task_id: str
    revision: int = Field(default=1, ge=1)
    revision_of: str | None = None
    origin: Literal["build_time_reference", "runtime_api_generated", "orchestration_fixture", "external_baseline"]
    design: str
    code_artifact: str
    code_sha256: str
    environment_id: str
    information_tier: str
    io_contract: Literal["npz_v1", "npz_multimodal_v2", "bioalgo_csr_v1"] = "npz_v1"
    observation_conversion: Literal["npz_to_csr"] | None = None
    output_resolution: Literal["gene", "bin"] = "gene"
    genes_per_bin: int = Field(default=25, gt=0, strict=True)
    supported_outputs: list[str]
    evidence_snapshot: str | None = None
    requirements: list[str] = Field(default_factory=list)
    status: str = "registered"

    @model_validator(mode="after")
    def compatible_conversion(self):
        if self.output_resolution == 'bin' and self.io_contract == 'bioalgo_csr_v1':
            raise ValueError('Bin output requires NPZ; legacy CSR remains gene resolution')
        if self.observation_conversion and self.io_contract != 'bioalgo_csr_v1':
            raise ValueError('NPZ-to-CSR conversion requires a CSR candidate')
        return self


class DatasetSpec(Record):
    id: str
    accession: str | None = None
    study: str
    patient: str | None = None
    sections: list[str] = Field(default_factory=list)
    platform: str
    origin: Literal["simulation", "real", "engineering_fixture"]
    availability: str
    observation_manifest: str | None = None
    reference_derivation: str | None = None
    matching_resolution: str | None = None
    eligible_evaluations: list[str] = Field(default_factory=list)
    missing_resources: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)


class ExperimentResult(Record):
    id: str
    run_id: str
    task_id: str
    candidate_id: str
    dataset_id: str
    execution_status: ExecutionStatus
    scientific_outcome: ScientificOutcome = ScientificOutcome.inconclusive
    code_sha256: str
    input_sha256: dict[str, str]
    configuration: dict[str, Any]
    evaluator_version: str
    evaluator_sha256: str
    evidence_snapshot: str | None = None
    prediction_artifact: str | None = None
    metrics_artifact: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    failure: str | None = None
    elapsed_seconds: float = 0


class ReviewDecision(Record):
    id: str
    run_id: str
    action: Literal["continue", "revise", "integrate", "stop"]
    rationale: str
    experiment_ids: list[str]
    evidence_refs: list[str] = Field(default_factory=list)
    candidate_ids: list[str] = Field(default_factory=list)
    scientific_outcome: ScientificOutcome = ScientificOutcome.inconclusive
    origin: Literal["deterministic_engineering", "runtime_api_critic", "human"]
    human_interventions: list[str] = Field(default_factory=list)


class SourceRecord(Record):
    id: str
    title: str
    identifier: str | None = None
    url: str | None = None
    version: str | None = None
    access_state: str
    inspected_scope: Literal["metadata_discovered", "abstract_inspected", "full_methods_inspected", "code_inspected", "locally_reproduced"]
    license: str | None = None
    added_reason: str
    informs_decision: str
    cached_artifact: str | None = None


class EvidenceRecord(Record):
    id: str
    source_id: str
    claim: str
    locator: str
    origin: Literal["author_claim", "project_interpretation", "local_experimental_finding"]
    inspected_scope: str
    assumptions: list[str] = Field(default_factory=list)
    input_requirements: list[str] = Field(default_factory=list)
    equations: list[str] = Field(default_factory=list)
    algorithms: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    information_tier: str = "public"


class GenomicInterval(Record):
    id: str
    chromosome: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    build: str
    convention: Literal["0-based-half-open"] = "0-based-half-open"

    @model_validator(mode="after")
    def valid_interval(self):
        if self.end <= self.start:
            raise ValueError("Interval end must exceed start")
        return self


class ObservationManifest(Record):
    """Metadata for NPZ observations or an explicit sparse H5AD view.

    ``arrays_file`` contains counts, spot_ids, section_ids, gene_ids, chromosomes,
    starts, ends, coordinates, reference_mask and count_mask. Optional morphology
    features share the same spot axis. Inline IDs/genes below are optional metadata,
    not required copies of large arrays. Cross-artifact validation is numerical and
    remains the responsibility of evaluators.validate_bundle for dense inputs.
    Sparse views use observations.ObservationReader and source row/gene indices
    in arrays_file; counts remain in the separately hashed counts_file.
    """
    id: str
    origin: Literal["simulation", "real", "engineering_fixture"]
    arrays_file: str = Field(min_length=1)
    storage_format: Literal["npz", "h5ad_csr_view"] = "npz"
    counts_file: str | None = None
    counts_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    count_mask_kind: Literal["explicit", "all_assayed"] = "explicit"
    genome_build: str = Field(min_length=1)
    interval_convention: Literal["0-based-half-open"] = "0-based-half-open"
    coordinate_units: str
    counts_units: Literal["integer_gene_counts"] = "integer_gene_counts"
    morphology_kind: Literal["actual_he", "synthetic_features", "pixel_fixture", "absent"]
    information_tier: str
    spot_ids: list[str] | None = None
    section_ids: list[str] | None = None
    sample_ids: list[str] | None = None
    genes: list[GenomicInterval] | None = None
    reference_ids: list[str] | None = None
    reference_provenance: str | None = None
    image_path: str | None = None
    image_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    image_alignment: dict | None = None
    morphology_transform: list[list[float]] | None = None
    coordinate_to_hires_scale: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    dataset_id: str | None = None
    real_data: bool | None = None
    relative_signal_units: str | None = None
    annotation_source: str | None = None
    source_count_shape: list[int] | None = None
    prepared_shape: list[int] | None = None
    arrays_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    annotation_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    annotation_commit: str | None = None
    source_files: dict[str, dict[str, str]] = Field(default_factory=dict)
    selection: str | None = None
    source_quality_policy: str | None = None
    grid_plan_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    panel_scope: str | None = None
    evaluation_eligibility: str | None = None
    missing_resources: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ids(self):
        if self.storage_format == "h5ad_csr_view" and (not self.counts_file or not self.counts_sha256 or self.count_mask_kind != "all_assayed"):
            raise ValueError("Sparse H5AD views require hashed counts and explicit all-assayed mask semantics")
        if self.spot_ids is not None and len(self.spot_ids) != len(set(self.spot_ids)):
            raise ValueError("Spot IDs must be unique")
        for ids in (self.sample_ids, self.section_ids):
            if self.spot_ids is not None and ids is not None and len(ids) != len(self.spot_ids):
                raise ValueError("One sample/section ID is required per spot")
        if self.reference_ids is not None and self.spot_ids is not None and not set(self.reference_ids) <= set(self.spot_ids):
            raise ValueError("Reference IDs must align to observations")
        if self.morphology_kind == "actual_he" and not self.image_path:
            raise ValueError("Actual H&E requires an image artifact")
        if self.morphology_transform is not None:
            from math import isfinite
            matrix = self.morphology_transform
            if len(matrix) != 3 or any(len(row) != 3 for row in matrix) or not all(isfinite(v) for row in matrix for v in row):
                raise ValueError("Morphology transform must be a finite 3x3 homogeneous matrix")
        if self.source_count_shape is not None and (len(self.source_count_shape) != 2 or any(v <= 0 for v in self.source_count_shape)):
            raise ValueError("Source count shape must contain positive spot and gene dimensions")
        if self.real_data is not None and self.real_data != (self.origin == "real"):
            raise ValueError("real_data must agree with observation origin")
        return self


class PredictionBundle(Record):
    """Metadata for emitted predictions, using canonical NPZ array names.

    Arrays hold IDs, genomic intervals, relative_cna and callable_mask, plus any
    supported optional outputs. Optional locator fields can override a canonical
    member with a separate artifact; None means unspecified metadata, not proof
    an array is absent. ``unsupported_fields`` declares unsupported capabilities.
    validate_bundle checks actual arrays, masks, alignment and evaluation units.
    """
    id: str
    observation_id: str
    arrays_file: str = Field(min_length=1)
    # Optional host-owned identity binding for shared-reference validation.
    observation_manifest: str | None = Field(default=None, min_length=1)
    observation_manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    prediction_layout: Literal["npz_shared_axes_v1", "npz_gene_bins_v1"] | None = None
    output_resolution: Literal["gene", "bin"] = "gene"
    genes_per_bin: int | None = Field(default=None, gt=0, strict=True)
    binning_policy: dict[str, Any] | None = None
    arrays_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    axes_file: str | None = Field(default=None, min_length=1)
    axes_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    storage_note: str | None = None
    genome_build: str = Field(min_length=1)
    origin: Literal["build_time_reference", "runtime_api_generated", "orchestration_fixture", "external_baseline"]
    information_tier: str
    interval_convention: Literal["0-based-half-open"] = "0-based-half-open"
    signal_units: str | None = None
    candidate_id: str | None = None
    spot_ids: list[str] | None = None
    section_ids: list[str] | None = None
    sample_ids: list[str] | None = None
    method: str | None = None
    known_k: bool = False
    cna_threshold: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    threshold_origin: str | None = None
    relative_cna: str | None = None
    segments: str | None = None
    absolute_total_copy: str | None = None
    allele_copy: str | None = None
    tumor_score: str | None = None
    clone_labels: str | None = None
    mixtures: str | None = None
    mixture_units: str | None = None
    clone_profiles: str | None = None
    wgd_score: str | None = None
    wgd_unit: Literal["sample", "section", "clone", "mixed_spot_prevalence"] | None = None
    wgd_status: str | None = None
    uncertainty: str | None = None
    callable_mask: str | None = None
    rejections: str | None = None
    morphology_kind: Literal["actual_he", "synthetic_features", "pixel_fixture", "absent", "unused"] | None = None
    unsupported_fields: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_outputs(self):
        if (self.observation_manifest is None) != (self.observation_manifest_sha256 is None):
            raise ValueError("Observation binding requires both locator and digest")
        if (self.prediction_layout == "npz_gene_bins_v1") != (self.output_resolution == "bin"):
            raise ValueError("Prediction layout and output resolution disagree")
        if self.output_resolution == "bin" and (self.genes_per_bin is None or self.binning_policy is None):
            raise ValueError("Bin predictions require fixed binning metadata")
        if self.output_resolution == "gene" and (self.genes_per_bin is not None or self.binning_policy is not None):
            raise ValueError("Gene predictions cannot declare binning metadata")
        if self.prediction_layout in {"npz_shared_axes_v1", "npz_gene_bins_v1"}:
            if not self.arrays_sha256 or not self.axes_file or not self.axes_sha256:
                raise ValueError("Shared predictions require hash-bound data and axes artifacts")
        elif self.axes_file is not None or self.axes_sha256 is not None:
            raise ValueError("Prediction axes require an explicit shared layout")
        if self.spot_ids is not None and len(self.spot_ids) != len(set(self.spot_ids)):
            raise ValueError("Duplicate prediction IDs")
        for ids in (self.sample_ids, self.section_ids):
            if self.spot_ids is not None and ids is not None and len(ids) != len(self.spot_ids):
                raise ValueError("One sample/section ID is required per prediction spot")
        if (self.relative_cna or self.signal_units is not None) and self.signal_units not in {"log2_relative_expression", "relative_copy_ratio", "centered_log2_expression"}:
            raise ValueError("Relative CNA output must declare its scale")
        if self.wgd_score and not self.wgd_unit:
            raise ValueError("WGD prediction unit is required")
        if self.mixtures and self.mixture_units not in {"rna_contribution", "cell_fraction_model_estimate"}:
            raise ValueError("Mixture scale must be explicit")
        return self
