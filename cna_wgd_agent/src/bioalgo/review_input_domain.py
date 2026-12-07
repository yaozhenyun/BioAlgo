"""Controller-owned input-domain context for implementation review.

The policy describes reachable inputs. It neither blesses candidate code nor
turns a synthetic probe into full-domain scientific evidence.
"""
import ast
import hashlib
import json
from pathlib import Path

from .copykat_multimodal import multimodal_policy

DOMAIN_REVIEW_INSTRUCTIONS = (
    "Read input-domain-policy.json and input-exporter-source.txt before judging input branches. "
    "Separate exported valid inputs, contract violations, and hypothetical inputs the exporter rejects. "
    "For a blocker dependent on a branch, identify how its preconditions can occur under the supplied "
    "input contract. An unestablished or unreachable precondition is a hypothesis, not measured failure. "
    "Still inspect every reachable algorithm path, dimensions, finite values and units; this policy "
    "does not prove the candidate correct and does not excuse an actual source defect. "
    "Cite candidate or parent source for source findings; exporter text is controller context. "
    "For memory counterexamples use jointly reachable S,G,B under the exact primary or supplemental "
    "limits in task_contract.md and the host bin mapping; count resident inputs and simultaneous arrays. "
    "Trace positive-depth sparse rows with zero observed median, zero-depth rows and empty/singleton "
    "references through actual source formulas; distinguish semantic abstention from scientific coverage. "
    "For neighborhood findings identify the affected row/edge, eligibility and fallback scope. If the plan "
    "leaves per-neighbor versus whole-row fallback undefined, request the explicit output-changing choice "
    "rather than treating an invented interpretation as a proven defect; actual source behavior remains reviewable. "
    "Synthetic probes establish only their exact finite observations and must state input-domain limits."
)


def implementation_input_domain_files(contract):
    from . import copykat_capabilities

    path = Path(copykat_capabilities.__file__)
    raw = path.read_bytes()
    source = raw.decode("utf-8")
    functions = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in {
                "absent_image_arrays", "inspect_image_alignment", "multimodal_arrays",
                "prepare_capability_view"}:
            functions[node.name] = {"start": node.lineno, "end": node.end_lineno}
    policy = {
        "schema_version": 1,
        "scope": "Generic controller export invariants; no candidate-specific exception or scientific result",
        "exporter": {"module": "bioalgo.copykat_capabilities",
                     "source_file": "input-exporter-source.txt",
                     "sha256": hashlib.sha256(raw).hexdigest(), "functions": functions},
        "frozen_multimodal_policy": multimodal_policy(),
        "invariants": [
            "Absent image: image_available=False, RGB shape (0,0,3), image_coordinates shape (n,2) all zero, image_mask shape (n,) all false; generic coordinates stay finite and row-aligned.",
            "Candidate NPZ views include a boolean spatial_valid_mask with shape (n,). The exporter preserves the observation mask; when absent on a coordinate-valid source it emits all true. Older coordinate-valid archives can omit this field. Coordinate validity and image availability are independent. Any false value is accepted only with source_quality_policy=rna_only_spatial_unverified and morphology_kind=absent. Otherwise export raises ValueError.",
            "A declared rna_only_spatial_unverified input without an explicit spatial_valid_mask is rejected. Placeholder coordinates for unavailable rows are not established spatial evidence.",
            "Actual H&E requires actual real source imagery, hashed acquisition/coordinate sources, exact spot alignment and calibrated finite coordinates inside the source image. Export returns bounded uint8 RGB, transformed aligned pixels, image_available=True and an all-true image_mask.",
            "In this exporter actual H&E cannot coexist with a false spatial_valid_mask. Do not infer that arbitrary external arrays satisfy these export invariants.",
            "The inferred-reference view withholds the reference mask; the RNA rows, genes and observation identity are retained. An image-withheld view does not create synthetic image evidence.",
            "These are input-domain guarantees only. They do not establish candidate shape compatibility, algorithm correctness, performance, H&E benefit or any scientific gate.",
        ],
        "review_rule": DOMAIN_REVIEW_INSTRUCTIONS,
    }
    return {"task_contract.md": contract,
            "input-domain-policy.json": json.dumps(policy, ensure_ascii=False, indent=2),
            "input-exporter-source.txt": source}
