"""Compact development guidance at the Studio experiment-manager handoff."""
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import json
import math

RUNTIME_FEASIBILITY_BRIEF = '\nRuntime feasibility and retained development incident (engineering guidance; all existing scientific checks and resource limits remain in force).\n{"schema_version":1,"source_invocation":"b4fac66b-e97d-49b2-873f-ac87e665a644","route":"parent","candidate_sha256":"81a353a6a3df8d938e96f62308f3f1524a0635a6880be633d74c454d635585a9","scope":"Historical development execution incident, not qualification data, not a scientific result or a new candidate runtime guarantee.","observed_public_input":{"spots":3712,"genes":19755,"bins":801,"counts_dtype":"int64","maximum_over_all_inputs":false},"original_jobs":[{"section":"P6_vis_rep1","mode":"with_he","status":"timed_out","elapsed_seconds":600.281246296945,"exit_code":137},{"section":"P6_vis_rep1","mode":"without_he","status":"timed_out","elapsed_seconds":600.5586713020457,"exit_code":137}],"original_limits":{"timeout_seconds":600,"cpu_limit":2,"memory_limit":"6g"},"peer_route":"denovo tasks were cancelled by whole-batch stop; no independent denovo timeout established.","diagnostic":{"instrumented_exit_code":139,"instrumented_completed":false,"interpretation":"Instrumented run ended abnormally; not a complete profile or proof of a unique bottleneck. No runtime success demonstrated."},"sources":[{"path":"/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261115T153541Z-8733b001-parent/stages/round-001-real/attempt-000/real/applications/P6_vis_rep1-with_he/attempt-000/application/jobs/candidate/job.json","sha256":"f090004b7ef43d2bb9c7a98c90fe33822e1016fedda718389ffb7f5d9e9fb715"},{"path":"/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261115T153541Z-8733b001-parent/stages/round-001-real/attempt-000/real/applications/P6_vis_rep1-without_he/attempt-000/application/jobs/candidate/job.json","sha256":"a2a58334d3aeb0ba354b3bc43b70caa1f5c43e2954dcf224c992651dfa849459"}],"origin_isolation":"Operational incident and public input dimensions only. No historical candidate source, model design, or scientific performance is supplied to the fresh-design route."}\nFor the proposed implementation, state the worst reachable spots/genes/bins, clone count, segment count, history count, scale-grid cardinality and state count. Trace the actual nested-loop work and peak array memory under the existing 2 CPU/6g/600-second primary budget and the unchanged supplemental contract. An asymptotic label alone is insufficient: account for products of loops and repeated small numerical calls, and inspect the available public input inventory rather than treating this one section as the maximum. In design, implementation and review, explicitly assess whether combinatorial enumeration or repeated fitting can finish on the documented real input scale. Prefer scientifically equivalent precomputation, reuse and batched numerical operations when applicable. Any approximation remains model-owned and must be explicitly justified and checked for scientific effects. Distinguish analytic estimates, small-fixture timings and measured representative-input timings; none substitutes for formal evaluation. Do not bypass cases, shorten the data, relax thresholds, increase resource limits, return placeholder/all-unknown WGD outputs, or silently omit scientific mechanisms to claim runtime success. A missing benchmark is uncertainty, not evidence of acceptable runtime. Preserve the supplied reference semantics, candidate interface, outputs and complete evaluation.\n'


SCRATCH_FEASIBILITY_BRIEF = '\nScratch-space contract and retained execution failure (engineering constraints, not a new scientific mechanism).\n{"schema_version":1,"source_invocation":"47091c88-071c-415d-9b5b-3a4ad8f92553","route":"denovo","scope":"Retained development execution incident and sandbox contract; no algorithm source, scientific design, performance or qualification truth.","candidate_sha256":"f6dfdf9c3f7856894741be3008776542dbaeab1a229736f23c6546ab1f2ab90a","public_input":{"spots":3712,"genes":19755,"bins":801,"maximum_over_all_inputs":false},"original_exit_code":135,"scratch_tmpfs_bytes":134217728,"diagnostic":{"same_source_and_input":true,"exit_code":135,"signal":"SIGBUS","location":"write to a newly memory-mapped array","last_sample_tmp_available_bytes":6332416,"next_matrix_payload_bytes":11893248,"oom_killed":false},"control":{"same_source_input_image_cpu_ram_and_tmpfs_limit":true,"only_execution_change":"temporary files redirected to an owned subdirectory of the existing writable output mount","exit_code":0,"elapsed_seconds":28.295924442005344,"scope":"isolated engineering diagnosis only; no output validation, gate result or scientific qualification claimed"},"sources":[{"path":"/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261115T191906Z-2adf3dbf-denovo/stages/round-001-real/attempt-000/real/applications/P6_vis_rep1-without_he/attempt-000/application/jobs/candidate/job.json","sha256":"437b9120d5ad99d158de0baf63cfeef6f3c35e2284779a6133af5341532537d0"},{"path":"/opt/bioalgo/runtime/launches/apierror-default-20261116/sigbus-diagnosis/intent.json","sha256":"0c249bb257e7971293260ac61190f323ae2b063374d8cd281fbe63c2b379f99b"},{"path":"/opt/bioalgo/runtime/launches/apierror-default-20261116/sigbus-diagnosis/receipt.json","sha256":"051ff57d8f73bce26a7527cd2312c8bae8731c09818c3cb1b1592e7351e7f63d"},{"path":"/opt/bioalgo/runtime/launches/apierror-default-20261116/sigbus-diagnosis/trace.log","sha256":"972fd1a95c4db2077370e60b1200a5b14acee833cab270b503c6eabb73557a18"},{"path":"/opt/bioalgo/runtime/launches/apierror-default-20261116/sigbus-diagnosis/disk-backed-control/intent.json","sha256":"f39db0d416015d98a9a9add8029f777f0d492c6d4717579cd523fc47b569e077"},{"path":"/opt/bioalgo/runtime/launches/apierror-default-20261116/sigbus-diagnosis/disk-backed-control/receipt.json","sha256":"9785469d0ba0bbd7037436547d3de3fc9fe1ca86c996ddd12d55117049e7325a"}]}\nThe existing candidate Docker sandbox mounts /work read-only, /output writable, and /tmp as a 128 MiB tmpfs. Default Python tempfile scratch uses /tmp unless explicitly directed elsewhere; the RAM budget does not make this tiny filesystem larger, and tmpfs pages also consume memory. Memory mapping is not free disk capacity: truncating a file or creating open_memmap may succeed before pages are allocated, then writing can raise SIGBUS when the filesystem fills.\nFor design, implementation and review, inventory all simultaneously live temporary arrays and files, with dimensions, dtype bytes, headers and transient copies; include storage retained by open memory maps even after unlinking. Check both RAM and actual filesystem capacity on the largest public inputs. Do not treat successful file creation or a small fixture as capacity validation. When using file-backed scratch, create a unique owned temporary directory under the CLI output path\'s writable parent (derive it from --output, without relying on a fixed host path), check available capacity, reserve required storage where supported or write bounded chunks with clear capacity errors, close mappings and remove only that owned directory after use. Alternatively use a bounded in-memory plan within the unchanged RAM limit. Keep final predictions outside scratch, and preserve the original schema, full data, all computations and deterministic numerical behavior. An allocation failure must not become a successful placeholder or silently skipped stage. Avoid generating large intermediates in the default /tmp and do not alter sandbox mounts, resource caps, fixed evaluation gates, input data or model/round budgets. Explain the chosen storage lifetime and peak bound in the implementation review. These facts do not supply candidate code or validate any future candidate.\n'
RUNTIME_FEASIBILITY_BRIEF += SCRATCH_FEASIBILITY_BRIEF

OUTPUT_FEASIBILITY_BRIEF = '\nOutput diagnostics and interpretation of prior development evidence.\n{"source_batch":"7384c380-84e1-45e6-b183-82fdf3066df5","scope":"Prior interrupted development only; no qualification results or candidate source.","parent_execution":{"stage":"semantic input diagnostic","exception":"Object of type int64 is not JSON serializable","counter_fields":["entries","entries_pulled"],"before_exit":2,"after_exit":0,"same_input_and_sandbox":true,"semantic_check_count":11},"denovo_evaluation":{"wgd_cases_completed":72,"wgd_clones_scored":0,"wgd_clones_planned":144,"wgd_auroc":null,"wgd_checks":{"coverage":false,"clone_recovery":false,"discrimination":false,"calibration":false,"output_contract":true,"reference_conditions":false,"partial_wgd":false,"ambiguity":true},"reference_free_checks":{"complete_cases":true,"execution":true,"coverage":true,"positive_accuracy":false,"negative_controls":false},"supplemental_copykat_passed":false,"wgd_cases_no_predicted_clones":29,"wgd_cases_with_predicted_clones":43,"wgd_cases_with_an_evaluator_clone_match":0}}\nDesign, implementation, and review must keep candidate diagnostics serializable on the same paths that produce predictions. Trace each diagnostic field back to its producer, including NumPy reductions or accumulators with a Python zero starting value. At the JSON boundary use Python scalars (for example int() for counts and bool() for flags); handle nonfinite values explicitly according to the existing diagnostic contract. Do not stringify numeric fields, suppress required diagnostics or disable strict JSON. A valid import or syntax check does not exercise that path. Use the available evidence and report paths not executed as unverified. For a proposed check, choose non-empty data with a selected branch and an abstention case so the boundary is actually exercised. The fixed evaluator and test inputs remain unchanged.\nFor scientific planning, distinguish prediction artifact acceptance, clone assignment, scoring coverage and uncertainty. The prior WGD outputs had no predicted clones in 29 cases and some predicted clones but no evaluator match in the other 43. This locates a failure before discrimination, without identifying its biological cause. Identify an observable failure discriminator among normal-reference assignment, usable tumor-clone recovery, and score abstention. State which supplied/inferred reference checks and ambiguity controls would diagnose it. Keep the evaluator’s labels out of candidate inputs. The prior reference-free accuracy and negative controls both failed despite complete execution and coverage. Require evidence that an improvement preserves negative-control behavior and abstention. Use these as development hypotheses to test, not as performance claims or thresholds to change.\n'
RUNTIME_FEASIBILITY_BRIEF += OUTPUT_FEASIBILITY_BRIEF
FIRST_ROUND_DIAGNOSTIC_BRIEF = '\nCross-check fit support and no-CNA controls before the first implementation review.\n{"source_batch":"b4473b1b-4aa0-410b-91be-74971f92dfca","scope":"Round-one development engineering and matched development diagnostics only; no qualification results or candidate code.","paired_history_probe":{"round_1_parent_expected_behavior":"Represented signal must be computed on the data actually passed to the fit.","common_runs":[4,4],"actual_fit_omitted_energy_first_clone":0.6902428632296548,"reported_omitted_energy_first_clone":0.0,"candidate_score_first_clone":0.5114562792994065,"reference_attenuation_on_same_fit_first_clone":0.5035486642738255,"scope":"Isolated synthetic unit probe of the reviewed source; no prevalence or score-gate inference."},"paired_no_cna_controls":{"cases":6,"positive_accuracy_passed_inferred":false,"negative_controls_passed_inferred":false,"altered_fraction_mean":{"empirical_nb":{"supplied":0.19461578113155537,"inferred":0.20111937151126733,"change":0.006503590379711942},"empirical_resample":{"supplied":0.3244812900558197,"inferred":0.37239313624147197,"change":0.04791184618565225}},"scope":"Same model candidate and matched cases under supplied and hidden labels; broad false alteration persists with supplied references and rises with inferred ones."},"wgd_development_partition_diagnostic":{"worlds_per_reference_mode":24,"completed_wgd_jobs":72,"scored_clones":0,"planned_clones":144,"clone_match_minimum_iou":0.5,"supplied":{"predicted_clone_count_histogram":{"1":21,"0":3},"max_iou":0.3673469387755102,"pure_tumour_assignment_fraction":0.8588286713286714,"cases_largest_group_mixes_all_three_truth_lineages":21,"pure_tumour_assigned_normal_reference":0},"inferred":{"predicted_clone_count_histogram":{"2":3,"1":7,"0":14},"max_iou":0.3516483516483517,"pure_tumour_assignment_fraction":0.2491258741258741,"cases_largest_group_mixes_all_three_truth_lineages":9,"pure_tumour_assigned_normal_reference":43},"scope":"Distributional development only; cluster assignment evaluated against frozen truth after inference. Previously measured template cannot use truth during inference."},"real_development_transfer_diagnostic":{"primary_public_patients":4,"primary_with_he":{"candidate":{"PCC":0.12823892044007107,"Macro_AUC":0.6364029122840884},"CopyKAT":{"PCC":0.01314863929620316,"Macro_AUC":0.5677265345890138}},"supplemental_patients":5,"supplemental_mean_deltas":{"PCC":-0.2055061921199659,"Gain_AUC":-0.10684357861469809,"Loss_AUC":-0.10443023135594162,"Macro_AUC":-0.10563690498531983},"supplemental_noninferiority":false,"scope":"Public development cohorts and existing benchmarks, no external qualification."}}\nFor any multi-clone comparison, test the identical-support control and a case with usable signal present in only one clone. Keep the original eligible evidence denominator and relate uncertainty or omitted-evidence accounting to the observations actually passed to that fit. Check both singleton and pair paths and ensure paired fallback or abstention follows the stated uncertainty rule. Run a small controlled probe or clearly label the unresolved behavior before submission.\nFor reference-free errors, use paired supplied/inferred results to separate sensitivity to inferred-normal selection from calibration errors that already exist with supplied normals. Compare altered fraction and signed score distributions on no-CNA controls across both count families. Use this to choose a single falsifiable change and protect a previously passing check. Do not treat full callability as accuracy or assume these measurements identify a causal mechanism.\nReviewers should cover the risky support-mask, normal-reference, and diagnostic-output paths in their first source review when applicable. Report all then-supported blocking findings together so the repair can exercise their interactions within the existing request and repair limits. Continue to flag any new supported blocker after repair.\nFor WGD development, distinguish upstream clone assignment from WGD scoring. Under the supplied-reference condition this candidate assigned most pure tumor spots in this example, yet pooled three truth lineages in one largest predicted group on 21 cases. The inferred-reference condition additionally left many spots unassigned. Prioritize stable CNA clone separation and compare predicted count, assignment coverage, and one-to-one membership by reference condition before tuning probability calibration. Use evaluator diagnostics only after predictions.\nIn public real development, preserve the primary and supplemental cohort distinctions. A favorable primary average alongside negative supplemental paired deltas warrants a targeted transfer diagnostic and repeatable evidence before claiming general improvement. Use the existing selection scope and criteria.\n'
RUNTIME_FEASIBILITY_BRIEF += FIRST_ROUND_DIAGNOSTIC_BRIEF
NUMPY_COMPATIBILITY_BRIEF = '\nCheck the candidate\'s runtime dependency surface before submitting or approving implementation.\n{"source_run":"studio-20261124T155442Z-4f6b23f9-denovo","image":"sha256:e1e892dde2f3c26873dcafaa2455428b437c9f08868d5901778e296ec88beed9","numpy_version":"2.5.3","removed_private_api":"numpy.lib.format._read_array_header","original_exit":1,"forensic_replay_exit":1,"public_header_probe_exit":0,"public_npy_headers_parsed":20,"observed_npy_versions":{"(1, 0)":20},"scope":"Default pinned semantic sandbox and exact public input archive. Probe validates only the parser surface and does not validate the scientific algorithm."}\nUse supported public NumPy APIs for NPZ/NPY input. For memory-bounded metadata inspection, public read_magic and version-appropriate public header functions can inspect supported formats without loading whole arrays. Handle other versions deliberately using a public loader or an explicit justified fallback. Do not assume functions under NumPy private namespaces exist because they were present in another environment.\nBefore submitting, trace the real CLI input path from archive open through header inspection and output. Check imported callables against the pinned sandbox and repair unsupported calls. During source review, use the synthetic probe when available for an uncertain runtime dependency on this path: construct a tiny NPZ and execute the relevant immutable input helper in the provided image. Keep the source review and probe claims restricted to the demonstrated compatibility behavior. The controller\'s existing semantic and scientific evaluations still apply.\n'
V60_CNA_DEVELOPMENT_BRIEF = '\nPrior model-generated candidate development evidence from the interrupted v60 batch. The supplied-normal-reference CNA panel finished 60 simulation cases with valid outputs. In ordinary no-CNA, transcriptional and nonidentifiable controls, all 6 cases in each group failed the existing negative-control limits. Maximum altered fractions were 44.25%, 46.48%, and 44.25%, respectively. These worlds had synthetic morphology features, not actual H&E. Average PCC and Macro AUC also trailed CopyKAT in both count families. This points to a broad false-alteration problem even with supplied reference, before any attribution to inferred reference or H&E. Ask whether depth/dispersion calibration or shrinkage on the relative CNA signal can reduce false alterations from normal variation. State one observation-only calibration or ablation, the negative control it targets, and one positive-signal or callability check to protect. The evidence does not select an algorithm, change a threshold, or describe completed reference-free, real-candidate, or WGD measurements. Keep the separate H&E ablation and current real-data and simulated qualification policies.\n'
RUNTIME_FEASIBILITY_BRIEF += V60_CNA_DEVELOPMENT_BRIEF
SPATIAL_NEIGHBOR_REPAIR_BRIEF = '\nSpatial neighbor cutoff and repair rehearsal. Exercise the implemented same-section nearest-neighbor graph on zero-distance neighbors with distinct row indices. Test a three-spot case below the neighbor cap and a distance tie spanning the last retained neighbor. For a six-neighbor cap, eight spots at the same coordinate and one distinct spot reach the cutoff-expansion branch. In the v65 repair, the first case passed, while the larger case crashed after a one-dimensional vector of tree hits replaced the two-dimensional neighbor-index table. Keep those arrays separate. Pick neighbors by row identity and verify deterministic ties, consistent index/weight pairing, and finite outputs on callable bins. During a repair, rerun the original failure and any distinct branch introduced by the repair. Use bounded synthetic probes when available and record which branches were exercised.\n'
V65_DEVELOPMENT_FAILURE_BRIEF = '\nMeasured v65 development limits. The 96-feature WGD sketch existed in all 48 distributional worlds, yet testing every eligible seed at the fitted radius 0.16 produced no three-member provisional group. Even the best third distance in each world ranged from 0.282 to 0.493. Inspect distance, support and seed-cluster reachability before tuning history scores. Compare observation-only grouping against a matched control and check evaluator clone overlap and exact-input uncertainty separately.\nThe reference-free coherence veto removed every adequately covered spot in 60 worlds; the two numerical screens alone admitted at least three spots in only 5. Audit the reference screens separately from normal variation on supplied-reference negatives. Primary real H&E descriptors were available at all 10,692 spots, but paired CNA changed at 63 of 2,279 eligible graph rows. Inspect where aligned images affect support or effective updates with matched withheld and shuffled controls. Only 3 of 9 supplemental regions had images; even perfect AUC there with the other six fixed would give 0.847 against the 0.970 requirement. Evaluate the RNA-only path as well. These are development observations for one candidate; use the current frozen acceptance rules.\n'
V62_REFERENCE_SCREEN_BRIEF = '\nPrior development diagnosis for reference-withheld RNA. In all 42 positive CNA development worlds of the previous model-generated candidate, its initial depth and block-support check passed but zero spots entered its fixed low-contrast group (five required); its high-contrast group had 354 to 400 spots. The corroboration stage was never reached. A Docker replay that logged these counts reproduced all 42 original prediction archives byte for byte. This is candidate-specific, not a calibration target. A historical looser pooled-reference screen admitted many tumor-dominant spots in its own measured development evaluation. For a new model-owned reference strategy, explicitly distinguish evidence of absent or unresolved normal signal from a low-score group defined only relative to a mixed pilot. Consider exposure-aware uncertainty, independent genomic-block corroboration, or an observation-only multi-component calibration; compare stability and error in paired supplied and withheld runs without forcing a reference call or tuning to fixed development labels. Check distributions and branch counts at each step and protect CNA in the negative controls and clone coverage. These are development diagnostics. All original simulated, WGD and real acceptance rules apply.\n'
RUNTIME_FEASIBILITY_BRIEF += '\nIn the previous development batch, a candidate failed both observation-only reference probes at the same matrix multiplication after a fitted clone reached final readout. The error reported a bin axis of length 700 where the other operand required a clone axis of length 1. For any mapped responsibility or support readout, trace the producer axes and verify the public entry point on a positive-support fit with clone and bin dimensions deliberately unequal. Include both supplied and inferred reference modes where supported. Use the current candidate and its actual arrays, then check both result shape and values.\n'
RUNTIME_FEASIBILITY_BRIEF += '\nReference-withheld development evidence and the first-round check. A prior candidate required three spots at each end of a fixed RNA contrast screen before retaining any normal reference. On the frozen reference-withheld development inputs, 16 of 24 distributional cases lacked sufficient low-contrast spots, 20 lacked sufficient high-contrast spots, and all 24 failed at least one support condition. These are observation-only reachability counts, with no estimator qualifications or labels. The 12 exact-input ambiguity cases also lacked anchors under that rule. Uncertain histories in those cases require the existing ambiguity checks. For a new reference or clone-fitting proposal, state which observable cross-fitted evidence can orient a normal anchor, and when the available data require abstention. Check the full contrast distribution and the attainable support, rather than setting fixed cutoffs from one tested input. Evaluate positive RNA signal, false changes on negative controls and finite WGD scores separately. In paired implementation probes compare retained normal references, emitted clones and finite_wgd_scores. The probe counts describe reachability on two observations; they do not measure clone matching, WGD accuracy or qualification. Do not tune on evaluator labels.\n'

RUNTIME_FEASIBILITY_BRIEF += (
    '\nSeparate absolute CNA orientation from relative subclone membership. With no trusted normal reference, '
    'check whether within-gene spot contrasts support the same memberships across held-out chromosome '
    'blocks before requiring an absolute gain/loss orientation. Compare held-out support with RNA-only, '
    'spatial-only and registered H&E controls; spatial or image agreement alone does not prove a clone. '
    'Distinguish splitting a clone, mixing different clones in a fitted group and leaving spots unassigned. '
    'Test the CNA fallback without clone pooling on negative controls. For WGD history use separately '
    'supported evidence and report ambiguity as uncertain when the observations cannot distinguish the histories.'
)

RUNTIME_FEASIBILITY_BRIEF += V62_REFERENCE_SCREEN_BRIEF
RUNTIME_FEASIBILITY_BRIEF += NUMPY_COMPATIBILITY_BRIEF

V76_INDEPENDENT_DEVELOPMENT_GUIDANCE = '\nIndependent v76 development and observation-only replays on the same frozen benchmark. This is prior evidence, not a fresh score or a prescribed estimator.\nIn the retained candidate, the shared gene-mean CNA amplitude slope fell from about .64 to .10 when normal references were hidden; within-gene spot contrast retained substantially more amplitude. Simulated specificity failed in both reference arms. Primary real bulk concordance passed, whereas both supplemental relative metrics failed. Diagnose these outcomes separately.\nA new signed multiblock split seed was used in all 24 eligible supplied-reference WGD worlds, but no split survived refit and selection. Simultaneous starts were subsequently tested. In 144 observed starts, 20 lost the requested groups during refitting and 124 lost a group at hard assignment, before there was any held-out comparison. Protect useful RNA and CNA evidence while investigating whether soft membership can support stable groups and what evidence disappears at the hard-label readout. Changing only starts or a threshold after a step that never runs cannot resolve that earlier failure. Report the fit, assignment and scored-candidate denominators independently.\nThe cross-fitted inferred-reference experiment ran both directions in all 24 hidden-reference distributional WGD worlds and retained no normal spots. Of its 48 folds, 29 lacked a positive gain in both directions, 18 lacked a positive dispersion margin and just one produced an oriented group. Keep reference identification distinct from a robust CNA-only virtual baseline. Preserve uncertainty for WGD when no usable reference exists.\nFor refinements with a protected branch, inspect the same-input paired parent and candidate review outputs when provided. Compare all controlled paths of the proposed mechanism. If an unrelated change also affects output, keep its effect separate in the interpretation. The paired review observation is unscored. A difference can expose a source path to inspect; one matching case cannot establish invariance across a cohort. Real, simulation, WGD and independent qualification requirements remain unchanged.\n'

SUBCLONE_IMPLEMENTATION_GUIDANCE = (
    '\nBefore submitting a changed fit helper, follow each caller through initialization, '
    'iteration and final prediction. Pair the template with the responsibilities computed from '
    'that same template. Exercise the changed branch on a supported observation. In review, '
    'use review_execution.json and review_execution_inferred.json when available to see which '
    'reference condition ran. Each records engineering evidence from one observation. '
    'For branch diagnostics in the accepted experiment, define eligibility from the actual '
    'observable support guards. Distinguish all invocations, support-eligible observations, '
    'comparisons performed and accepted changes. On a zero-depth or insufficient-support '
    'fixture, check the emitted denominator as well as the missing comparison margin. '
    'Trace every relevant return through the same public entry point, including during repair.\n'
)

DIAGNOSTIC_RECORD_LIMIT = 32


ZERO_DEPTH_DIAGNOSTIC_GUIDANCE = (
    '\nFor every diagnostic required by an accepted plan, trace all valid successful returns, '
    'including all-zero or zero-positive-depth observations. Review the fitted path and the '
    'comparison-not-attempted path together. Exercise a supported fit and a valid zero-support '
    'case in a bounded probe when permitted. On no attempt, report actual support counts as zero '
    'and leave evidence margins absent. Keep scoring and prediction conventions unchanged.\n'
)



def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _cohort_delta(metric, archive_parent, feedback, comparison, current_value, patients):
    """Require four controller-paired patient metrics on identical fixed domains."""
    old = archive_parent['summary'].get('real') or {}
    new = feedback.get('real_public_selection') or {}
    if not all(group.get('status') == 'completed' and group.get('fixed_domain_verified') is True
               and set(group.get('patients', {})) == set(patients) for group in (old, new)):
        return None
    pairs = (comparison.get('real') or {}).get('patients', {})
    values, deltas = [], []
    for patient in patients:
        left, right = old['patients'][patient], new['patients'][patient]
        if not all(row.get('status') == 'completed' and row.get('fixed_domain_verified') is True
                   and row.get('domain_coverage') == 1 for row in (left, right)):
            return None
        if any(not left.get(key) or left[key] != right.get(key)
               for key in ('sections', 'aggregation', 'bins', 'CopyKAT')):
            return None
        cell = ((pairs.get(patient) or {}).get('metrics') or {}).get(metric) or {}
        before = (left.get('candidate') or {}).get(metric)
        after = (right.get('candidate') or {}).get(metric)
        delta = cell.get('delta')
        if not (cell.get('status') == 'paired' and all(_finite(v) for v in (before, after, delta))
                and (cell.get('parent') or {}).get('value') == before
                and (cell.get('current') or {}).get('value') == after
                and math.isclose(delta, after-before, abs_tol=1e-12)):
            return None
        values.append(after)
        deltas.append(delta)
    if not math.isclose(sum(values)/len(patients), current_value, abs_tol=1e-12):
        return None
    return sum(deltas)/len(patients)


def _relative_margins(record, rows, check_prefix):
    """Read a relative gate only when the patient means and evaluator agree."""
    from bioalgo.copykat_cohort import REAL_METRICS, _copykat_comparison

    comparisons = record.get('real_copykat_comparisons') or {}
    checks = record.get('checks') or {}
    report = {}
    for metric in REAL_METRICS:
        candidate = [(row.get('candidate') or {}).get(metric) for row in rows]
        baseline = [(row.get('CopyKAT') or {}).get(metric) for row in rows]
        if not candidate or not all(_finite(value) for value in candidate + baseline):
            continue
        value = sum(candidate)/len(rows)
        copykat = sum(baseline)/len(rows)
        expected = _copykat_comparison(value, copykat)
        if comparisons.get(metric) != expected or checks.get(check_prefix + metric + '_relative_gain') is not expected['passed']:
            continue
        report[metric] = {'observed': value, 'CopyKAT': copykat,
                          'paired_delta': expected['delta'], 'minimum_delta': expected['minimum_delta'],
                          'margin': expected['delta'] - expected['minimum_delta'], 'passed': expected['passed']}
    return report


def _primary_relative_margins(gate, candidate, feedback, patients):
    archived = (candidate['summary'].get('real') or {}).get('patients')
    current = feedback.get('real_public_selection') or {}
    rows = current.get('patients', {})
    if (current.get('status') != 'completed' or current.get('fixed_domain_verified') is not True
            or set(rows) != set(patients) or archived != rows
            or not all(row.get('status') == 'completed' and row.get('fixed_domain_verified') is True
                       and row.get('domain_coverage') == 1. for row in rows.values())):
        return {}
    return _relative_margins(gate, [rows[name] for name in patients], 'real_equal_patient_')


def development_brief(archive, comparison, feedback):
    """Describe just the latest observed development candidate, never the next parent."""
    from bioalgo.copykat_cohort import POLICY, PATIENTS, RELATIVE_COPYKAT, cohort_policy
    identity = feedback.get('measurement_identity') or {}
    candidate = archive.get(identity.get('candidate_id'))
    gate = feedback.get('gates') or {}
    policy = gate.get('policy')
    relative = policy == cohort_policy(RELATIVE_COPYKAT)
    if (not candidate or identity.get('source') != 'controller'
            or identity.get('code_sha256') != candidate['code_sha256']
            or identity.get('parent_id') != candidate['parent_id']
            or (not relative and policy != POLICY)
            or (gate.get('checks') or {}).get('real_complete_patients') is not True):
        return None

    # Archive summaries bind the development seeds and shared cohort values.
    # Qualification/analyst material can coexist in feedback but supplies no values here.
    development = candidate['summary'].get('per_seed') or {}
    observed_metrics = gate.get('real_equal_patient_metrics') or {}
    if (not development or set(development) != set(gate.get('per_seed') or {})
            or any(row.get('real_equal_patient_metrics') != observed_metrics for row in development.values())):
        return None

    parent = archive.get(candidate['parent_id'])
    pair = comparison.get('identity') or {}
    bound_pair = bool(parent and pair.get('source') == 'controller'
                      and pair.get('current_id') == candidate['id']
                      and pair.get('current_code_sha256') == candidate['code_sha256']
                      and pair.get('parent_id') == parent['id']
                      and pair.get('parent_code_sha256') == parent['code_sha256'])
    metrics = {}
    if relative:
        comparisons = _primary_relative_margins(gate, candidate, feedback, PATIENTS)
        for name, row in comparisons.items():
            observed = observed_metrics.get(name)
            if not _finite(observed) or row['observed'] != observed:
                continue
            delta = _cohort_delta(name, parent, feedback, comparison, observed, PATIENTS) if bound_pair else None
            metrics[name] = {**row, 'current_minus_paired_parent':delta}
    else:
        for name, threshold in (('PCC','real_mean_pcc_min'),('Macro_AUC','real_mean_macro_auc_min')):
            observed = observed_metrics.get(name)
            floor = policy[threshold]
            if _finite(observed):
                delta = _cohort_delta(name, parent, feedback, comparison, observed, PATIENTS) if bound_pair else None
                metrics[name] = {'observed':observed, 'floor':floor, 'observed_minus_floor':observed-floor,
                                 'current_minus_paired_parent':delta}
    if not metrics:
        return None
    brief = {'latest_development_candidate':candidate['id'], 'code_sha256':candidate['code_sha256'],
             'historical_parent':candidate['parent_id'],
             'historical_parent_sha256':parent['code_sha256'] if parent else None,
             'equal_patient_metrics':metrics,
             'sources':['feedback.json#/gates/real_equal_patient_metrics','feedback.json#/gates/policy',
                        'comparison.json#/real/patients']}
    if relative:
        brief['real_data_acceptance'] = RELATIVE_COPYKAT
        brief['sources'].append('feedback.json#/gates/real_copykat_comparisons')
    return brief


def _reference_free_scenario_margins(worlds, seeds, checks):
    """Describe the original reference-free gate by scenario on the complete case grid."""
    from bioalgo.copykat_multimodal import POLICY
    from bioalgo.copykat_protocol import FAMILIES, NEGATIVE_SCENARIOS, SCENARIOS

    expected = {(str(seed), family, scenario) for seed in seeds
                for family in FAMILIES for scenario in SCENARIOS}
    observed = {(row['seed'], row['family'], row['scenario']) for row in worlds}
    case_ids = {row['case_id'] for row in worlds}
    if observed != expected or not expected or len(worlds) != len(expected) or len(case_ids) != len(worlds):
        return None

    negative = {}
    positive = {}
    for scenario in SCENARIOS:
        cases = [row for row in worlds if row['scenario'] == scenario]
        is_negative = scenario in NEGATIVE_SCENARIOS
        fields = ('negative_rmse', 'negative_altered_fraction') if is_negative else ('PCC', 'Macro_AUC')
        limits = tuple(POLICY[name] for name in (
            ('negative_log2_rmse_max', 'negative_altered_fraction_max') if is_negative
            else ('reference_free_pcc_min', 'reference_free_macro_auc_min')
        ))
        values = [[], []]
        failed = 0
        for row in cases:
            cells = row['negative_controls'] if is_negative else row['metrics']['candidate']
            crossed = False
            for index, (field, limit) in enumerate(zip(fields, limits)):
                cell = cells[field]
                value = cell['value']
                if value is None and cell['status'] == 'undefined':
                    crossed = True
                    continue
                if not _finite(value) or cell['status'] != 'measured':
                    return None
                values[index].append(value)
                crossed |= value > limit if is_negative else value < limit
            failed += crossed
        if is_negative:
            negative[scenario] = {'cases': len(cases), 'failed': failed,
                                  'max_log2_rmse': max(values[0], default=None),
                                  'max_altered_fraction': max(values[1], default=None)}
        else:
            positive[scenario] = failed

    if (all(row['failed'] == 0 for row in negative.values()) != checks['negative_controls']
            or all(failures == 0 for failures in positive.values()) != checks['positive_accuracy']):
        return None
    return {'negative_controls_by_scenario': negative,
            'positive_failures_by_scenario': {'cases_each': len(seeds) * len(FAMILIES), 'failed': positive}}


_MEMBERSHIP_COUNTS = (
    'insufficient_assignment',
    'fragmented',
    'low_iou',
    'one_to_one_conflict',
    'matched',
)


def _clone_partition_counts(partition, iou_minimum):
    if (not isinstance(partition, dict) or partition.get('status') != 'evaluated'
            or partition.get('used_for_acceptance') is not False
            or partition.get('matching_iou_threshold') != iou_minimum):
        return None
    rows = partition.get('truth_clones')
    truth_ids = partition.get('truth_clone_ids')
    groups = partition.get('predicted_clone_ids')
    overlaps = partition.get('overlap_counts')
    ious = partition.get('iou_matrix')
    if (not all(isinstance(x, list) for x in (rows, truth_ids, groups, overlaps, ious))
            or len(rows) != len(truth_ids) or len(rows) != len(overlaps) or len(rows) != len(ious)
            or any(type(x) is not int for x in truth_ids + groups)
            or len(set(truth_ids)) != len(truth_ids) or len(set(groups)) != len(groups)):
        return None

    count = Counter({key: 0 for key in _MEMBERSHIP_COUNTS})
    assigned_groups = set()
    for truth_id, row, intersection, iou_row in zip(truth_ids, rows, overlaps, ious):
        if (not isinstance(row, dict) or row.get('truth_clone_id') != truth_id
                or not isinstance(intersection, list) or len(intersection) != len(groups)
                or not isinstance(iou_row, list) or len(iou_row) != len(groups)):
            return None
        eligible = row.get('eligible_pure_spots')
        if (type(eligible) is not int or eligible <= 0
                or any(type(x) is not int or not 0 <= x <= eligible for x in intersection)
                or sum(intersection) > eligible
                or any(type(x) not in (float, int) or not math.isfinite(x) or not 0 <= x <= 1 for x in iou_row)):
            return None
        match = row.get('one_to_one_match')
        if match is not None:
            group = match.get('predicted_clone_id') if isinstance(match, dict) else None
            if (type(group) is not int or group not in groups or group in assigned_groups
                    or match.get('truth_clone_id') != truth_id
                    or match.get('iou') != iou_row[groups.index(group)] or match['iou'] < iou_minimum):
                return None
            assigned_groups.add(group)
            count['matched'] += 1
        elif 2 * sum(intersection) < eligible:
            count['insufficient_assignment'] += 1
        elif 2 * max(intersection, default=0) < eligible:
            count['fragmented'] += 1
        elif max(iou_row, default=0) < iou_minimum:
            count['low_iou'] += 1
        else:
            count['one_to_one_conflict'] += 1

    if (type(partition.get('matched_clones')) is not int or count['matched'] != partition['matched_clones']
            or type(partition.get('unmatched_truth_clones')) is not int
            or len(rows) - count['matched'] != partition['unmatched_truth_clones']):
        return None
    return count


def _wgd_spot_assignment(stepwise, candidate_sha, worlds_planned, iou_minimum=None):
    """Summarize assignment over the same fully measured WGD worlds as the clone cascade."""
    cascade = stepwise.get('wgd_cascade_by_reference') or {}
    cases = stepwise.get('cases')
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        return None
    worlds = [case for case in cases if case.get('domain') == 'wgd']
    if type(worlds_planned) is not int or not worlds or len(worlds) != worlds_planned:
        return None
    ids = set()
    report = {}
    empty_reference = {}
    membership = {}
    size_recovery = {}
    for mode in ('supplied', 'inferred'):
        subset = [case for case in worlds if case.get('reference_mode') == mode]
        expected = (cascade.get(mode) or {}).get('cases')
        if type(expected) is not int or len(subset) != expected or not subset:
            return None
        eligible = assigned = empty_worlds = 0
        reference_sizes = []
        smallest_truth = smallest_matched = predicted = 0
        best_overlap_sum = smallest_best_overlap_sum = 0.0
        counts = Counter({key: 0 for key in _MEMBERSHIP_COUNTS}) if _finite(iou_minimum) and 0 < iou_minimum <= 1 else None
        for case in subset:
            case_id = case.get('case_id')
            identity = case.get('identity')
            partition = case.get('clone_partition')
            if (not isinstance(case_id, str) or not case_id or case_id in ids
                    or case.get('status') != 'evaluated'
                    or not isinstance(identity, dict) or identity.get('candidate_sha256') != candidate_sha
                    or not isinstance(partition, dict) or partition.get('status') != 'evaluated'
                    or partition.get('used_for_acceptance') is not False):
                return None
            total = partition.get('eligible_spots')
            retained = partition.get('assigned_callable_spots')
            groups = partition.get('predicted_clone_ids')
            if (type(total) is not int or type(retained) is not int or not 0 <= retained <= total
                    or not isinstance(groups, list) or any(type(group) is not int or group < 0 for group in groups)
                    or (not groups and retained)):
                return None
            ids.add(case_id)
            eligible += total
            assigned += retained
            empty_worlds += int(not groups)
            if counts is not None:
                case_counts = _clone_partition_counts(partition, iou_minimum)
                if case_counts is None:
                    counts = None
                else:
                    counts.update(case_counts)
                    predicted += len(groups)
                    rows = partition['truth_clones']
                    if rows:
                        minimum = min(row['eligible_pure_spots'] for row in rows)
                        smallest = [row for row in rows if row['eligible_pure_spots'] == minimum]
                        smallest_truth += len(smallest)
                        smallest_matched += sum(row['one_to_one_match'] is not None for row in smallest)
                        for row, ious in zip(rows, partition['iou_matrix']):
                            best_overlap = max(ious, default=0.0)
                            best_overlap_sum += best_overlap
                            if row['eligible_pure_spots'] == minimum:
                                smallest_best_overlap_sum += best_overlap
            reference = case.get('normal_reference')
            if isinstance(reference, dict) and reference.get('status') == 'evaluated':
                selected = reference.get('selected_spots')
                if type(selected) is int and selected >= 0:
                    reference_sizes.append(selected)
        summary = cascade.get(mode) or {}
        if (counts is not None and sum(counts.values()) == summary.get('truth_clones')
                and counts['matched'] == summary.get('matched_clones')):
            membership[mode] = dict(counts)
            size_recovery[mode] = {
                'matched': counts['matched'], 'truth': sum(counts.values()), 'predicted': predicted,
                'smallest_matched': smallest_matched, 'smallest_truth': smallest_truth,
            }
            if smallest_truth:
                size_recovery[mode].update(
                    mean_best_iou_per_truth_clone=best_overlap_sum / sum(counts.values()),
                    mean_best_iou_per_smallest_truth_clone=smallest_best_overlap_sum / smallest_truth,
                )
        archived_empty = summary.get('empty_reference_cases')
        if (len(reference_sizes) == len(subset) and type(archived_empty) is int
                and archived_empty == reference_sizes.count(0)):
            empty_reference[mode] = archived_empty
        if not eligible:
            return None
        report[mode] = {
            'worlds': expected, 'worlds_without_predicted_clones': empty_worlds,
            'eligible_pure_tumor_spots': eligible, 'assigned_callable_pure_tumor_spots': assigned,
            'assignment_fraction': assigned / eligible,
        }
    if len(ids) != len(worlds):
        return None
    details = {'spot_assignment_by_reference': report}
    if len(empty_reference) == 2:
        details['empty_reference_worlds_by_reference'] = empty_reference
    if len(membership) == 2:
        details['membership_failures_by_reference'] = membership
        details['clone_recovery_by_size'] = size_recovery
    return details


def _supplemental_margins(supplemental):
    from bioalgo.copykat_cohort import supplemental_relative_policy, supplemental_relative_check_names
    from bioalgo.supplemental_copykat import PATIENTS

    deltas = supplemental.get('mean_deltas') or {}
    policy = supplemental.get('policy') or {}
    if policy == supplemental_relative_policy():
        rows = supplemental.get('patient_metrics') or []
        checks = supplemental.get('checks') or {}
        integrity = supplemental_relative_check_names() - {'mean_PCC_relative_gain', 'mean_Macro_AUC_relative_gain'}
        if (len(rows) != len(set(PATIENTS.values()))
                or {row.get('patient_id') for row in rows} != set(PATIENTS.values())
                or not all(checks.get(name) is True for name in integrity)):
            return {}
        return _relative_margins(supplemental, rows, 'mean_')

    values = {}
    for metric in ('PCC', 'Macro_AUC'):
        value, floor = deltas.get(metric), policy.get('mean_delta_' + metric + '_min')
        if _finite(value) and _finite(floor):
            values[metric] = {'paired_delta': value, 'floor': floor, 'margin': value - floor}
    return values


def _wgd_ambiguity_brief(wgd, gate):
    from bioalgo.wgd_task import POLICY

    if wgd.get('policy') != POLICY or wgd != gate.get('wgd'):
        return None
    metrics = wgd.get('metrics') or {}
    consistent = metrics.get('ambiguous_pair_consistency')
    fraction = metrics.get('ambiguous_uncertain_fraction')
    if type(consistent) is not bool or not _finite(fraction) or not 0 <= fraction <= 1:
        return None
    minimum = POLICY['ambiguity_uncertain_fraction_min']
    passed = consistent and fraction >= minimum
    if ((wgd.get('checks') or {}).get('ambiguity') is not passed
            or (gate.get('checks') or {}).get('wgd_ambiguity') is not passed):
        return None
    return {
        'paired_outputs_consistent': consistent,
        'uncertain_fraction': fraction,
        'minimum_uncertain_fraction': minimum,
        'uncertain_fraction_margin': fraction - minimum,
        'probability_band': POLICY['ambiguity_probability_band'],
        'passed': passed,
    }


def _wgd_profile_summary(stepwise, candidate_sha, worlds_planned):
    cases = [c for c in stepwise.get('cases', []) if c.get('domain') == 'wgd']
    if type(worlds_planned) is not int or not cases or len(cases) != worlds_planned:
        return {}
    if len({c.get('case_id') for c in cases}) != worlds_planned:
        return {}
    views = ('cna_within_section', 'cna_within_distance_bands', 'cna_across_sections', 'spatial_within_section')
    result = {}
    for mode in ('supplied','inferred'):
        rows = [c for c in cases if c.get('reference_mode') == mode]
        if len(rows)*2 != worlds_planned:
            return {}
        records = []
        for c in rows:
            row = c.get('wgd_profile_separation')
            if (c.get('identity') or {}).get('candidate_sha256') != candidate_sha or not isinstance(row,dict):
                continue
            if row.get('status') == 'evaluated':
                records.append(row)
        if not records:
            return {}
        summary = {'planned_worlds':len(rows), 'evaluated_worlds':len(records)}
        for name in views:
            valid = []
            for r in records:
                data = r.get(name)
                if not isinstance(data,dict):
                    return {}
                n,auc = data.get('defined_strata'),data.get('auc')
                if type(n) is not int or n < 0 or (n == 0 and auc is not None):
                    return {}
                if n:
                    if not _finite(auc) or not 0 <= auc <= 1:
                        return {}
                    valid.append(auc)
            summary[name] = {'defined_worlds':len(valid),'mean_auc':sum(valid)/len(valid) if valid else None}
        result[mode] = summary
    return result


def _paired_cna_focus(stepwise, expected):
    if (stepwise.get('identity') != expected or stepwise.get('source') != 'evaluator_computed'
            or stepwise.get('phase') != 'development' or stepwise.get('used_for_acceptance') is not False):
        return []
    summary = stepwise.get('paired_cna_signal_components')
    if not isinstance(summary, list):
        return []
    focus = []
    try:
        for entry in summary:
            if entry['scenario'] != 'cna' or entry['family'] not in ('empirical_nb', 'empirical_resample'):
                continue
            planned, matched = entry['planned_pairs'], entry['matched_pairs']
            if type(matched) is not int or type(planned) is not int or not 0 < matched <= planned:
                continue
            record = {'family':entry['family'], 'planned_pairs':planned, 'matched_pairs':matched}
            for component in ('gene_mean', 'within_gene'):
                record[component] = {}
                for metric in ('pcc', 'slope_prediction_on_truth'):
                    data = entry['equal_world_means'][component][metric]
                    n = data['defined_pairs']
                    if type(n) is not int or not 0 <= n <= matched:
                        return []
                    values = [data[mode] for mode in ('supplied','inferred')]
                    if n == 0:
                        if any(v is not None for v in values):
                            return []
                    elif not all(_finite(v) and (metric != 'pcc' or abs(v) <= 1) for v in values):
                        return []
                    record[component][metric] = dict(zip(('defined_pairs','supplied','inferred'), [n, *values]))
            focus.append(record)
    except (TypeError, KeyError):
        return []
    return focus if len({r['family'] for r in focus}) == len(focus) else []


def _wgd_mechanism_activity(wgd, candidate_sha):
    observations = wgd.get('mechanism_observations')
    if (not isinstance(observations, dict) or observations.get('status') != 'observed'
            or observations.get('candidate_sha256') != candidate_sha):
        return {}
    observed_modes = observations.get('by_reference')
    evaluated_modes = wgd.get('by_reference')
    if not isinstance(observed_modes, dict) or not isinstance(evaluated_modes, dict):
        return {}

    result = {}
    fields_by_stage = {'branch_coverage': ('eligible', 'selected'),
                       'intervention': ('eligible', 'selected', 'changed')}
    for mode in ('supplied', 'inferred'):
        source = observed_modes.get(mode)
        evaluated = evaluated_modes.get(mode)
        if not isinstance(source, dict) or not isinstance(evaluated, dict):
            continue
        worlds = source.get('worlds_planned')
        records = source.get('records')
        if (type(worlds) is not int or worlds <= 0 or worlds != evaluated.get('worlds_planned')
                or source.get('completed_applications') != worlds
                or source.get('rejected_records') != 0 or not isinstance(records, list)):
            continue
        counts_by_id = {}
        seen = set()
        for record in records:
            if not isinstance(record, dict):
                continue
            stage, mechanism = record.get('stage'), record.get('mechanism_id')
            if not isinstance(stage, str) or stage not in fields_by_stage or type(mechanism) is not int or mechanism < 0:
                continue
            key = (stage, mechanism)
            if key in seen:
                counts_by_id.pop(key, None)
                continue
            seen.add(key)
            if record.get('worlds_with_record') != worlds or not isinstance(record.get('counts'), dict):
                continue
            fields = fields_by_stage[stage]
            counts = {}
            for name in fields:
                field = record['counts'].get(name)
                count = field.get('nonzero_worlds') if isinstance(field, dict) else None
                if type(count) is int and 0 <= count <= worlds:
                    counts[name] = count
            if len(counts) == len(fields):
                counts_by_id[key] = counts
        if counts_by_id:
            result[mode] = {'worlds': worlds, 'records': [
                {'stage': stage, 'mechanism_id': mechanism, **counts_by_id[(stage, mechanism)]}
                for stage, mechanism in sorted(counts_by_id)]}
    return result


def measured_development_diagnostics(archive, comparison, feedback):
    """Expose measured gate bottlenecks without changing the search criterion."""
    measured = development_brief(archive, comparison, feedback)
    if measured is None:
        return None
    candidate_id, candidate_sha = measured['latest_development_candidate'], measured['code_sha256']
    principal = archive[candidate_id]
    checks = feedback['gates'].get('checks') or {}
    archived = principal['summary']
    development_seeds = archived['per_seed']
    if not checks or archived.get('gate_checks') != checks:
        return None

    report = {'candidate_id': candidate_id, 'code_sha256': candidate_sha, 'scope': 'development'}
    capability = (feedback.get('real_public_selection') or {}).get('reference_capability') or {}
    try:
        worlds = capability['worlds']
        total = capability['summary']
        ref_checks = {name: capability['checks'][name] for name in ('coverage', 'positive_accuracy', 'negative_controls')}
        if (total['reference_mode'] == 'inferred' and total['planned'] == total['measured'] == len(worlds) > 0
                and all(t['execution'] == 'completed' and t['binding']['status'] == 'verified'
                        and t['binding']['candidate_sha256'] == candidate_sha for t in worlds)
                and all(type(value) is bool and checks.get('real_reference_free_' + name) is value
                        for name, value in ref_checks.items())):
            controls = {}
            for family in sorted({world['family'] for world in worlds}):
                values = [w['negative_controls']['negative_altered_fraction']['value']
                          for w in worlds if w['family'] == family and w['scenario'] == 'no_cna']
                if values and all(_finite(value) and 0 <= value <= 1 for value in values):
                    controls[family] = {'cases': len(values), 'mean_altered_fraction': sum(values) / len(values),
                                        'maximum_altered_fraction': max(values)}
            report['reference_free'] = {'cases': len(worlds), 'checks': ref_checks, 'no_cna_by_count_family': controls}
            assignment = total.get('development_reference_assignment')
            if isinstance(assignment, dict):
                fields = ('cases', 'empty_cases', 'cases_with_tumor_labeled',
                          'selected', 'tumor_labeled', 'pure_tumor_labeled')
                from bioalgo.copykat_protocol import FAMILIES, SCENARIOS

                grid_size = len(FAMILIES) * len(SCENARIOS)
                cases = assignment.get('cases')
                if (type(cases) is int and 0 < cases <= len(worlds) and cases % grid_size == 0
                        and all(type(assignment.get(key)) is int and assignment[key] >= 0 for key in fields)
                        and assignment['empty_cases'] + assignment['cases_with_tumor_labeled'] <= cases
                        and cases - assignment['empty_cases'] <= assignment['selected']
                        and assignment['cases_with_tumor_labeled'] <= assignment['tumor_labeled']
                        and assignment['pure_tumor_labeled'] <= assignment['tumor_labeled'] <= assignment['selected']
                        and (assignment['empty_cases'] == cases) == (assignment['selected'] == 0)
                        and (assignment['cases_with_tumor_labeled'] == 0) == (assignment['tumor_labeled'] == 0)):
                    report['reference_free']['development_reference_assignment'] = {
                        key: assignment[key] for key in fields}
            scenario_margins = _reference_free_scenario_margins(worlds, development_seeds, ref_checks)
            if scenario_margins is not None:
                report['reference_free'].update(scenario_margins)
    except (TypeError, KeyError, AttributeError, ValueError):
        pass

    supplemental = feedback.get('supplemental_copykat')
    if supplemental and supplemental == archived.get('supplemental_copykat'):
        values = _supplemental_margins(supplemental)
        if values:
            report['supplemental_copykat'] = values

    stepwise = feedback.get('stepwise_diagnostics') or {}
    wgd = feedback.get('wgd') or {}
    expected = {'candidate_id': candidate_id, 'candidate_sha256': candidate_sha}
    focus = _paired_cna_focus(stepwise, expected)
    if focus:
        report['paired_cna_signal_components'] = focus
    if (stepwise.get('identity') == expected and stepwise.get('source') == 'evaluator_computed'
            and stepwise.get('phase') == 'development' and stepwise.get('status') == 'complete'
            and stepwise.get('used_for_acceptance') is False and wgd.get('target_unit') == 'clone'):
        mode_counts = {}
        for mode in ('supplied', 'inferred'):
            row = (stepwise.get('wgd_cascade_by_reference') or {}).get(mode) or {}
            names = ('truth_clones', 'matched_clones', 'matched_abstained', 'finite_probabilities')
            if not all(type(row.get(x)) is int and row[x] >= 0 for x in names):
                continue
            count, matched, abstained, finite = (row[x] for x in names)
            if matched <= count and finite + abstained == matched:
                mode_counts[mode] = {x: row[x] for x in names}
        if len(mode_counts) == 2:
            counts = wgd.get('metrics') or {}
            if (sum(v['truth_clones'] for v in mode_counts.values()) == counts.get('clones_planned')
                    and sum(v['finite_probabilities'] for v in mode_counts.values()) == counts.get('clones_scored')):
                value = counts.get('auroc')
                report['wgd'] = {'by_reference': mode_counts, 'auroc': value if _finite(value) else None}
                activity = _wgd_mechanism_activity(wgd, candidate_sha)
                if activity:
                    report['wgd']['candidate_reported_mechanism_activity'] = activity
                policy = wgd.get('policy') or {}
                partition = _wgd_spot_assignment(stepwise, candidate_sha, counts.get('worlds_planned'),
                                                 policy.get('clone_match_iou_min'))
                similarity = _wgd_profile_summary(stepwise, candidate_sha, counts.get('worlds_planned'))
                if similarity:
                    report['wgd']['development_clone_pair_ranking'] = similarity
                if partition is not None:
                    report['wgd'].update(partition)
    return report if len(report) > 3 else None


HE_GRAPH_DEPENDENCY_GUIDANCE = '\nWhen testing H&E, check that the fusion can change the update on the inputs that reach it. In a prior development candidate, all 10 sections yielded valid patches, but an RNA-only edge filter left 43 eligible edges and only one row above the degree cap. H&E only reranked those edges and produced identical final CNA. An encoder such as ResNet supplies descriptors. For this graph design, test image-conditioned update weights or a controlled change in neighbor eligibility. Use an available frozen encoder or a multiscale patch descriptor. Compare matched RNA-only and shuffled-image controls, and report valid patch coverage, changed edges or weights, and changed CNA rows together with patient-level metrics.\n'


V70_WGD_PARTITION_GUIDANCE = '\nIn v70 WGD development, 511 of 561 predicted groups already had finite scores, but zero of 144 truth clones matched. Across 24 worlds per reference mode, assignment was 1281/2288 supplied and 1219/2288 inferred. Each true clone had median best single-group IoU .154 and .143, respectively. Even a post-inference truth-assisted union of existing groups reached IoU .50 for only 13/72 supplied and 8/72 inferred clones. Those unions are evaluator diagnostics; keep membership labels and score truth out of candidate input, splitting and calibration. Prioritize assignment coverage and clean, reproducible clone partitions before history-score tuning. Test whether proposed splits replicate on held-out genomic evidence while accounting for depth and assay support; check negative and ambiguity controls as well as positive clone recovery on the frozen development grids.\n'


V63_PARTITION_AND_NEGATIVE_GUIDANCE = "\nPrior v63 development evidence showed distinct failure stages. The first de novo candidate passed both primary real-cohort CopyKAT relative comparisons, while both supplemental metrics and simulated negative controls failed. In that candidate's supplied negative controls, the share of eligible entries above the existing altered threshold was about 60% in raw log ratios, 35% after genomic processing, and 30% after spatial processing. The remaining RMSE exceeds the limit even after removing the best constant offset per case. Consider what stabilizes the expression-ratio estimator on negative and low-depth paired cases, and check positive signal and the two real cohorts separately. Its WGD panel had eligible pure tumor observations in both reference modes but no retained clones. On exact saved profiles, first-pass group size never exceeded one. Its top-four discrepancy distance within the same true clone had median about 0.91 against a proposed assignment radius of 0.27, with weak within-versus-between pair ranking. Use observation-only diagnostics to check screening, pair-distance scales, assignment and group retention before interpreting history probabilities. Evaluator-only pair labels are diagnostic evidence and must stay out of candidate inputs and threshold selection.\n"


V63_REFERENCE_PARTITION_IMAGE_GUIDANCE = '\nRecent v63 development readbacks prioritize three concrete failure points. First, the parent round-three reference-withheld selector reported zero normals on all 60 official cases. Exact source replay found the same raw median absolute log2 residual guard below 0.28 was the only failed condition on all 60. The observed positive and negative case ranges overlap. The CNA fallback remained callable, but all 42 positive PCC checks failed. Derive count- and assay-aware reference evidence from observation-only null or replicate variation, trace acceptance and contamination separately, and preserve the already passing reference-free negative controls. Keep the supplied-reference branch and its measurable positives as paired controls.\nSecond, the revised de novo partition emitted groups in all 48 matched WGD development observations. Its first proposed split passed corroboration in 0 of 24 supplied and 7 of 24 inferred worlds, and no groups reached evaluator IoU 0.50 for a truth clone in either mode. Before adding history complexity, examine observed clone-feature signal and repeated membership on held-out blocks or spots. Separate support, the provisional split, corroboration against sibling and parent, final membership overlap, and finite historical scores. Set all candidate calibration with observation-only data. Reserve simulator membership for fixed evaluation.\nThird, only 3 of 9 supplemental regions supplied usable aligned H&E to the first de novo candidate. The exact image-withheld comparison in those three changed many CNA values with about 0.00002 patient-equal gain in PCC and Macro AUC. For a new image mechanism, consider a locally available frozen patch encoder such as ResNet and multiscale tiles, with an effect path through update weights or neighbor eligibility. Use matched RNA-only and shuffled-image controls on eligible sections. Measure real image coverage, changed predictions and patient-level benefit, and retain a runnable RNA-only path for all other regions. Treat the supplemental deficit and the primary cohort separately.\n'


# Pretrained image support is scoped to the exact verified, content-addressed candidate image.
RESNET_CANDIDATE_IMAGE = 'sha256:6c96cb1c2cde6819d5e8e0e9a891765eea9cec7ad9071ca345becb2f1d8243b9'
BASE_DEPENDENCIES = "Only numpy, scipy, scikit-learn and Python standard library are installed."
RESNET_DEPENDENCIES = (
    "NumPy, SciPy, scikit-learn and the Python standard library are available. "
    "This exact candidate image also bundles an optional offline CPU ResNet encoder."
)
BASE_ENCODER_GUIDANCE = (
    "The current candidate image has NumPy, SciPy and scikit-learn; "
    "it does not have PyTorch, torchvision or ONNX Runtime."
)
RESNET_ENCODER_GUIDANCE = (
    "The pinned image supplies ONNX Runtime 1.24.4 under /opt/bioalgo-vision/site "
    "and the frozen ImageNet ResNet-18 encoder at /opt/bioalgo-vision/resnet18-v1-7-pooled.onnx. "
    "On valid image input, add that site path before importing onnxruntime; use CPUExecutionProvider "
    "with two intra-op and one inter-op threads. The data input is float32 RGB NCHW. "
    "Divide pixels by 255 and normalize channels using means [0.485, 0.456, 0.406] and "
    "standard deviations [0.229, 0.224, 0.225]. The exported final global-average-pooled output "
    "has 512 features per crop. In a sandbox engineering probe, 16-patch batches and two registered "
    "window sizes resized to 96 pixels processed 666 spots of one real section. "
    "This establishes execution and resource feasibility. Test benefit separately. "
    "Use the embedding to inform a bounded RNA-supported graph or update rule, compare it against "
    "the same RNA-only estimator, a simple stain/texture baseline and spatially shuffled images, "
    "and quantify patient-equal performance and actual graph or prediction changes. "
    "In the v69 development comparison, the stain/texture path changed patient-equal Macro AUC "
    "by -0.00021 on the parent route and +0.00162 on the de novo route when aligned H&E was "
    "enabled, compared with matched image-withheld inputs. When proposing an image change, "
    "prioritize a paired encoder-versus-stain/texture comparison with the same RNA estimator, "
    "image coordinates and realized update opportunity. Explain how the image branch changes "
    "the final RNA-supported update and check whether that survives shuffled patches. "
    "A signed v70 ResNet development candidate changed CNA predictions on an audited section. "
    "Across all ten frozen primary sections its patient-equal Macro AUC was 0.569912 aligned, "
    "0.569977 RNA-only, 0.569977 stain-only and 0.569906 shuffled. Two of four patients improved "
    "against RNA-only. Before expanding an encoder, verify how alignment changes the actual update "
    "and whether the resulting paired gains are consistent across patients. "
    "For an image-only change, bound its possible supplemental gain on the proposed RNA parent. "
    "Give regions with usable H&E a score of 1, retain measured scores for every other region, "
    "average regions within patient and then patients equally, and compare with the current "
    "CopyKAT-relative target. In v72, the three H&E-available regions carried 30% of the weight. "
    "Even perfect scores there bounded supplemental Macro AUC at 0.9032 for the retained seed "
    "and 0.8469 for the retained de novo round-001, below the 0.9695 target. "
    "Recompute for a different RNA parent. Where this bound falls short, address the RNA path "
    "on the image-unavailable regions and test the incremental H&E effect on aligned images. "
    "Use the current frozen panels for acceptance. "
    "If image data are absent or invalid, use the RNA path directly without loading the encoder."
)


SOURCE_FREE_ENCODER_GUIDANCE = (
    "The pinned image supplies ONNX Runtime 1.24.4 under /opt/bioalgo-vision/site and a frozen "
    "ResNet-18 at /opt/bioalgo-vision/resnet18-v1-7-pooled.onnx. Use float32 RGB NCHW inputs, "
    "standard ImageNet channel normalization, bounded CPU batches and a no-image RNA path. "
    "Evaluate image contributions against matched RNA-only, stain and shuffled-image controls."
)


def image_capability_contract(contract, candidate_image, *, source_free=False):
    if candidate_image != RESNET_CANDIDATE_IMAGE or BASE_ENCODER_GUIDANCE not in contract:
        return contract
    if contract.count(BASE_ENCODER_GUIDANCE) != 1 or contract.count(BASE_DEPENDENCIES) != 1:
        raise ValueError("Unexpected candidate vision contract structure")
    return contract.replace(BASE_DEPENDENCIES, RESNET_DEPENDENCIES, 1).replace(
        BASE_ENCODER_GUIDANCE, SOURCE_FREE_ENCODER_GUIDANCE if source_free else RESNET_ENCODER_GUIDANCE, 1)


@contextmanager
def install(campaign, *, candidate_image=None, source_free=False):
    """Wrap planning and authoritative contract callbacks in one lane process and restore them."""
    from bioalgo import campaign_evidence
    from bioalgo.engineering_limits import unrestricted, validate
    from bioalgo.feedback_preview import PREVIEW_LIMIT
    from bioalgo.workers import ROLE_PROMPTS
    original_archive = campaign.archive_context
    original_prompt = campaign.manager_request_prompt
    original_contract = campaign.campaign_candidate_contract
    original_run_campaign = campaign.run_campaign
    original_decision_summary = campaign.decision_summary
    archive = {}

    @wraps(original_run_campaign)
    def run_campaign(root, config, run_id):
        engineering = validate(config.get('engineering_limits'))
        if engineering is None:
            return original_run_campaign(root, config, run_id)
        from bioalgo.candidate_submission import wgd_archive_preflight
        wgd = config.get('wgd_task')
        joint_archive = isinstance(wgd, dict) and wgd.get('version') == 'joint-cna-wgd-subclone-v2'
        previous_limit = campaign_evidence._MAX_DIAGNOSTICS
        campaign_evidence._MAX_DIAGNOSTICS = DIAGNOSTIC_RECORD_LIMIT
        try:
            with wgd_archive_preflight(joint_archive):
                return original_run_campaign(root, config, run_id)
        finally:
            campaign_evidence._MAX_DIAGNOSTICS = previous_limit

    @wraps(original_decision_summary)
    def decision_summary(feedback):
        existing = original_decision_summary(feedback)
        if not unrestricted():
            return existing
        supplemental = feedback.get('supplemental_real_development')
        assessment = feedback.get('supplemental_copykat')
        if not isinstance(supplemental, dict) or not isinstance(assessment, dict):
            return existing
        policy = assessment.get('policy')
        checks = assessment.get('checks')
        regions = supplemental.get('regions')
        if (not isinstance(policy, dict) or policy.get('version') != 'copykat-relative-10-v1'
                or not isinstance(checks, dict) or not isinstance(regions, list)
                or type(assessment.get('passed')) is not bool):
            return existing
        if (supplemental.get('status') != 'completed' or not regions
                or len(regions) != supplemental.get('planned_regions')
                or not all(isinstance(row, dict) and row.get('status') == 'completed'
                           and row.get('scoring_status') == 'completed' for row in regions)
                or checks.get('complete_regions') is not True or checks.get('region_execution') is not True
                or feedback.get('supplemental_complete') is not assessment['passed']):
            return existing
        summary = json.loads(existing)
        summary['supplemental_execution_complete'] = True
        summary['supplemental_acceptance_passed'] = assessment['passed']
        wire = json.dumps(summary, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        return wire if len(wire.encode('utf-8')) <= PREVIEW_LIMIT else existing

    @wraps(original_archive)
    def archive_context(records, incumbent):
        view = original_archive(records, incumbent)
        archive.clear()
        archive.update((row['id'],row) for row in view)
        return view

    @wraps(original_prompt)
    def manager_request_prompt(incumbent, comparison, feedback, *, require_exploration=False, contract=None):
        prompt = original_prompt(incumbent, comparison, feedback, require_exploration=require_exploration,
                                 contract=contract)
        rules = campaign.MANAGER_PROMPT
        prefix = '' if contract is None else 'Authoritative task contract:\n' + contract + '\n'
        if ROLE_PROMPTS.get('experiment_manager') == rules and prompt.startswith(prefix + rules + '\nIncumbent: '):
            prompt = prefix + prompt[len(prefix + rules):].lstrip('\n')
        prompt += ('\nPropose one falsifiable main mechanism for the chosen parent. Name an expected '
                   'development change and a previously working check to protect. Separate any required '
                   'interface migration from the scientific change in your reasoning. Use existing submission fields.')
        if unrestricted():
            prompt += ('\nFor the subclone experiment, name the provisional parent group, the RNA '
                       'interval proposal, an alternative partition and the independent observation '
                       'used to decide between them. Plan both matched/truth and matched/predicted '
                       'readouts. Reserve official scientific selection for the complete gate panel.')
        brief = development_brief(archive, comparison, feedback)
        if brief is not None:
            prompt += ('\nLatest four-patient development measurement only. Null parent deltas mean unavailable. '
                       'Negative margins miss the recorded requirement; negative changes against a paired parent flag regressions. '
                       'Use this for orientation and read the chosen parent facts for exact citations. '
                       'These two continuous margins leave every existing check in force.\n'
                       + json.dumps(brief, separators=(',', ':'), allow_nan=False))
        else:
            prompt += '\nLatest four-patient development comparison unavailable. Use the archive-bound evidence for your chosen parent.'
        if unrestricted():
            diagnostic = measured_development_diagnostics(archive, comparison, feedback)
            if diagnostic is not None:
                prompt += (
                    '\nVerified diagnostics for the latest measured development candidate. '
                    'Use the unchanged gates and the cited development evidence for exact claims. '
                    'Identify the primary bottleneck and one check to protect. '
                    'Read the failing reference-free scenarios separately; passing the no-CNA control does not '
                    'establish robustness to transcriptional confounding. '
                    'Compare WGD spot assignment, clone matching and finite-score coverage by reference condition. '
                    'When the membership breakdown is available, distinguish insufficient assignment, members split '
                    'across groups, and adequate recall with insufficient membership overlap before tuning WGD scores. '
                    'Post-inference reference assignment counts cover designated development cases. Distinguish empty selection from selecting '
                    'spots with simulator tumor labels. Compare supplied and inferred behavior and test the global '
                    'fallback separately. Design reference selection and fallback from observation-only variation. '
                    'Keep evaluator-only labels out of candidate inputs and calibration. '
                    'Interpret AUROC with the number of finite scores. '
                    'Keep primary and supplemental cohort outcomes distinct. '
                    'Values describe development; unmeasured or unavailable fields remain unknown.\n'
                    + json.dumps(diagnostic, separators=(',', ':'), allow_nan=False)
                )
                supplemental_pcc = diagnostic.get('supplemental_copykat', {}).get('PCC', {})
                if supplemental_pcc.get('margin', 0) < 0:
                    prompt += ('\nWhen supplemental bulk concordance is below its recorded PCC requirement, '
                               'distinguish chromosome-average orientation from within-chromosome CNA contrast. '
                               'Use the same scoring domain and report centered correlation within chromosomes '
                               'and effective signal variance alongside the frozen overall metrics. '
                               'Choose segment evidence or shrinkage from observations and cross-fitted counts. '
                               'Use bulk values only in post-inference development diagnostics, and check that '
                               'the change preserves informative broad events and negative controls.\n')
                if (diagnostic.get('wgd') or {}).get('clone_recovery_by_size'):
                    prompt += (
                        '\nCompare the final reported groups with the retained parent within each reference arm. '
                        'The mean best IoU averages the highest overlap per truth clone, counting an empty '
                        'prediction as zero. The smallest-clone mean includes ties within each world. '
                        'Several truth clones can share a best predicted group. Interpret these descriptive '
                        'values alongside one-to-one matches, assignment coverage and fragmentation. If '
                        'held-out count prediction improves but final overlap or small-clone recovery falls, '
                        'locate the loss from soft responsibilities to final groups, or test a distinct '
                        'source of clone separation. Use truth only for post-inference development feedback.\n'
                    )
                if 'paired_cna_signal_components' in diagnostic:
                    prompt += ('\nPaired CNA simulations on a common gene and spot domain. Across-spot gene means '
                               'describe shared CNA amplitude. Within-gene deviations describe spot contrasts. '
                               'Compare supplied and inferred reference arms using the defined-pair counts; '
                               'test whether a proposed reference or H&E update preserves the component already '
                               'working. Full results by scenario are available in the development diagnostics.\n')
                if (diagnostic.get('wgd') or {}).get('development_clone_pair_ranking'):
                    prompt += ('\nDevelopment clone-pair AUC ranks same versus different pure-tumor membership before hard '
                               'assignment. Compare each reported CNA profile within and across sections, and within '
                               'physical-distance quartiles. Use the within-section spatial-only control to check '
                               'how much local structure could explain apparent recovery. This is distinct from WGD '
                               'history AUROC. Do not tune cutoffs to the spatial layout of simulated tumors.\n')
                if (diagnostic.get('wgd') or {}).get('candidate_reported_mechanism_activity'):
                    prompt += ('\nMechanism activity shows development worlds with nonzero candidate-reported counters. '
                               'Read the selected candidate source to map each ID and stage to the relevant branch, '
                               'comparison, adoption, or output change. A zero is an explicit observation '
                               'for a fully recorded counter. Missing records leave activity unknown. '
                               'Use paired scores to assess scientific effects.\n')
                if 'wgd' in diagnostic:
                    ambiguity = _wgd_ambiguity_brief(feedback['wgd'], feedback['gates'])
                    if ambiguity is not None:
                        prompt += (
                            '\nFrozen WGD ambiguity controls for this candidate. Paired output consistency '
                            'and the fraction with adequate uncertainty are distinct. A finite scorer can '
                            'restore reachability while failing uncertainty. Check which observed signals '
                            'distinguish histories under matched model assumptions.\n'
                            + json.dumps(ambiguity, separators=(',', ':'), allow_nan=False)
                        )
        return prompt

    @wraps(original_contract)
    def campaign_candidate_contract(*args, **kwargs):
        if source_free:
            # This lane receives literature and its own within-run measurements.
            # Archived incident summaries and past image ablations include candidate results.
            contract = original_contract(*args, **kwargs)
            return image_capability_contract(contract, candidate_image, source_free=True) if unrestricted() else contract
        brief = RUNTIME_FEASIBILITY_BRIEF
        if unrestricted():
            brief += (
                ZERO_DEPTH_DIAGNOSTIC_GUIDANCE
                + SUBCLONE_IMPLEMENTATION_GUIDANCE
                + HE_GRAPH_DEPENDENCY_GUIDANCE
                + V63_PARTITION_AND_NEGATIVE_GUIDANCE
                + V63_REFERENCE_PARTITION_IMAGE_GUIDANCE
                + SPATIAL_NEIGHBOR_REPAIR_BRIEF
                + V65_DEVELOPMENT_FAILURE_BRIEF
                + V70_WGD_PARTITION_GUIDANCE
                + V76_INDEPENDENT_DEVELOPMENT_GUIDANCE
                + f'\nThe collector retains up to {campaign_evidence._MAX_DIAGNOSTICS} distinct valid '
                  'diagnostic records per execution. Count each stage and mechanism identity once; use '
                  'aggregates rather than repeating identities or emitting individual observations.\n'
            )
        else:
            brief = brief.removesuffix(NUMPY_COMPATIBILITY_BRIEF).removesuffix(V62_REFERENCE_SCREEN_BRIEF)
        base = original_contract(*args, **kwargs)
        if unrestricted():
            base = image_capability_contract(base, candidate_image)
        return base + brief

    campaign.campaign_candidate_contract = campaign_candidate_contract
    campaign.archive_context = archive_context
    campaign.manager_request_prompt = manager_request_prompt
    campaign.run_campaign = run_campaign
    campaign.decision_summary = decision_summary
    try:
        yield
    finally:
        campaign.campaign_candidate_contract = original_contract
        campaign.archive_context = original_archive
        campaign.manager_request_prompt = original_prompt
        campaign.run_campaign = original_run_campaign
        campaign.decision_summary = original_decision_summary
