# Frozen terminal diagnosis, 2026-09-27

This document was written once after autonomous-copykat-bounded-20260927-a1 terminated not_qualified at the five-round bound. It contains terminal measurements and static source findings, not runtime operator instructions or a manually designed next algorithm. Candidate code, data, CopyKAT outputs and scientific gates are unchanged. The model remains responsible for choosing the next mechanism.

## Provenance and measurement boundaries

Run prefix: runs/autonomous-copykat-bounded-20260927-a1/.
Authoritative records are archive/seed.json and archive/round-001.json, round-003.json, round-005.json; seed/feedback.json and the corresponding round-N-feedback.json and round-N-comparison.json. Source and evidence binding SHA256 values were checked, and case values were cross-checked between feedback and comparisons.

The actual ancestry is seed -> round-001 -> round-003 -> round-005. Code SHA256:

- seed: 3ae1d61cbfc6539ef06e2df9a3fbe55bbe62ad000eacb9f4cd568a819c97b4ac
- round-001: cc207d68325c79a15afb107f2c8699c8ee17cc941747d9d7a5131bda9860f3a6
- round-003: 8f187e74132a6315fdb7c43801f08c74516ff8eebabadba7382f164a82158e55
- round-005: 236fefcbb20c53463112affe016d39536df02fc14f1cd2e552d18628720bf9d9

All four candidates have engineering correctness=passed but are scientifically unqualified. Each was measured on 60 existing development worlds: seeds 206003, 306007, 306108 x two families x ten scenarios. These consumed seeds are development/regression evidence, not fresh validation. There was no qualification stage and 406007 remains unconsumed by this run. Rounds 2 and 4 did not reach candidate scientific evaluation; rejected plans are not measured failed algorithms. P6 is repeatedly used public bulk-DNA selection, not independent patient or spot-level DNA validation.

## What improved, and what did not

There are 42 positive case worlds with defined PCC/Macro_AUC, hence 84 paired metric cells; the other 18 worlds use negative-control metrics and have undefined PCC/AUC.

Round 1 added a within-dataset noise-quantile ramp to the existing unconditional arm-median shrinkage, increasing its noise coefficient and easing its maximum-pull cap. It also row-chunked the arm loop. Against seed, 76/84 metric cells improved and 8 declined. Round 3 changed two constants relative to round 1: DEPTH_STEEP_GAMMA 0.5 to 1.0 and DEPTH_STEEP_CAP_MAX 0.75 to 0.85, plus explanatory text. It improved 72/84 cells and degraded 12. These are broad partial gains, not strict dominance or qualification.

The main low_depth target was not repaired. Mean NB low_depth PCC across the three seeds was 0.217445 -> 0.218128 -> 0.218018 for seed/r1/r3; resample was 0.208826 -> 0.210002 -> 0.210132. These changes do not meet the proposed +0.05 effect. On seed 306108 specifically:

| Family | CopyKAT PCC | seed | r1 | r3=r5 |
| --- | --- | --- | --- | --- |
| empirical_nb | 0.472100 | 0.171036 | 0.166456 | 0.164374 |
| empirical_resample | 0.426182 | 0.174488 | 0.170367 | 0.168445 |

Both steepening experiments worsened both of those target PCC values. The loss is not confined to low_depth: r3/r5 has lower PCC than CopyKAT in all seven positive scenarios of both 306108 families. Excluding low_depth, mean PCC deficits remain -0.093807/-0.092701 (NB/resample).

An originally passing gate was lost: 206003 NB mean Macro_AUC advantage over CopyKAT was +0.005216 in seed, +0.003164 in r1, +0.002669 in r3/r5; the frozen requirement is +0.005. The 206003 NB reference_contamination Macro_AUC decreased by 0.073260 then 0.014287 in the two parent-child comparisons. The 306007 NB reference_contamination PCC decreased by 0.050344 then 0.010367. Counting improved cells alone conceals these regressions.

Final r3/r5 candidate-minus-CopyKAT means (PCC, Macro_AUC):

| Seed | empirical_nb | empirical_resample |
| --- | --- | --- |
| 206003 | +0.056729, +0.002669 | +0.077061, +0.028855 |
| 306007 | -0.063391, +0.004600 | -0.040130, +0.013207 |
| 306108 | -0.124367, -0.015874 | -0.116278, -0.007795 |

All 18 negative worlds passed in every candidate. Each of their RMSE and altered-fraction values decreased in r1 and again in r3; r5 equals r3. Worst negative RMSE/altered fraction were seed 0.157517/0.092609, r1 0.138633/0.063613, r3/r5 0.133862/0.058067, below the unchanged 0.2/0.1 limits. Every measured simulation had coverage 1.0 and completed; all retained semantic checks passed, including zero-reference abstention, single-reference inference, masked-count invariance, coordinate/gene permutations and RNA-identical WGD ambiguity. Those checks do not establish absolute-copy or WGD inference ability.

P6 PCC/Macro_AUC improved from seed 0.203841/0.740550 to r1 0.229018/0.764197 to r3/r5 0.236322/0.769849; fixed CopyKAT is 0.130675/0.702763. Gain_AUC/Loss_AUC also passed. P6 exits were 0, about 90-97 seconds. Candidate-writable GNU-time maxrss was near 6 GiB (6290152, 6292944, 6292012, 6293264 KiB). Some readings exceed 6*1024^2 KiB slightly; this alone proves neither OOM nor a strictly below-limit peak. Container enforcement and execution provenance are separate evidence.

## Static mechanism and diagnostic findings

1. R1/r3 intervention specificity was not achieved. Their ramp is based on each input's q50/q75 row-noise quantiles. All 60 worlds, including ordinary scenarios, report selected=200/400. Raw simulation diagnostic lines show 197-200 rows whose weight changed by >1e-3. This does not satisfy the plan's low_depth >50% and ordinary-world <10% expectations. R1 analyst changed >50% to >=50% and called coverage satisfied, omitting the ordinary-world requirement. Observed coverage is not evidence that only low-depth worlds were targeted.

2. The r3 diagnostic comparison weight wp still uses the original unsteepened seed schedule (r3 candidate.py:817-818), not the actual r1 parent's ramp/gamma/capmax. rows_weight_changed_gt_1e-3 and mean_dw are therefore not r3-minus-r1 diagnostic deltas. The structured field reference_depth stores ramp_mean_selected, a dimensionless ramp mean, not reference depth. R5 analyst used that field to explain reference downsampling; that interpretation has the wrong variable semantics.

3. A local unchanged weight does not establish unchanged final output. R1/r3 ramp=0 rows keep their local shrinkage weights, but the following _gene_covariate_adjust learns shared gmean/SVD directions from already changed reference rows (r3:915-940) and applies them to all rows. The design's final bit-identical claim is not established by this local property or by the existing permutation tests.

4. R5 added adaptive smoothing width based on the ratio of cleaned-reference and row medians of den_all+p. But den_all (r5:1380-1392) is the window sum of the shared gene profile mu under the observation mask, without that row's counts or library depth. For matching row masks/callable sets these denominators and medians coincide, giving ratio 1; the threshold 1.5 cannot fire. Mask differences can change the quantity but are not evidence of per-row sequencing depth. The proposal reviewer checked that both ratio sides used the same statistic, without tracing whether the statistic contained observed row depth.

5. R5 has 84/84 equal PCC/Macro_AUC cells, equal negative controls and all four equal P6 metrics relative to r3. All 60 simulation smoothing log lines explicitly show the scalar half=50 form, never the adaptive-half form; combined with the source branch, this supports use of the old width path in these runs. There is no dedicated structured zero-fired counter. Metric equality alone is not a bitwise output-array comparison. No raw patient arrays were inspected to make a stronger claim. This result is not a statistical test of an adequately activated adaptive-width mechanism.

## Numeric attribution and review limitations

R3's hypothesis quotes the correct r1 low_depth PCC 0.166456/0.170367, but its expected_observation labels seed's 0.171036/0.174488 as the same parent. R5 analyst quotes the r1 pair as r3/r5 current values; actual r3/r5 are 0.164374/0.168445. R1's revised proposal quotes seed resample low_depth mean 0.1793 vs 0.4491, but the measured means are 0.208826 vs 0.444666. Controller comparison tables and canonical identities were correct; these are model attribution errors.

Proposal review correctly blocked r1's initial claim that seed gated shrinkage behind a rarely entered branch: the selected seed applies shrinkage unconditionally. However, quantitative inconsistencies and coverage-specificity contradictions survived later review. The reviewer received only compact parent feedback, not all case measurements, and sometimes correctly marked case claims unverified. That limitation does not make an unavailable or misattributed value a measurement. R1 analyst also said no previously passing gates regressed, contradicted by 206003 NB Macro_AUC above.

PCC is invariant to a global positive affine transformation. Different PCC/AUC behavior is compatible with several heterogeneous errors; it does not prove a specific calibration or reference mechanism. The model's baseline/target explanation remains a hypothesis. A useful but unqualified candidate, a localized regression, and a condition that did not activate are different observations.

## Compact prior history retained by reference

Source: docs/COPYKAT_CAMPAIGN_LESSONS_20260926.md, preserved unchanged. These are prior frozen terminal observations, not new measurements in this run.

- Original long campaign round 28 failed consumed seed 306007; round 35 failed consumed 306108 despite passing original development/P6. Reverting to round 28 and removing an addition absent from that parent was not evidence of generalization. Round 35 coupled an offset to an already-crossed evaluator threshold; its causal contribution was not isolated.
- Bounded a3 r1 changed both own-weight floor and shrink target, regressed all 12 seed/family mean PCC/AUC comparisons and negative controls/P6. A3 r3's relative-depth branch entered only 9-37/400 low_depth rows; it did not adequately test the whole smoothing hypothesis. Its P6 exit137/signal9 had no retained OOMKilled proof and no P6 score. A3 r4 syntax failure and r5 review failure were not scientific tests of their proposed estimators.
- Old analyst prose confused parents with children and source-comment round labels with controller experiment identities. Those narrative claims are not measurements. This new run makes partial gains over its starting seed but does not erase earlier failures or turn consumed seeds into independent validation.

Detailed current audit: D:/BioAlgo/bioalgo_20260927_a1_scientific_audit.md. No next statistical formula, candidate implementation, changed acceptance gate or guaranteed superiority is supplied by this diagnosis.
