# Frozen diagnosis for the next bounded campaign

The operator stopped autonomous-copykat-20260926-a1 during round 36 qualification preparation. It did not produce a qualified delivery. Process exit 130 and absence of remaining campaign processes/containers were verified. Historical artifacts and model-generated code are unchanged. This is a new framework version, not a continuation claiming uninterrupted autonomy.

## Verified observations

Sources: round-028-feedback.json, round-035-feedback.json, round-035 developer candidate.py, round-036 experiment.json in the stopped campaign.

Round 28 passed original seed 206003 and public P6, but FAILED fresh seed 306007: candidate minus CopyKAT PCC was -0.094597 (empirical_nb) and -0.082345 (empirical_resample); Macro-AUC -0.004516 and -0.005325. Correct execution is not evidence of statistical qualification.

Round 35 passed original development and public P6 but FAILED seed 306108: PCC deltas -0.153942/-0.136717; Macro-AUC deltas -0.025910/-0.022698. Its P6 PCC was 0.199982 vs CopyKAT 0.130675, Macro-AUC 0.739504 vs 0.702763. P6 is repeatedly used public selection, not unseen patient validation. The late candidates are not uniformly worse; their generalization is the unresolved issue.

Round 35 code adds a gene-dependent capped offset only to calls already above the evaluator's 0.25 alteration threshold. That is an observed coupling of inference to an evaluation threshold. Its causal contribution to failure is NOT isolated by comparing different code on different seeds. The analyst's explanation that this offset alone caused the collapse is unproven. PCC is invariant to a global positive affine transformation; heterogeneous nonlinear calibration can change it. Distinguish these cases.

The fresh-seed round-35 low-depth PCC is 0.174950/0.179315 versus CopyKAT 0.472100/0.426182. Source inspection of round 28 shows sequential variance-adaptive smoothing, soft thresholding, leave-one-out null calibration and depth-dependent shrinkage. These are observed mechanisms, not proof that any one causes failure. The agent must distinguish competing explanations with measured experiments, not simply append another calibration constant.

Round 36 proposed reverting to round 28 and removing a round-35-only addition from that parent. The original round-28 parent had already failed an independent seed. Treat this as a failure of historical evidence retention and parent/experiment consistency, not as evidence that a rollback will generalize. Do not repeat an already falsified claim because old validation evidence disappeared from the latest feedback.

## Framework changes and role responsibilities

Five proposal/development rounds maximum, including failed submissions. No unbounded loop. At most one fresh qualification attempt per campaign; failure ends the campaign for external framework diagnosis. No changes by the operator during a launch. Model-produced candidate code is preserved verbatim.

Fixed development now includes original 206003 plus consumed 306007 and 306108: 60 existing worlds and their existing official CopyKAT outputs. They are all visible development/regression evidence; NONE is held out. Do not claim independence for them. All three seeds must independently pass the unchanged scientific gates before fresh qualification. Fresh seed 406007 is reserved for qualification and cannot be reused as a fresh test later.

Manager: read per-seed outcomes and parent history; choose one falsifiable mechanism rather than compensating for a score threshold. Developer: verify the target code exists in the chosen parent; implement the exact proposal and document a before/after mechanism. Reviewer: compare parent, proposal and implementation, including missing or fictitious ablations. Analyst: separate observed failure, causal hypothesis and proposed discriminating experiment. A cross-seed code comparison is not a controlled ablation.

The starting code is unmodified model-generated round 28, explicitly UNQUALIFIED. It retains some measured strengths and avoids manually rewriting an algorithm. The new agent must measure it across all three development seeds, then independently decide how to improve it. No proposed statistical mechanism is guaranteed by this diagnosis. Thresholds, comparator implementation, domains, coverage and runtime limits are unchanged.

## Verified terminal bounded campaign a3

`autonomous-copykat-bounded-20260926-a3` terminated not_qualified after five rounds,
without consuming fresh seed 406007. Controller round IDs and archived code hashes
identify experiments; old round labels inside source comments do not.

Only rounds 1 and 3 had scientific measurements. Both used seed as their actual
parent. All 12 seed/family mean PCC and Macro_AUC comparisons declined relative to
the parent (3 seeds x 2 families x 2 metrics). The parent is still unqualified,
although it passes negative-control gates on all three development seeds.

Round 1 floored the own-value weight at 0.5 and changed the shrink target to a
per-gene reference median. Negative controls regressed; P6 PCC changed from
0.203841 to 0.137146 and Macro_AUC from 0.740550 to 0.703472. This is evidence
against this specific combined change, not proof that all shrinkage is harmful.

Round 3 retained the original pipeline and added a low-depth smoothing/scale
branch. Its condition was depth < 0.5 times the current reference median depth.
Across six low_depth worlds, only 9-37 of 400 rows entered that branch. Uniformly
reducing depth need not increase this relative-threshold coverage. The tiny mixed
low_depth PCC changes do not falsify smoothing as a whole or prove that baseline
estimation is the sole remaining cause. First establish actual intervention
coverage and distinguish a conditional branch that seldom runs from one whose
effect was adequately tested.

Round 3 P6 exited 137/signal 9 with no prediction, after 89.5 seconds and reported
maximum RSS 5,210,168 KB under a 6 GiB limit. Extra full-size intermediate arrays
make memory pressure plausible, but no retained OOMKilled field proves an OOM.
This is an engineering failure, not a measured P6 performance regression.

Round 2 produced no accepted code because of transport/protocol failures. Round 4
submitted a robust pooled-baseline/quantile-calibration proposal but its code had
a duplicated broken tail and failed syntax checking. Round 5 removed that tail;
review then found that design.md falsely described prediction when there were
zero usable references, while the code abstained. Neither round 4 nor 5 was
evaluated. Their statistical ideas remain untested; no superiority claim follows.

The old final analyst report incorrectly attributed child metrics to the parent
and treated a source-comment round number as another experiment. Do not carry
these narrative claims forward as measurements. New controller paired tables
explicitly name current and parent IDs/SHA, match seed/family/scenario and mark
missing measurements. Analyst text is an unverified interpretation. Any causal
claim needs a discriminating experiment, including observable intervention
coverage, preservation of negative controls and feasible real-input memory use.

Sources: a3 archive/seed.json, archive/round-001.json, archive/round-003.json;
seed/feedback.json and round-001/003/004/005-feedback.json; round-003 low_depth
application logs and round-003-real result/resource records. These are terminal
observations collected before the next launch, not runtime operator guidance.
