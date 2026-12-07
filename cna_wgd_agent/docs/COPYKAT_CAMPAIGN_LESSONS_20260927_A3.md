# Frozen terminal observations after bounded campaign a3

A3 (`autonomous-copykat-bounded-20260927-a3`) terminated not_qualified after
round 2 because of repeated generation failures. No new candidate was accepted
for scientific evaluation. An unfinished draft is not an evaluated algorithm.
The unchanged a2 round-002 starting source was evaluated again: P6 PCC
0.22628436348603403, Gain_AUC 0.6397746264561351, Loss_AUC
0.6993447468080759, Macro_AUC 0.6695596866321055. Its remaining AUC deficit
is unchanged. Do not treat absent new scores as evidence that a proposed idea
failed scientifically, and do not infer performance from an unsubmitted draft.

A3 engineering failures included interrupted SSE responses, restarting a worker
from its initial source instead of continuing its edited workspace, and reaching
the final submission without design.md. The operator did not repair or import
that partial candidate. Historical aggregate feedback below remains applicable
to its exact source identities; current controller-bound facts take precedence.

Reviewers also issued unsupported deterministic memory-failure claims from
historical peak RSS plus a possible allocation, without establishing lifetimes.
Historical peak plus allocation size does not alone prove simultaneous peak.
Reviewers' algebraic descriptions of source expressions can be incorrect.
An accepted review is not a correctness proof or a mandatory estimator recipe.
Use the actual source and executed, source-bound finite probes when applicable;
keep untested hypotheses separate from observations. A passing finite probe does
not prove universal correctness, while an applicable counterexample can refute
a universal claim. The next estimator and its implementation remain the model's
responsibility; these are terminal lessons, not a prescribed algorithm.

A3 integrity was verified before framework edits: 225 launch-bound files,
39 linked events, 14 completed stage receipts and 1037 listed artifact hashes,
including ordered stage bindings and archived results. No fresh qualification
panel was opened. CopyKAT, data and scientific acceptance rules remain fixed.
The campaign's reported usage is not its complete remote cost: 70 recorded
requests reported 1968666 tokens, with 8 unknown completions.

The following earlier scientific observations are retained with their original
identities. They describe a2, not new a3 candidates.

---

# Frozen terminal observations after bounded campaign a2

Written after `autonomous-copykat-bounded-20260927-a2` exited not_qualified at
five rounds. These are historical observations, not a prescribed next estimator.
No candidate, data, comparator output or scientific acceptance rule was edited.
The model chooses the next falsifiable experiment using its current bound facts.

## Identity and selection

All following IDs belong to a2, not to the new campaign. Its actual ancestry was
seed -> round-001 -> round-002 -> round-003. Code SHA256:

- seed: 8f187e74132a6315fdb7c43801f08c74516ff8eebabadba7382f164a82158e55
- round-001: 6de51a6067560269e24e3590975039df89de216db83d5953251d8256f34dfce0
- round-002: 5783358adeb2375ed4ae5c82b16f52ce6597c6052afcb1f7addb1e0d22061aa9
- round-003: 6b65ed95e7e87ef32ac6f2a9b817a868d56c5542042bb4993c540d5073b9977d

R1 failed execution; r2/r3 passed engineering correctness but were scientifically
unqualified. R4/r5 stopped at proposal review; their ideas were not implemented
or scientifically tested. No qualification panel was opened in a2. The 60 worlds
on seeds 206003, 306007, 306108 are consumed development evidence. P6 is public
bulk-DNA selection, never independent patient or spot-level DNA validation.

The previous controller kept seed as incumbent. Its scalar search merit is only
a search ordering. It does not imply that seed dominates r2/r3 on all metrics.
That old ordering counted the same semantic and P6 checks three times through
the per-seed reports. The next controller version, shared-observations-once-v2,
counts those shared observations once, while retaining every seed's independent
simulation checks. Under this deterministic search rule, r2 scores33/36 and seed
28/36 passed checks. R2 and r3 tie; the earlier archived r2 is selected unchanged
as the next starting candidate. No qualification requirement has changed.
Embedded source-comment revision labels and old analyst prose are not canonical
experiment identities. New-campaign feedback and structured evidence references
take precedence over all historical numbers below.

## Measured tradeoff, not universal failure

R1 had `SyntaxError: return outside function` at candidate.py line2054, because
an extra main-tail fragment was appended at module level. All60 simulation
worlds, the semantic cases and P6 failed. The old ast.parse-only screen missed
this error; Python compilation detects it without running code. R2 removed the
39-line dangling tail; it did not add another statistical change relative to r1.
Because r1 has no measured scores, r2-minus-r1 metric deltas remain undefined.

R2 and r3 pass all12 seed/family PCC and Macro_AUC improvement checks. The
following entries are candidate-minus-CopyKAT means, with threshold +0.005:

| seed | NB PCC | NB Macro_AUC | resample PCC | resample Macro_AUC |
| --- | ---: | ---: | ---: | ---: |
| 206003 | .121236 | .014196 | .162845 | .063419 |
| 306007 | .128141 | .029541 | .153119 | .049407 |
| 306108 | .040553 | .007727 | .042503 | .021775 |

Coverage, negative controls and semantic tests also pass for r2/r3. The
per-seed qualified flag still includes shared P6 conditions; false does not mean
these12 simulation checks failed. Some individual scenarios still trail CopyKAT.
The narrowest simulation margin is306108 NB Macro_AUC, .002727 above threshold.

P6 is the remaining qualification deficit for r2/r3:

| metric | a2 seed | a2 r2/r3 | fixed CopyKAT |
| --- | ---: | ---: | ---: |
| PCC | .236322 | .226284 | .130675 |
| Macro_AUC | .769849 | .669560 | .702763 |
| Gain_AUC | .734385 | .639775 | .696261 |
| Loss_AUC | .805312 | .699345 | .709264 |

The seed had the opposite tradeoff: it passed P6 but failed several simulation
advantages. For example its206003 NB Macro_AUC advantage was .002669, whereas
r2/r3's was .014196. Several later roles incorrectly reused .002669 as the
current r2/r3 value. Current-source claims must cite the current candidate.

Relative to the runnable seed ancestor (not its failed direct parent), r2 improved
83 of84 defined simulation PCC/Macro_AUC cells. The one regression was206003 NB
reference_contamination Macro_AUC, .795057 to .748810. This does not establish
qualification because the three P6 AUC checks fail.

## Intervention coverage and causal uncertainty

R1/r2 changed both a count-based noise floor, including conversion back to the
normalised units, and a noise-standardised smoothing-protection condition. The
two interventions were not separately ablated. Across60 worlds, self-reported
diagnostics show96.69-99.99% of old protection removed; P6 reports59,011,555 of
59,415,861 removed (99.32%). This was broad intervention, not low-depth-only
activation. Greater smoothing is consistent with the observed tradeoff, but the
paired scores do not identify which coupled change alone caused it.

R3 added per-gene reference-observation-count scaling before a shared SVD. All
reference-count min/median/max values coincide within each measured world; P6
reported1234/1234/1234. Its sqrt(n_ref/c_ref) rule therefore degenerates to uniform
scaling under these observed conditions. Candidate diagnostics report changed=0
at their1e-3 threshold. All84 defined simulation PCC/Macro_AUC cells and all four
P6 scores equal r2. This is not proof of bitwise equal arrays or a rejection of
every method in this mechanism class.

R3 emitted two records with stage=intervention. The old collector rejected both
as duplicates and then hid the rejection metadata in model-visible feedback.
R2 also had a legacy/structured shrinkage collision. Missing diagnostics were
therefore not evidence of zero intervention. The new optional mechanism_id must
have a stable documented meaning; units, denominators and comparison baselines
must be explicit. Counts, weight changes and prediction changes are distinct.

## Review errors and valid blockers

Reviews correctly caught later proposals whose supposed depth ratio cancels
depth, or whose proposed noise multiplier decreases while prose claims stronger
shrinkage. These were unimplemented plans, not poor measured algorithms.

Some review claims were wrong: if masked centred residuals are zeroed outside
their masks, zero co-observation implies a zero Gram numerator, so dividing that
zero by epsilon does not amplify it. Also the implemented transform is
log(sqrt(x)+sqrt(x+1)); its internal +1 means differences cannot in general be
treated as scale-invariant log ratios. Trace the full source expression instead
of substituting an asymptotic formula. A finite synthetic source probe can refute
a universal claim; passing examples cannot establish universal correctness.

Accepted review recommendations previously did not reach the current developer.
They now do, labelled unverified opinions. A reviewer is a fallible role; resolve
claims using source and measured evidence, not the review's authority.

Earlier history remains unchanged in COPYKAT_CAMPAIGN_LESSONS_20260927.md:
stronger quantile-dependent shrinkage improved P6 but regressed simulation gates;
relative-depth formulas built only from shared gene profiles often did not vary
with row depth. Local unchanged weights do not guarantee unchanged final output
after shared reference fitting. The next mechanism, formula and implementation
remain the agent's responsibility.

Provenance: a2 archive/*.json, seed/feedback.json, round-{001,002,003}-feedback.json,
paired comparison files, submitted candidate sources and aggregate process
diagnostics. Terminal seal, event/receipt binding and3995 artifact hashes were
verified before using this diagnosis. No raw patient or DNA arrays were sent to
the model. Engineering fixes and these observations do not guarantee superiority.
