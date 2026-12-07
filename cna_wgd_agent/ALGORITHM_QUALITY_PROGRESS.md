# Live algorithm quality progress

The full live run `live-wsl-planner-correction-20260922` completed after explicit
recovery of a transient developer stream failure. Both candidates, 36 frozen
evaluations and the API critic ran. The critic requested revision. Execution
completion is not algorithm acceptance. The run used 15 API attempts, with
98558 reported tokens and three unknown remote completions retained.

Development audit `quality-development-20260922` uses only development-split
worlds, seeds 5101 and 5107, 96 spots and 600 genes, seven scenarios each. The
unchanged RNA reference has mean RMSE 0.414688 across all 14 worlds. Original A
has RMSE 2.122112 conditional on 12 successes, with two low-depth failures
(NaN input to PCA). Original B abstains everywhere. Neither qualifies.

The refinement script generates real API revisions from explicitly marked
development feedback; it rejects evaluation feedback and preserves predecessor
hashes. Candidate v2 was generated in `relative-refinement-20260922-v2`, with
five API requests and 37068 reported tokens, no unknown completions. It passed
all 14 Docker jobs, with mean RMSE 0.332481 and mean coverage 0.996786. Gain F1
0.260137 and loss F1 0.267786 are below reference values 0.311044 and 0.277334.
These are development observations, not independent validation.

Truth-free Docker input tests in `quality-inputs-v2-20260922` found two defects:
zero-count rows are incorrectly callable, and predictions change when columns
are permuted along with genomic metadata (maximum restored difference 1.91247).
V2 therefore does not qualify despite improved RMSE. Revision v3 is being
generated using these exact development and interface failures. No new sealed
evaluation has yet been run for these revisions.

Orchestration now rejects entirely unevaluable development output for candidate
promotion and routes it through the existing repair loop. Scientific evaluators
still accept abstention and report coverage. Research prompts explicitly exclude
unapproved spatial inputs and unsupported WGD identifiability claims. Critic
prompts clarify that E1 denominators count spot-by-gene entries, and constant-truth
Pearson is undefined by definition. Eight targeted/integration tests passed in
47.02 seconds in WSL Conda.

Subsequent v3 passed the initial input tests but did not improve overall
development performance. A new pooled-count mechanism was generated as v4.
Its malformed trailing source was retained as failed evidence. Version v4.1
contains explicit engineering repairs with truthful mixed provenance in
`algorithms/pooled_relative_cna_v4_1/lineage.json`; it is not described as an
untouched model output.

V4.1 passed all five input-semantics requirements in Docker and improved
development RMSE and gain/loss F1. It was then frozen before a separate batch
of 70 evaluation worlds using 10 new seeds. The independent assessment passed
every preregistered engineering criterion: RMSE 0.254062 versus reference
0.419107, mean coverage 0.996643, minimum world coverage 0.963333, zero failures.
Across the 50 CNA-containing worlds, gain F1 was 0.608011 versus 0.460882 and
loss F1 was 0.542908 versus 0.386996. Paired seed-bootstrap RMSE difference
95% interval: [-0.166683, -0.163288]. Full scenario results and checks are in
`runs/pooled-v4-1-assessment-20260922/assessment.json`.

The saved algorithm also executed on the existing public P6 intake, 2000 spots
by 6000 genes, within the original Docker limits; coverage was 0.915 with
finite callable predictions. No raw data were sent to a model. Real P6 genomic
accuracy remains unsupported because independent applicable truth is absent.

The delivered method is a qualified relative-RNA engineering candidate for
the declared supplied-reference subtask. No claim of biological WGD validation,
absolute copy inference or superiority over published methods is established.
