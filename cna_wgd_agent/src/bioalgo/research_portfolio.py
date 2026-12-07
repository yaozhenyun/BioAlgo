"""Method learning instructions; the runtime model owns scientific choices."""
import json
import re
from pathlib import Path


def load_method_library(path):
    document = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if document.get('schema_version') != 1 or not isinstance(document.get('cards'), list):
        raise ValueError('Invalid method library')
    seen = set()
    for card in document['cards']:
        if not isinstance(card, dict) or not re.fullmatch(r'[a-z0-9-]{1,80}', str(card.get('id', ''))):
            raise ValueError('Invalid method card identity')
        if card['id'] in seen:
            raise ValueError('Duplicate method card identity')
        seen.add(card['id'])
        for field in ('name', 'url', 'locator', 'inspected_scope', 'mechanism', 'inputs', 'transfer_limits'):
            if not isinstance(card.get(field), str) or not 1 <= len(card[field].strip()) <= 1500:
                raise ValueError('Missing or oversized method card field: ' + field)
        if not card['url'].startswith('https://') or card.get('kind') not in {'cna_method', 'research_agent'}:
            raise ValueError('Invalid method card source or kind')
    if not seen or len(json.dumps(document, ensure_ascii=False)) > 12000:
        raise ValueError('Method library must be nonempty and bounded')
    return document


RESEARCH_PORTFOLIO_PROMPT = (
    'Write evidence.md as a research portfolio, not a list of method names. '
    'Use every supplied method card: report source ID, inspected scope, core mechanism, '
    'assumptions, required inputs, and whether transfer is direct, partial or unavailable. '
    'The appended authoritative task contract determines the available input fields and optional modalities. '
    'Distinguish inputs present for every observation from optional inputs that may be absent. '
    'Never invent missing modalities or use evaluator-only data. '
    'Keep primary-source claims separate from your proposed adaptations. Overview cards do not establish '
    'full mathematical or implementation details; state those gaps. '
    'Compare at least three meaningfully different statistical hypotheses for the stated inference task. '
    'For each, give the failure mode it could address, a model-chosen estimation objective or equations, '
    'noise and normalization assumptions, genomic dependence, reference handling, and what would falsify it. '
    'Check each proposed likelihood against its actual observation support: raw counts, transformed reals, '
    'pooled counts and medians are different objects. Define every equation index and operand unit; do not '
    'claim a count likelihood is justified merely because a statistic came from counts. '
    'Give complete estimators, not ellipses or undefined fitting operations. If a derivation is unavailable, '
    'mark that hypothesis incomplete and identify what must be resolved before implementation. Never invent '
    'completeness: naming a Kalman smoother or forward-backward algorithm is not a full fitting recipe. '
    'Specify initialization, update rules, boundaries and output conversion for the chosen mechanism, or mark it incomplete. '
    'Check multiplicative exposure units: distinguish a raw reference mean from a normalized gene proportion '
    'before multiplying by library size. Do not silently switch between different baseline definitions. '
    'Check zero and large-variance limits of dependency models before describing an ablation; distinguish '
    'constant latent states from independent states. Label all runtime predictions unmeasured and avoid assurances '
    'such as trivial or well under the limit without measurements. Never invent '
    'source hashes. Criticisms inferred from your reading are your hypotheses, not documented source findings. '
    'Check permutation-equivariant tie handling; input row order is not biological evidence. Do not assume '
    'NPZ members can be memory-mapped merely because numpy.load accepts mmap_mode. '
    'Include a compatibility analysis for at least one combination of ideas from two sources: '
    'identify complementary functions, shared assumptions, duplicated corrections and incompatible units. '
    'Reject combinations requiring absent inputs. You may reject all combinations if none are justified. '
    'Describe runtime/memory scaling and chunking for 3712 by 19755 counts under 6 GiB, 2 CPUs and 600 seconds. '
    'Complexity estimates are unmeasured hypotheses. Include full resident input, output, masks and intermediates '
    'when estimating memory; chunking one step does not remove other resident arrays. Never invent timings '
    'or claim that fewer Monte Carlo samples have unchanged accuracy without a convergence experiment. '
    'Propose a bounded five-round research agenda with alternative branches, a return-to-parent option, '
    'and one model-chosen ablation that would distinguish a useful component from unnecessary complexity. '
    'Do not equate code length, method count or novelty with quality. An estimator-level replacement or '
    'joint model is allowed when motivated; local scalar edits are not the only experiments. '
    'Do not select winners from literature claims: unchanged controller measurements decide acceptance. '
    'Use the appended authoritative task contract and acceptance policy: do not substitute held-out likelihood, '
    'purity, new permutations, new data splits or new scoring denominators for controller PCC/AUC and semantic '
    'gates. Proposed diagnostics are optional internal experiments, not existing observations or new acceptance '
    'criteria. Use reference_mask only as permitted by the contract, including its absent or empty case; '
    'private CNA truth is not an input. No extra round R1b/R3b '
    'may be added outside the five-round budget. An agenda proposes choices rather than overriding the controller. '
    'Follow the appended complete-synthesis character limit so the portfolio can accompany the frozen historical lessons. '
    'No runtime guidance from an external operator is available.'
)

PORTFOLIO_SELECTION_RULES = (
    'Use the frozen research portfolio when choosing the next experiment. '
    'Treat its equations, source interpretations and resource estimates as unverified model suggestions. '
    'Resolve undefined operands or fitting rules and check the actual parent and input loader before adopting them. '
    'The controller archive alone determines available parent IDs; agenda labels do not create parents. '
    'Compare three alternatives briefly in hypothesis: a local correction, a different estimator-level mechanism, and a compatible combination '
    'or an explicit reason to reject combination. Cite method-card IDs for borrowed ideas and distinguish '
    'them from measured parent evidence_refs. The selected change remains one falsifiable experiment, '
    'which may replace a whole estimator; it is not restricted to a parameter tweak. '
    'State why the added complexity addresses an actual failed check, and what parent comparison or '
    'later ablation could disprove its value. Keep an alternative branch available instead of endlessly '
    'adding corrections to one pipeline. No source card licenses unavailable inputs or changed gates.'
)
