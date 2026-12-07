"""Measure a model-authored partition function before asking for full CNA/WGD integration."""
from collections import defaultdict
from hashlib import sha256
import ast
import re
import json
from pathlib import Path
import zipfile
import tempfile

import numpy as np

from .artifact_storage import open_array_manifest
from .autonomous import check_candidate_code
from .execution import EnvironmentRegistry, EnvironmentSpec, JobRunner, validate_execution_limits
from .live import export_candidate_inputs
from .subclone_partition import _align, _partition_counts
from .util import write_json


# One transport limit applies to complete and edited membership programs, including comparisons.
MAX_PARTITION_SOURCE_BYTES = 64 * 1024

TASK = """Write one Python function partition(obs) for blinded spatial tumour subclone discovery. Return two arrays aligned to input spot_ids: signed integer clone labels (-1 for background or unresolved, nonnegative arbitrary clone identities), and boolean normal_reference_mask. The observation is a dictionary of NumPy arrays. counts and count_mask have shape (spots,genes); coordinates is (spots,2) with spatial_valid_mask and section_ids; gene_to_bin maps genes to bin_chromosomes, with negative values for unmapped genes. The boolean reference_mask marks supplied normal spots or is entirely false. Gene intervals and optional image arrays can also be present. Negative labels must cover all accepted normal references. Handle missing data, constant blocks, and multiple sections. Return no clones when observations give insufficient evidence. Choose the number of groups from observations, without a fixed tumour clone count. Use numpy, scipy or sklearn only. Make this standalone source importable, without file, network or process operations. Do not access truth, scenario, family, seeds, run IDs, or special-case input sizes or encoded spot/gene identifiers.

Develop a population-level grouping experiment. In at least one proposal let within-section coordinates AND spatially denoised contiguous genomic RNA blocks both contribute to distances between spots before cutting groups. A many-column molecular block can drown out two coordinate columns even after each column is standardized. Show in code how each block influences distances, and how the automatic cut distinguishes several coherent populations from one normal tissue. Before committing to a cut, check that an additional group can win under your objective at the observed scale. Compare the total one-group fitting error with the per-group cost in the same units, and bound the largest possible improvement. A per-group cost greater than the entire baseline loss forces one group regardless of the memberships tried. Preserve a justified no-clone outcome on null tissue; an additional group must earn its place using observed evidence. The clinical observation contract has RNA, without allelic DNA measurements. Pooled gene-block corroboration can also occur in a transcriptional-only domain. Consider how to distinguish evidence for distinct sibling clone profiles from one shared spatial program. When marked normals are absent, provisional broad grouping may precede background inference. Decide the actual algorithms, thresholds, combination, calibration and speed tradeoffs yourself. Check both true matches and the number of predicted groups: many redundant fragments can recover some true identities while giving low precision. Separate the decision that a tissue lacks convincing CNA from the reassignment of members within a supported group. Keep the original memberships usable when independent evidence supports a proposed group. Aggregate development results describe a failure to investigate. When testing an early molecular veto, also develop a genuine alternative in which whole-specimen or regional tumour evidence and fine spatial membership are separate decisions. A weak sibling-specific RNA contrast need not prevent the program from ever proposing the provisional population boundary. Compare the actual positive memberships and negative calls rather than loosening all filters together. For your own revisions to see where matches are lost, add a module-level no-op def report_membership(name, labels): pass. Call it with "proposed" and the complete spot-aligned preliminary labels before any molecular rejection, and with "confirmed" immediately before final reassignment. -1 is an unassigned spot. The development runner records those actual arrays and returns aggregate one-to-one matches and false groups to you. The normal standalone program sees a no-op. If the first method reaches no matches, test a materially different membership and tissue-confirmation decision in the next attempt. Respond with exactly one JSON object with string fields method, source. For a newly authored design provide at least one materially different runnable policy for this comparison. Assemble provisional observations into full populations and test which unmarked regions are consistent with normal tissue, including unmarked normal spots when donor normals are supplied. Without supplied donors, compare multiple plausible normal/background hypotheses, including ambiguity or no convincing background, by evidence from observed genomic RNA structure. Region size and distance to the tissue edge alone can select a tumour group. Consider separately learning when an entire sample exhibits only shared transcriptional variation. Return every policy's scientifically justified labels through its ordinary partition function.  You can submit up to two scientifically distinct alternatives in comparisons. Each entry has a method plus either one literal assignment to a MEMBERSHIP_POLICY setting your program reads, or an edits list of exact non-overlapping old/new replacements relative to the PRIMARY program in this same response. A comparison does not inherit another comparison. Each becomes a complete executable and is measured on identical positives and negatives. When a failure is structural, consider replacing how one step makes a decision, instead of adjusting its numeric threshold. Keep useful upstream partitions the same when testing a different background or tumour-evidence decision. For example, test whether an observation-supported whole-tissue or regional CNA call can retain the membership boundaries already found by the coordinate and segment model, compared with requiring every sibling contrast to clear a separate molecular threshold. Specify your own evidence, decision rules and policy values. The internal comparison rewards clone F1 in both reference modes, weighted 2 to 1 in favor of supplied normals, and discounts false positives in the least specific negative condition. A reported normal mask and an unassigned spot are distinct outputs. The region you actually use to fit your RNA baseline can also differ from the normals you return. When the fitted baseline uses identifiable spots, provide an optional standalone no-op report_fitted_reference(mask) and call it with the boolean support of the actual fitted baseline used for the returned result, including during abstention. Describe genuinely distributed baselines instead of inventing a discrete reference. In development the evaluator counts true normal and tumour members of this fitted reference separately from the public mask. If plausible tumour territory becomes the baseline, compare alternative reference hypotheses before excluding those members from discovery. Assess rejection among the remaining regions separately. When the model rejects multiple initial groups, determine whether the specimen lacked CNA evidence, the inferred baseline made their profiles uninformative, or a proposed group included normal spots. On development only, matches_achievable_by_joining_whole_groups is the number of matches in an explicit truth-assisted regrouping of entire proposed regions, or the original output if stronger. It does not move individual spots, give your program any group identities, or indicate that a negative tissue has clones. When many more true groups can be matched this way before confirmation than after it, compare an inference policy which jointly decides which provisional pieces belong together or to background, using only observable independent evidence, against individually vetoing, merging or dropping each piece early. When an observation has several sections, IDs created by a section-local cut are provisional. Two local regions from different sections can be the same biological clone; a clone can also be private to one section. Consider comparing cross-section segment profiles and their uncertainty before discarding weak regions, with section-specific normalization of technical shifts. Coordinate distances across unregistered sections have no common origin. Compare a joint identity assignment with the behavior of your earlier implementation. Permit no counterpart, multiple evidence-supported pieces in a section, and no clones in negative tissue. The per-stage development feedback compares actual matches with matches_if_group_ids_are_section_local: the evaluator gives every reported group a distinct ID on each section and reruns the same official matcher. This is a diagnostic of what the code actually links. More multi-section groups alone is not a success criterion. Select the grouping and cross-section linkage from observations, without imposing a clone count or requiring a partner in each section. Return only memberships supported at inference. Test how much positive membership each of your choices retains and what it costs on transcriptional-only tissue. In one comparison, investigate a different assignment mechanism for a group with an ambiguous reference; do not assume the largest group or the group nearest the global expression average must be normal. Each setting must keep automatic group-number selection and have a principled no-tumour outcome. Do not select settings using identifiers or a known number of clones. If one submission loses good proposal matches, use measured final recall, false calls and group counts to propose genuinely different policies. The strongest fully measured program is available to the joint algorithm developer. If your discovery builds regions and then links them, you may call report_membership("linked", labels) immediately after your primary grouping or cross-section assignment and before any optional extra merges. If useful also report joined after all assembly and admitted after your background/tumour decision. These are intermediate partitions; the ordinary return still determines the scientific score. The development evaluator compares your proposed regions with your linked, confirmed and returned memberships. It counts when well-characterized regions representing different tumour clones become one group, when regions of the same tumour clone stay together, and when tumour regions become split or unassigned. Read within-section and across-section counts separately. An indirect chain of admissible contacts can erase a boundary even when its end regions were never directly paired. When the measured loss is at assembly, compare a different way to admit or undo merges, including the option to leave evidence-supported boundaries intact, while testing the full null controls. Choose and implement your own approach. This is a focused research module; the ordinary candidate must subsequently integrate its reference and memberships consistently with CNA and WGD before any qualification."""

TASK += '\nKeep three decisions distinct in both normal-reference modes: exclusion from tumour groups, spots used internally to fit background, and the public normal_reference_mask. A supplied donor must have a negative clone label; when any donors were supplied, every True entry in your returned reference mask must come from the supplied set. An additional background spot can simply have clone label -1. The optional fitted-reference report describes the separate internal fitting choice. Development feedback named reference_contract counts extra returned normal spots and actual donors labeled as tumour separately. A mask-only label-match diagnostic leaves your emitted labels fixed and is ineligible for model selection; repair the contract and rerun to establish a valid result.\nTest whether apparently independent molecular support repeats the same regional expression effect. Interleaved genes within one interval can reproduce a regulatory program as well as a DNA alteration. When transcription-only tissue produces groups, consider a competing observation-only policy that measures whether the grouping, clone-to-background evidence and comparisons between siblings depend almost entirely on one influential region. Use comparable unaffected features or held-out loci to estimate sensitivity. Treat evidence for one real alteration and evidence for several distinct populations as separate questions; a genuine single-event tumour is possible. You choose how to combine molecular support and tissue continuity, what uncertainty to report, and whether the competitor should win. Evaluate both positive recovery and transcriptional false calls, including the cost of abstention.'

TASK += '\nFor a method that links provisional pieces, explicitly compare which memberships survive the linkage step, before normal selection or final confirmation. If the provisional pieces carry useful information, use a model-authored comparison that holds them fixed and changes which additional joins can occur. For instance, compare an assignment with an unmatched option against allowing extra within-section or cross-section joins; a probabilistic joint assignment is another possible design. Similarity due to a shared tumour-versus-normal signal alone need not identify a shared clone. Check whether a join removes evidence for a distinct sibling or attaches a small region to a larger normal region. Compare the effects on recovered identities, predicted groups and false calls. Let the observations decide which links and how many clones to retain. Do not force one-to-one links, a particular spatial shape, or a fixed number of populations.'

TASK += '\nWhen the current request supplies editable_base_sha256 and the corresponding previous program, you may submit a focused code revision instead of retyping the full program. Return {"method":"...", "base_sha256":"the supplied digest", "edits":[{"old":"exact unique original text", "new":"your replacement"}]}. Every old string must occur exactly once in the same original source; edits cannot overlap. The ordinary optional comparisons field is supported for either format. Use this option when testing a distinct, localized scientific change while keeping the measured upstream decisions reproducible. You may instead author a complete new program. Without an explicit base, supply full source.'

TASK += f'\nKeep each complete membership program, including a program reconstructed from exact edits, within {MAX_PARTITION_SOURCE_BYTES} UTF-8 bytes. For a small revision to a supplied source, use its exact-source edit format.'

DRIVER = '''import argparse
from pathlib import Path
import numpy as np
import partition_head
from partition_head import partition

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as z:
        obs = {key: z[key] for key in z.files}
    size = len(obs["spot_ids"])
    stages = {}
    def report(name, values):
        if name in ("proposed","linked","joined","admitted","confirmed"):
            x = np.asarray(values)
            if x.shape == (size,) and x.dtype.kind == "i" and np.all(x >= -1):
                stages[name] = x.astype(np.int64, copy=True)
    fitted_reference = None
    def report_fit(values):
        nonlocal fitted_reference
        mask = np.asarray(values)
        if mask.shape == (size,) and mask.dtype == np.bool_:
            fitted_reference = mask.copy()
    partition_head.report_membership = report
    partition_head.report_fitted_reference = report_fit
    labels, reference = partition(obs)
    np.savez(args.output, clone_labels=np.asarray(labels), normal_reference_mask=np.asarray(reference))
    if fitted_reference is not None:
        np.save(Path(args.output).with_name("trace-fitted-reference.npy"), fitted_reference)
    for name, values in stages.items():
        path = Path(args.output).with_name("trace-" + name + ".npz")
        np.savez(path, clone_labels=values, normal_reference_mask=np.zeros(size, dtype=bool))

if __name__ == "__main__":
    main()
'''



def response_object(text):
    raw = text.strip()
    if raw.startswith('```json') and raw.endswith('```'):
        raw = raw[7:-3].strip()
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError('Expected a JSON object for the membership submission')
    return obj


def apply_source_edits(base, expected, edits):
    """Apply disjoint edits to the exact model-owned source shown in the request."""
    if not isinstance(base, bytes) or len(base) > MAX_PARTITION_SOURCE_BYTES or sha256(base).hexdigest() != expected:
        raise ValueError('Requested edit base differs from the source in this development request')
    if not isinstance(edits, list) or not 1 <= len(edits) <= 16:
        raise ValueError('Submit one to sixteen non-overlapping source edits')
    original = base.decode()
    spans = []
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {'old', 'new'}:
            raise ValueError('Each edit needs exact old and new strings')
        before, after = edit['old'], edit['new']
        if not isinstance(before, str) or not before or not isinstance(after, str) or before == after:
            raise ValueError('Source edit has empty or unchanged search text')
        start = original.find(before)
        if start < 0 or original.find(before, start+1) >= 0:
            raise ValueError('Each old string must match exactly once in the original source')
        spans.append((start, start+len(before), after))
    chunks = []
    cursor = 0
    for start, end, replacement in sorted(spans):
        if start < cursor:
            raise ValueError('Source edits overlap in the original program')
        chunks.extend((original[cursor:start], replacement))
        cursor = end
    chunks.append(original[cursor:])
    return ''.join(chunks)


def bound_edit_base(head):
    expected = head.get('edit_base_sha256')
    if expected is None:
        return None
    path = Path(head['source_path']).parent/'edit-base.py'
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_PARTITION_SOURCE_BYTES:
        raise ValueError('Cannot recover the measured source used as the edit base')
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError('Saved edit base digest differs')
    return data


def replay_policy(head, text, index=None):
    """Replay the original model response using its recorded local source base."""
    if index is None:
        index = head.get('policy_index', 0)
    return response_policy(text, index, base_source=bound_edit_base(head))

def comparison_source(source, option):
    if not isinstance(option,dict) or set(option) not in ({'method','edits'}, {'method','assignment'}):
        raise ValueError('A comparison needs a method and either an assignment or exact edits to this response’s primary program')
    method = option['method']
    if not isinstance(method,str) or not method.strip() or len(method)>3000:
        raise ValueError('Invalid comparison method')
    if 'edits' in option:
        base=source.encode()
        return apply_source_edits(base,sha256(base).hexdigest(),option['edits'])
    line=option['assignment']
    if not isinstance(line,str) or not line.strip() or len(line)>1800:
        raise ValueError('Invalid policy description or assignment')
    syntax=ast.parse(line).body
    if len(syntax)!=1 or not isinstance(syntax[0],ast.Assign) or len(syntax[0].targets)!=1:
        raise ValueError('Comparison must be one literal MEMBERSHIP_POLICY assignment')
    assignment=syntax[0]
    if not isinstance(assignment.targets[0],ast.Name) or assignment.targets[0].id!='MEMBERSHIP_POLICY':
        raise ValueError('Unexpected configuration variable')
    try:
        policy=ast.literal_eval(assignment.value)
        json.dumps(policy,allow_nan=False)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError('Comparison configuration must be a finite literal') from exc
    module=ast.parse(source)
    if not any(isinstance(n,ast.Name) and n.id=='MEMBERSHIP_POLICY' and isinstance(n.ctx,ast.Load)
               for f in module.body if isinstance(f,ast.FunctionDef) for n in ast.walk(f)):
        raise ValueError('The source does not read this setting during inference')
    return source+'\n'+line+'\n'


def response_policy(text, index=0, *, base_source=None):
    """Recover one complete policy and its model-authored comparison setting."""
    obj = response_object(text)
    keys = set(obj) - {'comparisons'}
    method = obj.get('method')
    if keys == {'method', 'source'}:
        source = obj['source']
        if not isinstance(source, str) or not source.strip():
            raise ValueError('Expected a non-empty membership source')
    elif keys == {'method', 'base_sha256', 'edits'}:
        source = apply_source_edits(base_source, obj['base_sha256'], obj['edits'])
        if not source.strip():
            raise ValueError('Empty edited source')
    else:
        raise ValueError('Submit either a complete source or edits to the exact supplied base')
    if not isinstance(method, str) or not method.strip():
        raise ValueError('Expected a nonempty method description')
    options=obj.get('comparisons',[])
    if not isinstance(options,list) or len(options)>2:
        raise ValueError('At most two additional model-authored policy settings are supported')
    if type(index) is not int or index<0 or index>len(options):
        raise ValueError('Unknown policy index')
    if len(source.encode()) > MAX_PARTITION_SOURCE_BYTES:
        raise ValueError(f'Membership source uses {len(source.encode())} UTF-8 bytes; limit {MAX_PARTITION_SOURCE_BYTES}')
    if index:
        option=options[index-1]
        source=comparison_source(source,option)
        method=option['method']
    if index and len(source.encode()) > MAX_PARTITION_SOURCE_BYTES:
        raise ValueError(f'Comparison source uses {len(source.encode())} UTF-8 bytes; limit {MAX_PARTITION_SOURCE_BYTES}')
    if len(method)>3000:
        raise ValueError('Partition explanation exceeds artifact bound')
    return method,source,len(options)


def authored_response(out, response, index=0, *, base_source=None):
    method,text,n=response_policy(response.text,index,base_source=base_source)
    module=ast.parse(text)
    heads=[f for f in module.body if isinstance(f,ast.FunctionDef) and f.name=='partition']
    if len(heads)!=1 or len(heads[0].args.args)!=1:
        raise ValueError('Expected one module-level partition(obs) function')
    path=Path(out)/'partition_head.py'
    path.write_bytes(text.encode())
    if not check_candidate_code(path)['passed']:
        raise ValueError('Invalid candidate source')
    binding = {}
    if 'edits' in response_object(response.text):
        (path.parent/'edit-base.py').write_bytes(base_source)
        binding['edit_base_sha256'] = sha256(base_source).hexdigest()
    return dict(**binding,origin='runtime_api_generated',method=method,source_path=str(path),
                source_sha256=sha256(path.read_bytes()).hexdigest(),response_id=response.response_id,
                model=response.model,policy_index=index,comparison_count=n,
                scope='membership-only research module')


def declared_policy(out, primary, index):
    from types import SimpleNamespace
    original=Path(primary['source_path']).parent/'model-response.txt'
    data=original.read_bytes()
    if sha256(data).hexdigest()!=primary['response_text_sha256'] or load_source(primary)!=replay_policy(primary,data.decode(),0)[1].encode():
        raise ValueError('Original source and response binding differ')
    (Path(out)/'model-response.txt').write_bytes(data)
    response=SimpleNamespace(text=data.decode(),model=primary['model'],response_id=primary['response_id'])
    try:
        head=authored_response(out,response,index,base_source=bound_edit_base(primary))
    except (TypeError,ValueError,SyntaxError) as exc:
        return {'status':'invalid_source','error':str(exc)[:400]}
    return dict(head,status='authored',response_text_sha256=primary['response_text_sha256'],
                primary_sha256=primary['source_sha256'])

def load_source(head):
    data=Path(head['source_path']).read_bytes()
    if head['origin']!='runtime_api_generated' or sha256(data).hexdigest()!=head['source_sha256']:
        raise ValueError('Partition module provenance mismatch')
    if head.get('edit_base_sha256'):
        raw = Path(head['source_path']).parent/'model-response.txt'
        if raw.is_symlink() or not raw.is_file():
            raise ValueError('Missing original model edit request')
        response = raw.read_bytes()
        if sha256(response).hexdigest() != head.get('response_text_sha256') or replay_policy(head,response.decode())[1].encode() != data:
            raise ValueError('Model edits do not reproduce the recorded membership source')
    return data


def read_output(path, size):
    # Check the lengths before loading any untrusted NPY payload.
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32*size+16384:
        raise ValueError('Invalid membership artifact size')
    names={'clone_labels.npy','normal_reference_mask.npy'}
    with zipfile.ZipFile(path) as arc:
        items=arc.infolist()
        if len(items)!=2 or {z.filename for z in items}!=names or any(z.file_size>8*size+1024 for z in items):
            raise ValueError('Invalid membership archive members')
        for z in items:
            with arc.open(z) as stream:
                version=np.lib.format.read_magic(stream)
                if version!=(1,0):
                    raise ValueError('Expected a v1 NPY member')
                shape,_,dtype=np.lib.format.read_array_header_1_0(stream)
                if shape!=(size,) or dtype.kind!=('i' if z.filename=='clone_labels.npy' else 'b'):
                    raise ValueError('Membership axes or dtype differ')
    with np.load(path,allow_pickle=False) as ar:
        labels,normal=ar['clone_labels'],ar['normal_reference_mask']
    if np.any(labels < -1) or np.any(normal & (labels>=0)):
        raise ValueError('Clone and reference assignments overlap or use invalid labels')
    return labels,normal


def outcome_counts(truth, labels):
    pure=truth['pure_mask'].astype(bool)
    y=truth['clone_labels']
    called=np.unique(labels[labels>=0])
    counts=defaultdict(int)
    for clone in np.unique(y[pure & (y!=0)]):
        member=pure & (y==clone)
        size=int(member.sum())
        intersections=[int(np.count_nonzero(member & (labels==k))) for k in called]
        if 2*int(np.count_nonzero(member & (labels>=0))) < size:
            counts['insufficient_assigned_members']+=1
        elif 2*max(intersections,default=0) < size:
            counts['fragmented']+=1
        elif not any(2*i >= int(np.count_nonzero(pure & (member | (labels==k)))) for k,i in zip(called,intersections)):
            counts['mixed_with_other_spots']+=1
        else:
            counts['individually_reachable']+=1
    return dict(counts)


def prepare_reference_input(inputs, condition):
    """Keep the content-addressed public export intact when hiding donor markings."""
    with np.load(inputs, allow_pickle=False) as original:
        before = np.asarray(original['reference_mask'], dtype=bool)
        if condition.endswith('_inferred'):
            data = {k: original[k] for k in original.files}
            data['reference_mask'] = np.zeros_like(before)
        else:
            data = None
    if data is not None:
        # Exported inputs may be hard links to this campaign's immutable cache.
        # Replace this one directory entry only. The container sees one input.
        with tempfile.NamedTemporaryFile(dir=inputs.parent, suffix='.npz', delete=False) as f:
            private = Path(f.name)
        try:
            np.savez(private, **data)
            private.replace(inputs)
        finally:
            private.unlink(missing_ok=True)
    with np.load(inputs, allow_pickle=False) as ready:
        count = int(np.count_nonzero(ready['reference_mask']))
    supplied = condition == 'supplied' or condition.endswith('_supplied')
    if supplied != (count > 0):
        raise ValueError('Prepared reference markings disagree with the declared evaluation condition')
    return count


def background_counts(truth, labels, reference=None):
    """Locate background assignment errors on evaluator-owned pure spots."""
    pure=np.asarray(truth['pure_mask'], dtype=bool)
    clone=np.asarray(truth['clone_labels'])
    normal=pure & (clone==0)
    tumour=pure & (clone!=0)
    called=labels>=0
    dominant=0
    for group in np.unique(labels[called]):
        in_group=labels==group
        normal_members=int(np.count_nonzero(in_group & normal))
        pure_members=int(np.count_nonzero(in_group & pure))
        dominant+=int(pure_members>0 and 5*normal_members>=4*pure_members)
    result=dict(pure_normal=int(normal.sum()),pure_tumour=int(tumour.sum()),
                pure_normal_in_clones=int((normal & called).sum()),pure_tumour_in_clones=int((tumour & called).sum()),
                groups_at_least_80_percent_normal=dominant)
    if reference is not None:
        result.update(pure_normal_in_reference=int((normal & reference).sum()),
                      pure_tumour_in_reference=int((tumour & reference).sum()),
                      samples_without_reported_reference=int(not reference.any()))
    return result


def achievable_by_joining_groups(truth, labels, observed_matches):
    """Give a truth-assisted, feasible diagnostic by joining or dropping whole groups."""
    from .wgd_task import POLICY, match_truth

    pure = np.asarray(truth['pure_mask'], dtype=bool)
    clones = np.asarray(truth['clone_labels'])
    cutoff = POLICY['clone_match_iou_min']
    eligible = np.asarray([i for i in truth['clone_ids'] if i != 0])
    joined = np.full(labels.shape, -1, dtype=np.int64)
    if not len(eligible):
        return int(observed_matches)
    for group in np.unique(labels[pure & (labels >= 0)]):
        members = labels == group
        subset = clones[pure & members]
        ids, counts = np.unique(subset, return_counts=True)
        keep = np.isin(ids, eligible)
        if not keep.any():
            continue
        ids, counts = ids[keep], counts[keep]
        best = int(np.argmax(counts))
        # Joining a group with a positive contribution can help reach the IoU cutoff.
        if (1 + cutoff) * counts[best] > cutoff * len(subset):
            joined[members] = ids[best]
    ids = np.unique(joined[joined >= 0])
    result = match_truth(truth, dict(clone_labels=joined, wgd_clone_ids=ids,
                                    wgd_score=np.full(len(ids), np.nan)))
    return max(int(observed_matches), sum(r['predicted_clone_id'] is not None for r in result))


def fitted_reference_counts(output_dir, reported, truth):
    """Measure a submitted fitted reference separately from the public output mask."""
    path = Path(output_dir) / 'trace-fitted-reference.npy'
    if not path.is_file():
        return {'fitted_reference_traces': 0}
    try:
        fitted = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return {'fitted_reference_traces': 0}
    if not isinstance(fitted,np.ndarray) or fitted.dtype != np.bool_ or fitted.shape != reported.shape:
        return {'fitted_reference_traces': 0}
    pure = np.asarray(truth['pure_mask'], dtype=bool)
    clone = np.asarray(truth['clone_labels'])
    return dict(fitted_reference_traces=1, empty_fitted_reference_traces=int(not fitted.any()),
                fitted_reference_spots=int(fitted.sum()),
                fitted_reference_spots_not_reported=int(np.count_nonzero(fitted & ~reported)),
                reported_reference_spots_outside_fit=int(np.count_nonzero(reported & ~fitted)),
                pure_normal_in_fitted_reference=int(np.count_nonzero(pure & (clone==0) & fitted)),
                pure_tumour_in_fitted_reference=int(np.count_nonzero(pure & (clone!=0) & fitted)))


def section_linkage_counts(labels, sections, truth=None):
    """Describe reported group identities on a development observation."""
    from .wgd_task import match_truth

    _, section_index = np.unique(sections, return_inverse=True)
    assigned = labels >= 0
    group_section = np.column_stack((labels[assigned], section_index[assigned]))
    pairs, split_ids = np.unique(group_section, axis=0, return_inverse=True)
    _, occupied = np.unique(pairs[:, 0], return_counts=True)
    result = {'predicted_groups_spanning_sections': int(np.count_nonzero(occupied > 1))}
    if truth is None:
        return result
    pure = np.asarray(truth['pure_mask'], dtype=bool)
    native_clone = np.asarray(truth['clone_labels'])
    tumour = pure & np.isin(native_clone, np.asarray(truth['clone_ids'])) & (native_clone != 0)
    truth_pairs = np.unique(np.column_stack((native_clone[tumour], section_index[tumour])), axis=0)
    _, occupied = np.unique(truth_pairs[:, 0], return_counts=True)
    result['truth_clones_spanning_sections'] = int(np.count_nonzero(occupied > 1))
    split = np.full(labels.shape, -1, dtype=np.int64)
    split[assigned] = split_ids.reshape(-1)
    ids = np.arange(len(pairs), dtype=np.int64)
    matched = match_truth(truth, dict(clone_labels=split, wgd_clone_ids=ids,
                                     wgd_score=np.full(len(ids), np.nan)))
    result['matches_if_group_ids_are_section_local'] = sum(
        r['predicted_clone_id'] is not None for r in matched)
    return result



def proposal_transition_counts(proposed, destinations, sections, truth):
    """Count losses and joins of well-characterized provisional regions on development only."""
    if not destinations:
        return {}
    section_ids = np.unique(sections, return_inverse=True)[1].reshape(-1)
    pure = np.asarray(truth['pure_mask'], dtype=bool)
    biology = np.asarray(truth['clone_labels'])
    regions = []
    excluded = 0
    for section in np.unique(section_ids):
        in_section = section_ids == section
        for label in np.unique(proposed[in_section & (proposed >= 0)]):
            spots = np.flatnonzero(in_section & (proposed == label))
            values, counts = np.unique(biology[spots[pure[spots]]], return_counts=True)
            if counts.sum() < 5 or 5 * counts.max(initial=0) < 4 * counts.sum():
                excluded += 1
                continue
            regions.append((section, int(values[counts.argmax()]), spots))
    result = {}
    for name, labels in destinations.items():
        stats = {'cases': 1, 'interpretable_regions': len(regions), 'other_regions': excluded,
                 'tumour_regions_unassigned': 0, 'tumour_regions_split_or_partially_assigned': 0,
                 'normal_regions_assigned': 0}
        for where in ('within', 'across'):
            for relation in ('same', 'distinct'):
                stats[where+'_'+relation+'_tumour_pairs'] = 0
                stats[where+'_'+relation+'_tumour_pairs_grouped'] = 0
        seen = []
        for section, identity, spots in regions:
            values, counts = np.unique(labels[spots], return_counts=True)
            i = counts.argmax()
            concentrated = 5 * counts[i] >= 4 * len(spots)
            group = int(values[i]) if concentrated else -1
            if identity == 0:
                stats['normal_regions_assigned'] += int(group >= 0)
                continue
            if not concentrated:
                stats['tumour_regions_split_or_partially_assigned'] += 1
            elif group < 0:
                stats['tumour_regions_unassigned'] += 1
            for other_section, other_id, other_group in seen:
                where = 'within' if section == other_section else 'across'
                relation = 'same' if identity == other_id else 'distinct'
                field = where+'_'+relation+'_tumour_pairs'
                stats[field] += 1
                stats[field+'_grouped'] += int(group >= 0 and group == other_group)
            seen.append((section, identity, group))
        result[name] = stats
    return result

def stage_measurements(output_dir, size, truth, sections=None, arrays=None, matched_by_stage=None):
    """Score optional intermediate labels separately from the deployed partition."""
    measured = {}
    for name in ('proposed', 'linked', 'joined', 'admitted', 'confirmed'):
        path = Path(output_dir)/('trace-'+name+'.npz')
        if not path.is_file():
            continue
        try:
            labels, unused = read_output(path, size)
        except (ValueError, OSError, EOFError, zipfile.BadZipFile):
            continue
        if unused.any():
            continue
        if arrays is not None:
            arrays[name] = labels
        row = {'groups': int(len(np.unique(labels[labels>=0])))}
        if truth is not None:
            if matched_by_stage is None:
                score = _partition_counts(truth, labels, unused)
            else:
                ids = set()
                score = _partition_counts(truth, labels, unused, matched_ids=ids)
                matched_by_stage[name] = ids
            row.update(truth=int(score['truth']), matched=int(score['matched']))
            if 'pure_mask' in truth and 'clone_labels' in truth:
                row['background']=background_counts(truth,labels)
                row['background']['matches_achievable_by_joining_whole_groups']=achievable_by_joining_groups(truth,labels,score['matched'])
        if sections is not None:
            row['section_linkage']=section_linkage_counts(labels,sections,truth)
        measured[name] = row
    return measured


def supplied_reference_violation(labels, reported, supplied):
    """Distinguish a public donor-mask error from assigning a donor to a clone."""
    if not supplied.any():
        return None
    added = int(np.count_nonzero(reported & ~supplied))
    assigned = int(np.count_nonzero(labels[supplied] >= 0))
    if not (added or assigned):
        return None
    return {'extra_reported_normals': added, 'supplied_spots_in_clones': assigned,
            'cases': 1, 'groups_in_unmodified_labels': int(len(np.unique(labels[labels >= 0])))}


def membership_truth(case, spots):
    with open_array_manifest(case['truth_manifest']) as (_, values):
        truth = {k: values[k] for k in ('clone_ids', 'wgd_clone')}
        for k in ('clone_labels', 'pure_mask'):
            truth[k] = _align(values['spot_ids'], values[k], spots)
    return truth

def candidate_error_frame(lines, source):
    """Locate the deepest recorded frame in the exact authored module."""
    error_types = ('ValueError', 'TypeError', 'IndexError', 'KeyError', 'AttributeError',
                   'NameError', 'UnboundLocalError', 'ZeroDivisionError', 'RuntimeError')
    if not lines or 'Traceback (most recent call last):' not in lines:
        return None
    kind = lines[-1].split(':', 1)[0]
    if kind not in error_types:
        return None
    code = source.decode('utf-8').splitlines()
    frames = []
    for entry in reversed(lines):
        if entry == 'Traceback (most recent call last):':
            break
        frame = re.fullmatch(r'\s*File "/work/partition_head\.py", line ([1-9][0-9]*), in ([A-Za-z_][A-Za-z_0-9]*|<module>)', entry)
        if frame:
            line = int(frame[1])
            if 1 <= line <= len(code):
                frames.append(dict(line=line, function=frame[2], statement=code[line-1].strip()[:240]))
                if len(frames) == 3:
                    break
    if not frames:
        return None
    fault = dict(frames[0], exception=kind)
    if len(frames) > 1:
        fault['callers'] = list(reversed(frames[1:]))
    return fault


def final_repair_source(generation):
    """Spend at most one final repair when no setting of this idea ever executed successfully."""
    if not generation or any(row['scored'] for t in generation for row in t['score']['results'].values()):
        return None
    first = generation[0]
    faults = first['score'].get('candidate_runtime_faults', [])
    planned = sum(row['planned'] for row in first['score']['results'].values())
    if faults and planned > 0 and faults[0]['cases'] == planned:
        return first
    return None


def partition_fingerprint(labels):
    """Identify a spot partition independently of the names given to its groups."""
    assigned = labels >= 0
    normalized = np.full(labels.shape, -1, dtype='<i8')
    if assigned.any():
        _, first, inverse = np.unique(labels[assigned], return_index=True, return_inverse=True)
        by_first_spot = np.empty(len(first), dtype=np.int64)
        by_first_spot[np.argsort(first)] = np.arange(len(first))
        normalized[assigned] = by_first_spot[inverse.reshape(-1)]
    return sha256(normalized.tobytes()).hexdigest()


def _output_index(rows, source):
    index = {}
    ambiguous = set()
    for row in rows:
        if row.get('status') != 'scored' or row.get('module_sha256') != source:
            continue
        fields = ('observation_sha256', 'input_sha256', 'labels_sha256', 'reference_sha256')
        if not all(isinstance(row.get(k), str) and re.fullmatch('[0-9a-f]{64}', row[k]) for k in fields):
            continue
        pair = (row['observation_sha256'], row['input_sha256'])
        value = (row['labels_sha256'], row.get('partition_sha256'), row['reference_sha256'], row.get('groups'))
        if pair in index and index[pair] != value:
            ambiguous.add(pair)
        index[pair] = value
    return {k: v for k, v in index.items() if k not in ambiguous}


def _compare_outputs(earlier, current):
    shared = earlier.keys() & current.keys()
    if not shared:
        return None
    same = different = unresolved = same_ref = identical = 0
    for pair in shared:
        raw_a, partition_a, ref_a, groups_a = earlier[pair]
        raw_b, partition_b, ref_b, groups_b = current[pair]
        shared_reference = ref_a == ref_b
        shared_membership = raw_a == raw_b or (partition_a is not None and partition_a == partition_b)
        same_ref += int(shared_reference)
        if shared_membership:
            same += 1
            identical += int(shared_reference)
        elif (partition_a is not None and partition_b is not None) or (
                groups_a is not None and groups_b is not None and groups_a != groups_b):
            different += 1
        else:
            # Older receipts have only an ID-sensitive hash. Renaming groups can change it.
            unresolved += 1
    return dict(paired_inputs=len(shared), same_membership=same, changed_membership=different,
                relabeling_unresolved=unresolved, same_reference=same_ref, both_unchanged=identical)


def _trial_output_index(source, folder):
    if not folder:
        return {}
    paths = [p for p in Path(folder).glob('receipt-*.json') if p.is_file() and not p.is_symlink()]
    return _output_index((json.loads(p.read_bytes()) for p in paths), source)


def compare_development_finalists(completed, holdout, deadline, measure_one):
    ranked = sorted(completed, key=lambda trial: score_study(trial['score']), reverse=True)
    leader = ranked[0]
    if len(ranked) < 2 or not holdout:
        return leader, None, None
    finalists = ranked[:2]
    pilot_inputs = []
    for trial in finalists:
        index = _trial_output_index(trial['head']['source_sha256'], trial.get('measurement_root'))
        if not index or len(index) != sum(r['scored'] for r in trial['score']['results'].values()):
            return leader, None, None
        pilot_inputs.append(index.keys())
    if pilot_inputs[0] != pilot_inputs[1]:
        return leader, None, None
    remaining = deadline.remaining() if deadline is not None else None
    if remaining is not None:
        estimate = 0.
        for trial in finalists:
            times = trial['score'].get('execution_seconds', {})
            for _, mode in holdout:
                seconds = times.get(mode, {}).get('maximum', 0)
                if seconds <= 0:
                    return leader, None, None
                estimate += seconds
        if remaining <= 2 * estimate:
            return leader, None, None
    expected = defaultdict(int)
    for _, mode in holdout:
        expected[mode] += 1
    measurements = {}
    references = []
    ranks = []
    log = {'status': 'incomplete', 'pilot_inputs': len(pilot_inputs[0]),
           'pilot_leader': leader['head']['source_sha256'], 'finalists': []}
    for trial in finalists:
        if deadline is not None and deadline.remaining() is not None and deadline.remaining() <= 0:
            break
        source = trial['head']['source_sha256']
        result = measure_one(trial)
        measurements[source] = result
        details = {'source': source, 'pilot_rank': score_study(trial['score'])}
        log['finalists'].append(details)
        if score_study(result) is None or {k: r['planned'] for k, r in result['results'].items()} != dict(expected):
            break
        inputs = _trial_output_index(source, result.get('measurement_root')).keys()
        if len(inputs) != len(holdout) or inputs & pilot_inputs[0]:
            break
        references.append(inputs)
        fields = ('planned', 'scored', 'matched', 'truth', 'groups', 'called')
        pooled = {
            mode: {field: pilot[field] + result['results'][mode][field] for field in fields}
            for mode, pilot in trial['score']['results'].items()
        }
        rank = score_study({'results': pooled})
        details.update(additional_rank=score_study(result), pooled_rank=rank)
        ranks.append(rank)
    if len(ranks) == 2 and references[0] == references[1]:
        # Stable on ties. A candidate can advance only after both ran on exactly the same new inputs.
        leader = finalists[max(range(2), key=ranks.__getitem__)]
        log.update(status='paired', additional_inputs=len(references[0]), selected=leader['head']['source_sha256'])
    return leader, measurements.get(leader['head']['source_sha256']), log


def development_output_changes(route, trials, chosen):
    """Describe actual outputs at the next author handoff. Only aggregate counts enter its prompt."""
    chosen_source = chosen['head']['source_sha256']
    records = {t['head']['source_sha256']: t for t in [chosen, *trials[-3:]]}
    snapshots = {}
    for source, trial in records.items():
        snapshots[source] = _trial_output_index(source, trial.get('measurement_root'))
    comparisons = []
    def add(earlier_source, earlier, current_source):
        if earlier_source == current_source:
            return
        counts = _compare_outputs(earlier, snapshots.get(current_source, {}))
        if counts:
            comparisons.append(dict(earlier=earlier_source, current=current_source, **counts))
    if route == 'parent':
        evidence = Path(__file__).resolve().parents[1]/'evidence'
        packet_path = evidence/'parent-membership-seed.json'
        if packet_path.is_file():
            packet = json.loads(packet_path.read_bytes())
            path = evidence/'parent-development-output-index.json'
            binding = packet.get('development_output_index_sha256')
            if binding and path.is_file() and not path.is_symlink():
                raw = path.read_bytes()
                if sha256(raw).hexdigest() == binding:
                    index = json.loads(raw)
                    if index['source'] == packet['source']:
                        add(packet['source'], _output_index(index['rows'], packet['source']), chosen_source)
    for source in records:
        add(chosen_source, snapshots.get(chosen_source, {}), source)
    if not comparisons:
        return None
    return {
        'comparisons': comparisons,
        'question': 'These are paired development observations with the same submitted inputs. If a new source returned identical groups and reference on every paired case, trace whether the new decision was reached, whether it accepted or rejected any region, and whether later steps erased the change. In the next comparison keep a measured control and investigate the first inactive or damaging decision. If every measured case is unchanged, verify on other development seeds before claiming an improvement. A different partition alone does not establish a better partition.'
    }


def run_case(case, condition, source, out, image, limits, timeout):
    out=Path(out);out.mkdir()
    workspace=out/'workspace'
    inputs=export_candidate_inputs(case['observation_manifest'], workspace, io_contract='npz_multimodal_v2',
                                   output_resolution='bin', genes_per_bin=25)
    observed_reference_count=prepare_reference_input(inputs, condition)
    submitted_input_sha256=sha256(inputs.read_bytes()).hexdigest()
    (workspace/'partition_head.py').write_bytes(source)
    (workspace/'partition_driver.py').write_text(DRIVER)
    registry=EnvironmentRegistry(out/'environments.json')
    registry.register(EnvironmentSpec(id='partition-research',kind='docker',image=image,**validate_execution_limits(limits)))
    runner=JobRunner(out/'jobs',registry)
    job=runner.submit_job('partition-research',workspace,'partition_driver.py',
                          args=['--input','{workspace}/'+inputs.name,'--output','{output}/labels.npz'],
                          expected_artifacts=['labels.npz'],job_id='membership',timeout=timeout,measure_resources=True)
    artifact=out/'application.json'
    execution={'scope':'membership-only development', 'status':job['status'],'job':job,
               'candidate_sha256':sha256(source).hexdigest(),'image':image}
    write_json(artifact,execution)
    job=runner.wait_until_terminal(job['id'],observation_seconds=min(30,timeout+15))
    write_json(artifact,{**execution,'status':job['status'],'job':job})
    row={'status':job['status'],'job_id':job['id'],'elapsed_seconds':job.get('elapsed_seconds')}
    row['input_sha256']=sha256(inputs.read_bytes()).hexdigest()
    row['observed_reference_spots']=observed_reference_count
    if row['input_sha256']!=submitted_input_sha256:
        raise ValueError('Membership input changed during execution')
    row['observation_sha256']=sha256(Path(case['observation_manifest']).read_bytes()).hexdigest()
    row['module_sha256']=sha256(source).hexdigest()
    if job['status']!='completed':
        log=Path(job['log_path'])
        if log.is_file():
            lines=log.read_text(errors='replace').splitlines()
            row['error']=next((line[-280:] for line in reversed(lines) if 'Error:' in line),'Candidate execution failed')
            if job['status'] == 'failed':
                frame = candidate_error_frame(lines, source)
                if frame is not None:
                    row['candidate_fault'] = frame
        return row
    with np.load(inputs,allow_pickle=False) as obs:
        spot=obs['spot_ids']; supplies=obs['reference_mask'].astype(bool)
        sections=obs['section_ids']
    try:
        labels,reference=read_output(Path(job['output_dir'])/'labels.npz',len(spot))
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as problem:
        return {**row,'status':'invalid_output','error':str(problem)[:280]}
    violation = supplied_reference_violation(labels, reference, supplies)
    if violation is not None:
        if condition == 'supplied' and violation['supplied_spots_in_clones'] == 0:
            # A developmental diagnostic of the unmodified labels. This invalid output
            # never contributes matches, precision or rank to the study.
            diagnostic = _partition_counts(membership_truth(case, spot), labels, supplies)
            violation.update(mask_only_cases_with_truth=1,
                             mask_only_label_matches=int(diagnostic['matched']),
                             mask_only_truth=int(diagnostic['truth']))
        return {**row, 'status': 'invalid_output', 'reference_contract': violation,
                'error': 'Supplied normal spots entered a tumour clone or a new reference was asserted'}
    row.update(labels_sha256=sha256(labels.tobytes()).hexdigest(),reference_sha256=sha256(reference.tobytes()).hexdigest())
    row['partition_sha256'] = partition_fingerprint(labels)
    row.update(status='scored',groups=int(len(np.unique(labels[labels>=0]))),truth=0,matched=0)
    truth=None
    returned_matches=set()
    if condition in ('supplied','inferred'):
        truth = membership_truth(case, spot)
        row['background']=background_counts(truth,labels,reference)
        row['background'].update(fitted_reference_counts(job['output_dir'],reference,truth))
        scores=_partition_counts(truth,labels,reference,matched_ids=returned_matches)
        row['background']['matches_achievable_by_joining_whole_groups']=achievable_by_joining_groups(truth,labels,scores['matched'])
        row.update(truth=int(scores['truth']),matched=int(scores['matched']),failure_location=outcome_counts(truth,labels))
    row['section_linkage']=section_linkage_counts(labels,sections,truth)
    traces = {}
    stage_matches = {}
    row['membership_stages']=stage_measurements(job['output_dir'],len(spot),truth,sections,arrays=traces,
                                               matched_by_stage=stage_matches)
    if truth is not None:
        row['paired_stage_changes'] = paired_stage_changes(
            {**stage_matches, 'returned': returned_matches}, {**traces, 'returned': labels}, truth)
    if truth is not None and 'proposed' in traces:
        proposed = traces.pop('proposed')
        row['proposal_transitions'] = proposal_transition_counts(proposed, {**traces, 'returned': labels}, sections, truth)
    return row


def reserved_cases(wgd_panel, cna_panel):
    """Reserve complete development seeds outside every pilot tissue."""
    from .partition_pilot import examples
    if wgd_panel.get('split')!='development' or cna_panel.get('split')!='development':
        return []
    positives,negatives=examples(wgd_panel,cna_panel)
    seen={case['seed'] for case in positives+negatives}
    grouped=[(c,c['reference_mode']) for c in wgd_panel['cases']
             if c['stratum']=='distributional' and c['seed'] not in seen]
    grouped.extend((c,c['scenario']+'_'+mode) for c in cna_panel['cases']
                   if c['seed'] not in seen and c['scenario'] in ('no_cna','transcriptional')
                   for mode in ('supplied','inferred'))
    kinds={mode for _,mode in grouped}
    return grouped if kinds=={'supplied','inferred','no_cna_supplied','no_cna_inferred','transcriptional_supplied','transcriptional_inferred'} else []


def measure(head, wgd_panel, cna_panel, out, image, limits, timeout, deadline=None, cases=None):
    from .partition_pilot import examples
    if cases is None:
        positives,negatives=examples(wgd_panel,cna_panel)
        cases=[(c,c['reference_mode']) for c in positives]+[(c,c['scenario']+'_'+m) for c in negatives for m in ('supplied','inferred')]
    source=load_source(head)
    totals={key:dict(planned=0,scored=0,matched=0,truth=0,groups=0,called=0) for key in ('supplied','inferred','no_cna_supplied','no_cna_inferred','transcriptional_supplied','transcriptional_inferred')}
    stage_totals={key:{} for key in totals}
    transition_totals = {}
    admission_totals = {}
    link_totals={key:defaultdict(int) for key in totals}
    background_totals={key:defaultdict(int) for key in ('supplied','inferred')}
    reasons={key:defaultdict(int) for key in ('supplied','inferred')}
    errors=defaultdict(int)
    fault_counts = defaultdict(int)
    caller_counts = defaultdict(lambda: defaultdict(int))
    reference_errors = defaultdict(lambda: defaultdict(int))
    time_by_condition=defaultdict(list)
    for i,(c,key) in enumerate(cases):
        limit=timeout
        if deadline is not None:
            remaining=deadline.remaining()
            if remaining is not None and remaining<=0:
                totals[key]['planned']+=1
                errors['Research deadline expired before this case']+=1
                continue
            if remaining is not None:limit=min(timeout,max(1,int(remaining)))
        row=run_case(c,key,source,Path(out)/('case-'+str(i)),image,limits,limit)
        write_json(Path(out)/('receipt-'+str(i)+'.json'),row)
        aggregate=totals[key];aggregate['planned']+=1
        if row['status']=='scored':
            if row.get('elapsed_seconds') is not None:time_by_condition[key].append(float(row['elapsed_seconds']))
            aggregate['scored']+=1;aggregate['called']+=int(row['groups']>0)
            for field in ('groups','matched','truth'):aggregate[field]+=row[field]
            for name,metrics in row.get('membership_stages',{}).items():
                stage=stage_totals[key].setdefault(name,dict(cases=0,groups=0,truth=0,matched=0,called=0))
                stage['cases']+=1
                stage['called']+=int(metrics['groups']>0)
                for field in ('groups','truth','matched'):stage[field]+=metrics.get(field,0)
                for field,count in metrics.get('background',{}).items():stage[field]=stage.get(field,0)+count
                for field,count in metrics.get('section_linkage',{}).items():stage[field]=stage.get(field,0)+count
            for transition, metrics in row.get('paired_stage_changes', {}).items():
                target = admission_totals.setdefault(key, {}).setdefault(transition, {})
                for metric, count in metrics.items():
                    target[metric] = target.get(metric, 0) + count
            for transition, counts in row.get('proposal_transitions', {}).items():
                target = transition_totals.setdefault(key, {}).setdefault(transition, {})
                for field, count in counts.items():
                    target[field] = target.get(field, 0) + count
            for field,count in row.get('section_linkage',{}).items():link_totals[key][field]+=count
            for field,count in row.get('background',{}).items():background_totals[key][field]+=count
            for name,n in row.get('failure_location',{}).items():reasons[key][name]+=n
        else:
            errors[row.get('error') or row['status']]+=1
            if 'candidate_fault' in row:
                frame = row['candidate_fault']
                identity = (frame['line'], frame['function'], frame['exception'], frame['statement'])
                fault_counts[identity] += 1
                callers = tuple((c['line'], c['function'], c['statement']) for c in frame.get('callers', ()))
                if callers:
                    caller_counts[identity][callers] += 1
            for field, count in row.get('reference_contract', {}).items():
                reference_errors[key][field] += count
    faults = []
    for identity, count in sorted(fault_counts.items(), key=lambda item: (-item[1], item[0]))[:4]:
        line, function, exception, statement = identity
        fault = dict(line=line, function=function, exception=exception, statement=statement, cases=count)
        paths = sorted(caller_counts[identity].items(), key=lambda item: (-item[1], item[0]))[:2]
        if paths:
            fault['calling_paths'] = [
                dict(cases=n, callers=[dict(line=i, function=f, statement=s) for i, f, s in path])
                for path, n in paths
            ]
        faults.append(fault)
    return dict(scope='development only, membership and inferred reference, no CNA/WGD qualification',
                source_sha256=head['source_sha256'],measurement_root=str(Path(out).resolve()),results=totals,membership_stages=stage_totals,paired_stage_changes=admission_totals,proposal_transitions=transition_totals,background={k:dict(v) for k,v in background_totals.items()},
                candidate_runtime_faults=faults,
                reference_contract={k:dict(v) for k,v in reference_errors.items()},
                section_linkage={k:dict(v) for k,v in link_totals.items()},execution_seconds={k:dict(median=float(np.median(v)),maximum=max(v)) for k,v in time_by_condition.items()},failure_location={k:dict(v) for k,v in reasons.items()},errors=dict(errors))


GUIDANCE = """The two routes may perform a bounded membership-only development study before proposing the complete algorithm. A model-authored partition function and its measured counts are available to the builder when this study succeeds. Consider its source and precision, recall, negative calls and execution failures. If a model-authored module recovered clones, give the full CLI a fair comparison: exercise its actual measured memberships through your implementation of the shared reference, CNA and per-clone WGD path. You can compare a faithful membership path against a refit using the ordinary default and the existing --partition-alternative experiment. Neither path is automatically correct. If integration changes many spots or loses matches relative to the same module on the same inputs, identify the first conversion, eligibility, reference, grouping or output step that changed them and test a targeted correction. Preserve gains on positive tissue only when negative behavior also supports them. Run or reason through at least one nonempty predicted clone end to end; verify concrete return shapes and types from segmentation to the per-clone WGD serializer. A no-clone-only execution cannot exercise that interface. Verify that neighborhood and scale estimation agree with the actual implementation when spot coordinates repeat, when more donors tie at a distance cutoff than the neighborhood size, and when distinct sampled positions coexist with many zero distances. Keep the spatial behavior reproducible under input row permutations if the specification promises that property. Use stable identifiers only for bookkeeping where appropriate; they carry no biological information. The full candidate must apply its own consistent normal calibration, CNA estimation, group membership and clone-level WGD readout. Verify measured modules through the normal CLI before crediting the complete algorithm. The study does not supply simulation truths or guarantee that any grouping should be retained."""

def score_study(result):
    rows=result['results']
    if any(r['planned']!=r['scored'] or r['planned']==0 for r in rows.values()):
        return None
    def f1(row):
        return 2*row['matched']/max(1,row['truth']+row['groups'])
    observed=[1-r['called']/r['planned'] for k,r in rows.items() if k not in ('supplied','inferred')]
    specificity=min(observed)
    a,b=f1(rows['supplied']),f1(rows['inferred'])
    # Supplied-reference work has priority, with inferred-reference F1 contributing
    # before tie-breaking. Frozen scientific acceptance is evaluated separately.
    paired_f1=(2*a+b)/3
    return (paired_f1*(.5+.5*specificity),specificity,a,b)


def author(provider, out, prompt):
    from .workers import _worker_request
    response=_worker_request(provider,[{'role':'user','content':prompt}],
                              role='developer',instructions=TASK)
    out=Path(out)
    if response.tool_calls:
        return {'status':'invalid_source','error':'Expected one JSON text artifact'}
    (out/'model-response.txt').write_text(response.text)
    try:
        base = None
        if 'edits' in response_object(response.text):
            context = json.loads(prompt)
            supplied = context.get('previous_source') or context.get('previous_parent_membership', {}).get('implementation')
            if not isinstance(supplied, str) or context.get('editable_base_sha256') != sha256(supplied.encode()).hexdigest():
                raise ValueError('No matching base was made available to this lane and request')
            base = supplied.encode()
        head=authored_response(out,response,base_source=base)
    except SyntaxError as exc:
        # Only an already bounded primary response reaches Python syntax validation.
        _, source, _ = response_policy(response.text, base_source=base)
        data = source.encode()
        rejected = out/'invalid-partition.txt'
        rejected.write_bytes(data)
        return {'status': 'invalid_source', 'error': str(exc)[:400],
                'syntax_draft': {'path': str(rejected), 'sha256': sha256(data).hexdigest(),
                                 'line': exc.lineno, 'message': exc.msg}}
    except (TypeError,ValueError) as exc:
        return {'status':'invalid_source','error':str(exc)[:400]}
    head.update(status='authored',response_text_sha256=sha256(response.text.encode()).hexdigest())
    return head



def ambiguous_reference_feedback(score):
    """Ask for a controlled reference comparison when a fitted background absorbs tumour spots."""
    row = score.get('results', {}).get('inferred', {})
    stages = score.get('membership_stages', {}).get('inferred', {})
    background = score.get('background', {}).get('inferred', {})
    tumour = background.get('pure_tumour', 0)
    fitted = background.get('pure_tumour_in_fitted_reference', 0)
    if not row.get('planned') or row.get('scored') != row['planned'] or not tumour or 2 * fitted <= tumour:
        return None
    # An actual assembled partition can recover identities that no individual small piece matches.
    stage = next((name for name in ('joined', 'linked')
                  if stages.get(name, {}).get('cases') == row['scored'] and
                  stages[name].get('matched', 0) > 2 * row.get('matched', 0)), None)
    if stage is None:
        if row.get('groups') != 0 or not stages.get('proposed', {}).get('matched'):
            return None
        stage = 'proposed'
    return {
        'stage': stage, 'matched_before_confirmation': stages[stage]['matched'],
        'returned_matches': row.get('matched', 0), 'true_groups': row['truth'],
        'returned_groups': row['groups'], 'pure_tumour_spots_in_fitted_background': fitted,
        'pure_tumour_spots_evaluated': tumour,
        'question': (
            'Your measured groups lose identities after the reported intermediate stage. A large share of tumour '
            'spots contributed to the fitted background; a trace can include the union of several plausible fits. '
            'Separate three decisions: evidence that a tissue has CNA, evidence that two populations differ, '
            'and evidence that a particular population is normal. Hold the region membership and linkage fixed '
            'in one comparison. If several plausible backgrounds are used, measure whether their scores actually '
            'distinguish them and how much membership requires agreement from all of them. Compare a different '
            'observation-based way to orient or combine hypotheses with your present rule, including abstention. '
            'Retain a separately tested way to reject transcriptional-only domains. Report the change to returned '
            'matches, total groups, and both negative controls. Choose and implement the estimator yourself.'
        ),
    }


def admission_feedback(score):
    """Summarize measured stage losses when the same mode also calls transcription-only tissues."""
    evidence = {}
    for mode in ('supplied', 'inferred'):
        stages = score.get('membership_stages', {}).get(mode, {})
        results = score.get('results', {})
        positive = results.get(mode, {})
        negative = results.get('transcriptional_' + mode, {})
        if (not negative.get('called') or negative.get('scored') != negative.get('planned')
                or not positive.get('planned') or positive.get('scored') != positive['planned']):
            continue
        losses = {}
        stages = {**stages, 'returned': {**positive, 'cases': positive['scored']}}
        observed = [stage for stage in ('proposed', 'linked', 'joined', 'admitted', 'confirmed', 'returned')
                    if stages.get(stage, {}).get('cases') == positive['planned']]
        for before, after in zip(observed, observed[1:]):
            left, right = stages.get(before, {}), stages.get(after, {})
            if (left.get('cases') != positive['planned'] or right.get('cases') != positive['planned']
                    or left.get('truth') != positive['truth'] or right.get('truth') != positive['truth']):
                continue
            if left.get('matched', 0) <= right.get('matched', 0):
                continue
            losses[before + '_to_' + after] = {
                label: {key: data[key] for key in ('groups', 'matched', 'pure_tumour_in_clones', 'pure_normal_in_clones') if key in data}
                for label, data in ((before, left), (after, right))}
        if losses:
            evidence[mode] = dict(positive_tissues=positive['planned'], truth=positive['truth'],
                                  stage_comparisons=losses,
                                  transcriptional_tissues=negative['scored'], transcriptional_false_calls=negative['called'])
            measured_pairs = score.get('paired_stage_changes', {}).get(mode, {})
            paired = {name: counts for name, counts in measured_pairs.items()
                      if name in losses and counts.get('cases') == positive['planned'] and counts.get('lost', 0)}
            if paired:
                evidence[mode]['paired_stage_changes'] = paired
    if not evidence:
        return None
    return {'source': score.get('source_sha256'), 'by_reference': evidence,
            'research_question': (
                'Your own stage traces lose matched clones and still call transcription-only regions. '
                'Compare the scientific admission rule while holding the proposed memberships fixed, '
                'then compare membership formation or reassignment while holding the scientific check fixed. '
                'Consider testing whether genomic contrasts learned on one set of ordered regions recur on '
                'separate genes or chromosome blocks, relative to the observed normal or inferred background. '
                'Use paired_stage_changes, when available, to distinguish whole tissues left without groups from '
                'partial group losses. Compare tissue-wide rejection, any exception for one group, and '
                'independent region evidence separately. Quantify both lost recovery and extra predicted groups '
                'when a veto is relaxed; a higher match count alone can mask fragmentation. Compare a '
                'specific replacement for the one-group exception if it admits transcriptional tissue. Test '
                'whether it can retain weak true groups without accepting a shared expression program. '
                'Use different development seeds to check whether a gain survives the pilot. '
                'Design your own evidence and group-count selection. Report matched and predicted groups on '
                'positive development tissues and false calls on both kinds of negative controls. The evaluator '
                'provides aggregate feedback only; deployment has no truth labels.')}


def paired_stage_changes(matched_by_stage, traces, truth):
    if truth is None:
        return {}
    pure = np.asarray(truth['pure_mask'], dtype=bool)
    true_labels = np.asarray(truth['clone_labels'])
    observed = [name for name in ('proposed', 'linked', 'joined', 'admitted', 'confirmed', 'returned')
                if name in matched_by_stage and name in traces]
    changes = {}
    for start, end in zip(observed, observed[1:]):
        before, after = matched_by_stage[start], matched_by_stage[end]
        lost = before - after
        assigned = traces[end] >= 0
        lost_spots = pure & np.isin(true_labels, list(lost))
        changes[start + '_to_' + end] = {
            'cases': 1, 'lost': len(lost), 'gained': len(after - before), 'retained': len(after & before),
            'lost_in_tissues_with_no_groups_after': 0 if np.any(assigned) else len(lost),
            'pure_spots_of_lost_clones': int(np.sum(lost_spots)),
            'those_spots_still_assigned': int(np.sum(lost_spots & assigned)),
        }
    return changes


def early_development_cases(trial, wgd, cna, deadline):
    """Recheck one-sided failures or measured stage losses with persistent transcriptional calls before the last design."""
    score = trial['score']
    if score_study(score) is None:
        return []
    matches = [score['results'][mode]['matched'] for mode in ('supplied','inferred')]
    rows = score['results']
    recovery_and_false_calls = any(
        rows[mode]['matched'] < rows[mode]['truth']
        and rows.get('transcriptional_' + mode, {}).get('called', 0) > 0
        for mode in ('supplied', 'inferred')
    )
    if not max(matches) or (min(matches) and not recovery_and_false_calls):
        return []
    cases = reserved_cases(wgd, cna)
    if not cases:
        return []
    remaining = deadline.remaining() if deadline is not None else None
    if remaining is not None:
        times = score.get('execution_seconds', {})
        seconds = sum(times.get(mode,{}).get('maximum',0) for _,mode in cases)
        # Preserve the existing authoring budget when there is no time to run the extra inputs.
        if seconds <= 0 or remaining <= 2 * seconds:
            return []
    return cases


def development_confirmation(record, head, cases):
    """Return a complete matching prior receipt only for the same source and development inputs."""
    if not record or record['source'] != head['source_sha256']:
        return None
    identity = [(c['observation_manifest'], mode) for c,mode in cases]
    if identity != record['case_identity'] or score_study(record['measurement']) is None:
        return None
    return dict(record['measurement'], reused_from=record['stage'])

def study(route, tag, provider, stage, budget_for, wgd, cna, image, limits, timeout, deadline):
    if route not in ('parent','denovo'):
        raise ValueError('Unknown partition study route')
    trials=[]
    prior_error=None
    syntax_draft=None
    early_check=None
    generation = []
    for number in (1,2,3,10):
        repair = final_repair_source(generation) if number == 10 else None
        syntax_repair = syntax_draft if not trials else None
        if number == 10 and ((repair is None and not syntax_repair) or (deadline is not None and deadline.remaining() is not None and deadline.remaining() <= 0)):
            break
        generation = []
        context={'scope':'blind membership development','route':route,
                 'goal':'Find genuine clone boundaries, especially with supplied normals. Test the inferred-normal case and negative tissue as well.'}
        if route=='parent':
            prior_path=Path(__file__).resolve().parents[1]/'evidence'/'objective-scale-development.json'
            context['parent_prior_evidence']=json.loads(prior_path.read_bytes())
            context['parent_background_evidence']=json.loads((prior_path.parent/'partition-background-development.json').read_bytes())
            if not trials:
                prior=json.loads((prior_path.parent/'parent-membership-seed.json').read_bytes())
                code=(prior_path.parent/'parent-membership-seed.py').read_bytes()
                if sha256(code).hexdigest()!=prior['source']:
                    raise ValueError('Prior parent membership source differs from its measured development results')
                context['previous_parent_membership']={key:prior[key] for key in ('source','method','results','failure')}
                context['previous_parent_membership']['implementation']=code.decode()
                context['previous_parent_membership']['instruction']=(
                    'This optional starting point is a complete earlier model-authored membership program. '
                    'Keep its working decisions only when justified, and investigate the first measurable loss. '
                    'You may replace it; submit your own complete new source and compare its operating points.')
            context['design_question']='How can a full-population cut resolve broad regions with weak but coherent differences, while preventing a shared regulatory signal from producing several tumour clones?'
        else:
            context['design_question']='How can a multiscale geometric and genomic representation decide which boundaries to keep, even when provisional reference estimates are uncertain?'
        if prior_error:
            context['source_submission_issue']=prior_error
        if trials:
            eligible=[t for t in trials if score_study(t['score']) is not None]
            prior=max(eligible,key=lambda t:score_study(t['score'])) if eligible else trials[-1]
            changed = development_output_changes(route, trials, prior)
            if changed is not None:
                context['paired_output_changes'] = changed
            faults = prior['score'].get('candidate_runtime_faults', [])
            if faults and not any(row['scored'] for row in prior['score']['results'].values()):
                context['repair_evidence'] = {
                    'source': prior['head']['source_sha256'], 'failures': faults,
                    'errors': prior['score'].get('errors', {}),
                    'question': 'Trace the actual failing calls from the caller into the helper. Verify the argument contracts and dimensions at each call site, including other uses of the same helper. Rerun the repaired scientific hypothesis before interpreting its performance.'
                }
            admission = admission_feedback(prior['score'])
            if admission is not None:
                context['membership_and_admission_evidence'] = admission
            incident = ambiguous_reference_feedback(prior['score'])
            if incident is not None:
                context['reference_fit_control'] = incident
            context['policy_comparisons']=[dict(source=t['head']['source_sha256'],method=t['head']['method'],results=t['score']['results']) for t in trials]

            context.update(previous_source=load_source(prior['head']).decode(),previous_scores=prior['score'],
                           task='Revise the actual partition function at the first observed failure. Keep successful membership boundaries when testing how to reject null tissue.')
        if repair is not None:
            context = dict(scope='current-lane repair of an unmeasurable research module', route=route,
                           previous_source=load_source(repair['head']).decode(),
                           original_method=repair['head']['method'],
                           runtime_fault=repair['score']['candidate_runtime_faults'][0],
                           measured_errors=repair['score']['errors'],
                           task='Your own last submitted program failed at this source line on every pilot input. Correct the numerical or interface error while preserving your grouping hypothesis. Return one complete executable source and its method, without extra comparison settings. All existing research and input restrictions apply. No performance is established until this source is run.')
        if syntax_repair:
            path = Path(syntax_repair['path'])
            if path.is_symlink() or path.stat().st_size > MAX_PARTITION_SOURCE_BYTES:
                raise ValueError('Invalid rejected membership draft')
            draft = path.read_bytes()
            if sha256(draft).hexdigest() != syntax_repair['sha256']:
                raise ValueError('Rejected membership draft digest differs')
            context = dict(scope='repair this lane’s own unmeasured membership source', route=route,
                           previous_source=draft.decode(),
                           syntax_error={'line': syntax_repair['line'], 'message': syntax_repair['message']},
                           task='Correct the Python syntax of this exact generated draft. You may use exact edits to the given base. It has never produced a measured result. Preserve your scientific design unless the correction requires otherwise.')
        stage_name=tag+'-partition-module-'+str(number)
        budget=budget_for(stage_name)
        if budget is None:
            break
        if number == 3 and trials:
            check_cases = early_development_cases(prior, wgd, cna, deadline)
            if check_cases:
                check_stage = tag+'-partition-module-early-development-check'
                checked = stage(check_stage, {'source':prior['head']['source_sha256'], 'split':'development',
                                'cases':[(c['observation_manifest'], mode) for c,mode in check_cases]},
                                lambda out:measure(prior['head'],wgd,cna,out,image,limits,timeout,deadline,cases=check_cases))
                early_check = {'source':prior['head']['source_sha256'], 'stage':check_stage,
                               'case_identity':[(c['observation_manifest'], mode) for c,mode in check_cases],
                               'measurement':checked}
                context['seed_disjoint_development'] = {
                    'source':early_check['source'], 'results':checked['results'],
                    'membership_and_admission_evidence':admission_feedback(checked),
                    'comparison':'Same prior source on different development seeds, before authoring this revision. '
                                 'These are training-time development checks. If a pilot gain disappears, '
                                 'try a genuinely different source of biological evidence in at least one comparison. '
                                 'Keep an executable comparison for what already worked. Evaluate both normal-reference settings and null tissue.'}
                if deadline is not None and deadline.remaining() is not None and deadline.remaining()<=0:
                    break
                budget = budget_for(stage_name)
                if budget is None:
                    break
        supplied = context.get('previous_source') or context.get('previous_parent_membership', {}).get('implementation')
        if isinstance(supplied, str) and supplied:
            context['editable_base_sha256'] = sha256(supplied.encode()).hexdigest()
        prompt=json.dumps(context,ensure_ascii=False,allow_nan=False)
        def generate(out):
            with provider.role_budget('developer',**budget):
                return author(provider,out,prompt)
        head=stage(stage_name+'-source',{'scope':TASK,'prompt':prompt,'model':provider.model},generate)
        if head.get('status')!='authored':
            prior_error=head.get('error','Missing submitted source')
            syntax_draft=head.get('syntax_draft')
            continue
        syntax_draft=None
        policy_count = 1 if number == 10 else 1+head.get('comparison_count',0)
        for index in range(policy_count):
            if index and deadline is not None and deadline.remaining() is not None and deadline.remaining()<=0:
                break
            if index==0:
                candidate=head
                prefix=stage_name
            else:
                number_id=4+2*(number-1)+(index-1)
                prefix=tag+'-partition-module-'+str(number_id)
                candidate=stage(prefix+'-source',{'from':head['source_sha256'],'response':head['response_text_sha256'],'policy':index},
                                lambda out:declared_policy(out,head,index))
            if candidate.get('status')!='authored':
                prior_error=candidate.get('error','Invalid declared comparison')
                continue
            if any(t['head']['source_sha256']==candidate['source_sha256'] for t in trials):
                prior_error='This executable policy has already been tested; submit a different decision rule.'
                continue
            score=stage(prefix+'-scores',{'head':candidate['source_sha256'],'split':'development',
                        'image':image,'scoring':'partition-only-v1'},
                        lambda out:measure(candidate,wgd,cna,out,image,limits,timeout,deadline))
            score=dict(score)
            storage=score.pop('measurement_root',None)
            record={'head':candidate,'score':score,'measurement_root':storage}
            generation.append(record)
            trials.append(record)
        ranks=[score_study(t['score']) for t in generation]
        if any(r and r[1]==1 and r[2]>=.8 and r[3]>=.7 for r in ranks):
            break
    completed=[t for t in trials if score_study(t['score']) is not None and
               any(t['score']['results'][k]['matched'] for k in ('supplied','inferred'))]
    chosen = max(completed, key=lambda trial: score_study(trial['score'])) if completed else None
    holdout = reserved_cases(wgd, cna) if chosen else []
    confirmation = None
    comparison = None
    if chosen and holdout:
        def check_finalist(trial):
            head = trial['head']
            prior = development_confirmation(early_check, head, holdout)
            if prior is not None:
                return prior
            name = tag + '-partition-finalist-' + head['source_sha256'][:16] + '-development'
            inputs = [(case['observation_manifest'], mode) for case, mode in holdout]
            return stage(name, {'source': head['source_sha256'], 'cases': inputs, 'split': 'development'},
                         lambda out: measure(head, wgd, cna, out, image, limits, timeout, deadline, cases=holdout))
        chosen, confirmation, comparison = compare_development_finalists(completed, holdout, deadline, check_finalist)
    if chosen and holdout and (confirmation is not None or deadline is None or deadline.remaining() is None or deadline.remaining()>0):
        existing = confirmation if confirmation is not None else development_confirmation(early_check, chosen['head'], holdout)
        confirmation=stage(tag+'-partition-module-selected-development-check',
                  {'source':chosen['head']['source_sha256'],'seeds':sorted({c['seed'] for c,_ in holdout}),'split':'development'},
                  lambda out:existing if existing is not None else measure(chosen['head'],wgd,cna,out,image,limits,timeout,deadline,cases=holdout))
        chosen['reserved_development']={k:confirmation[k] for k in ('results','membership_stages','background','errors')}
        if confirmation.get('proposal_transitions'):
            chosen['reserved_development']['proposal_transitions'] = confirmation['proposal_transitions']
        if 'section_linkage' in confirmation:
            chosen['reserved_development']['section_linkage']=confirmation['section_linkage']

    return {'scope':'model-authored module, separate from full candidate',
            'chosen':chosen,'trials':[{'source_sha256':t['head']['source_sha256'],'method':t['head']['method'],'score':t['score']} for t in trials],
            'last_source_issue':prior_error,'finalist_comparison':comparison}


def design_study_context(route, role, prompt, initial, result):
    """Keep fresh design independent and let the parent plan cite its own study."""
    if route not in ('parent', 'denovo') or role not in ('idea_generator', 'experiment_manager', 'code_reviewer'):
        return prompt, initial
    protocol = ('Reserve one of the two existing executable membership paths for a faithful comparison '
                'if a program authored on this lane has already recovered clones in development. '
                'Permit that comparison to keep its own proposal, tissue screen, inferred normal mask and '
                'final labels on the same observed spots. A competing estimator can use a different screen or '
                'evidence split. Specify which differences will be measured and which downstream outputs must '
                'be recomputed. Keep independent molecular tests separate from the data used to choose groups.')
    protocol += (' Plan both complete CLI paths explicitly. A registered same-lane control runs on the '
                 'original observations and exports its own final labels and normal mask. The alternative '
                 'may use its own normal selection, filtering and reassignment. Each path uses its own '
                 'single reference consistently for CNA and WGD. The paths can have different references. '
                 'A later reassignment that changes the registered labels belongs to the competing path. '
                 'Measure both on the same development inputs before choosing the ordinary entry point.')
    protocol += (' Cover both current and archived observations in the executable recipe. If the optional '
                 'spatial validity field is absent, honor the documented default on finite coordinates and preserve '
                 'any explicit false rows when present. For reference calibration, distinguish the module proposal '
                 'from the actual spot set contributing usable counts to both CNA and WGD. Demonstrate the '
                 'all-zero assay and a mixture of supported and unsupported nominal donors. Report the common '
                 'effective reference only; use the defined reference-free fallback and WGD abstention when needed. '
                 'Document any genuine change to the registered output on those edge inputs. On the paired '
                 'development inputs the controller checks the exported labels and normal reference. If independent '
                 'confirmation is claimed, ensure its evidence did not enter reference or eligibility fitting.')
    if route == 'denovo':
        return (prompt + '\n' + protocol +
                ' This is a prospective comparison. Design the primary estimator using the authorized literature. '
                'No earlier implementation or measurement is supplied during fresh design.'), initial
    chosen = result.get('chosen')
    if not chosen:
        return prompt, initial
    fields = ('planned', 'scored', 'matched', 'truth', 'groups', 'called')
    def compact(scores):
        return {mode: {k: row[k] for k in fields if k in row}
                for mode, row in scores.items()
                if mode in ('supplied', 'inferred', 'no_cna_supplied', 'no_cna_inferred',
                            'transcriptional_supplied', 'transcriptional_inferred')}
    packet = dict(scope='Current parent-lane membership module, development only. '
                        'CNA, WGD, the proposed complete CLI and qualification are unmeasured by this study.',
                  source_sha256=chosen['head']['source_sha256'],
                  method=chosen['head'].get('method', '')[:1400],
                  pilot=compact(chosen['score']['results']))
    reserved = chosen.get('reserved_development')
    if reserved and reserved.get('results'):
        packet['different_development_seeds'] = compact(reserved['results'])
    if role in ('experiment_manager', 'code_reviewer') and chosen['head'].get('origin') == 'runtime_api_generated':
        name = 'parents/measured_partition.py'
        source = load_source(chosen['head'])
        initial = {**(initial or {}), name: source.decode('utf-8')}
        packet['registered_source'] = {'path': name, 'sha256': sha256(source).hexdigest(),
                                       'entry_point': 'partition(observations)'}
        prompt += ('\nThe executable of this parent lane is attached at /parents/measured_partition.py. '
                   'Read it with current_membership_study.json. Its hash and measured pilot refer to these '
                   'exact bytes. The full developer receives the same source through the include directive. '
                   'Name its runnable CLI path in the plan; the inherited seed CLI need not already expose it.')
    text = json.dumps(packet, ensure_ascii=False, allow_nan=False)
    if 'registered_source' in packet:
        prompt += ('\nDuring proposal revision, check the registered arm against optional arrays and zero-depth '
                   'donors even when the main estimator already handles them. State how raw memberships are '
                   'retained while effective reference membership is shared by the downstream branches.')
    prompt += ('\nRead current_membership_study.json. Compare the pilot with different development seeds if '
               'available; account for positive recovery and both negative controls. ' + protocol)
    if role == 'code_reviewer':
        prompt += (' Check whether the proposed protocol actually permits the measured control to run. '
                   'A changed estimator may win; a functional control alone makes no scientific claim.')
    return prompt, {**(initial or {}), 'current_membership_study.json': text}


def registered_development_control(chosen, initial):
    """Bind a measured same-run membership module to this exact approved experiment."""
    experiment = (initial or {}).get('experiment.json')
    if not isinstance(experiment, str) or not chosen or not chosen.get('measurement_root'):
        return None
    head = chosen['head']
    score = chosen['score']
    if score_study(score) is None or not any(score['results'][m]['matched'] for m in ('supplied','inferred')):
        return None
    source_path = Path(head['source_path'])
    source_record = source_path.parent.parent/'complete.json'
    measurement_record = Path(chosen['measurement_root']).parent/'complete.json'
    if (not source_record.is_file() or not measurement_record.is_file()
            or source_record.parent.parent != measurement_record.parent.parent):
        return None
    source_bytes = source_record.read_bytes()
    measured_bytes = measurement_record.read_bytes()
    measured = json.loads(measured_bytes)['result']
    generated = json.loads(source_bytes)['result']
    code_hash = head['source_sha256']
    if (generated.get('origin') != 'runtime_api_generated' or generated.get('source_sha256') != code_hash
            or measured.get('source_sha256') != code_hash or measured.get('results') != score['results']):
        return None
    raw_evidence = (initial or {}).get('experiment-evidence.json')
    gap = json.loads(raw_evidence).get('missing_module_control', {}) if isinstance(raw_evidence, str) else {}
    lost = {}
    if gap.get('module') == code_hash:
        for mode, row in gap.get('by_reference', {}).items():
            counts = [row.get(k) for k in ('standalone','ordinary','alternative')]
            if all(type(v) is int for v in counts) and counts[0] > max(counts[1:]):
                lost[mode] = {k: row.get(k) for k in ('truth','standalone','ordinary','alternative')}
    return dict(
        kind='same-run-membership-development-control-v1',
        run=source_record.parent.parent.parent.name, source_sha256=code_hash,
        experiment_sha256=sha256(experiment.encode()).hexdigest(),
        authored_stage=source_record.parent.name, authored_stage_sha256=sha256(source_bytes).hexdigest(),
        measured_stage=measurement_record.parent.name, measured_stage_sha256=sha256(measured_bytes).hexdigest(),
        measurements=score['results'], paired_complete_program_losses=lost, require_executable_control=True,
        scope='The controller registers this same-run model-authored source as a development comparison for the identified experiment. These are standalone membership measurements. The complete program still requires its own development evaluation and scientific qualification.'
    )


def role_context(role, prompt, initial, result):
    if not result or role!='developer':
        return prompt,initial
    public={'scope':result['scope'],'last_source_issue':result['last_source_issue'],'trials':[
        {'source_sha256':trial['source_sha256'],'method':trial['method'][:240],'results':trial['score']['results']}
        for trial in result['trials']]}

    chosen=result['chosen']
    public['selected_module']=chosen['head']['source_sha256'] if chosen else None
    if result.get('finalist_comparison'):
        public['finalist_comparison'] = result['finalist_comparison']
    if chosen and chosen.get('reserved_development'):
        public['reserved_development']=chosen['reserved_development']
    if chosen:
        fit_control = ambiguous_reference_feedback(chosen['score'])
        if fit_control is not None:
            public['selected_reference_fit_control'] = fit_control
        public['selected_background_diagnosis']=chosen['score'].get('background',{})
        public['selected_cross_section_diagnosis']=chosen['score'].get('section_linkage',{})
        if chosen['score'].get('proposal_transitions'):
            public['selected_proposal_transitions'] = chosen['score']['proposal_transitions']
    prompt+='\n'+GUIDANCE+'\nSource-bound module study (only development observations):\n'+json.dumps(public,allow_nan=False)
    if chosen:
        initial={**(initial or {}),'partition_study_source.py':load_source(chosen['head']).decode()}
        registration = registered_development_control(chosen, initial)
        if registration:
            initial['partition_control_registration.json'] = json.dumps(registration, ensure_ascii=False, allow_nan=False)
            prompt += ('\nRead partition_control_registration.json alongside experiment.json. The controller registers '
                       'this exact same-lane source as a prospective runnable control for this approved experiment. '
                       'The source-stage and measurement-stage receipts identify the observations; prior complete-program '
                       'measurements are unnecessary for testing this control. Show the registered implementation in '
                       'the ordinary CLI first. Keep the competing estimator in --partition-alternative. '
                       'Do not treat this registered comparison as an external baseline. The final deployment choice '
                       'depends on the observed complete-program results.')
            if registration['paired_complete_program_losses']:
                prompt = ('Both complete CLI paths have already lost matches relative to the registered source on '
                          'the same inputs. For this measured repair the editor checks that the exact registered source '
                          'is included. Call it on the actual observations in the default CLI, preserve its groups and normal '
                          'mask through export, and compute CNA and WGD in your own complete program. A paired execution '
                          'determines whether the control really reproduced the groups. The other estimator remains open.\n' + prompt)

        prompt+='\nFor a faithful executable control, you may put the following comment alone at column zero in candidate.py: # bioalgo-include-partition '+chosen['head']['source_sha256']+'. On submission the editor replaces that line with the exact measured Python source at module scope. Place it before your adapter and after any required future imports. Inspect its global names for collisions. You own the observation adapter, the call to partition, and how the returned labels and reference feed the CNA and WGD calculations; measure their outputs against the standalone method. Use your own refit in the competing path. When a control is registered the editor checks the included source.'
        if any(chosen['score']['results'].get(mode, {}).get('matched', 0) for mode in ('supplied','inferred')):
            rows = chosen['score']['results']
            positives = ', '.join(f"{mode} {rows[mode].get('matched', 0)}/{rows[mode].get('truth', '?')} matched"
                                  for mode in ('supplied', 'inferred') if mode in rows)
            negatives = ', '.join(f"{key} {rows[key]['called']}/{rows[key]['planned']} called"
                                  for key in ('no_cna_supplied', 'no_cna_inferred', 'transcriptional_supplied',
                                              'transcriptional_inferred') if {'called', 'planned'} <= rows.get(key, {}).keys())
            prompt = (f"This lane authored and ran partition_study_source.py in this same round. Development measurements were {positives}; {negatives}. "
                      "In one complete candidate path, import the exact source through the editor directive below and call its partition function. "
                      "The shared-reference contract applies to CNA and WGD within each path. Each path may infer a different normal mask. "
                      "Use the second path for your new grouping hypothesis and compare both on the same observations. "
                      "Identify the command for each path in design.md and use actual group comparisons to select the ordinary path.\n"
                      f"# bioalgo-include-partition {chosen['head']['source_sha256']}\n" + prompt)
            prompt += ('\nA tested membership program is available in this request. In the first complete CLI, '
                       'use one of your two runnable paths as a faithful control: call that exact model-authored '
                       'partition on the original observation, return both its labels and normal mask on the original spot axis, '
                       'and compute clone-specific downstream outputs from those memberships. Keep the other path free to '
                       'test a new estimator, including a replacement that outperforms the control. Choose the ordinary path '
                       'from the development evidence and examine both types of negative tissue. '
                       'A threshold switch in a different estimator does not establish whether the tested groups survive integration. '
                       'Use the normal mask actually returned by that same path when writing the full output. '
                       'If there is no reported normal spot, supported clone memberships and their IDs can still be returned. '
                       'The existing full-output contract requires NaN for WGD on every such clone. An internal fitted '
                       'background is separate from a reported normal annotation. Do not delete supported groups or invent '
                       'an anchor to obtain a finite WGD score. Verify both supplied and inferred branches through the full exporter. '
                       'For a revision with a missing control, implement this reference path before additional retuning. '
                       'Compare partitions up to relabeling; the controller measures the actual complete programs.')
        prompt+='\nRead partition_study_source.py. Incorporate and refit it in the one self-contained candidate.py when supported. The extra workspace file is not shipped in the ordinary candidate. Document differences between the measured module and the deployed estimator.'
    if chosen and 'partition_control_registration.json' in (initial or {}):
        prompt = ('Controller registration for the approved experiment: partition_control_registration.json binds '
                  'the selected source and real development measurements to the exact experiment.json hash. '
                  'Consult this receipt when filling the comparison named in the protocol.\n' + prompt)
    return prompt,initial



def same_memberships(left, right):
    """Require the same assigned spots and a bijection between arbitrary clone IDs."""
    left=np.asarray(left)
    right=np.asarray(right)
    if left.shape!=right.shape or not np.array_equal(left<0,right<0):
        return False
    assigned=left>=0
    pairs=np.column_stack((left[assigned],right[assigned]))
    return len(np.unique(pairs,axis=0))==len(np.unique(left[assigned]))==len(np.unique(right[assigned]))


def group_transfer_counts(module_labels, candidate_labels):
    """Describe transfer of measured groups through a full program, ignoring label names."""
    left = np.asarray(module_labels)
    right = np.asarray(candidate_labels)
    if left.ndim != 1 or left.shape != right.shape:
        raise ValueError("Paired membership arrays must share their spot axis")
    source_ids, source_index, sizes = np.unique(left[left >= 0], return_inverse=True, return_counts=True)
    counts = dict(module_groups=int(source_ids.size), entirely_lost=0, split_across_outputs=0,
                  joined_into_shared_output=0, majority_in_one_output=0, spots_lost=0, spots_added=0)
    counts['spots_lost'] = int(np.count_nonzero((left >= 0) & (right < 0)))
    counts['spots_added'] = int(np.count_nonzero((left < 0) & (right >= 0)))
    assigned = right[left >= 0]
    retained = assigned >= 0
    if not np.any(retained):
        counts['entirely_lost'] = int(source_ids.size)
        return counts
    pairs, overlaps = np.unique(np.column_stack((source_index[retained], assigned[retained])),
                                axis=0, return_counts=True)
    origin, destination = pairs.T
    counts['entirely_lost'] = int(source_ids.size - np.unique(origin).size)
    substantial = 4 * overlaps >= sizes[origin]
    _, pieces = np.unique(origin[substantial], return_counts=True)
    counts['split_across_outputs'] = int(np.count_nonzero(pieces >= 2))
    majority = 2 * overlaps > sizes[origin]
    counts['majority_in_one_output'] = int(np.count_nonzero(majority))
    _, contributors = np.unique(destination[majority], return_counts=True)
    counts['joined_into_shared_output'] = int(contributors[contributors >= 2].sum())
    return counts


def compare_full_output(chosen, cases, evaluated):
    if not chosen or not chosen.get('measurement_root'):
        return {}
    origin=Path(chosen['measurement_root'])
    by_id={r['case_id']:r for r in evaluated}
    comparisons={}
    for i,c in enumerate(cases):
        mode=c['reference_mode']
        summary=comparisons.setdefault(mode,dict(planned=0,compared=0,identical_partitions=0,
                reference_masks_changed=0,spots_entering_or_leaving_groups=0,module_matches=0,full_candidate_matches=0,truth=0))
        summary['planned']+=1
        result=by_id[c['id']];app=result['application']
        row=json.loads((origin/('receipt-'+str(i)+'.json')).read_bytes())
        if row['status']!='scored' or result['score']['status']!='evaluated':
            continue
        if row['module_sha256']!=chosen['head']['source_sha256'] or row['observation_sha256']!=app['observation_manifest_sha256']:
            raise ValueError('Cannot compare partition measurements with different source or observation')
        folder=origin/('case-'+str(i))
        native=json.loads((folder/'application.json').read_bytes())
        with np.load(folder/'workspace/input.npz',allow_pickle=False) as obs:
            ids=obs['spot_ids']
        labels,normal=read_output(Path(native['job']['output_dir'])/'labels.npz',len(ids))
        if row['labels_sha256']!=sha256(labels.tobytes()).hexdigest() or row['reference_sha256']!=sha256(normal.tobytes()).hexdigest():
            raise ValueError('Measured module assignments changed after scoring')
        with open_array_manifest(app['prediction']) as (_,pred):
            deployed=_align(pred['spot_ids'],pred['clone_labels'],ids)
            refs=_align(pred['spot_ids'],pred['normal_reference_mask'],ids)
        summary['compared']+=1
        summary['identical_partitions']+=int(same_memberships(labels,deployed))
        summary['reference_masks_changed']+=int(not np.array_equal(normal,refs))
        summary['spots_entering_or_leaving_groups']+=int(np.count_nonzero((labels>=0)!=(deployed>=0)))
        transfer = summary.setdefault('group_transfer', {})
        for key, number in group_transfer_counts(labels, deployed).items():
            transfer[key] = transfer.get(key, 0) + number
        summary['module_matches']+=row['matched'];summary['full_candidate_matches']+=result['score']['matched_clones']
        summary['truth']+=int(row['truth'])
    return {'scope':'same observed spot axes, paired module vs full CLI, label names ignored',
            'module':chosen['head']['source_sha256'],'by_reference':comparisons}
