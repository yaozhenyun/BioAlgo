"""Prepare compact, source-bound engineering evidence for implementation review and repair."""
import ast
import difflib
import hashlib
import inspect
import json


VERSION = 'clone-review-repair-v1'
DEVELOP = ('Before submitting, trace the production split from its first posterior through pooling and '
           'final reassignment. Check every call to changed helpers on assignment and scoring branches. '
           'For each behavior that experiment.json freezes, preserve the selected parent path; trace '
           'null/one-group initialization, a single eligible neighbor, reference-fold membership and '
           'the no-adoption handoff including unsuccessful/disabled refits if applicable. If two '
           'requirements conflict, request a plan clarification before implementing.')
REVIEW = ('Read implementation_preflight.json before the first review and after every repair. '
          'Follow each highlighted call or first-iteration read in the current source. '
          'Compare the two source maps against the actual protected paths in experiment.json. '
          'Exercise the boundary condition with probe_source when it resolves the question. '
          'Source cues are not automatic blockers. Distinguish an unexercised path from a broken '
          'path and report all independently confirmed blockers in the same review.')
REPAIR = ('Read implementation_preflight.json and repair_targets.json first. Inspect each cited '
          'source range and its callers; fix every confirmed blocker on the exact submitted bytes. '
          'Recheck the original accepted scope after applying the patch. Do not change the control '
          'path to make the new path pass. Use current candidate.py as the repair base; parent.py is '
          'the protected comparison. For a shared-reference fallback, test the original handoff '
          'before changing an already successful fit. Keep original train/held-out folds when '
          'fixing a reference leak. If a prior issue recurs, use the supplied earlier findings '
          'and current runtime evidence to identify what the previous patch missed.')


def source_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _functions(tree):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            yield node.name, node
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    yield node.name + '.' + method.name, method


def _body_nodes(fn):
    def descend(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                             ast.GeneratorExp, ast.SetComp, ast.DictComp, ast.ListComp)):
            return
        yield node
        for child in ast.iter_child_nodes(node):
            yield from descend(child)
    for statement in fn.body:
        yield from descend(statement)


def _signature(node):
    a = node.args
    pos = a.posonlyargs + a.args
    params = []
    for i, p in enumerate(pos):
        kind = inspect.Parameter.POSITIONAL_ONLY if i < len(a.posonlyargs) else inspect.Parameter.POSITIONAL_OR_KEYWORD
        default = None if i >= len(pos)-len(a.defaults) else inspect.Parameter.empty
        params.append(inspect.Parameter(p.arg, kind, default=default))
    if a.vararg:
        params.append(inspect.Parameter(a.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
    for p, v in zip(a.kwonlyargs, a.kw_defaults):
        default = None if v is not None else inspect.Parameter.empty
        params.append(inspect.Parameter(p.arg, inspect.Parameter.KEYWORD_ONLY, default=default))
    if a.kwarg:
        params.append(inspect.Parameter(a.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(params)


def call_hints(tree):
    globals_ = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.decorator_list}
    results = []
    for caller, fn in _functions(tree):
        nodes = list(_body_nodes(fn))
        local = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        local.update(a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg))
        for n in nodes:
            if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Name):
                continue
            callee = n.func.id
            if callee in local or callee not in globals_ or any(isinstance(a, ast.Starred) for a in n.args) or any(k.arg is None for k in n.keywords):
                continue
            defined = globals_[callee]
            try:
                _signature(defined).bind(*([None] * len(n.args)), **{k.arg: None for k in n.keywords})
            except TypeError as exc:
                results.append({'caller': caller, 'call_line': n.lineno, 'callee': callee,
                                'definition_line': defined.lineno, 'reason': str(exc)})
    return results


def first_iteration_hints(tree):
    hints = []
    for name, fn in _functions(tree):
        nodes = list(_body_nodes(fn))
        definitions = {}
        for n in nodes:
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                definitions[n.id] = min(definitions.get(n.id, n.lineno), n.lineno)
        params = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)}
        for loop in nodes:
            if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and
                    isinstance(loop.iter, ast.Call) and isinstance(loop.iter.func, ast.Name) and
                    loop.iter.func.id == 'range' and len(loop.iter.args) == 1):
                continue
            for branch in loop.body:
                if not isinstance(branch, ast.If):
                    continue
                # A disjunction can enter even when the iteration index is zero.
                if not (isinstance(branch.test, ast.BoolOp) and isinstance(branch.test.op, ast.Or)
                        and any(isinstance(a, ast.Name) and a.id == loop.target.id for a in branch.test.values)):
                    continue
                seen = set()
                for stmt in branch.body:
                    for use in ast.walk(stmt):
                        if not isinstance(use, ast.Name) or not isinstance(use.ctx, ast.Load):
                            continue
                        first = definitions.get(use.id)
                        if first and use.lineno < first and use.id not in params and use.id not in seen:
                            seen.add(use.id)
                            hints.append({'function': name, 'guard_line': branch.lineno, 'guard': ast.unparse(branch.test),
                                          'read_line': use.lineno, 'name': use.id, 'first_binding': first})
    return hints


ROLE_WORDS = {
    'initialization_and_neighbors': ('seed_sequences','eligible_seeds','hard_seed','start','anchors','neighbor'),
    'reference_and_handoff': ('handoff','full_refit','same_reference','endpoint_adopted','refit','adopted'),
    'training_and_reference_scope': ('fold','heldout','holdout','archive_supplied','archive_reference'),
}


def control_map(source, tree, changed):
    lines = source.splitlines()
    result = {}
    for category, terms in ROLE_WORDS.items():
        selected = []
        for fn_name, fn in _functions(tree):
            for node in _body_nodes(fn):
                if not isinstance(node, (ast.If, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return, ast.Expr)):
                    continue
                if isinstance(node, ast.Expr) and not isinstance(node.value, ast.Call):
                    continue
                line = lines[node.lineno-1].strip()[:210]
                if not any(word in line.lower() for word in terms):
                    continue
                selected.append((node.lineno, fn_name, line))
        # Include differences first and also their surrounding existing entry points.
        def order(entry):
            number, _, line = entry
            specific = ('fold[' in line or '.fold ' in line or 'seed_sequences(' in line or 'eligible_seeds(' in line
                        or 'full_refit(' in line or 'handoff(' in line or 'if len(anchors)' in line)
            return (number not in changed, not specific, number)
        rows = sorted(set(selected), key=order)
        result[category] = [{'line': i, 'function': f, 'source': line, 'changed': i in changed}
                            for i, f, line in rows[:24]]
    return result


def preflight(source, parent, probes):
    tree = ast.parse(source)
    prior = ast.parse(parent)
    edited, previous = set(), set()
    for op,a,b,c,d in difflib.SequenceMatcher(None, parent.splitlines(),source.splitlines(), autojunk=False).get_opcodes():
        if op != 'equal':
            edited.update(range(c+1, d+1))
            previous.update(range(a+1, b+1))
    summaries = {}
    for key, value in probes.items():
        if not key.startswith('review_execution'):
            continue
        row = json.loads(value)
        summaries[key] = {k: row[k] for k in ('status','return_code','candidate_log_excerpt','paired_parent',
                          'paired_seed','emitted_groups','multiple_groups_emitted','ordinary_prediction_equal') if k in row}
    return {'version': VERSION, 'candidate_sha256': source_sha(source), 'parent_sha256': source_sha(parent),
            'direct_call_arguments': call_hints(tree), 'first_iteration_reads': first_iteration_hints(tree),
            'candidate_control_paths': control_map(source, tree, edited), 'parent_control_paths': control_map(parent, prior, previous),
            'cli_evidence': summaries, 'scope': 'Source navigation and unscored dynamic observations; confirm reachability and accepted scope.'}


def target_packet(source, review, prior):
    lines = source.splitlines()
    identity = source_sha(source)
    targets = []
    for row in review.get('blockers', ()):
        loc = row.get('source') or {}
        start, end = loc.get('start'), loc.get('end')
        snippet = []
        if loc.get('name') == 'candidate.py' and loc.get('sha256') == identity and isinstance(start,int) and isinstance(end,int):
            snippet = [[i,lines[i-1][:300]] for i in range(max(start-2,1),min(end+2,start+20,len(lines))+1)]
        targets.append({'id': row.get('id'), 'claim': row.get('claim'), 'reason': row.get('reason'),
                        'source': loc, 'candidate_excerpt': snippet})
    return {'version': VERSION, 'current_candidate_sha256': identity, 'blockers': targets,
            'earlier_reviews': list(prior)}
