"""Explicit model-owned submissions; invalid drafts remain editable in-session."""
from .engineering_limits import ceiling, maximum, exceeds, unrestricted, text_scope, text_limits
import ast
import json
import hashlib
import io
import tokenize
import os
from pathlib import Path
import tempfile

from langchain.agents.middleware import before_model
from langchain_core.tools import tool

from .util import safe_path

from contextlib import contextmanager
from contextvars import ContextVar

_wgd_archive_check = ContextVar('preflight_subclone_archive', default=False)


@contextmanager
def wgd_archive_preflight(enabled):
    """Enable the literal WGD archive check within one verified Studio campaign."""
    token = _wgd_archive_check.set(enabled is True)
    try:
        yield
    finally:
        _wgd_archive_check.reset(token)


_WGD_ARCHIVE_FIELDS = frozenset(("wgd_clone_ids", "wgd_score", "clone_labels", "normal_reference_mask"))
_NPZ_SAVERS = frozenset(("savez", "savez_compressed"))


def _literal_keys(value):
    if isinstance(value, ast.Dict):
        if all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in value.keys):
            return {k.value for k in value.keys}
        return None
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
            and value.func.id == "dict" and not value.args and all(k.arg for k in value.keywords)):
        return {k.arg for k in value.keywords}
    return None


def _named_return_keys(module, function, binding, call):
    name = binding.id
    references = [n for n in ast.walk(function) if isinstance(n, ast.Name) and n.id == name]
    if len(references) != 2 or sum(isinstance(n.ctx, ast.Store) for n in references) != 1:
        return None
    store = next(n for n in references if isinstance(n.ctx, ast.Store))
    if store.lineno >= call.lineno:
        return None
    assignments = [n for n in ast.walk(function) if isinstance(n, ast.Assign)
                   and len(n.targets) == 1 and n.targets[0] is store]
    if len(assignments) != 1:
        return None
    value = assignments[0].value
    literal = _literal_keys(value)
    if literal is not None:
        return literal
    if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name):
        return None
    callee = value.func.id
    definitions = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == callee]
    if len(definitions) != 1 or any(isinstance(n, ast.Name) and n.id == callee and isinstance(n.ctx, ast.Store)
                                    for n in ast.walk(module)):
        return None
    returns = [n for n in ast.walk(definitions[0]) if isinstance(n, ast.Return)]
    keys = [_literal_keys(n.value) for n in returns]
    if not keys or any(k is None for k in keys):
        return None
    return set.union(*keys)


def _is_cli_output(value):
    return (isinstance(value, ast.Attribute) and value.attr == "output"
            and isinstance(value.value, ast.Name) and value.value.id == "args")


def _writes_cli_output(call, main):
    value = call.args[0]
    if _is_cli_output(value):
        return True
    if not isinstance(value, ast.Name):
        return False
    for node in ast.walk(main):
        if not isinstance(node, ast.With) or call not in set(ast.walk(node)):
            continue
        for item in node.items:
            expr = item.context_expr
            target = item.optional_vars
            if (isinstance(target, ast.Name) and target.id == value.id
                    and isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                    and expr.func.id == "open" and len(expr.args) >= 2 and _is_cli_output(expr.args[0])
                    and isinstance(expr.args[1], ast.Constant) and expr.args[1].value == "wb"):
                return True
    return False


def missing_literal_wgd_fields(source):
    """Return provable missing ABI names, or None for dynamic or ambiguous writers."""
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None
    main = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    aliases = {a.asname or a.name for n in module.body if isinstance(n, ast.Import)
               for a in n.names if a.name == "numpy"}
    if len(main) != 1 or not aliases:
        return None
    if any((isinstance(n, ast.Name) and n.id in aliases | {"dict"} and isinstance(n.ctx, (ast.Store, ast.Del)))
           or (isinstance(n, ast.arg) and n.arg == "dict") for n in ast.walk(module)):
        return None
    writers = [n for n in ast.walk(module) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and isinstance(n.func.value, ast.Name) and n.func.value.id in aliases and n.func.attr in _NPZ_SAVERS]
    if len(writers) != 1 or writers[0] not in set(ast.walk(main[0])):
        return None
    writer = writers[0]
    if len(writer.args) != 1 or isinstance(writer.args[0], ast.Starred):
        return None
    if not _writes_cli_output(writer, main[0]):
        return None
    keys = {k.arg for k in writer.keywords if k.arg is not None}
    for k in writer.keywords:
        if k.arg is not None:
            continue
        v = k.value
        inferred = _literal_keys(v)
        if inferred is None and isinstance(v, ast.Name):
            inferred = _named_return_keys(module, main[0], v, writer)
        if inferred is None:
            return None
        keys.update(inferred)
    return tuple(sorted(_WGD_ARCHIVE_FIELDS - keys))



def _finish(text, submitted):
    submitted.append(text)
    return text


def submission_exit_middleware(submitted):
    @before_model(can_jump_to=['end'])
    def finish_validated_submission(state, runtime):
        if submitted:
            return {'jump_to': 'end'}
        return None
    return finish_validated_submission


def _edited_candidate(path, edits):
    """Return only the exact model-provided replacements, without writing."""
    if not isinstance(edits, list) or len(edits) > ceiling(32):
        raise ValueError('candidate_edits must be a list of at most 32 exact replacements')
    if not edits:
        return None
    if not path.is_file() or not 0 < path.stat().st_size <= ceiling(256_000):
        raise ValueError('candidate.py must exist and contain 1..256000 bytes')
    # Decode bytes directly so untouched CRLFs and other source bytes survive.
    candidate = path.read_bytes().decode('utf-8')
    for index, edit in enumerate(edits):
        if (not isinstance(edit, dict) or set(edit) != {'old_string', 'new_string'}
                or not isinstance(edit['old_string'], str) or not edit['old_string']
                or not isinstance(edit['new_string'], str)):
            raise ValueError(f'Edit {index} requires only nonempty old_string and string new_string')
        if candidate.count(edit['old_string']) != 1:
            raise ValueError(f'Edit {index} old_string must match exactly once')
        candidate = candidate.replace(edit['old_string'], edit['new_string'], 1)
        if not 0 < len(candidate.encode('utf-8')) <= ceiling(256_000):
            raise ValueError('Edited candidate.py must contain 1..256000 bytes')
    return candidate.encode('utf-8')


def _syntax_context(path):
    """Bounded draft evidence for model-owned repair, never a suggested fix."""
    content = path.read_bytes()
    text = content.decode('utf-8')
    try:
        # Match the syntax/compiler checks without importing or executing code.
        ast.parse(text, filename='candidate.py')
        compile(text, 'candidate.py', 'exec', dont_inherit=True)
    except RecursionError:
        # The primary compile screen reports this refusal; no syntax line is available.
        return None
    except SyntaxError as exc:
        if exc.lineno is None:
            return None
        lines = text.splitlines()
        start = max(1, exc.lineno - 3)
        end = min(len(lines), exc.lineno + 3)
        return {
            'file': 'candidate.py', 'sha256': hashlib.sha256(content).hexdigest(),
            'line': exc.lineno, 'column': exc.offset,
            'source_lines': [
                {'line': number, 'text': lines[number - 1].encode('utf-8')[:400].decode('utf-8', errors='ignore'),
                 'truncated': len(lines[number - 1].encode('utf-8')) > 400}
                for number in range(start, end + 1)],
            'scope': 'Current draft source data only; no code was executed and no repair is prescribed',
        }
    return None



def _executable_tree(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if ast.get_docstring(node, clean=False) is not None:
            node.body = node.body[1:]
    return ast.dump(tree, include_attributes=False)


def _measured_trial_parent(initial_files):
    if not initial_files or 'experiment-evidence.json' not in initial_files:
        return None
    try:
        evidence = json.loads(initial_files['experiment-evidence.json'])
    except (TypeError, ValueError):
        return None
    if not isinstance(evidence, dict) or 'development_trial' not in evidence:
        return None
    trial = evidence['development_trial']
    parent = initial_files.get('candidate.py')
    if (not isinstance(trial,dict) or trial.get('scope') != 'unpromoted membership experiment'
            or not isinstance(parent,str) or not parent.strip()
            or hashlib.sha256(parent.encode('utf-8')).hexdigest() != trial.get('source_sha256')
            or evidence.get('candidate_sha256') != trial.get('source_sha256')):
        raise ValueError('Development trial does not identify the measured parent source')
    return _executable_tree(parent)


def _include_selected_partition(candidate, selected):
    """Resolve the developer's explicit source inclusion against immutable session input."""
    prefix = b'# bioalgo-include-partition '
    if prefix not in candidate:
        return None
    try:
        comments = [item for item in tokenize.tokenize(io.BytesIO(candidate).readline)
                    if item.type == tokenize.COMMENT and item.start[1] == 0
                    and item.string.startswith(prefix.decode('ascii'))]
    except (tokenize.TokenError, SyntaxError) as exc:
        raise ValueError('Repair the candidate syntax before including the selected partition') from exc
    if not comments:
        return None
    if len(comments) != 1 or not isinstance(selected, str) or not selected:
        raise ValueError('Source inclusion requires one directive and one controller-selected partition in this session')
    source = selected.encode('utf-8')
    checksum = hashlib.sha256(source).hexdigest()
    marker = comments[0]
    if marker.string != prefix.decode('ascii') + checksum:
        raise ValueError('The inclusion directive must name the exact selected partition SHA-256')
    lines = candidate.split(b'\n')
    index = marker.start[0] - 1
    body = lines[index]
    ending = b'\r\n' if body.endswith(b'\r') else b'\n'
    if body.removesuffix(b'\r') != marker.string.encode('ascii'):
        raise ValueError('Place the inclusion directive alone at module scope')
    start = b''.join(line+b'\n' for line in lines[:index])
    tail = b'\n'.join(lines[index+1:])
    if index + 1 < len(lines) and not source.endswith(b'\n'):
        source += ending
    joined = start + source + tail
    if len(joined) > ceiling(256_000):
        raise ValueError('The combined candidate.py exceeds the submission size limit')
    return joined, checksum

def registered_partition_repair(initial, *, accept_initial_control=False):
    """Require a retained control only for a controller-registered, measured loss in both CLI paths."""
    source = initial.get('partition_study_source.py')
    experiment = initial.get('experiment.json')
    registration = initial.get('partition_control_registration.json')
    if not all(isinstance(value, str) for value in (source, experiment, registration)):
        return None
    packet = json.loads(registration)
    if (packet.get('kind') != 'same-run-membership-development-control-v1'
            or packet.get('source_sha256') != hashlib.sha256(source.encode()).hexdigest()
            or packet.get('experiment_sha256') != hashlib.sha256(experiment.encode()).hexdigest()):
        return None
    initial_required = accept_initial_control and packet.get('require_executable_control') is True
    if not initial_required and not packet.get('paired_complete_program_losses'):
        return None
    return packet['source_sha256']


def make_candidate_submission(directory, submitted, audit=None, *, implementation_context=None, trial_parent=None, selected_partition=None, registered_partition_sha256=None):
    directory = Path(directory)
    check_wgd_archive = _wgd_archive_check.get()
    if implementation_context is not None:
        implementation_context = dict(implementation_context)
    from pydantic import BaseModel, ConfigDict
    # A failed syntax precheck must not discard a model-authored design supplied
    # in that same call. Keep it only within this tool/session and only while
    # design.md is absent; any workspace design or new argument takes priority.
    pending_design = None
    pending_implementation = None
    pending_review_resolutions = None

    class SubmissionArguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        design_content: str | None = None
        candidate_edits: list[dict] | None = None
        candidate_content: str | None = None
        implementation: dict | None = None
        review_resolutions: list[dict] | None = None

    @tool(args_schema=SubmissionArguments)
    def submit_candidate(design_content: str | None = None, candidate_edits: list[dict] | None = None,
                         implementation: dict | None = None, review_resolutions: list[dict] | None = None,
                         candidate_content: str | None = None):
        """Validate root /candidate.py and finish. candidate_content supplies the complete model-authored code, creating or replacing root candidate.py before validation in this same call; use it for an empty initial candidate or a wrong-path draft, and do not combine it with candidate_edits. Optional candidate_edits applies at most 32 model-authored exact unique replacements (old_string, new_string only), then validates in this same call, including the last request. No automatic code repair is performed. Optional design_content supplies model-authored design.md; valid inline design survives a failed precheck in this session while design.md is absent. All checks must pass before saving that design. Invalid repaired code remains an unsubmitted model draft. Never executes candidate code or proves performance."""
        nonlocal pending_design, pending_implementation, pending_review_resolutions
        if review_resolutions is not None:
            pending_review_resolutions = review_resolutions
        if implementation is not None:
            pending_implementation = implementation
        from .autonomous import check_candidate_code
        design_path = directory / 'design.md'
        if design_content is not None or design_path.exists() or design_path.is_symlink():
            pending_design = None
        reused_design = design_content is None and pending_design is not None
        effective_design = pending_design if reused_design else design_content
        errors = []
        valid_candidate = False
        if candidate_content is not None:
            try:
                if candidate_edits is not None:
                    raise ValueError('Choose candidate_content or candidate_edits, not both')
                replacement = candidate_content.encode('utf-8')
                if not candidate_content.strip() or not 0 < len(replacement) <= ceiling(256_000):
                    raise ValueError('candidate_content must contain 1..256000 UTF-8 bytes of complete nonempty model-authored code')
                raw_path = directory / 'candidate.py'
                if raw_path.is_symlink() or (raw_path.exists() and not raw_path.is_file()):
                    raise ValueError('Root candidate.py must be a regular file or absent, never a symbolic link')
                candidate_path = safe_path(directory, 'candidate.py')
                before = hashlib.sha256(candidate_path.read_bytes()).hexdigest() if candidate_path.exists() else None
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(mode='wb', dir=directory, prefix='.candidate-submit-', suffix='.tmp', delete=False) as stream:
                        temporary = Path(stream.name)
                        stream.write(replacement);stream.flush();os.fsync(stream.fileno())
                    os.replace(temporary, candidate_path)
                finally:
                    if temporary is not None and temporary.exists():
                        temporary.unlink()
                if audit:
                    audit[-1].setdefault('candidate_submission_content', []).append({
                        'source':'model_tool_arguments', 'before_sha256':before,
                        'after_sha256':hashlib.sha256(replacement).hexdigest(), 'bytes':len(replacement)})
            except (ValueError, UnicodeError) as exc:
                errors.append({'file':'candidate.py','reason':str(exc)})
        for name in ('candidate.py', 'design.md'):
            if (directory / name).is_symlink():
                errors.append({'file': name, 'reason': name + ' must not be a symbolic link'})
                continue
            path = safe_path(directory, name)
            if name == 'design.md' and effective_design is not None:
                if not effective_design.strip() or not 0 < len(effective_design.encode('utf-8')) <= ceiling(256_000):
                    errors.append({'file': name, 'reason': name + ' must contain 1..256000 UTF-8 bytes of nonempty text'})
                elif path.exists() and not path.is_file():
                    errors.append({'file': name, 'reason': name + ' must be a regular file'})
                elif not path.exists():
                    pending_design = effective_design
                continue
            if not path.is_file() or not 0 < path.stat().st_size <= ceiling(256_000):
                errors.append({'file': name, 'reason': name + ' must contain 1..256000 bytes'})
            elif name == 'candidate.py':
                valid_candidate = True
        if candidate_edits is not None and not errors:
            candidate_path = safe_path(directory, 'candidate.py')
            try:
                replacement = _edited_candidate(candidate_path, candidate_edits)
            except (ValueError, UnicodeError) as exc:
                errors.append({'file': 'candidate.py', 'reason': str(exc)})
            else:
                if replacement is not None:
                    before = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
                    candidate_path.write_bytes(replacement)
                    if audit:
                        audit[-1].setdefault('candidate_submission_edits', []).append({
                            'source': 'model_tool_arguments', 'edit_count': len(candidate_edits),
                            'edits_sha256': hashlib.sha256(json.dumps(candidate_edits, ensure_ascii=False,
                                sort_keys=True).encode('utf-8')).hexdigest(),
                            'before_sha256': before,
                            'after_sha256': hashlib.sha256(replacement).hexdigest(),
                        })
        if valid_candidate and not errors:
            candidate_path = safe_path(directory, 'candidate.py')
            draft = candidate_path.read_bytes()
            try:
                inclusion = _include_selected_partition(draft, selected_partition)
            except (ValueError, UnicodeError) as exc:
                errors.append({'file':'candidate.py','reason':str(exc)})
            else:
                if inclusion is not None:
                    complete, module_hash = inclusion
                    temporary = None
                    try:
                        with tempfile.NamedTemporaryFile(mode='wb', dir=directory, prefix='.candidate-include-', suffix='.tmp', delete=False) as stream:
                            temporary = Path(stream.name)
                            stream.write(complete)
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(temporary, candidate_path)
                    finally:
                        if temporary is not None:
                            temporary.unlink(missing_ok=True)
                    if audit:
                        audit[-1].setdefault('candidate_source_inclusions', []).append({
                            'selected_partition_sha256': module_hash,
                            'draft_sha256': hashlib.sha256(draft).hexdigest(),
                            'candidate_sha256': hashlib.sha256(complete).hexdigest(),
                        })
        syntax = check_candidate_code(directory / 'candidate.py') if valid_candidate else None
        if syntax is not None and not syntax['passed']:
            errors.append({'file': 'candidate.py', 'reason': syntax['reason']})
        if registered_partition_sha256 and valid_candidate and syntax is not None and syntax['passed']:
            if not isinstance(selected_partition, str) or hashlib.sha256(selected_partition.encode()).hexdigest() != registered_partition_sha256:
                raise ValueError('Registered partition repair and selected source disagree')
            source = selected_partition.encode().rstrip(b'\r\n')
            if source not in (directory/'candidate.py').read_bytes():
                errors.append({'file': 'candidate.py', 'reason': (
                    'The registered same-lane module is required in one runnable comparison path. '
                    'partition_control_registration.json binds the measured control to this experiment. '
                    'Keep the current draft and insert this directive alone at column zero: '
                    '# bioalgo-include-partition ' + registered_partition_sha256 +
                    '. Call the included partition(obs) from one runnable path and supply its returned labels and '
                    'normal mask to your CNA/WGD exporter. Either path may become the ordinary output after evaluation.'
                )})
        context = _syntax_context(directory / 'candidate.py') if syntax is not None and not syntax['passed'] else None
        if check_wgd_archive and syntax is not None and syntax['passed']:
            missing = missing_literal_wgd_fields((directory / 'candidate.py').read_bytes())
            if missing:
                errors.append({'file': 'candidate.py', 'reason': 'The final literal NPZ writer omits required subclone WGD fields: ' + ', '.join(missing) + '. Correct the submitted output archive on paths with both fitted and empty results.'})
        if trial_parent is not None and valid_candidate and syntax is not None and syntax['passed']:
            if _executable_tree((directory / 'candidate.py').read_bytes()) == trial_parent:
                errors.append({'file':'candidate.py','reason':'Unchanged executable submission for a measured trial. The baseline is already retained. Implement a new membership experiment or report the concrete development blocker.'})
        implementation_record = None
        if implementation_context is not None and valid_candidate:
            from .development_blocker import implementation_design
            try:
                raw_design = effective_design if effective_design is not None else design_path.read_bytes().decode('utf-8')
                effective_design, implementation_record = implementation_design(pending_implementation,
                    implementation_context, (directory/'candidate.py').read_bytes().decode('utf-8'), raw_design,
                    review_resolutions=pending_review_resolutions)
                if not 0 < len(effective_design.encode('utf-8')) <= ceiling(256_000):
                    raise ValueError('Final design with implementation decisions exceeds artifact size limit')
            except (OSError, ValueError, TypeError, UnicodeError) as exc:
                errors.append({'file': 'implementation', 'reason': str(exc)})
        elif implementation_context is None and implementation is not None:
            errors.append({'file': 'implementation', 'reason': 'No controller implementation context supplied'})
        diagnostic = {'accepted': not errors, 'errors': errors}
        if audit:
            audit[-1].setdefault('candidate_submission_validation', []).append(diagnostic)
        draft_state = None
        if pending_design is not None:
            draft_state = {
                'status': 'retained_in_session' if errors else 'committed',
                'sha256': hashlib.sha256(pending_design.encode('utf-8')).hexdigest(),
                'bytes': len(pending_design.encode('utf-8')), 'reused': reused_design,
                'source': 'model_design_content',
            }
        if errors:
            if audit and draft_state is not None:
                audit[-1].setdefault('candidate_design_drafts', []).append(draft_state)
            candidate_path = directory / 'candidate.py'
            current_source = (candidate_path.read_bytes() if candidate_path.is_file() and not candidate_path.is_symlink()
                              and candidate_path.stat().st_size <= ceiling(256_000) else None)
            artifact_state = {'expected_path':'/candidate.py', 'virtual_root':'the session workspace itself',
                'exists':candidate_path.exists(), 'bytes':len(current_source) if current_source is not None else None,
                'sha256':hashlib.sha256(current_source).hexdigest() if current_source is not None else None}
            alternative = directory / 'workspace' / 'candidate.py'
            if (not (directory/'workspace').is_symlink() and not alternative.is_symlink()
                    and alternative.is_file() and alternative.stat().st_size <= ceiling(256_000)):
                raw = alternative.read_bytes()
                artifact_state['unsubmitted_alternative'] = {'path':'workspace/candidate.py','bytes':len(raw),
                    'sha256':hashlib.sha256(raw).hexdigest(),'scope':'Different file; never selected or copied automatically'}
            repair_state = None
            if implementation_context is not None and 'review.json' in implementation_context:
                original = implementation_context.get('candidate.py','').encode('utf-8')
                repair_state = {'initial_candidate_sha256':hashlib.sha256(original).hexdigest(),
                    'current_candidate_sha256':artifact_state['sha256'],
                    'code_changed':current_source is not None and current_source != original,
                    'review_resolutions_supplied':pending_review_resolutions is not None}
            return json.dumps({**diagnostic, 'syntax': syntax, 'artifact_state':artifact_state,
                               **({'repair_state':repair_state} if repair_state is not None else {}),
                               **({'source_context': context} if context is not None else {}),
                               **({'design_draft': draft_state} if draft_state is not None else {}),
                               'next_action': 'The only submitted code is root /candidate.py; workspace/candidate.py is a different file. '
                                              'For empty, missing or misplaced code use submit_candidate(candidate_content="your complete code", '
                                              'design_content="your design", implementation={...}) to write and validate in this same request. '
                                              'For an existing code repair use model-authored exact replacements. '
                                              'submit_candidate(candidate_edits=[{"old_string":"exact draft text",'
                                              '"new_string":"your corrected text"}]) repairs and validates in one request, '
                                              'including the final request. repair_candidate_files also remains available '
                                              'before final submission. Missing design.md can '
                                              'be supplied as model-authored design_content directly in submit_candidate. '
                                              + ('The valid inline design is retained in this session; submit_candidate() '
                                                 'will reuse it if design.md remains absent. New design text or a workspace '
                                                 'design supersedes the draft.' if draft_state is not None else '')
                                              + (REPAIR_INSTRUCTIONS if repair_state is not None else '')})
        if effective_design is not None:
            # Do not overwrite even an old design if candidate validation fails.
            # Exclusive staging and replace also avoid accepting a partial write.
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory,
                                                 prefix='.design-submit-', suffix='.tmp', delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(effective_design)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, safe_path(directory, 'design.md'))
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
        if audit and draft_state is not None:
            audit[-1].setdefault('candidate_design_drafts', []).append(draft_state)
        if audit and implementation_record is not None:
            audit[-1].setdefault('implementation_submission', []).append(implementation_record)
        pending_design = None
        pending_implementation = None
        pending_review_resolutions = None
        return _finish('Model submitted candidate.py and design.md after syntax/import checks; scientific evaluation remains pending.',
                       submitted)

    submit_candidate.handle_validation_error = lambda _: json.dumps({
    'accepted': False, 'reason': 'Use optional candidate_content (complete code string), design_content (string or null) and candidate_edits '
                               '(list of exact replacement objects or null); no other arguments are accepted',
    'next_action': 'Keep candidate.py in the workspace; supply only model-authored exact repairs and any missing design'})
    if implementation_context is not None:
        from .development_blocker import OWNERSHIP_DEVELOPER, REPAIR_INSTRUCTIONS
        submit_candidate.description += ' Required implementation argument: ' + OWNERSHIP_DEVELOPER
        if 'review.json' in implementation_context:
            submit_candidate.description += REPAIR_INSTRUCTIONS
        submit_candidate.handle_validation_error = lambda _: json.dumps({
            'accepted': False, 'reason': 'Use candidate_content or candidate_edits, design_content, implementation and review_resolutions when repairing; implementation requires '
            'summary and decisions; do not wrap the arguments under another key',
            'next_action': OWNERSHIP_DEVELOPER})
    if unrestricted():
        submit_candidate.description = submit_candidate.description.replace("at most 32 model-authored", "model-authored")
    return submit_candidate


def make_candidate_repair(directory):
    """One bounded model-owned repair can update both submission files."""
    directory = Path(directory)
    from pydantic import BaseModel, ConfigDict

    class RepairArguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        candidate_edits: list[dict]
        design_content: str | None = None

    @tool(args_schema=RepairArguments)
    def repair_candidate_files(candidate_edits: list[dict], design_content: str | None = None) -> str:
        """Apply exact unique replacements to candidate.py and optional full design.md text. Each edit has only old_string and new_string. All validation precedes writes; no code is generated or executed by this tool."""
        try:
            if not isinstance(candidate_edits, list) or len(candidate_edits) > ceiling(32):
                raise ValueError('candidate_edits must be a list of at most 32 exact replacements')
            if not candidate_edits and design_content is None:
                raise ValueError('Supply at least one candidate edit or design_content')
            if design_content is not None and (not isinstance(design_content, str)
                    or not 0 < len(design_content.encode('utf-8')) <= ceiling(256_000)):
                raise ValueError('design_content must contain 1..256000 UTF-8 bytes')
            if any((directory / name).is_symlink() for name in ('candidate.py', 'design.md')):
                raise ValueError('Candidate repair does not follow symbolic links')
            candidate_path = safe_path(directory, 'candidate.py')
            design_path = safe_path(directory, 'design.md')
            if design_content is not None and design_path.exists() and not design_path.is_file():
                raise ValueError('design.md must be a regular file or an absent path')
            candidate = _edited_candidate(candidate_path, candidate_edits)
        except (ValueError, UnicodeError) as exc:
            return json.dumps({'accepted': False, 'reason': str(exc),
                               'next_action': 'Correct the repair arguments; no files were changed'})
        # Both paths and every edit/size are validated before either file changes.
        # Filesystem I/O failures propagate rather than claiming an atomic commit.
        changed = []
        if candidate is not None:
            candidate_path.write_bytes(candidate)
            changed.append('candidate.py')
        if design_content is not None:
            design_path.write_text(design_content, encoding='utf-8')
            changed.append('design.md')
        return json.dumps({'accepted': True, 'changed': changed,
                           'next_action': 'Call submit_candidate to validate the files; scientific evaluation is still pending'})

    repair_candidate_files.handle_validation_error = lambda error: json.dumps({
        'accepted': False, 'reason': 'Use only candidate_edits (a list of exact replacement objects) '
                                     'and optional design_content (a string); invalid argument fields or types',
        'next_action': 'Correct the repair arguments; no files were changed'})
    return repair_candidate_files



def _review_json_loads(content):
    # Legacy content is a second JSON layer, separate from tool arguments.
    # Duplicate fields must never silently replace model-authored findings.
    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('Review JSON contains duplicate object fields')
            value[key] = item
        return value
    def reject_constant(_value):
        raise ValueError('Review JSON must contain only finite numeric values')
    try:
        return json.loads(content, object_pairs_hook=unique_object,
                          parse_constant=reject_constant)
    except RecursionError as exc:
        raise ValueError('Review JSON nesting exceeds parser capability; submit a valid review structure') from exc


def _review_json_dumps(document, *, indent=None):
    try:
        return json.dumps(document, ensure_ascii=False, indent=indent, allow_nan=False)
    except RecursionError as exc:
        raise ValueError('Review JSON nesting exceeds serializer capability; submit a valid review structure') from exc


def make_review_submission(directory, submitted, *, review_context=None, audit=None, design_context=None):
    directory = Path(directory)
    from pydantic import BaseModel, ConfigDict, Field

    if review_context is not None and design_context is not None:
        raise ValueError('Source and fresh design review contexts are mutually exclusive')
    document_extra = None
    if design_context is not None:
        from .design_review import design_review_schema
        document_extra = {'anyOf': [design_review_schema(), {'type': 'null'}]}
    if review_context is not None:
        from .review_schema import review_document_schema
        document_extra = {'anyOf': [review_document_schema(review_context['source_files']), {'type': 'null'}]}

    class ReviewArguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        document: dict | None = Field(default=None, json_schema_extra=document_extra)
        content: str | None = None

    def record(content, accepted, reason=None):
        if audit:
            bounded = isinstance(content, str) and len(content.encode('utf-8')) <= 64_000
            audit[-1].setdefault('review_submission_validation', []).append({
                'accepted': accepted, 'reason': reason,
                'content_sha256': hashlib.sha256(content.encode('utf-8')).hexdigest()
                    if isinstance(content, str) else None,
                # Model-authored review only; no tool messages or patient inputs.
                'submitted_content': content if bounded else None})

    @tool(args_schema=ReviewArguments)
    def submit_review(document: dict | None = None, content: str | None = None):
        """Submit the complete review as document={blockers:[...],recommendations:[...]}. Prefer this JSON object over a JSON-encoded string. Legacy content accepts the JSON string instead; supply exactly one argument. Never submit placeholders. Ends only after full validation; concrete issues remain distinct from untested hypotheses."""
        try:
            if (document is None) == (content is None):
                raise ValueError('Supply exactly one of document (JSON object) or legacy content (JSON string)')
            if document is not None:
                content = _review_json_dumps(document)
            if not isinstance(content, str) or len(content.encode('utf-8')) > ceiling(64_000):
                raise ValueError('Review must be at most 64000 UTF-8 bytes')
            document = _review_json_loads(content)
            if not isinstance(document, dict) or not all(isinstance(document.get(k), list)
                                                         for k in ('blockers', 'recommendations')):
                raise ValueError('Review requires blockers and recommendations lists')
            if review_context is not None:
                from .review_evidence import validate_review_evidence
                document = validate_review_evidence(document, **review_context)
            if design_context is not None:
                document = design_context.validate(document)
            # Finish strict JSON validation before exclusive file creation.
            # NaN/Infinity (including overflowing exponents) must not leave a
            # partial review that prevents the model correcting its submission.
            serialized = _review_json_dumps(document, indent=2)
            # JSON escapes may decode to lone surrogates even when the outer
            # model tool arguments are valid UTF-8. Validate before open('x')
            # so encoding refusal cannot leave an empty blocking artifact.
            serialized.encode('utf-8')
        except (ValueError, TypeError) as exc:
            record(content, False, str(exc))
            return json.dumps({'accepted': False, 'reason': str(exc),
                               'errors': getattr(exc, 'errors', []),
                               'next_action': 'Correct the complete review and call submit_review(document={...}); '
                                              'do not submit placeholders or remove substantive findings merely to pass formatting'})
        with safe_path(directory, 'review.json').open('x', encoding='utf-8') as stream:
            stream.write(serialized)
        record(content, True)
        return _finish('Model submitted review.json; this review cannot certify numerical performance.', submitted)

    def argument_error(_):
        reason = 'Use exactly one document object or legacy content string, with no extra arguments'
        record(None, False, reason)
        return json.dumps({'accepted': False, 'reason': reason})
    submit_review.handle_validation_error = argument_error

    if design_context is not None:
        from .design_review import DESIGN_REVIEW_INSTRUCTIONS
        submit_review.description += '\n' + DESIGN_REVIEW_INSTRUCTIONS
        submit_review.description += '\nCurrent design input bindings: ' + json.dumps(design_context.contract['files'])
    if review_context is not None:
        from .review_evidence import review_evidence_instructions
        submit_review.description += '\n' + review_evidence_instructions()
        submit_review.description += '\nController source bindings (copy the SHA exactly): ' + json.dumps([
            {'name': name, 'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
             'line_count': len(text.splitlines())}
            for name, text in review_context['source_files'].items()])
    return submit_review
