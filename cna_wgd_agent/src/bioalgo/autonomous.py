"""Autonomous research, implementation, revision, qualification and release.

Unlike the original bounded comparison, a negative review triggers another
model-written revision. Only machine-verifiable gates can produce a release.
No candidate code is repaired, reformatted or patched by this harness.
"""
from __future__ import annotations

from dataclasses import asdict
import ast
import json
from pathlib import Path
import re
import shutil

from .engineering_limits import unrestricted, current, exceeds
from .autonomous_runtime import Journal, exclusive_run, run_simulation_batch, compact_feedback
from .orchestrator import code_digest, freeze_evidence, new_run_id, snapshot_code
from .provider import Provider, ProviderError
from .util import read_json, write_json, sha256, stable_hash, redact

SCENARIOS = ['no_cna', 'cna', 'wgd', 'low_depth', 'mixed', 'transcriptional', 'reference_contamination']


def provider_for(folder, config):
    pc = config.get('provider', {})
    return Provider(folder / 'model_requests.jsonl', request_limit=None,
        timeout=pc.get('socket_timeout_seconds', 120), max_retries=pc.get('max_retries', 2),
        streaming=True, generation_timeout=pc.get('generation_timeout_seconds', 300),
        reasoning_effort=pc.get('reasoning_effort', 'low'), max_output_tokens=pc.get('max_output_tokens', 16384),
        stream_wire_limit_bytes=pc.get('stream_wire_limit_bytes',8*1024*1024),
        retry_http_statuses=(502, 503, 504), retry_stream_disconnects=True,
        tool_backend=pc.get('tool_backend', 'auto'),
        max_input_characters=(current()['context_hard_characters'] if unrestricted() else pc.get('max_input_characters',180000)),
        unrestricted=unrestricted(), prompt_cache=pc.get('prompt_cache', False),
        role_reasoning_efforts=pc.get('role_reasoning_efforts'))


def check_candidate_code(path):
    """Syntax/prohibited-dependency screening; Docker remains the boundary."""
    text = Path(path).read_text(encoding='utf-8')
    if exceeds(len(text.encode()), 256_000):
        return {'passed': False, 'reason': 'Candidate exceeds 256 KB source contract'}
    try:
        tree = ast.parse(text)
        # AST parsing alone accepts compiler-semantic errors such as a
        # module-level return. Compile for validation only; never execute it.
        compile(text, str(path), 'exec', dont_inherit=True)
    except SyntaxError as exc:
        return {'passed': False, 'reason': f'SyntaxError line {exc.lineno}: {exc.msg}'}
    except RecursionError:
        return {'passed': False, 'reason': 'RecursionError: candidate exceeds Python parser/compiler depth; revise the model-authored expressions'}
    blocked = {'bioalgo', 'st_cnabench', 'requests', 'urllib', 'socket', 'subprocess'}
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
            [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
        if any(name.split('.')[0] in blocked for name in names):
            return {'passed': False, 'reason': 'Candidate imports a prohibited project/network/process dependency'}
    return {'passed': True, 'scope': 'Syntax and direct imports only; not a security or scientific proof'}


def verify_worker_artifact(result, name):
    path = (Path(result['workspace']) / name).resolve()
    matches = [a for a in result['artifacts'] if Path(a['path']).resolve() == path]
    if len(matches) != 1 or not path.is_file() or matches[0]['sha256'] != sha256(path):
        raise ValueError('Model worker artifact hash differs from saved original: ' + name)
    return path


def real_domain_evidence(baseline_dir, comparison_dir, baseline_id, candidate_id):
    """Compute domain identity and call coverage from evaluator-owned TSVs."""
    import pandas as pd
    base = pd.read_csv(Path(baseline_dir) / 'aligned_cn.tsv', sep='\t')
    joint = pd.read_csv(Path(comparison_dir) / 'aligned_cn.tsv', sep='\t')
    coordinates = ['Chromosome', 'Start', 'End']
    # Pinned native mapper may export the bin identifier instead of coordinates.
    if not all(k in base and k in joint for k in coordinates):
        coordinates = ['Bin_ID'] if 'Bin_ID' in base and 'Bin_ID' in joint else ['bin_id']
    if not all(k in base and k in joint for k in coordinates):
        raise ValueError('Cannot verify fixed genomic domain from aligned output')
    def identities(frame):
        values = [tuple(str(v) for v in row) for row in frame[coordinates].itertuples(index=False, name=None)]
        if len(values) != len(set(values)):
            raise ValueError('Duplicate aligned genomic intervals')
        return sorted(values)
    a, b = identities(base), identities(joint)
    report = read_json(Path(comparison_dir) / 'result.json')
    coverages = {}
    for method in (baseline_id, candidate_id):
        profile = report['profiles'][method]
        # Use actual per-gene spot denominators, not just number of exported genes.
        profile_dir = Path(profile['_profile_manifest']).parent
        if profile.get('output_resolution') == 'bin':
            coverage_path = (profile_dir / profile['gene_coverage_file']).resolve()
            if (not coverage_path.is_relative_to(profile_dir.resolve())
                    or sha256(coverage_path) != profile.get('gene_coverage_sha256')):
                raise ValueError('Bin profile gene coverage provenance mismatch')
            table = pd.read_csv(coverage_path, sep='\t')
        else:
            table = pd.read_csv(profile_dir / profile['profile'], sep='\t')
        if method == baseline_id:
            baseline_genes = table['ID'].astype(str).tolist()
        table = table.set_index(table['ID'].astype(str)).reindex(baseline_genes)
        if table['N_Called'].isna().any():
            coverages[method] = 0.0
        else:
            coverages[method] = float(table['N_Called'].sum() / (len(baseline_genes) * profile['spots_eligible']))
    return {'baseline_bin_count': len(a), 'shared_bin_count': len(b),
        'baseline_bins_sha256': stable_hash(a), 'shared_bins_sha256': stable_hash(b),
        'candidate_covers_baseline_domain': a == b,
        'baseline_profile_call_coverage': coverages[baseline_id],
        'candidate_profile_call_coverage': coverages[candidate_id]}


def run_autonomous(root, config, run_id=None):
    from .autonomous_gates import validate_policy, assess_simulation, assess_real
    from .autonomous_inputs import prepare_dense_protocol
    from .autonomous_semantics import audit_semantics
    from .live import CANDIDATE_CONTRACT
    from .binning_contract import campaign_resolution, bin_candidate_contract
    from .real_execution import freeze_protocol, validate_candidates, apply_candidate, verify_frozen
    from .real_benchmark import export_profile, evaluate_cna_profile
    from .workers import DeepAgentsWorker
    from .autonomous_context import feedback_for_model, machine_contract, revision_instruction
    from .autonomous_release import (prepare_release_inputs, verify_staged_release,
        verify_release_receipt, validate_published_release)
    resolution = campaign_resolution(config)
    candidate_contract = bin_candidate_contract(CANDIDATE_CONTRACT, resolution['genes_per_bin'])
    config = dict(config, **resolution)
    root = Path(root).resolve()
    run_id = run_id or new_run_id('autonomous')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', run_id):
        raise ValueError('Invalid autonomous run ID')
    if config.get('execution_backend', 'container') != 'container' or config.get('allow_local_execution'):
        raise ValueError('Autonomous development requires Docker isolation')
    if config.get('candidate_io_contract', 'npz_v1') != 'npz_v1':
        raise ValueError('New bin-resolution qualification requires the NPZ interface with count masks; CSR bin generation is unsupported')
    policy = validate_policy(config.get('qualification'))
    folder = root / 'runs' / run_id
    with exclusive_run(folder):
        journal = Journal(folder / 'stages')
        current = {'mode': 'autonomous', 'config': config, 'code_digest': code_digest(), 'policy': policy}
        configuration = folder / 'configuration.json'
        if configuration.exists() and read_json(configuration) != current:
            raise ValueError('Autonomous configuration/code changed; start a new run ID')
        write_json(configuration, current)
        provider = provider_for(folder, config)
        def status(state, **extra):
            result = {'run_id': run_id, 'status': state, 'provider': provider.summary(),
                'manual_candidate_postprocessing': False, **extra}
            write_json(folder / 'autonomous_status.json', result)
            return result
        if (folder / 'release/release.json').exists():
            release = read_json(folder / 'release/release.json')
            for name, digest in release['files'].items():
                if sha256(folder / 'release' / name) != digest:
                    raise ValueError('Released artifact changed')
            validate_published_release(folder / 'release/release.json')
            return status('qualified', release=str(folder / 'release/release.json'))
        status('running', stage='preflight')
        try:
            journal.stage('snapshot', current, lambda out: snapshot_code(root, out)[0])
            baseline = validate_candidates(root, [config['baseline']])[0]
            if baseline['id'] != 'pooled-v4-1' or baseline['io_contract'] != 'npz_v1':
                raise ValueError('Explicit unchanged pooled-v4-1 NPZ baseline required')
            # Baseline bytes become part of run-owned evidence before model calls.
            def freeze_baseline(out):
                shutil.copyfile(baseline['code_artifact'], out / 'candidate.py')
                if sha256(out / 'candidate.py') != baseline['code_sha256']:
                    raise ValueError('Baseline changed during freeze')
                return dict(baseline, code_artifact=str(out / 'candidate.py'))
            baseline = journal.stage('baseline-source', baseline, freeze_baseline)
            baseline_source = Path(baseline['code_artifact']).read_text(encoding='utf-8')
            limits = config.get('execution_limits', {'memory_limit': '8g', 'cpu_limit': 1})
            prepared = journal.stage('real-inputs', {'protocol': config['real_benchmark_protocol'], 'limits': limits},
                lambda out: prepare_dense_protocol(root, config['real_benchmark_protocol'], out / 'dense', execution_limits=limits))
            frozen = journal.stage('real-protocol', prepared, lambda out: freeze_protocol(root, prepared['protocol']))
            image = frozen['protocol']['image']
            cases = frozen['protocol']['datasets']
            if len(cases) != 1:
                raise ValueError('Qualification currently requires exactly one explicit matched DNA case')
            case = cases[0]
            role_contract = '\nFrozen machine contract:\n' + json.dumps(machine_contract(config, frozen['protocol']), ensure_ascii=False)
            truth = next(e['truth'] for e in case['evaluations'] if e['task'] == 'cna_profile')
            def real_application(out, candidate):
                verify_frozen(frozen)
                app = apply_candidate(case['observation'], candidate, out / 'application', image=image,
                    timeout=frozen['protocol']['timeout_seconds'], execution_limits=limits)
                if app['status'] == 'completed':
                    try:
                        export_profile(case['observation'], app['prediction'], out / 'profile',
                            patient_id=case['patient_id'], section_id=case['section_id'])
                        app['profile'] = str(out / 'profile/profile.json')
                    except (ValueError, RuntimeError) as exc:
                        app.update(status='rejected_output', reason=redact(exc))
                return app
            base_app = journal.stage('baseline-real', {'baseline': baseline, 'protocol': frozen},
                lambda out: real_application(out, baseline))
            if base_app['status'] != 'completed' or 'profile' not in base_app:
                return status('blocked', category='baseline_execution', evidence=base_app)
            def score_base(out):
                report = evaluate_cna_profile(root, {baseline['id']: base_app['profile']}, truth, out / 'score')
                return {'report': report, 'directory': str(out / 'score')}
            base_score = journal.stage('baseline-real-score', {'profile': base_app['profile'], 'truth': truth}, score_base)
            if not provider.configured:
                return status('blocked', category='authentication', reason='Model key is absent from the launching process')
            capability = journal.stage('capability', {'model': provider.model, 'endpoint': provider.base_url},
                lambda out: provider.capability_check())
            if not capability.get('supported'):
                return status('blocked', category='model_capability', evidence=capability)
            worker = DeepAgentsWorker(provider, capability['backend'], max_steps=64)
            evidence = journal.stage('evidence', {'code': current['code_digest']},
                lambda out: freeze_evidence(root, out)[0])
            def model_stage(name, role, prompt, artifact, initial=None, evidence_context=None):
                def call(out):
                    result = worker.run(role, prompt, out / 'workers', evidence=evidence_context,
                        required_artifacts=artifact, initial_files=initial)
                    if role == 'code_reviewer':
                        try:
                            document = read_json(Path(result.workspace) / 'review.json')
                        except (ValueError, OSError) as exc:
                            raise ProviderError('model_output', 'Reviewer must write valid review.json') from exc
                        if (not isinstance(document, dict) or not isinstance(document.get('blockers'), list)
                                or not isinstance(document.get('recommendations'), list)):
                            raise ProviderError('model_output', 'Review requires blockers and recommendations lists')
                    return asdict(result)
                for attempt in range(3):
                    try:
                        return journal.stage(name, {'role': role, 'prompt': prompt, 'initial': initial,
                            'evidence': evidence_context}, call)
                    except ProviderError as exc:
                        if role == 'developer' or exc.category in {'authentication', 'quota', 'unsupported_capability'} or attempt == 2:
                            raise
            research = model_stage('research', 'researcher',
                'Develop a research brief for robust relative RNA CNA estimation. Propose several competing '
                'mechanisms, failure modes, assumptions and rejection behavior. Use only inspected sources; '
                'do not fabricate citations. The target must improve a fixed prior estimator on simulation '
                'AND matched bulk DNA concordance. RNA-only counts cannot identify historical WGD or absolute '
                'copy number. Write evidence.md. No access to patient expression or truth is permitted.',
                ['evidence.md'], evidence_context=evidence)
            research_text = (Path(research['workspace']) / 'evidence.md').read_text()[:22000]
            feedback = {'objective': 'Improve the fixed strong baseline, not just execute successfully',
                        'requirements': policy, 'real_data_policy': 'P6 is a public repeated qualification benchmark, not held-out patient validation'}
            predecessor = baseline
            previous_hashes = {baseline['code_sha256']}
            maximum = config.get('max_rounds')
            if maximum is not None and (type(maximum) is not int or maximum < 1):
                raise ValueError('max_rounds must be null or a positive integer')
            round_index = 0
            while maximum is None or round_index < maximum:
                round_index += 1
                tag = f'round-{round_index:03d}'
                status('running', stage=tag, completed_rounds=round_index - 1)
                consumed_failure = folder / (tag + '-generation-failed.json')
                if consumed_failure.exists():
                    failure = read_json(consumed_failure)
                    saved_feedback = failure.get('scientific_feedback')
                    if (not isinstance(saved_feedback, dict)
                            or stable_hash(saved_feedback) != failure.get('scientific_feedback_sha256')
                            or failure.get('predecessor') != predecessor
                            or sha256(predecessor['code_artifact']) != predecessor['code_sha256']):
                        raise ValueError('Generation-failure context or predecessor changed; cannot resume')
                    feedback = saved_feedback
                    continue
                source = Path(predecessor['code_artifact']).read_text()
                write_json(folder / (tag + '-feedback.json'), feedback)
                prompt = candidate_contract + role_contract + '\nThis is an autonomous development revision. '
                prompt += revision_instruction(feedback) + '\n'
                prompt += ('Use the supplied predecessor candidate.py and actual feedback. baseline.py is a '
                    'read-only reference copy of the original frozen baseline, unchanged across revisions; '
                    'compare against it without editing it. You own all algorithm code and '
                    'must repair syntax, masks, numeric bugs and scientific performance yourself. No later human '
                    'patches are allowed. Preserve zero-depth abstention, all-zero abstention, genomic permutation '
                    'equivariance and masked-count invariance. Do not filter difficult entries that the fixed '
                    'baseline can call. Evaluation masks are frozen before your predictions. Design must remain '
                    'general: no sample IDs, truth-derived chromosome templates, hardcoded CNA intervals or '
                    'simulator-seed detection. The real input has 3712 rows and 19755 genes, but code must work '
                    'on arbitrary shapes; all comparisons share a frozen resource envelope. No need to emit '
                    'uncalibrated tumor scores. Write candidate.py and design.md.\n'
                    'Machine feedback (simulation development or public benchmark selection, not independent validation):\n')
                prompt += feedback_for_model(feedback)
                try:
                    generated = model_stage(tag + '-develop', 'developer', prompt, ['candidate.py', 'design.md'],
                        initial={'candidate.py': source, 'baseline.py': baseline_source}, evidence_context=research_text)
                except ProviderError as exc:
                    if exc.category in {'authentication', 'quota', 'unsupported_capability'}:
                        raise
                    # Transport/submission failure says nothing about the
                    # evaluated predecessor. Preserve its scientific context
                    # and never promote partial worker files into a revision.
                    write_json(consumed_failure, {'category': exc.category, 'reason': redact(exc),
                        'scientific_feedback': feedback, 'scientific_feedback_sha256': stable_hash(feedback),
                        'predecessor': predecessor, 'incomplete_worker_artifacts_ignored': True})
                    continue
                workspace = Path(generated['workspace'])
                code = verify_worker_artifact(generated, 'candidate.py')
                verify_worker_artifact(generated, 'design.md')
                candidate = dict(baseline, id=f'api-r{round_index:03d}', code_artifact=str(code),
                                 code_sha256=sha256(code), origin='runtime_api_generated', arguments=[], **resolution)
                syntax = check_candidate_code(code)
                candidate['io_contract'] = 'npz_v1'
                if candidate['code_sha256'] in previous_hashes:
                    syntax = {'passed': False, 'reason': 'Unchanged or previously tried candidate bytes; propose an actual revision'}
                previous_hashes.add(candidate['code_sha256'])
                write_json(folder / (tag + '-candidate.json'), {'candidate': candidate, 'worker_result': generated,
                    'parent_sha256': predecessor['code_sha256'], 'syntax': syntax})
                predecessor = candidate
                if not syntax['passed']:
                    feedback = {'syntax_or_revision_failure': syntax}
                    continue
                review = model_stage(tag + '-review', 'code_reviewer',
                    'The following contract applies to the candidate, not to your review artifact. '
                    'Your only output is review.json; do not rewrite candidate.py or design.md.\n'
                    '<candidate_contract>\n' + candidate_contract + '\n</candidate_contract>\n' + role_contract +
                    '\nInspect the attached candidate.py and design.md. Write review.json with keys blockers '
                    '(list of concrete bugs/input violations), recommendations (list) and rationale. '
                    'Check count masks, zero-depth, sort/restore genomic order, no truth/ID leakage, '
                    'finite values, memory use and actual mechanism. Do not edit candidate.py. '
                    'The input contract is authoritative: count_mask=True means observed/assayed and '
                    'False means missing. Do not require automatic polarity detection, extra unavailable '
                    'inputs or unrelated capabilities as blockers. Concrete reproducible bugs and violations '
                    'of this contract remain blockers. You cannot certify performance without numerical evidence.', ['review.json'],
                    initial={'candidate.py': code.read_text(), 'design.md': (workspace / 'design.md').read_text()})
                review_doc = read_json(Path(review['workspace']) / 'review.json')
                if not isinstance(review_doc.get('blockers'), list) or not isinstance(review_doc.get('recommendations'), list):
                    feedback = {'review_contract_error': 'Reviewer must provide blockers and recommendations lists'}
                    continue
                if review_doc['blockers']:
                    feedback = {'code_review': review_doc}
                    continue
                dev = journal.stage(tag + '-development', {'candidate': candidate, 'baseline': baseline},
                    lambda out: run_simulation_batch(root, [baseline, candidate], out, seeds=[95101, 95107],
                        scenarios=SCENARIOS, split='development', image=image, execution_limits=limits,
                        timeout=config.get('candidate_timeout_seconds', 180)), resume_incomplete=True)
                dev_gate = assess_simulation(dev['rows'], candidate['id'], [95101, 95107], SCENARIOS, policy)
                semantics = journal.stage(tag + '-semantics', {'candidate': candidate},
                    lambda out: audit_semantics(root, candidate, dev['rows'][0]['observation_manifest'], out / 'audit',
                                               image=image, timeout=config.get('candidate_timeout_seconds', 180)))
                passed_dev = dev_gate['qualified'] is True and semantics['status'] == 'passed'
                feedback = {'development': compact_feedback(dev), 'gates': dev_gate,
                            'input_semantics': semantics['checks'], 'review_recommendations': review_doc['recommendations']}
                def analyze_feedback(measured_feedback):
                    analysis = model_stage(tag + '-analysis', 'performance_analyst',
                        'Your only output is analysis.md. candidate.py and design.md are read-only reference '
                        'copies of the evaluated revision; baseline.py is a read-only copy of the original '
                        'frozen baseline. Inspect all three files alongside the measured feedback before '
                        'diagnosing the implementation. Do not edit these files or execute code.\n'
                        'The following contract applies to candidate algorithms, not to your output artifact.\n'
                        '<candidate_contract>\n' + candidate_contract + '\n</candidate_contract>\n' + role_contract +
                        '\nExplain the observed failures using concrete code and result evidence; distinguish '
                        'confirmed defects from testable hypotheses. Diagnose execution or input correctness '
                        'failures first and recommend minimal repairs that preserve the existing mechanism. '
                        'Only when correctness is established, propose general, testable improvements for '
                        'measured performance failures. The simulation CNA threshold is fixed at 0.25 in '
                        'log2_relative_expression units. Do not propose custom gain/loss thresholds, output '
                        'rescaling to bypass that threshold, or abstaining on entries the frozen baseline '
                        'can call. All fixed coverage rules and denominators remain in force. Do not lower '
                        'gates, modify the simulator/evaluator or frozen baseline, or use patient truth. '
                        'Passing simulation does not establish matched-DNA improvement. Use only the supplied '
                        'aggregate real-data metrics, never request patient arrays or locus-level labels. '
                        'Submit a prioritized diagnosis and one next testable revision; its success will be '
                        'measured after implementation, not guaranteed in this report.\n' +
                        feedback_for_model(measured_feedback, max_chars=22000), ['analysis.md'],
                        initial={'candidate.py': code.read_text(), 'design.md': (workspace / 'design.md').read_text(),
                                 'baseline.py': baseline_source}, evidence_context=research_text)
                    # Retain the complete report in durable feedback; the
                    # structured prompt compactor keeps bounded head/tail
                    # evidence without silently discarding recommendations.
                    return dict(measured_feedback,
                        analysis=(Path(analysis['workspace']) / 'analysis.md').read_text())

                if not passed_dev:
                    feedback = analyze_feedback(feedback)
                    continue
                # Freeze this exact revision before generating unseen simulation seeds.
                seeds = [100003 + round_index * 10000 + 37 * i for i in range(10)]
                freeze = {'candidate': candidate, 'baseline': baseline, 'policy': policy,
                    'seeds': seeds, 'scenarios': SCENARIOS, 'code_digest': current['code_digest'],
                    'real_protocol_sha256': stable_hash(frozen), 'model_generated_sha256': sha256(code)}
                journal.stage(tag + '-freeze', freeze, lambda out: {'freeze': str(write_json(out / 'freeze.json', freeze))})
                validation = journal.stage(tag + '-validation', freeze,
                    lambda out: run_simulation_batch(root, [baseline, candidate], out, seeds=seeds,
                        scenarios=SCENARIOS, split='evaluation', image=image, execution_limits=limits,
                        timeout=config.get('candidate_timeout_seconds', 180)), resume_incomplete=True)
                validation_gate = assess_simulation(validation['rows'], candidate['id'], seeds, SCENARIOS, policy)
                if validation_gate['qualified'] is not True:
                    feedback = {'previous_validation_now_consumed_as_development': compact_feedback(validation),
                                'gates': validation_gate, 'next_validation': 'Fresh disjoint seeds; no claim the old batch remains independent'}
                    feedback = analyze_feedback(feedback)
                    continue
                real = journal.stage(tag + '-real', {'candidate': candidate, 'protocol': frozen},
                    lambda out: real_application(out, candidate))
                if real['status'] != 'completed' or 'profile' not in real:
                    feedback = {'real_execution_failure': real.get('reason', real['status']),
                                'scope': 'Public benchmark execution feedback only, no patient arrays'}
                    feedback = analyze_feedback(feedback)
                    continue
                def score_real(out):
                    profiles = {baseline['id']: base_app['profile'], candidate['id']: real['profile']}
                    report = evaluate_cna_profile(root, profiles, truth, out / 'score')
                    for method, path in profiles.items():
                        report['profiles'][method]['_profile_manifest'] = path
                    write_json(out / 'score/result.json', report)
                    domain = real_domain_evidence(base_score['directory'], out / 'score', baseline['id'], candidate['id'])
                    # Baseline callability is fixed before new-candidate output;
                    # require coverage of its actual spot/gene entries as well
                    # as bin identities. Otherwise easy-spot selection can game
                    # even a full-bin bulk comparison.
                    import numpy as np
                    base_meta, new_meta = read_json(base_app['prediction']), read_json(real['prediction'])
                    with np.load(Path(base_app['prediction']).parent / base_meta['arrays_file'], allow_pickle=False) as old:
                        baseline_calls = old['callable_mask']
                    with np.load(Path(real['prediction']).parent / new_meta['arrays_file'], allow_pickle=False) as new:
                        proposed_calls = new['callable_mask']
                    domain['candidate_covers_baseline_domain'] = bool(domain['candidate_covers_baseline_domain'] and
                        proposed_calls.shape == baseline_calls.shape and proposed_calls[baseline_calls].all())
                    gate = assess_real(report, candidate['id'], baseline['id'], policy, domain_evidence=domain)
                    return {'report': report, 'domain': domain, 'gate': gate}
                real_score = journal.stage(tag + '-real-score', {'candidate': candidate, 'baseline': baseline,
                    'profiles': [base_app['profile'], real['profile']]}, score_real)
                if real_score['gate']['qualified'] is not True:
                    feedback = {'development': compact_feedback(dev), 'real_public_selection': real_score['gate'],
                        'scope': 'Repeated public single-patient benchmark selection, not unseen clinical validation. No locus-specific DNA information is exposed.'}
                    feedback = analyze_feedback(feedback)
                    continue
                verify_frozen(frozen)
                if sha256(code) != freeze['model_generated_sha256']:
                    raise ValueError('Candidate changed after model generation/freeze')
                final_release = folder / 'release'
                if final_release.exists():
                    # Preserve an interrupted older publication without treating
                    # its partial contents as an accepted algorithm.
                    incomplete = folder / f'release-incomplete-{len(list(folder.glob("release-incomplete-*"))):03d}'
                    final_release.rename(incomplete)
                release = folder / f'release-pending-{len(list(folder.glob("release-pending-*"))):03d}'
                release.mkdir(exist_ok=False)
                shutil.copyfile(code, release / 'candidate.py')
                shutil.copyfile(workspace / 'design.md', release / 'design.md')
                verification_inputs = prepare_release_inputs(candidate, freeze['model_generated_sha256'],
                    validation, folder / 'stages' / (tag + '-validation') / 'complete.json', final_release,
                    image=image, execution_limits=limits,
                    timeout_seconds=config.get('candidate_timeout_seconds', 180))
                verification_stage = tag + '-release-verification'
                journal.stage(verification_stage, verification_inputs,
                    lambda out: verify_staged_release(verification_inputs, release, out), resume_incomplete=True)
                verification_receipt = folder / 'stages' / verification_stage / 'complete.json'
                verify_release_receipt(verification_receipt, verification_inputs, package=release)
                write_json(release / 'qualification.json', {'simulation': validation_gate,
                    'semantics': semantics, 'real': real_score['gate'], 'policy': policy,
                    'manual_candidate_postprocessing': False, 'candidate_sha256': candidate['code_sha256'],
                    'limits': ['Single simulation family', 'Single public patient used for benchmark selection',
                               'No absolute copy, spot DNA accuracy, CN-LOH or historical WGD validation']})
                write_json(release / 'candidate.json', dict(candidate, code_artifact=str(final_release / 'candidate.py')))
                (release / 'README.md').write_text('# Automatically qualified relative RNA CNA candidate\n\n'
                    'The candidate.py bytes match the model-generated and evaluated revision exactly.\n'
                    'Run: python candidate.py --input INPUT.npz --output OUTPUT.npz\n\n'
                    'See design.md for assumptions and qualification.json for every deterministic gate.\n'
                    'Input contains counts, count_mask, reference_mask, genomic coordinates and opaque IDs.\n'
                    'Requires NumPy, SciPy and scikit-learn in the frozen candidate image.\n'
                    'Qualification is specific to the stated synthetic and public P6 benchmarks.\n'
                    'Repeated public-patient selection is not independent patient validation.\n')
                files = {p.name: sha256(p) for p in release.iterdir() if p.is_file()}
                write_json(release / 'release.json', {'status': 'qualified', 'files': files,
                    'candidate_sha256': candidate['code_sha256'], 'source_workspace': str(workspace),
                    'rounds': round_index, 'source_run': run_id, 'provider': provider.summary(),
                    'verification': {'stage': verification_stage, 'receipt': str(verification_receipt),
                                     'sha256': sha256(verification_receipt)},
                    'manual_candidate_postprocessing': False})
                release.rename(final_release)
                return status('qualified', rounds=round_index, release=str(final_release / 'release.json'))
            return status('not_qualified', rounds=round_index, reason='Configured research-round limit reached; no qualified release created')
        except (ProviderError, ValueError, RuntimeError, OSError, KeyError) as exc:
            return status('blocked', category=getattr(exc, 'category', type(exc).__name__), reason=redact(exc))
