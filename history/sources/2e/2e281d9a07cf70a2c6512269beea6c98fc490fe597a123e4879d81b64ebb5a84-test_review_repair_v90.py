import json
from pathlib import Path

import numpy as np

from bioalgo import clone_split_probe, copykat_campaign, review_repair


def test_checker_uses_signatures_and_guards():
    src = '''def evaluate(raw, score, *, weight=1):
    return raw * score * weight

def select(p, dynamic, *, provisional=False):
    for t in range(p):
        if t or provisional:
            pooled = q + kernel
        kernel = dynamic()
        q = evaluate(0, 1, 2)
    return evaluate(0, 1, weight=2), evaluate(*dynamic())
'''
    packet = review_repair.preflight(src, '', {})
    assert [x['callee'] for x in packet['direct_call_arguments']] == ['evaluate']
    assert {x['name'] for x in packet['first_iteration_reads']} == {'q','kernel'}
    corrected = src.replace('if t or provisional:', 'if t:').replace('evaluate(0, 1, 2)', 'evaluate(0, 1)')
    after = review_repair.preflight(corrected, src, {})
    assert after['direct_call_arguments'] == after['first_iteration_reads'] == []
    assert after['parent_sha256'] == packet['candidate_sha256']


def test_sparse_fixture_has_small_sections_and_bound_counts(tmp_path):
    case = clone_split_probe.write_observation(tmp_path/'observation', boundary=True)
    manifest = json.loads(Path(case['observation_manifest']).read_text())
    assert manifest['id'] == clone_split_probe.BOUNDARY_VERSION
    with np.load(tmp_path/'observation'/manifest['arrays_file'], allow_pickle=False) as arrays:
        assert sorted(np.unique(arrays['section_ids'], return_counts=True)[1]) == [2,2,2,2,44,44]
        assert int(arrays['reference_mask'].sum()) == 4
        assert 'clone_labels' not in arrays


def test_bound_evidence_names_and_current_source_only():
    old = 'def route(d):\n    return None\n'
    source = 'def route(d):\n    d.fold[d.supplied] = 5\n    return route_after_handoff(d)\n'
    checks = review_repair.preflight(source, old, {'review_execution_boundary.json':'{"status":"completed"}'})
    assert checks['cli_evidence']['review_execution_boundary.json']['status']=='completed'
    scope = checks['candidate_control_paths']['training_and_reference_scope']
    assert any(i['changed'] and 'fold' in i['source'] for i in scope)
    review = {'blockers':[{'id':'moved_fold', 'source':{'name':'candidate.py',
                        'sha256':checks['candidate_sha256'],'start':2,'end':2}}]}
    targeted = review_repair.target_packet(source, review, [{'candidate_sha256':'prior'}])
    assert targeted['earlier_reviews'][0]['candidate_sha256']=='prior'
    assert [2,'    d.fold[d.supplied] = 5'] in targeted['blockers'][0]['candidate_excerpt']
    assert not review_repair.target_packet(old, review, [])['blockers'][0]['candidate_excerpt']


def test_boundary_probe_pairs_selected_parent_and_observation(tmp_path, monkeypatch):
    old = tmp_path/'old.py'
    old.write_text('old')
    parent = {'id':'round-002', 'correctness':'passed',
              'code':{'path':str(old),'sha256':copykat_campaign.sha256(old)}}
    candidate = {'id':'round-003','code_sha256':'new'}
    calls = []
    def apply(panel, source, output, **options):
        calls.append((source['code_sha256'], options['independent_observation']['observation_sha256']))
        return {'status':'completed', 'candidate_sha256':source['code_sha256'],
                'input_sha256':'same','partition_sha256':'same','relative_cna_sha256':source['code_sha256']}
    monkeypatch.setattr(copykat_campaign,'review_execution_probe',apply)
    def stage(name, inputs, execute):
        out = tmp_path/name
        out.mkdir()
        return execute(out)
    out = copykat_campaign.boundary_review_evidence(candidate,parent,stage=stage,name='pair',image='img',
                                                     limits={},timeout=30,round_deadline=None)
    assert [item[0] for item in calls] == ['new',parent['code']['sha256']]
    assert calls[0][1] == calls[1][1]
    assert out['paired_parent']['partitions_equal_up_to_relabeling']
    assert out['paired_parent']['relative_cna_equal'] is False
    calls.clear()
    copykat_campaign.boundary_review_evidence(candidate,{'id':None},stage=stage,name='fresh',image='img',
                                               limits={},timeout=30,round_deadline=None)
    assert [item[0] for item in calls] == ['new']
