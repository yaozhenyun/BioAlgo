"""Transported to and executed only on the BioAlgo server; no BioAlgo imports."""
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

reader = types.ModuleType('monitor_remote_reader')
exec(compile(READER_SOURCE, 'remote_reader.py', 'exec'), reader.__dict__)
REAL_RUNS = reader.RUNS


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='bioalgo-monitor-reader-test-')
        self.root = Path(self.temp.name)
        reader.RUNS = self.root/'runs'
        reader.RUNS.mkdir()
        self.run = reader.RUNS/'cluster-dual-bin25-20261019-c19-parent'
        self.run.mkdir()

    def tearDown(self):
        reader.RUNS = REAL_RUNS
        self.temp.cleanup()

    def put(self, name, value):
        p = self.run/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))
        return p

    def test_paths_symlinks_and_nonregular_files_are_refused(self):
        outside = self.root/'outside.json'
        outside.write_text('{"private":true}')
        (self.run/'link.json').symlink_to(outside)
        (self.run/'indirect').symlink_to(self.root, target_is_directory=True)
        for path in ['../outside.json', '/etc/passwd', 'link.json', 'indirect/outside.json', 'a//b', './x']:
            with self.assertRaises((OSError, ValueError)):
                reader.read_artifact(self.run.name, path)
        self.assertIsNone(reader.read_json(self.run/'indirect/outside.json'))
        self.assertIsNone(reader.read_json(self.run/'link.json'))
        import os
        os.mkfifo(self.run/'pipe.json')
        with self.assertRaises(ValueError):
            reader.read_bytes(self.run/'pipe.json', 100)

    def test_hash_size_and_type_checks(self):
        p = self.run/'candidate.py'
        p.write_bytes(b'print("never executed")\n')
        expected = hashlib.sha256(p.read_bytes()).hexdigest()
        value = reader.read_artifact(self.run.name, 'candidate.py', expected)
        self.assertTrue(value['verified'])
        self.assertEqual(value['sha256'], expected)
        with self.assertRaises(ValueError):
            reader.read_artifact(self.run.name, 'candidate.py', '0'*64)
        with self.assertRaises(ValueError):
            reader.read_bytes(p, 3)
        (self.run/'secret.bin').write_bytes(b'abc')
        with self.assertRaises(ValueError):
            reader.read_artifact(self.run.name, 'secret.bin')

    def test_round_order_and_unconfirmed_stage(self):
        self.put('archive/seed.json', {})
        self.put('archive/round-003.json', {})
        self.put('archive/round-010.json', {})
        self.put('stages/round-011-plan/attempt-000/started.json', {})
        self.put('stages/round-010-develop/attempt-000/result.json', {})
        detail = reader.run_detail(self.run.name)
        self.assertEqual(detail['selected_round'], 'round-011')
        self.assertEqual([r['id'] for r in detail['rounds']], ['seed', 'round-003', 'round-010', 'round-011'])
        statuses = {r['name']:r['status'] for r in detail['stages']}
        self.assertEqual(statuses['round-011-plan'], 'unconfirmed')
        self.assertEqual(statuses['round-010-develop'], 'result_ready')
        self.assertFalse(detail['process_live'])

    def test_incomplete_mean_never_imputes_missing_patient(self):
        patients = {p:{'candidate':{'PCC':v},'CopyKAT':{'PCC':0.1}} for p,v in zip(['P2','P5','P6','P9'],[0.1,0.2,0.3,0.4])}
        full = reader.real_means({'patients':patients})
        self.assertAlmostEqual(full['candidate']['PCC'], 0.25)
        self.assertTrue(full['complete_patient_set'])
        del patients['P9']
        self.assertIsNone(reader.real_means({'patients':patients})['candidate']['PCC'])
        self.assertIsNone(reader.metric_cell({'mean':None,'defined':0,'planned':3})['value'])
        self.assertIsNone(reader.finite(float('nan')))
        self.assertIsNone(reader.finite(True))

    def fake_process(self, directory, pid, args, state='S', tick='12345'):
        p = directory/str(pid)
        p.mkdir()
        fields = [state]+['0']*18+[tick]+['0']*5
        (p/'stat').write_text(str(pid)+' (python worker) '+' '.join(fields))
        (p/'cmdline').write_bytes(('\0'.join(args)+'\0').encode())

    def test_live_scan_matches_actual_cli_and_excludes_zombie_and_mentions(self):
        proc = self.root/'proc'
        proc.mkdir()
        args = ['python','-B','-m','bioalgo','--project','/project','run','--run-id',self.run.name]
        self.fake_process(proc, 11, args)
        self.fake_process(proc, 12, args, state='Z')
        self.fake_process(proc, 13, ['python','-c','bioalgo run --run-id '+self.run.name])
        found = reader.process_scan(proc)
        self.assertEqual([p['pid'] for p in found], [11])
        self.assertEqual(found[0]['start_ticks'], '12345')
        self.assertNotIn('args', found[0])

    def test_studio_adapter_process_is_bound_to_owned_run(self):
        name='studio-20261023T120000Z-0123abcd-parent'
        run=reader.RUNS/name
        run.mkdir()
        invocation='00000000-0000-4000-8000-000000000001'
        (run/'studio-owner.json').write_text(json.dumps({'invocation_id':invocation}))
        proc=self.root/'proc';proc.mkdir()
        self.fake_process(proc, 42, ['python','-B',str(reader.ROOT/'runtime/studio/lane.py'),invocation,'parent'])
        self.fake_process(proc, 43, ['python','-B',str(reader.ROOT/'runtime/studio/lane.py'),'another-invocation','parent'])
        found=reader.process_scan(proc)
        self.assertEqual([p['pid'] for p in found], [42])
        self.assertEqual(found[0]['runs'], [name])
        self.assertEqual(found[0]['role'], 'campaign')

    def test_studio_invocations_are_visible_and_process_identity_is_supported(self):
        name = 'studio-20261023T082000Z-a1b2c3d4-parent'
        (reader.RUNS/name).mkdir()
        proc = self.root/'proc'
        proc.mkdir()
        self.fake_process(proc, 15, ['python', '-m', 'bioalgo', 'run', '--run-id', name])
        found = reader.process_scan(proc)
        self.assertEqual(found[0]['runs'], [name])
        with patch.object(reader, 'process_scan', return_value=found):
            runs = reader.list_runs()['runs']
        group = next(item for item in runs if item['id'] == 'studio-20261023T082000Z-a1b2c3d4')
        self.assertEqual(group['lanes'][0]['id'], name)
        self.assertEqual(group['status'], 'running')
        (reader.RUNS/name/'status.json').write_text('{"status":"completed","scientific_qualification":false}')
        with patch.object(reader, 'process_scan', return_value=[]):
            completed = next(item for item in reader.list_runs()['runs'] if item['id'] == group['id'])
        self.assertEqual(completed['status'], 'completed')

    def test_bad_json_and_events_do_not_crash_reader(self):
        self.put('status.json', [])
        self.assertEqual(reader.compact_status(reader.read_json(self.run/'status.json', {}))['provider']['unknown_completions'], 0)
        (self.run/'campaign-events.jsonl').write_text('partial\n[]\n{"event":"ok","payload":null}\n')
        self.assertEqual(reader.events_tail(self.run)[0]['event'], 'ok')

    def test_wrong_manifest_cannot_expose_other_candidate_figures(self):
        self.put('archive/round-001.json', {})
        manifest = self.put('figures/manifest.json', {'candidate_id':'round-002','figure_inventory':[]})
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        self.put('visualizations/index.json', {'reports':[{'candidate_id':'round-001','manifest':str(manifest),'manifest_sha256':digest}]})
        value = reader.run_detail(self.run.name)
        self.assertEqual(value['figure_status'], 'identity_mismatch')
        self.assertEqual(value['figures'], [])

    def test_stage_root_receipt_and_newer_retry(self):
        import os
        started = self.put('stages/round-001-plan/attempt-000/started.json', {})
        receipt = self.put('stages/round-001-plan/complete.json', {'result': {'ok': True}})
        os.utime(started, (100, 100))
        os.utime(receipt, (200, 200))
        self.assertEqual(reader.stages(self.run)[0]['status'], 'completed')
        retry = self.put('stages/round-001-plan/attempt-001/started.json', {})
        os.utime(retry, (300, 300))
        self.assertEqual(reader.stages(self.run)[0]['status'], 'unconfirmed')

    def test_activity_requires_live_process_and_omits_model_payload(self):
        self.put('status.json', {'status': 'running'})
        started = self.put('stages/round-003-plan-submission-0/attempt-000/started.json', {})
        ledger = self.run/'model_requests.jsonl'
        ledger.write_text(json.dumps({'event': 'request_start', 'request_id': 'one', 'role': 'experiment_manager',
                                     'timestamp': started.stat().st_mtime+1, 'prompt': 'PRIVATE', 'api_key': 'PRIVATE'})+'\npartial')
        with patch.object(reader, 'process_scan', return_value=[]):
            stopped = reader.activity(self.run.name)
        self.assertEqual(stopped['status'], 'interrupted')
        self.assertEqual(stopped['request']['status'], 'interrupted')
        self.assertEqual(stopped['round_id'], 'round-003')
        self.assertNotIn('PRIVATE', json.dumps(stopped))
        process = {'role': 'campaign', 'runs': [self.run.name], 'state': 'S'}
        live = reader.activity(self.run.name, processes=[process])
        self.assertEqual(live['subagent'], 'experiment_manager')
        self.assertEqual(live['request']['status'], 'pending')
        self.assertIsNone(live['progress']['total_stages'])
        process['state'] = 'T'
        self.assertEqual(reader.activity(self.run.name, processes=[process])['status'], 'paused')
        self.put('stages/round-003-plan-submission-0/complete.json', {})
        self.put('status.json', {'status': 'completed', 'scientific_qualification': False})
        done = reader.activity(self.run.name, processes=[])
        self.assertEqual(done['status'], 'completed')
        self.assertIsNone(done['request'])

    def test_old_pending_global_request_cannot_be_current_subagent(self):
        started = self.put('stages/round-002-development/attempt-000/started.json', {})
        (self.run/'model_requests.jsonl').write_text(json.dumps({'event': 'request_start', 'request_id': 'stale',
             'role': 'algorithm_developer', 'timestamp': started.stat().st_mtime-10})+'\n')
        value = reader.activity(self.run.name, processes=[])
        self.assertEqual(value['subagent'], 'evaluation')
        self.assertEqual(value['stage_kind'], 'scientific_evaluation')
        self.assertIsNone(value['request'])
        self.assertEqual(reader.stage_role('round-002-figures'), 'figure_generator')
        self.assertEqual(reader.stage_role('round-002-visualization-page'), 'report_builder')

    def test_activity_round_is_independent_of_selected_historical_result(self):
        self.put('archive/round-001.json', {})
        self.put('stages/round-002-review/attempt-000/started.json', {})
        with patch.object(reader, 'process_scan', return_value=[]):
            detail = reader.run_detail(self.run.name, 'round-001')
        self.assertEqual(detail['selected_round'], 'round-001')
        self.assertEqual(detail['activity']['round_id'], 'round-002')

    def put_figures(self, rid, ordinal='002', mode='supplied', copykat='rendered'):
        self.put('archive/'+rid+'.json', {})
        filename = ordinal+'-simulation-cna-206003-genome.png'
        figure = {'id': filename[:-4], 'file': filename, 'type': 'cna_heatmap', 'title': 'CNA comparison'}
        case = {'id': 'simulation-cna-206003', 'kind': 'simulation', 'reference_mode': mode,
                'figures': [figure], 'display_sampling': {'panel_states': {'current': 'rendered', 'CopyKAT': copykat}}}
        manifest = self.put('figures/'+rid+'/manifest.json', {'candidate_id': rid, 'cases': [case],
                'visualization_status': 'complete', 'figure_inventory': [figure]})
        (manifest.parent/filename).write_bytes(b'PNG-test-content')
        index = reader.read_json(self.run/'visualizations/index.json', {})
        reports = index.get('reports', [])
        reports.append({'candidate_id': rid, 'manifest': str(manifest),
                        'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()})
        self.put('visualizations/index.json', {'reports': reports})
        return manifest, figure

    def test_matching_preserves_reference_mode_and_ignores_ordinal(self):
        self.put_figures('round-001', ordinal='002')
        self.put_figures('round-002', ordinal='117')
        self.put_figures('round-003', ordinal='117', mode='reference_free')
        a = reader.figure_bundle(self.run, 'round-001')['figures'][0]
        b = reader.figure_bundle(self.run, 'round-002')['figures'][0]
        c = reader.figure_bundle(self.run, 'round-003')['figures'][0]
        self.assertEqual(a['comparison_key'], b['comparison_key'])
        self.assertNotEqual(a['comparison_key'], c['comparison_key'])
        self.assertEqual(a['methods'], ['candidate', 'CopyKAT'])
        self.assertFalse(a['baseline_only'])
        self.assertEqual(a['presentation'], 'shared_panel')
        case = {'id': 'case', 'kind': 'real', 'display_sampling': {'panel_states': {'CopyKAT': 'rendered'}}}
        self.assertEqual(reader.figure_metadata({'id': 'case-he', 'type': 'he_image'}, case, self.run.name, 'round-001')['methods'], [])
        unscoped = {'id': 'metrics-001', 'type': 'accuracy'}
        self.assertNotEqual(reader.figure_metadata(unscoped, {}, self.run.name, 'round-001')['comparison_key'],
                            reader.figure_metadata(unscoped, {}, self.run.name, 'round-002')['comparison_key'])

    def test_baseline_only_uses_rendered_panels_and_saved_baseline_metrics(self):
        self.put_figures('round-001')
        self.put('round-001-feedback.json', {'development': [{'family': 'A', 'scenario': 'B',
                 'metrics': {'candidate': {'PCC': 0.8}, 'CopyKAT': {'PCC': 0.3}}}]})
        with patch.object(reader, 'process_scan', return_value=[]):
            comparison = reader.comparisons(self.run.name)
        base = next(item for item in comparison['items'] if item['role'] == 'baseline')
        self.assertEqual(base['tables']['simulation'][0]['candidate']['PCC']['value'], 0.3)
        self.assertEqual(base['figures'][0]['presentation'], 'shared_panel')
        self.assertIn('original figure', base['reason'])
        self.assertNotIn('he', base['tables'])
        self.assertFalse(base['delta_allowed'])
        self.put_figures('round-002', copykat='unavailable')
        with patch.object(reader, 'process_scan', return_value=[]):
            missing = next(item for item in reader.comparisons(self.run.name)['items'] if item['role'] == 'baseline')
        self.assertEqual(missing['figures'], [])
        self.assertIn('No verified', missing['reason'])

    def test_disappearing_or_changed_manifest_is_reported_without_false_images(self):
        manifest, figure = self.put_figures('round-001')
        (manifest.parent/figure['file']).unlink()
        bundle = reader.figure_bundle(self.run, 'round-001')
        self.assertEqual(bundle['figures'], [])
        self.assertEqual(len(bundle['missing_figures']), 1)
        manifest.write_text('{"candidate_id":')
        bundle = reader.figure_bundle(self.run, 'round-001')
        self.assertEqual(bundle['figure_status'], 'identity_mismatch')
        self.assertEqual(bundle['figures'], [])

    def test_seed_never_substitutes_unrelated_latest_parent(self):
        self.put_figures('round-001')
        unrelated = reader.RUNS/'cluster-dual-bin25-20261022-c22-parent'
        (unrelated/'archive').mkdir(parents=True)
        (unrelated/'archive/round-999.json').write_text('{}')
        with patch.object(reader, 'process_scan', return_value=[]):
            item = next(item for item in reader.comparisons(self.run.name)['items'] if item['role'] == 'seed')
        self.assertFalse(item['available'])
        self.assertEqual(item['run_id'], self.run.name)

    def test_cross_run_seed_requires_unique_measured_hash_match(self):
        source = reader.RUNS/'cluster-dual-bin25-20261018-c18-parent'
        (source/'archive').mkdir(parents=True)
        sha = 'a'*64
        (source/'archive/round-004.json').write_text(json.dumps({'code': {'sha256': sha}}))
        (source/'round-004-feedback.json').write_text(json.dumps({'measurement_identity': {'code_sha256': sha}}))
        self.put('archive/seed.json', {'code': {'path': str(source/'candidate.py'), 'sha256': sha}})
        self.assertEqual(reader.seed_provenance(self.run), (source.name, 'round-004'))
        (source/'round-004-feedback.json').write_text(json.dumps({'measurement_identity': {'code_sha256': 'b'*64}}))
        self.assertIsNone(reader.seed_provenance(self.run))


suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReaderTests)
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful():
    raise SystemExit(1)

# Read actual C19 artifacts and bind every displayed metric to its saved value.
run_id = 'cluster-dual-bin25-20261019-c19-denovo'
detail = reader.run_detail(run_id, 'round-005')
raw_feedback = json.loads(reader.read_bytes(REAL_RUNS/run_id/'round-005-feedback.json', reader.MAX_JSON))
assert detail['code_identity_consistent'] is True
code = next(x for x in detail['artifacts'] if x['kind']=='code')
code_value = reader.read_artifact(run_id, code['path'], code['expected_sha256'])
assert code_value['verified'] is True
assert detail['figures']
assert detail['figure_expected_count'] == len(detail['figures']) + len(detail['missing_figures'])
assert any(x['file']=='152-supplemental-HCC-3L-he.png' for x in detail['missing_figures'])
figure = detail['figures'][0]
image = reader.read_artifact(run_id, figure['path'], figure['expected_sha256'])
assert image['verified'] is True and base64.b64decode(image['data']).startswith(b'\x89PNG')
for field in ['patients','sections']:
    for row in detail['tables'][field]:
        raw = raw_feedback['real_public_selection'][field][row['id']]
        for metric in reader.METRICS:
            assert row['candidate'][metric]['value'] == raw['candidate'][metric]
            assert row['baseline'][metric]['value'] == raw['CopyKAT'][metric]
for field, raw_rows in [('simulation',raw_feedback['development']),('reference_free',raw_feedback['real_public_selection']['reference_capability']['metrics'])]:
    assert len(detail['tables'][field]) == len(raw_rows)
    for row, raw in zip(detail['tables'][field],raw_rows):
        for metric in reader.METRICS:
            assert row['candidate'][metric]['value'] == raw['metrics']['candidate'][metric]['mean']
            assert row['candidate'][metric]['defined'] == raw['metrics']['candidate'][metric]['defined']
        assert row['execution_summaries'] == raw.get('execution_summaries')
        assert row['negative_rmse'] == raw.get('negative_rmse')
assert detail['process_live'] is False
parent = reader.run_detail('cluster-dual-bin25-20261019-c19-parent')
assert parent['selected_round'] == 'round-005'
print(json.dumps({'tests_passed':result.testsRun,'C19':{'candidate_sha256':code_value['sha256'],'figure_sha256':image['sha256'],
      'figure_bytes':image['bytes'],'figures':len(detail['figures']),'expected_figures':detail['figure_expected_count'],
      'missing_figures':detail['missing_figures'],'table_rows':{k:len(v) for k,v in detail['tables'].items()},
      'main_real':detail['main_real'],'process_live':detail['process_live'],'parent_latest_round':parent['selected_round']},
      'reader_sha256':hashlib.sha256(READER_SOURCE.encode()).hexdigest(),'server_only_python':True,'campaign_started':False}))
