"""Small installed-graph checks for the multipart archived-evidence contract."""
import json
from pathlib import Path

from bioalgo.provider import Provider
from bioalgo.workers import DeepAgentsWorker


def test_actual_analyst_graph_reads_approved_comparison_part_before_submission(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path / 'requests.jsonl', request_limit=2, max_retries=0)
    metric = -0.00016445911727514
    initial_files = {
        'candidate.py': '# Frozen candidate fixture.\n',
        'design.md': 'Frozen design fixture.\n',
        'baseline.py': '# Frozen baseline fixture.\n',
        'comparison.json': json.dumps({'case_pages': [
            {'file': 'comparison.part-001.json', 'case_ids': ['306007/empirical_nb/low_depth']}]}),
        'comparison.part-001.json': json.dumps({'cases': [{
            'case_id': '306007/empirical_nb/low_depth', 'seed': '306007',
            'family': 'empirical_nb', 'scenario': 'low_depth',
            'metrics': {'PCC': {'candidate': {'delta': metric}}}}]}),
    }
    calls = []

    def transport(payload):
        calls.append(payload)
        assert {tool['name'] for tool in payload['tools']} == {
            'ls', 'read_file', 'glob', 'grep', 'read_json', 'submit_analysis'}
        if len(calls) == 1:
            name, arguments = 'read_json', {
                'path': '/comparison.part-001.json', 'pointer': '/cases/0/metrics/PCC/candidate/delta'}
        else:
            outputs = [json.loads(item['output']) for item in payload['input']
                       if item.get('type') == 'function_call_output']
            assert len(outputs) == 1
            assert outputs[0]['ok'] and outputs[0]['complete'] and outputs[0]['value'] == metric
            name, arguments = 'submit_analysis', {'content': 'Fixture: selected parent comparison was read; no qualification claim.\n'}
        return {'status': 'completed', 'model': 'fixture', 'output': [{
            'type': 'function_call', 'name': name, 'call_id': f'call{len(calls)}',
            'arguments': json.dumps(arguments)}], 'usage': {'total_tokens': 1}}

    monkeypatch.setattr(provider, '_transport', transport)
    result = DeepAgentsWorker(provider, 'native', explicit_submission=True).run(
        'performance_analyst', 'Read the approved comparison part and submit the analysis.',
        tmp_path / 'workers', required_artifacts=['analysis.md'], initial_files=initial_files)
    assert provider.request_count == len(calls) == result.audit['requests_used'] == 2
    for name, content in initial_files.items():
        assert (Path(result.workspace) / name).read_text(encoding='utf-8') == content
    assert (Path(result.workspace) / 'analysis.md').is_file()
