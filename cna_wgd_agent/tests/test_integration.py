"""End-to-end protocol fixtures are deliberately not evidence of live API success."""
import json
from pathlib import Path
import re
import uuid

import numpy as np
import pytest

from bioalgo.cli import doctor
from bioalgo.live import export_candidate_inputs, run_live
from bioalgo.simulation import generate_world
from bioalgo.state import Store
from bioalgo.util import sha256, write_json
from bioalgo.workers import WorkerResult


def test_offline_doctor_without_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    result = doctor(tmp_path)
    assert result["offline_package_readiness"]["ready"]
    assert not result["live_api"]["configured"]


def test_candidate_export_has_only_allowed_observations(tmp_path):
    world = generate_world(tmp_path / "world", 7, "wgd", n_spots=24, n_genes=30)
    target = export_candidate_inputs(world["observation_manifest"], tmp_path / "candidate")
    with np.load(target, allow_pickle=False) as data:
        assert "counts" in data
        for key in ("wgd_section", "clone_labels", "cell_fractions", "rna_weights", "morphology_features", "coordinates", "history", "tumor_label"):
            assert key not in data
    assert not list((tmp_path / "candidate").glob("*truth*"))


def test_live_missing_key_saves_checkpoint_without_fake_candidates(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    result = run_live(tmp_path, {"budgets": {"max_model_requests": 24}}, "blocked-fixture")
    assert result["status"] == "blocked"
    assert result["live_candidates_generated"] == 0
    assert not result["scripted_fixture_substitution"]
    assert Path(result["report"]).exists()
    with Store(tmp_path / "runs/state.sqlite") as store:
        assert store.records("blocked-fixture", "candidate") == []


@pytest.mark.parametrize('gateway_interruption', [False, True])
@pytest.mark.parametrize('real_benchmark', [False, True])
@pytest.mark.parametrize('io_contract', ['npz_v1'])
def test_two_candidate_orchestration_with_explicit_protocol_fixture(monkeypatch, tmp_path, gateway_interruption, real_benchmark, io_contract):
    """An injected worker fixture tests scheduling/actual jobs; it is never a live validation."""
    import bioalgo.live as live
    monkeypatch.setenv("LLM_API_KEY", "TEST_ONLY_NEVER_SENT")
    monkeypatch.setattr(live.Provider, "capability_check", lambda self: {"supported": True, "backend": "native", "fixture": True})
    calls = []
    real_calls = []
    if real_benchmark:
        from bioalgo import real_execution
        def freeze(root, path):
            # On first entry this must precede even the planner; on resume it
            # verifies the same frozen fingerprint without rerunning inference.
            assert not calls or 'researcher' in calls
            return {'fixture': 'private-real-protocol'}
        def evaluate_real(root, frozen, selected, output):
            assert calls[-2:] == ['developer', 'developer']
            assert all(sha256(Path(c['code_artifact'])) == c['code_sha256'] for c in selected)
            assert all(c['io_contract'] == io_contract for c in selected)
            if io_contract == 'bioalgo_csr_v1':
                assert all(c['observation_conversion'] == 'npz_to_csr' for c in selected)
            real_calls.append('evaluated')
            result = {'status': 'partial', 'scope': 'Fixture: no real accuracy claim',
                'policy': 'No real-result repair', 'planned_pairs': 2, 'completed_pairs': 0,
                'applications': [], 'datasets': []}
            write_json(output / 'result.json', result)
            (output / 'prediction.bin').write_bytes(b'frozen real prediction fixture')
            return result
        monkeypatch.setattr(real_execution, 'freeze_protocol', freeze)
        monkeypatch.setattr(real_execution, 'run_real_panel', evaluate_real)

    class FixtureWorker:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, role, prompt, workspace, evidence=None, required_artifacts=(), initial_files=None):
            calls.append(role)
            assert 'private-real-protocol' not in prompt
            assert 'private-real-protocol' not in str(evidence)
            if gateway_interruption and role == 'researcher' and calls.count('researcher') == 1:
                from bioalgo.provider import ProviderError
                raise ProviderError('http_error', 'HTTP 504', diagnostic={'http_status': 504})
            folder = Path(workspace) / ("fixture_" + uuid.uuid4().hex)
            folder.mkdir(parents=True)
            if role == "planner":
                dependencies = {"research": ["planning"], "develop-a": ["research"], "develop-b": ["research"], "evaluate": ["develop-a", "develop-b"], "critic": ["evaluate"]}
                roles = {"research": "researcher", "develop-a": "developer", "develop-b": "developer", "evaluate": "deterministic", "critic": "critic"}
                write_json(folder / "plan.json", {"tasks": [{"id": k, "question": "Fixture question: " + k, "dependencies": v, "executor_role": roles[k], "output_contract": {"requires_artifacts": True}} for k, v in dependencies.items()]})
            elif role == "researcher":
                (folder / "evidence.md").write_text("Explicit orchestration test fixture, no external citation or live research claim.")
            elif role == "developer":
                assert "shape (spots, bins)" in prompt and "25 consecutive genes per bin" in prompt
                assert "with shapes equal to counts" not in prompt
                center = "median" if calls.count("developer") == 1 else "mean"
                code = """import argparse
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--input'); p.add_argument('--output'); a=p.parse_args()
with np.load(a.input,allow_pickle=False) as f:
    bins=f['gene_to_bin']; g=f['counts'].shape[1]; b=len(f['bin_ids'])
    counts=np.zeros((f['counts'].shape[0],b),float); called=np.zeros(counts.shape,bool)
    for j in range(b):
        members=bins==j
        counts[:,j]=np.where(f['count_mask'][:,members],f['counts'][:,members],0).sum(axis=1)
        called[:,j]=f['count_mask'][:,members].any(axis=1)
    depth=counts.sum(axis=1,keepdims=True)
    normalized=counts/np.maximum(depth,1)*10000
    refs=normalized[f['reference_mask']]
    signal=np.log2((normalized+.5)/(np.CENTER(refs,axis=0)+.5))
    called &= depth>0
    np.savez_compressed(a.output,relative_cna=signal,callable_mask=called)
""".replace("CENTER", center)
                if io_contract == 'bioalgo_csr_v1':
                    assert 'bioalgo_csr_v1' in prompt and 'OBSERVATIONS_NPZ' not in prompt
                    # Reused engineering baseline is explicit fixture code, never API evidence.
                    code = (Path(__file__).resolve().parents[1] / 'algorithms/streaming_rna_reference_v1/candidate.py').read_text()
                    if center == 'median':
                        code = code.replace('default=9)', 'default=1)')
                (folder / "candidate.py").write_text(code)
                (folder / "design.md").write_text("Test fixture with " + center + " reference. Not model-generated evidence.")
            elif role == "critic":
                if real_benchmark:
                    assert real_calls == ['evaluated']
                    assert 'Separate frozen real-data benchmark' in prompt
                write_json(folder / "review.json", {"action": "stop", "rationale": "Explicit orchestration fixture validated; no biological conclusion.", "scientific_outcome": "inconclusive"})
            return WorkerResult("Explicit scripted test fixture", str(folder), [], folder.name, "fixture", {"fixture": True})

    monkeypatch.setattr(live, "DeepAgentsWorker", FixtureWorker)
    config = {"mode": "live", "execution_backend": "local", "allow_local_execution": True,
              "candidate_io_contract": io_contract,
              "seeds": [137], "scenarios": ["cna"], "budgets": {"max_repair_attempts": 0, "max_model_requests": 24}}
    if real_benchmark:
        config['real_benchmark_protocol'] = 'fixture-protocol.json'
    result = run_live(tmp_path, config, "explicit-orchestration-fixture")
    if gateway_interruption:
        assert result['status'] == 'blocked' and result['category'] == 'http_error'
        result = run_live(tmp_path, config, 'explicit-orchestration-fixture', retry_failed_model_stages=True)
    expected_status = 'completed_with_failures' if real_benchmark else 'completed'
    assert result["status"] == expected_status, result
    assert calls == ["planner", "researcher"] + (['researcher'] if gateway_interruption else []) + ["developer", "developer", "critic"]
    with Store(tmp_path / "runs/state.sqlite") as store:
        candidates = store.records(result["run_id"], "candidate")
        assert len({c["code_sha256"] for c in candidates}) == 2
        assert all(c["output_resolution"] == "bin" and c["genes_per_bin"] == 25 for c in candidates)
        experiments = store.records(result["run_id"], "experiment")
        assert len(experiments) == 2
        assert all(Path(r["prediction_artifact"]).exists() for r in experiments)
        assert all(r["metrics"]["E5"]["status"] == "unsupported" for r in experiments)
        if io_contract == 'bioalgo_csr_v1':
            assert all(r['metrics']['candidate_io']['validation']['called_entries'] > 0 for r in experiments)
    before = list(calls)
    resumed = run_live(tmp_path, config, result["run_id"])
    assert resumed["status"] == expected_status
    assert calls == before  # artifact-validated resume does not request model responses again
    if real_benchmark:
        assert real_calls == ['evaluated']
        assert 'Frozen real-data benchmark' in Path(result['report']).read_text()
        binary = tmp_path / 'runs' / result['run_id'] / 'real_benchmark/prediction.bin'
        binary.write_bytes(b'changed')
        invalid = run_live(tmp_path, config, result['run_id'])
        assert invalid['status'] == 'blocked'
        assert 'artifact missing or altered' in invalid['reason']
        assert real_calls == ['evaluated'] and calls == before
    elif io_contract == 'bioalgo_csr_v1':
        binary = next((tmp_path / 'runs' / result['run_id'] / 'development_results').glob('*/sparse_prediction/relative_cna.bin'))
        binary.write_bytes(b'changed')
        invalid = run_live(tmp_path, config, result['run_id'])
        assert invalid['status'] == 'blocked' and 'artifact missing or altered' in invalid['reason']
        assert calls == before
