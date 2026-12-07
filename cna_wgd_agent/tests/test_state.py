import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from bioalgo.contracts import Budget, GenomicInterval, PredictionBundle, TaskSpec
from bioalgo.state import StateError, Store, validate_graph


def task(name, dependencies=(), **kwargs):
    return TaskSpec(id=name, question="Test question", dependencies=list(dependencies), executor_role="deterministic", **kwargs)


def test_graph_cycles_missing_duplicates_and_budget():
    with pytest.raises(StateError, match="cycle"):
        validate_graph([task("a", ["b"]), task("b", ["a"])])
    with pytest.raises(StateError, match="Missing dependencies"):
        validate_graph([task("a", ["missing"])])
    with pytest.raises(StateError, match="Duplicate"):
        validate_graph([task("a"), task("a")])
    with pytest.raises(StateError, match="budget"):
        validate_graph([task("a"), task("b")], 1)
    assert [t.id for t in validate_graph([task("b", ["a"]), task("a")])] == ["a", "b"]


def test_task_transitions_missing_artifacts_and_negative_completion(tmp_path):
    with Store(tmp_path / "state.sqlite") as store:
        store.create_run("r", "offline", {}, "v1")
        store.register_graph("r", [task("a", output_contract={"requires_artifacts": True}), task("b", ["a"])], Budget())
        with pytest.raises(StateError):
            store.transition("r", "b", "ready")
        assert [t["id"] for t in store.ready_tasks("r")] == ["a"]
        store.transition("r", "a", "running")
        with pytest.raises(StateError, match="actual files"):
            store.transition("r", "a", "completed")
        artifact = tmp_path / "result.json"
        artifact.write_text('{"outcome":"unsupported"}')
        store.transition("r", "a", "completed", outcome="unsupported", artifacts=[artifact])
        assert store.records("r", "task")[0]["scientific_outcome"] == "unsupported"
        assert [t["id"] for t in store.ready_tasks("r")] == ["b"]
        with pytest.raises(StateError, match="Invalid transition"):
            store.transition("r", "a", "running")


def test_resume_hash_validation_and_no_blind_rerun(tmp_path):
    state = tmp_path / "state.sqlite"
    calls = []
    output = tmp_path / "out.txt"

    def operation():
        calls.append(1)
        output.write_text("actual output")
        return {"answer": 42}, [output]

    with Store(state) as store:
        store.create_run("r", "offline", {}, "v1")
        assert store.stage("r", "step", {"seed": 1}, operation)["answer"] == 42
    with Store(state) as store:
        assert store.stage("r", "step", {"seed": 1}, operation)["answer"] == 42
        assert len(calls) == 1
        with pytest.raises(StateError, match="changed"):
            store.stage("r", "step", {"seed": 2}, operation)
        output.write_text("tampered")
        with pytest.raises(StateError, match="missing or altered"):
            store.stage("r", "step", {"seed": 1}, operation)


def test_interrupted_stage_requires_explicit_reconciliation(tmp_path):
    with Store(tmp_path / "db") as store:
        store.create_run("r", "offline", {}, "v")
        def interrupted():
            raise KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):
            store.stage("r", "job", {}, interrupted)
        with pytest.raises(StateError, match="unknown completion"):
            store.stage("r", "job", {}, interrupted)
        path = tmp_path / "out"
        path.write_text("job completed before interruption")
        store.reconcile_stage("r", "job", {"completion": "recovered"}, [path])
        assert store.stage("r", "job", {}, interrupted)["completion"] == "recovered"


def test_planner_revision_and_replanning_budget(tmp_path):
    with Store(tmp_path / "db") as store:
        store.create_run("r", "offline", {}, "v")
        store.register_graph("r", [task("a")], Budget())
        with pytest.raises(StateError, match="orchestrator owns status"):
            store.register_graph("r", [task("false-completion", execution_status="completed", scientific_outcome="supported")], Budget())
        with pytest.raises(StateError, match="overwrite"):
            store.register_graph("r", [task("a", output_contract={"different": True})], Budget())
        store.register_graph("r", [task("a-v2", revision_of="a", revision=2)], Budget())
        with pytest.raises(StateError, match="evidence"):
            store.consume_replan("r", [], 1)
        store.consume_replan("r", ["result-1"], 1)
        with pytest.raises(StateError, match="exhausted"):
            store.consume_replan("r", ["result-2"], 1)


def test_intervals_and_prediction_units():
    with pytest.raises(ValidationError):
        GenomicInterval(id="g", chromosome="1", start=5, end=5, build="GRCh38")
    values = dict(id="p", candidate_id="c", observation_id="o", spot_ids=["s"], sample_ids=["section"], genome_build="GRCh38",
                  arrays_file="predictions.npz", origin="build_time_reference", information_tier="rna_supplied_reference")
    with pytest.raises(ValidationError, match="scale"):
        PredictionBundle(**values, relative_cna="p.npz", signal_units="integer copies")
    with pytest.raises(ValidationError, match="unit"):
        PredictionBundle(**values, wgd_score="wgd.npz")
    with pytest.raises(ValidationError, match="Duplicate"):
        PredictionBundle(**{**values, "spot_ids": ["s", "s"]})
