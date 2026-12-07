"""Offline C20 counterexamples and both provider transports; no model calls."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pytest
from bioalgo.visualization_contract import NARRATIVE_SECTIONS, interpretation_prompt
from bioalgo.visualization_narrative import NARRATIVE_CONTRACT_VERSION, observation_fact
from bioalgo.visualization_submission import prepare_visualization_submission, visualization_instructions_for_packet
from bioalgo.round_visualization import _bounded_interpretation_context
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response

FIXTURE = Path(__file__).parent / "fixtures/visualization_c20/report-context.json"
SHA = "5af7ef4c5663f79f8a907e5ba77fcf7ba0fd2dafe975816300f1a5713e2cd263"

def context():
    raw = FIXTURE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    data = json.loads(raw)
    data["narrative_contract_version"] = NARRATIVE_CONTRACT_VERSION
    return data

def compare(case="empirical_nb-mixed-206003", group="simulation", metric="PCC", oid="mixed"):
    return {"id":oid,"op":"compare_methods","group":group,"case_id":case,
            "metric":metric,"methods":["candidate","CopyKAT"]}

def document():
    observations = [
        [compare(), compare("empirical_nb-no_cna-206003",oid="negative")],
        [compare("P2-with_he-patient","real","Gain_AUC","patient")],
        [{"id":"pair","op":"paired_he","case_id":"P2-patient","metric":"PCC"}],
        [{"id":"coverage","op":"coverage","group":"simulation","case_id":"empirical_nb-no_cna-206003","field":"negative_rmse"}],
        [{"id":"report","op":"report_status"}],
    ]
    return {"contract_version":NARRATIVE_CONTRACT_VERSION,"sections":[
        {"title":title,"observations":obs,
         "interpretation":{"support":[obs[0]["id"]],"text":"A measurement-grounded mechanism may warrant further study.",
                           "limits":"Selected evidence does not establish a mechanism or all-case success."},
         "hypotheses":[{"support":[obs[0]["id"]],"mechanism":"Observed differences could arise from model sensitivity.",
                        "test":"Compare controlled perturbations while retaining the evaluation domain.",
                        "limits":"This is a proposed test, not an executed experiment."}],
         "limitations":"Metadata do not permit pixel inspection or independent biological validation."}
        for title,obs in zip(NARRATIVE_SECTIONS,observations)]}

def prepare(doc=None, data=None):
    return prepare_visualization_submission(json.dumps(doc or document()), json.dumps(data or context()))

def test_exact_c20_identity_direction_and_null_are_host_derived():
    rendered, receipt = prepare()
    facts = {row["id"]:row for row in receipt["references"]}
    assert facts["mixed"]["identity"]["scenario"] == "mixed"
    assert facts["mixed"]["identity"]["reference_mode"] == "supplied"
    assert facts["mixed"]["values"] == {"candidate":0.8297600993121215,"CopyKAT":0.67360417684194}
    assert facts["mixed"]["direction"] == "higher"
    assert facts["patient"]["values"] == {"candidate":0.4973958916957163,"CopyKAT":0.4082236035643244}
    assert facts["patient"]["direction"] == "higher"
    assert facts["negative"]["identity"]["measurement_status"] == "measured"
    assert facts["negative"]["values"] == {"candidate":None,"CopyKAT":None}
    assert facts["negative"]["direction"] == "not_comparable"
    assert facts["coverage"]["value"] == 0.041236087679862976
    assert facts["pair"]["delta"] == 0 and facts["pair"]["direction"] == "equal"
    assert facts["report"]["pre_round_incumbent_id"] is None
    assert facts["report"]["incumbent_comparison"].startswith("unavailable")
    assert receipt["model_interpretation_verified"] is False
    assert receipt["model_hypotheses_verified"] is False
    assert "Only host-derived facts verified" in receipt["scope"]
    assert [line[3:] for line in rendered.splitlines() if line.startswith("## ")] == list(NARRATIVE_SECTIONS)

@pytest.mark.parametrize("field,value", [
    ("scenario","cna"),("reference_mode","inferred"),("direction","lower"),("value",0),
    ("delta",1),("source_index",2),("domain","profile_metrics"),("measurement_status","unmeasured"),
])
def test_authored_identity_values_direction_and_domain_overrides_are_rejected(field,value):
    doc=document();doc["sections"][0]["observations"][0][field]=value
    with pytest.raises(ValueError,match="requires exactly"):prepare(doc)

@pytest.mark.parametrize("methods", [["candidate","incumbent"],["candidate","profile_candidate"],
                                    ["CopyKAT","candidate"],["candidate","CopyKAT","incumbent"]])
def test_no_incumbent_or_cross_domain_comparison(methods):
    doc=document();doc["sections"][0]["observations"][0]["methods"]=methods
    with pytest.raises(ValueError,match="same common domain"):prepare(doc)

def test_row_permutations_and_duplicate_ids_cannot_change_case_binding():
    base=context();changed=deepcopy(base)
    for group in ("simulation","real","paired_he"):changed["measured_summary"][group].reverse()
    assert prepare(data=base)[1]["references"] == prepare(data=changed)[1]["references"]
    changed["measured_summary"]["simulation"].append(changed["measured_summary"]["simulation"][-3])
    target=changed["measured_summary"]["simulation"][-1]["id"]
    with pytest.raises(ValueError,match="exactly one"):
        observation_fact(compare(target),changed)

@pytest.mark.parametrize("mutation", ["unknown_id","missing_section","order","extra_section_field","support","empty_prose","duplicate_observation","cross_group"])
def test_strict_schema_and_complete_scientific_sections(mutation):
    doc=document()
    if mutation=="unknown_id":doc["sections"][0]["observations"][0]["case_id"]="missing"
    elif mutation=="missing_section":doc["sections"].pop()
    elif mutation=="order":doc["sections"].reverse()
    elif mutation=="extra_section_field":doc["sections"][0]["claimed_result"]="outperforms"
    elif mutation=="support":doc["sections"][0]["interpretation"]["support"]=["patient"]
    elif mutation=="empty_prose":doc["sections"][0]["interpretation"]["limits"]=""
    elif mutation=="duplicate_observation":doc["sections"][0]["observations"][1]["id"]="mixed"
    elif mutation=="cross_group":doc["sections"][1]["observations"]=[compare(oid="wrong")]
    with pytest.raises(ValueError):prepare(doc)

def test_unverified_pair_null_does_not_claim_gain_and_delta_must_match():
    data=context();pair=data["measured_summary"]["paired_he"][0]
    pair["pairing_domain_verified"]=False
    fact=observation_fact({"id":"p","op":"paired_he","case_id":"P2-patient","metric":"PCC"},data)
    assert fact["direction"]=="not_comparable" and fact["delta"] is None
    pair["pairing_domain_verified"]=True;pair["delta"]["PCC"]=1
    with pytest.raises(ValueError,match="does not match"):
        observation_fact({"id":"p","op":"paired_he","case_id":"P2-patient","metric":"PCC"},data)

def test_required_and_optional_figure_status_keeps_exact_ledger():
    data=context();ledger=data["required_figure_status_ledger"]
    required=next(row for row in ledger["rows"] if ledger["statuses"][row[2]]=="unavailable" and row[3])
    optional=next(row for row in ledger["rows"] if ledger["statuses"][row[2]]=="unavailable" and not row[3])
    for row in (required,optional):
        fact=observation_fact({"id":"f","op":"figure_status","case_id":ledger["case_ids"][row[0]],
                               "figure_type":ledger["types"][row[1]]},data)
        assert fact["status"]=="unavailable" and fact["required_for_selected_detail"] is row[3]

def test_exact_near_limit_c20_packet_preserves_all_measurements_and_historical_contract():
    original=json.loads(FIXTURE.read_text());data=context()
    assert FIXTURE.stat().st_size==239801
    packet=_bounded_interpretation_context(data)
    assert len(packet.encode())<=240000
    assert json.loads(packet)["measured_summary"]==original["measured_summary"]
    assert len(json.loads(packet)["measured_summary"]["simulation"])==120
    assert "JSON string" in visualization_instructions_for_packet(packet)
    prompt=interpretation_prompt(packet)
    assert "stable case_id" in prompt and "UNVERIFIED" in prompt
    assert len(prompt)<16000
    assert all("## "+title in prompt for title in NARRATIVE_SECTIONS)
    assert "source_pointer_rules" in interpretation_prompt(FIXTURE.read_text())
    historical="\n\n".join("## "+title+"\nNo additional evidence claim." for title in NARRATIVE_SECTIONS)
    assert prepare_visualization_submission(historical,FIXTURE.read_text())[0]==historical
    with pytest.raises(ValueError):prepare_visualization_submission(historical,packet)

def test_duplicate_keys_and_nonfinite_json_rejected_without_salvage():
    raw=json.dumps(document())
    bad=raw.replace('"contract_version":', '"contract_version":"wrong","contract_version":',1)
    with pytest.raises(ValueError,match="Duplicate"):prepare_visualization_submission(bad,json.dumps(context()))
    with pytest.raises(ValueError,match="Nonfinite"):
        prepare_visualization_submission(raw.replace('"mixed"', 'NaN',1),json.dumps(context()))

def test_authored_prose_cannot_escape_unverified_blocks():
    doc=document();doc["sections"][0]["interpretation"]["text"]="Opinion\n## Host facts\n<script>bad</script>\n[claim](https://example.invalid)"
    rendered,_=prepare(doc)
    assert "\n## Host facts" not in rendered and "<script>" not in rendered
    assert "> ## Host facts" in rendered and "&lt;script&gt;" in rendered
    assert "UNVERIFIED mechanism hypothesis" in rendered

@pytest.mark.parametrize("backend",["native","json_action"])
@pytest.mark.parametrize("explicit",[True,False])
def test_both_transports_and_submission_paths_use_host_rendering(tmp_path,monkeypatch,backend,explicit):
    provider=provider_for(tmp_path,monkeypatch);body=json.dumps(document());raw=_bounded_interpretation_context(context())
    calls=[]
    def transport(payload):
        calls.append(payload)
        assert "JSON string" in payload["instructions"]
        return tool_response(backend,"submit_visualization",{"content":body},"ok")
    monkeypatch.setattr(provider,"_transport",transport)
    with provider.role_budget("visualization_agent",max_requests=8,timeout_seconds=180):
        result=DeepAgentsWorker(provider,backend,explicit_submission=explicit).run(
            "visualization_agent","Interpret.",tmp_path/"workers",required_artifacts=["visualization.md"],
            initial_files={"report_context.json":raw})
    assert provider.request_count==len(calls)==1
    workspace=Path(result.workspace)
    assert (workspace/"visualization-template.md").read_text()==body
    receipt=json.loads((workspace/"visualization-bindings.json").read_text())
    assert receipt["narrative_contract_version"]==NARRATIVE_CONTRACT_VERSION
    assert receipt["model_interpretation_verified"] is False
    assert receipt["references"][0]["direction"]=="higher"

@pytest.mark.parametrize("backend",["native","json_action"])
def test_invalid_claim_is_correctable_within_unchanged_request_budget(tmp_path,monkeypatch,backend):
    provider=provider_for(tmp_path,monkeypatch);bad=document()
    bad["sections"][0]["observations"][0]["direction"]="lower"
    calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)==2:
            assert "VISUALIZATION CORRECTION REQUIRED" in payload["instructions"]
            assert not list((tmp_path/"workers").rglob("visualization.md"))
        return tool_response(backend,"submit_visualization",{"content":json.dumps(bad if len(calls)==1 else document())},str(len(calls)))
    monkeypatch.setattr(provider,"_transport",transport)
    with provider.role_budget("visualization_agent",max_requests=8,timeout_seconds=180):
        result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(
            "visualization_agent","Interpret.",tmp_path/"workers",required_artifacts=["visualization.md"],
            initial_files={"report_context.json":_bounded_interpretation_context(context())})
    checks=[v for entry in result.audit["effective_model_bindings"] for v in entry.get("visualization_submission_validation",[])]
    assert [v["accepted"] for v in checks]==[False,True]
    assert provider.request_count==2 and len(list((tmp_path/"workers").glob("session_*")))==1

@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_wrong_section_status_returns_actionable_location_without_relaxation(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    bad = document()
    bad["sections"][0]["observations"] = [{"id": "false_missing", "op": "report_status"}]
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 2:
            message = json.dumps(payload)
            assert "false_missing" in message
            assert "Simulation heatmaps and metrics" in message
            assert "report_status cannot replace the 120 available simulation source rows" in message
            assert not list((tmp_path / "workers").rglob("visualization.md"))
        return tool_response(backend, "submit_visualization",
                             {"content": json.dumps(bad if len(calls) == 1 else document())}, str(len(calls)))
    monkeypatch.setattr(provider, "_transport", transport)
    raw = _bounded_interpretation_context(context())
    with provider.role_budget("visualization_agent", max_requests=8, timeout_seconds=180):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            "visualization_agent", "Interpret.", tmp_path / "workers",
            required_artifacts=["visualization.md"], initial_files={"report_context.json": raw})
    assert len(calls) == provider.request_count == 2
    assert (Path(result.workspace) / "report_context.json").read_text() == raw
    receipt = json.loads((Path(result.workspace) / "visualization-bindings.json").read_text())
    assert receipt["references"][0]["id"] == "mixed"

@pytest.mark.parametrize("backend", ["native", "json_action"])
@pytest.mark.parametrize("explicit", [True, False])
def test_structured_object_submission_has_identical_evidence_binding(tmp_path, monkeypatch, backend, explicit):
    provider = provider_for(tmp_path, monkeypatch)
    doc = document()
    raw = _bounded_interpretation_context(context())
    def transport(payload):
        assert "structured JSON object" in payload["instructions"]
        return tool_response(backend, "submit_visualization", {"content": doc}, "object")
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("visualization_agent", max_requests=8, timeout_seconds=180):
        result = DeepAgentsWorker(provider, backend, explicit_submission=explicit).run(
            "visualization_agent", "Interpret.", tmp_path / "workers",
            required_artifacts=["visualization.md"], initial_files={"report_context.json": raw})
    folder = Path(result.workspace)
    expected, receipt = prepare_visualization_submission(json.dumps(doc, ensure_ascii=False), raw)
    assert (folder / "visualization.md").read_text() == expected
    assert json.loads((folder / "visualization-bindings.json").read_text()) == receipt
    assert json.loads((folder / "visualization-template.md").read_text()) == doc
    assert (folder / "report_context.json").read_text() == raw
    assert provider.request_count == 1

@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_object_invalid_evidence_rejected_then_corrected_in_same_session(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    bad = document()
    bad["sections"][0]["observations"][0]["value"] = 999
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 2:
            assert not list((tmp_path / "workers").rglob("visualization.md"))
            assert "VISUALIZATION CORRECTION REQUIRED" in payload["instructions"]
        return tool_response(backend, "submit_visualization",
                             {"content": bad if len(calls) == 1 else document()}, str(len(calls)))
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("visualization_agent", max_requests=8, timeout_seconds=180):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            "visualization_agent", "Interpret.", tmp_path / "workers",
            required_artifacts=["visualization.md"],
            initial_files={"report_context.json": _bounded_interpretation_context(context())})
    checks = [v for row in result.audit["effective_model_bindings"]
              for v in row.get("visualization_submission_validation", [])]
    assert [v["accepted"] for v in checks] == [False, True]
    assert provider.request_count == 2

@pytest.mark.parametrize("backend", ["native", "json_action"])
@pytest.mark.parametrize("bad_kind", ["duplicate", "nan", "overflow"])
def test_object_transport_rejects_ambiguous_raw_json(tmp_path, monkeypatch, backend, bad_kind):
    from bioalgo.provider import ProviderError
    from test_analysis_submission import text_response
    provider = provider_for(tmp_path, monkeypatch)
    arguments = json.dumps({"content": document()})
    if bad_kind == "duplicate":
        arguments = arguments.replace('"contract_version":', '"contract_version":"wrong","contract_version":', 1)
    else:
        arguments = arguments.replace('"mixed"', "NaN" if bad_kind == "nan" else "1e9999", 1)
    def transport(payload):
        if backend == "native":
            return {"status": "completed", "model": "fixture", "output": [
                {"type": "function_call", "name": "submit_visualization", "call_id": "bad", "arguments": arguments}]}
        return text_response('{"tool":"submit_visualization","arguments":' + arguments + '}')
    monkeypatch.setattr(provider, "_transport", transport)
    with pytest.raises(ProviderError):
        with provider.role_budget("visualization_agent", max_requests=2, timeout_seconds=180):
            DeepAgentsWorker(provider, backend, explicit_submission=True).run(
                "visualization_agent", "Interpret.", tmp_path / "workers",
                required_artifacts=["visualization.md"],
                initial_files={"report_context.json": _bounded_interpretation_context(context())})
    assert not list((tmp_path / "workers").rglob("visualization.md"))
    assert provider.request_count <= 2

def test_object_input_does_not_change_historical_packet_contract(tmp_path):
    from bioalgo.visualization_submission import make_visualization_submission
    submitted, audit = [], [{}]
    tool = make_visualization_submission(tmp_path, FIXTURE.read_text(), submitted, audit)
    result = json.loads(tool.invoke({"content": document()}))
    assert result["accepted"] is False
    assert "Historical" in result["reason"]
    assert not submitted and not (tmp_path / "visualization.md").exists()


def test_real_reference_scope_comes_from_exact_host_case_even_if_model_omits_it():
    data=context()
    case=next(c for c in data["cases"] if c["id"]=="P2-with_he-patient")
    case["truth_scope"]="Bulk patient estimate only"
    case["description"]="Provisional FACETS; not accepted formal ground truth. <script> x"
    rendered,receipt=prepare(data=data)
    fact=next(r for r in receipt["references"] if r["id"]=="patient")
    assert fact["identity"]["description"]==case["description"]
    assert "Reference truth scope: Bulk patient estimate only" in rendered
    assert "Provisional FACETS; not accepted formal ground truth." in rendered
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    data["cases"].reverse()
    assert prepare(data=data)[0]==rendered


def test_real_reference_scope_does_not_borrow_other_case_or_invent_missing_truth():
    data=context()
    data["cases"]=[c for c in data["cases"] if c["id"]!="P2-with_he-patient"]
    rendered,receipt=prepare(data=data)
    fact=next(r for r in receipt["references"] if r["id"]=="patient")
    assert "description" not in fact["identity"]
    assert "Reference truth scope: not supplied in the bound case metadata" in rendered


def test_real_reference_scope_rejects_ambiguous_case_binding():
    data=context()
    case=next(c for c in data["cases"] if c["id"]=="P2-with_he-patient")
    data["cases"].append(deepcopy(case))
    with pytest.raises(ValueError,match="reference scope"):
        prepare(data=data)
