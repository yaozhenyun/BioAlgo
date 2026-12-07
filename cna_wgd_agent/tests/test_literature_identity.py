"""Offline identity/provenance regressions, grounded in retained primary XML."""
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import xml.etree.ElementTree as ET

import pytest

from bioalgo import literature_catalog as module
from test_literature_catalog import fake_request, pubmed_xml


FIXTURES = Path(__file__).parent / "fixtures/literature_identity"
GROUNDING = json.loads((FIXTURES / "grounding.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Offline literature identity tests cannot access the network")
    monkeypatch.setattr(module, "urlopen", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)


def fixture_bytes(binding):
    raw = (FIXTURES / binding["path"]).read_bytes()
    assert len(raw) == binding["bytes"]
    assert hashlib.sha256(raw).hexdigest() == binding["sha256"]
    return raw


def card1000():
    return module._pubmed_cards(pubmed_xml(), "source")["1000"]


def pmc_xml(*, pmid="1000", pmcid="PMC1000", doi="10.0000/test0",
            title="Method 0 copy number", text="Primary method.", ids=None, tail=""):
    if ids is None:
        ids = (f"<article-id pub-id-type='pmcid'>{pmcid}</article-id>"
               f"<article-id pub-id-type='pmid'>{pmid}</article-id>"
               f"<article-id pub-id-type='doi'>{doi}</article-id>")
    return (f"<article><front><article-meta>{ids}<title-group><article-title>{title}</article-title>"
            f"</title-group></article-meta></front><body><sec sec-type='methods'>"
            f"<title>Methods</title><p>{text}</p>{tail}</sec></body></article>").encode()


def mock_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(module._EntrezClient, "request", fake_request)
    return module.freeze_literature_catalog(tmp_path / "catalog", queries=["test"], max_sources=3)


def save_document(path, document):
    path.write_text(module._dump(document), encoding="utf-8")


def rehash_card(manifest, mutate):
    document = json.loads(manifest.read_bytes())
    row = document["sources"][0]
    target = manifest.parent / row["card_path"]
    card = json.loads(target.read_bytes())
    mutate(card)
    save_document(target, card)
    # Rewrite ordinary card+manifest metadata hashes, simulating an internally
    # self-consistent forgery while keeping the primary XML proof unchanged.
    content = target.read_bytes()
    document["sources"][0] = module._source_row(card, content)
    save_document(manifest, document)
    return document, card


def test_saved_all_sixteen_primary_id_regression():
    cards = module._pubmed_cards(fixture_bytes(GROUNDING["pubmed"]), "retained-pubmed",
                                 expected_pmids=[r["expected"]["pmid"] for r in GROUNDING["records"]])
    assert len(cards) == 16
    for record in GROUNDING["records"]:
        card = cards[record["expected"]["pmid"]]
        assert {key: card[key] for key in ("pmid", "pmcid", "doi")} == record["expected"]
        assert card["title"] == record["expected_title"]


@pytest.mark.parametrize("binding", GROUNDING["pmc"], ids=lambda x: x["pmcid"])
def test_saved_thirteen_pmc_primary_identity_and_typography(binding):
    expected = next(r for r in GROUNDING["records"] if r["expected"]["pmid"] == binding["pmid"])
    value = module._pmc_methods(fixture_bytes(binding), binding["url"],
                                expected={**expected["expected"], "title": expected["expected_title"]})
    identity = value["identity_validation"]
    assert identity["observed"] == expected["expected"]
    assert identity["parser"] == module.IDENTITY_PARSER
    assert value["status"] in {"retrieved_excerpt", "methods_section_not_found"}
    if value["status"] == "retrieved_excerpt":
        assert value["excerpt_characters"] == len(value["text"]) <= 8500


def test_fixed_original_sixteen_replay_roundtrip_order_and_lineage(tmp_path, monkeypatch):
    pmids = [r["expected"]["pmid"] for r in GROUNDING["records"]]
    by_pmc = {r["pmcid"][3:]: r for r in GROUNDING["pmc"]}
    calls = []
    def replay(self, endpoint, **params):
        calls.append((endpoint, params))
        assert endpoint == "efetch"
        if params["db"] == "pubmed":
            assert params["id"] == ",".join(pmids)
            return fixture_bytes(GROUNDING["pubmed"]), "retained-pubmed"
        binding = by_pmc[params["id"]]
        return fixture_bytes(binding), binding["url"]
    monkeypatch.setattr(module._EntrezClient, "request", replay)
    lineage = {"manifest_path": "/historical/manifest.json",
               "manifest_sha256": "e0b805de982aa42d37a8a287bba9f2f981331986b4e79412249470fd0ac2c5f6"}
    manifest = module.freeze_literature_catalog(tmp_path / "replay", pmids=pmids, lineage=lineage)
    context, files = module.load_literature_catalog(manifest)
    document = json.loads(manifest.read_bytes())
    assert document["selection"]["selected_pmids"] == pmids
    assert document["lineage"] == lineage
    assert [r["source_id"] for r in context["sources"]] == ["PMID:" + p for p in pmids]
    assert len(calls) == 14
    assert len(context["file_bindings"]) == 32  # manifest + 16 cards + packet + 14 XML
    assert len(files) == 18 and not any(p.startswith("provenance/") for p in files)
    assert context["identity_verified"] is True


def test_reference_ids_never_supply_absent_optional_primary_ids():
    root = ET.fromstring(pubmed_xml())
    article = root.find("./PubmedArticle")
    primary = article.find("./PubmedData/ArticleIdList")
    for child in list(primary):
        if child.get("IdType") != "pubmed":
            primary.remove(child)
    refs = ET.SubElement(article.find("./PubmedData"), "ReferenceList")
    ref = ET.SubElement(refs, "Reference")
    ids = ET.SubElement(ref, "ArticleIdList")
    ET.SubElement(ids, "ArticleId", IdType="doi").text = "10.1234/wrong"
    ET.SubElement(ids, "ArticleId", IdType="pmc").text = "PMC9999"
    card = module._pubmed_cards(ET.tostring(root), "source")["1000"]
    assert card["doi"] is None and card["pmcid"] is None


@pytest.mark.parametrize("typ,value", [("doi", "10.1234/wrong"), ("pmc", "PMC9999"), ("pubmed", "9999")])
def test_conflicting_primary_ids_rejected(typ, value):
    root = ET.fromstring(pubmed_xml())
    ids = root.find("./PubmedArticle/PubmedData/ArticleIdList")
    ET.SubElement(ids, "ArticleId", IdType=typ).text = value
    with pytest.raises(module.LiteratureIdentityError, match="Conflicting"):
        module._pubmed_cards(ET.tostring(root), "source")


def test_equal_duplicate_ids_normalize_without_last_value_wins():
    root = ET.fromstring(pubmed_xml())
    ids = root.find("./PubmedArticle/PubmedData/ArticleIdList")
    ET.SubElement(ids, "ArticleId", IdType="doi").text = "https://doi.org/10.0000/TEST0"
    assert module._pubmed_cards(ET.tostring(root), "source")["1000"]["doi"] == "10.0000/test0"


@pytest.mark.parametrize("case", ["duplicate", "medline_mismatch", "missing_primary", "unexpected"])
def test_pubmed_missing_ambiguous_or_wrong_requested_identity(case):
    root = ET.fromstring(pubmed_xml())
    if case == "duplicate":
        root.append(copy.deepcopy(root[0]))
    elif case == "medline_mismatch":
        root.find("./PubmedArticle/MedlineCitation/PMID").text = "9999"
    elif case == "missing_primary":
        ids = root.find("./PubmedArticle/PubmedData/ArticleIdList")
        ids.remove(ids.find("./ArticleId[@IdType='pubmed']"))
    expected = ["1000", "1001", "1002"] if case != "unexpected" else ["1000", "1001", "9999"]
    with pytest.raises(module.LiteratureIdentityError):
        module._pubmed_cards(ET.tostring(root), "source", expected_pmids=expected)


@pytest.mark.parametrize("changes", [
    {"pmcid": "PMC9999"}, {"pmid": "9999"}, {"doi": "10.1234/wrong"},
    {"title": "Unrelated algorithm"}, {"ids": ""},
    {"ids": "<article-id pub-id-type='pmcaid'>1000</article-id>"},
    {"ids": "<article-id pub-id-type='pmcid'>PMC1000</article-id><article-id pub-id-type='pmc'>PMC9999</article-id>"},
])
def test_pmc_contradictions_and_missing_primary_identity_fail_closed(changes):
    with pytest.raises(module.LiteratureIdentityError):
        module._pmc_methods(pmc_xml(**changes), "expected-url", expected=card1000())


def test_pmc_ambiguous_duplicate_article_rejected():
    raw = b"<pmc-articleset>" + pmc_xml() + pmc_xml() + b"</pmc-articleset>"
    with pytest.raises(module.LiteratureIdentityError, match="ambiguous"):
        module._pmc_methods(raw, "source", expected=card1000())


def test_pmc_selected_body_excludes_siblings_subarticles_and_references():
    nested = ("<sub-article><body><sec><title>Methods</title><p>SUBARTICLE_SECRET</p></sec></body></sub-article>"
              "<ref-list><ref><sec><title>Methods</title><p>REFERENCE_SECRET</p></sec></ref></ref-list>")
    raw = (b"<pmc-articleset>" + pmc_xml(tail=nested)
           + pmc_xml(pmid="1001", pmcid="PMC1001", doi="10.0000/test1", title="Other", text="SIBLING_SECRET")
           + b"</pmc-articleset>")
    value = module._pmc_methods(raw, "source", expected=card1000())
    assert "Primary method." in value["text"]
    assert not any(word in value["text"] for word in ("SUBARTICLE_SECRET", "REFERENCE_SECRET", "SIBLING_SECRET"))


def test_pmc_optional_missing_pmid_doi_does_not_borrow_reference_ids():
    value = module._pmc_methods(
        pmc_xml(ids="<article-id pub-id-type='pmc'>pmc1000</article-id>"), "source", expected=card1000())
    assert value["identity_validation"]["observed"] == {"pmcid": "PMC1000"}


@pytest.mark.parametrize("raw", [
    b"<pmc-articleset/>", b"<article", b"<article xmlns='urn:unsupported'/>",
    b"<pmc-articleset><article><front xmlns='urn:unsupported'/></article></pmc-articleset>",
])
def test_pmc_invalid_xml_namespace_or_missing_article_is_identity_error(raw):
    with pytest.raises(module.LiteratureIdentityError):
        module._pmc_methods(raw, "source", expected=card1000())


def test_fixed_selection_never_filters_or_searches(tmp_path, monkeypatch):
    def invalid(self, endpoint, **params):
        assert endpoint == "efetch"
        return pubmed_xml().replace(b"Algorithm uses RNA counts and states limitations. ", b"x"), "source"
    monkeypatch.setattr(module._EntrezClient, "request", invalid)
    with pytest.raises(module.LiteratureIdentityError, match="cannot be dropped"):
        module.freeze_literature_catalog(tmp_path / "fixed", pmids=["1000", "1001", "1002"], max_sources=3)
    failure = json.loads((tmp_path / "fixed/preflight-failure.json").read_bytes())
    assert failure["status"] == "identity_rejected"


@pytest.mark.parametrize("pmids", [["1000", "1000", "1001"], ["01000", "1001", "1002"], [1000, "1001", "1002"]])
def test_fixed_selection_invalid_ids_fail_before_destination(tmp_path, pmids):
    with pytest.raises(module.LiteratureIdentityError):
        module.freeze_literature_catalog(tmp_path / "invalid", pmids=pmids, max_sources=3)
    assert not (tmp_path / "invalid").exists()


def test_identity_error_not_downgraded_to_unavailable(tmp_path, monkeypatch):
    def wrong_pmc(self, endpoint, **params):
        if params.get("db") == "pmc":
            return pmc_xml(pmcid="PMC9999"), "source"
        return fake_request(self, endpoint, **params)
    monkeypatch.setattr(module._EntrezClient, "request", wrong_pmc)
    with pytest.raises(module.LiteratureIdentityError):
        module.freeze_literature_catalog(tmp_path / "bad", queries=["test"], max_sources=3)
    assert not (tmp_path / "bad/manifest.json").exists()
    assert json.loads((tmp_path / "bad/preflight-failure.json").read_bytes())["category"] == "literature_identity"


@pytest.mark.parametrize("field,value", [
    ("doi", "10.1234/forged"), ("pmcid", "PMC9999"), ("title", "Forged title"),
    ("journal", "Other journal"), ("year", "1900"), ("publication_types", ["Review"]),
    ("primary_url", "https://pubmed.ncbi.nlm.nih.gov/9999/"), ("topic_support", ["forged"]),
])
def test_rehashed_card_metadata_forgery_rejected_from_raw(tmp_path, monkeypatch, field, value):
    manifest = mock_catalog(tmp_path, monkeypatch)
    rehash_card(manifest, lambda card: card.__setitem__(field, value))
    with pytest.raises(module.LiteratureIdentityError, match="offline primary XML"):
        module.load_literature_catalog(manifest)


@pytest.mark.parametrize("section,field,value", [
    ("abstract", "text", "Forged RNA copy number algorithm " * 10),
    ("methods", "text", "Methods from another article"),
    ("methods", "status", "unavailable"), ("methods", "complete", False), ("methods", "complete", 1),
    ("abstract", "original_text_sha256", "0" * 64),
])
def test_rehashed_excerpt_and_status_forgery_rejected(tmp_path, monkeypatch, section, field, value):
    manifest = mock_catalog(tmp_path, monkeypatch)
    rehash_card(manifest, lambda card: card[section].__setitem__(field, value))
    with pytest.raises(module.LiteratureIdentityError, match="offline primary XML"):
        module.load_literature_catalog(manifest)


def test_rehashed_manifest_metadata_mismatch_rejected(tmp_path, monkeypatch):
    manifest = mock_catalog(tmp_path, monkeypatch)
    document = json.loads(manifest.read_bytes())
    document["sources"][0]["journal"] = "Forged"
    save_document(manifest, document)
    with pytest.raises(module.LiteratureIdentityError, match="Manifest source metadata"):
        module.load_literature_catalog(manifest)


def test_rehashed_reading_packet_substitution_rejected(tmp_path, monkeypatch):
    manifest = mock_catalog(tmp_path, monkeypatch)
    document = json.loads(manifest.read_bytes())
    target = manifest.parent / document["reading_packet"]["path"]
    target.write_bytes(target.read_bytes().replace(b"Method 0", b"Forged 0"))
    document["reading_packet"].update(bytes=target.stat().st_size, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    save_document(manifest, document)
    with pytest.raises(module.LiteratureIdentityError, match="Reading packet"):
        module.load_literature_catalog(manifest)


def test_unavailable_has_explicit_empty_reconstructible_methods(tmp_path, monkeypatch):
    def unavailable(self, endpoint, **params):
        if params.get("db") == "pmc":
            raise module.LiteratureCatalogError("ordinary transport unavailable")
        return fake_request(self, endpoint, **params)
    monkeypatch.setattr(module._EntrezClient, "request", unavailable)
    manifest = module.freeze_literature_catalog(tmp_path / "unavailable", queries=["test"], max_sources=3)
    context, files = module.load_literature_catalog(manifest)
    card = json.loads(files["sources/PMID-1000.json"])
    assert card["methods"]["text"] == "" and card["methods"]["status"] == "unavailable"
    assert len(context["file_bindings"]) == 6
    rehash_card(manifest, lambda card: card["methods"].__setitem__("text", "stale"))
    with pytest.raises(module.LiteratureIdentityError):
        module.load_literature_catalog(manifest)


@pytest.mark.parametrize("mutation", ["missing", "unsafe", "raw_bytes", "raw_identity", "missing_packet", "order"])
def test_provenance_missing_tampered_or_unsafe_rejected(tmp_path, monkeypatch, mutation):
    manifest = mock_catalog(tmp_path, monkeypatch)
    document = json.loads(manifest.read_bytes())
    if mutation == "missing":
        document.pop("raw_inputs")
    elif mutation == "unsafe":
        document["raw_inputs"][0]["path"] = "../escape.xml"
    elif mutation == "raw_bytes":
        target = manifest.parent / document["raw_inputs"][0]["path"]
        target.write_bytes(target.read_bytes() + b" ")
    elif mutation == "raw_identity":
        document["raw_inputs"][1]["requested_ids"] = ["PMC9999"]
    elif mutation == "missing_packet":
        document.pop("reading_packet")
    else:
        document["sources"].reverse()
    save_document(manifest, document)
    with pytest.raises(module.LiteratureCatalogError):
        module.load_literature_catalog(manifest)


def test_raw_symlink_is_rejected_before_resolve(tmp_path, monkeypatch):
    manifest = mock_catalog(tmp_path, monkeypatch)
    document = json.loads(manifest.read_bytes())
    target = manifest.parent / document["raw_inputs"][0]["path"]
    retained = tmp_path / "outside.xml"
    retained.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(retained)
    with pytest.raises(module.LiteratureCatalogError, match="symbolic"):
        module.load_literature_catalog(manifest)


def test_legacy_refused_but_explicit_inspection_is_non_executable_and_read_only(tmp_path, monkeypatch):
    manifest = mock_catalog(tmp_path, monkeypatch)
    document = json.loads(manifest.read_bytes())
    document["schema_version"] = 1
    save_document(manifest, document)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in manifest.parent.rglob("*") if p.is_file()}
    with pytest.raises(module.LiteratureCatalogError, match="Legacy catalog"):
        module.load_literature_catalog(manifest)
    report = module.inspect_historical_literature_catalog(manifest)
    assert report["identity_verified"] is False and report["execution_eligible"] is False
    assert "file_bindings" not in report and "files" not in report and "context" not in report
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before}


@pytest.mark.parametrize("tag", ["sub-article", "ref-list", "ref", "response", "back"])
def test_namespaced_excluded_scope_cannot_leak_methods(tag):
    nested = (f"<x:{tag} xmlns:x='urn:unsupported'><body><sec><title>Methods</title>"
              f"<p>NAMESPACED_SECRET</p></sec></body></x:{tag}>")
    with pytest.raises(module.LiteratureIdentityError, match="namespace"):
        module._pmc_methods(pmc_xml(tail=nested), "source", expected=card1000())


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO regression requires POSIX")
@pytest.mark.parametrize("kind", ["manifest", "raw", "card"])
def test_special_file_rejected_without_reading(tmp_path, monkeypatch, kind):
    manifest = mock_catalog(tmp_path, monkeypatch)
    document = json.loads(manifest.read_bytes())
    target = (manifest if kind == "manifest" else
              manifest.parent / (document["raw_inputs"][0]["path"] if kind == "raw"
                                  else document["sources"][0]["card_path"]))
    target.unlink()
    os.mkfifo(target)
    with pytest.raises(module.LiteratureCatalogError, match="regular file"):
        module.load_literature_catalog(manifest)


def test_missing_primary_body_distinct_from_no_matching_methods():
    root = ET.fromstring(pmc_xml())
    body = root.find("./body")
    root.remove(body)
    missing = module._pmc_methods(ET.tostring(root), "source", expected=card1000())
    assert missing["status"] == "primary_body_missing"
    assert missing["text"] == "" and missing["identity_validation"]["primary_body_present"] is False
    root.append(ET.fromstring("<body><sec><title>Results</title><p>Observed outcome.</p></sec></body>"))
    no_methods = module._pmc_methods(ET.tostring(root), "source", expected=card1000())
    assert no_methods["status"] == "methods_section_not_found"
    assert no_methods["text"] == "" and no_methods["identity_validation"]["primary_body_present"] is True


def test_nested_scope_in_section_title_cannot_reenter_excerpt():
    raw = pmc_xml().replace(b"<title>Methods</title>",
                            b"<title>Methods<sub-article><p>TITLE_SECRET</p></sub-article>"
                            b"<ref-list><ref>REFERENCE_TITLE_SECRET</ref></ref-list></title>")
    result = module._pmc_methods(raw, "source", expected=card1000())
    assert result["section_titles"] == ["Methods"]
    assert "SECRET" not in result["text"]


def test_excessive_primary_xml_depth_is_bounded_identity_error():
    nested = "<boxed-text>" * 140 + "deep" + "</boxed-text>" * 140
    with pytest.raises(module.LiteratureIdentityError, match="nesting depth"):
        module._pmc_methods(pmc_xml(tail=nested), "source", expected=card1000())


@pytest.mark.parametrize("kind", ["card_title", "nested_text", "manifest"])
def test_rehashed_duplicate_json_keys_rejected(tmp_path, monkeypatch, kind):
    manifest = mock_catalog(tmp_path, monkeypatch)
    document = json.loads(manifest.read_bytes())
    if kind == "manifest":
        manifest.write_bytes(b'{"schema_version":2,' + manifest.read_bytes()[1:])
    else:
        row = document["sources"][0]
        target = manifest.parent / row["card_path"]
        raw = target.read_bytes()
        if kind == "card_title":
            raw = b'{"title":"UNVERIFIED_TITLE",' + raw[1:]
        else:
            raw = raw.replace(b'"abstract":{', b'"abstract":{"text":"UNVERIFIED_TEXT",', 1)
        target.write_bytes(raw)
        row.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        save_document(manifest, document)
    with pytest.raises(module.LiteratureIdentityError, match="Duplicate key"):
        module.load_literature_catalog(manifest)


def test_unavailable_cannot_explicitly_claim_an_identity_failure(tmp_path, monkeypatch):
    def unavailable(self, endpoint, **params):
        if params.get("db") == "pmc":
            raise module.LiteratureCatalogError("ordinary transport unavailable")
        return fake_request(self, endpoint, **params)
    monkeypatch.setattr(module._EntrezClient, "request", unavailable)
    manifest = module.freeze_literature_catalog(tmp_path / "unavailable", queries=["test"], max_sources=3)
    document, _ = rehash_card(manifest, lambda card: card["methods"].__setitem__("error_type", "LiteratureIdentityError"))
    document["pmc_retrievals"]["1000"]["error_type"] = "LiteratureIdentityError"
    save_document(manifest, document)
    with pytest.raises(module.LiteratureIdentityError, match="ordinary transport"):
        module.load_literature_catalog(manifest)
