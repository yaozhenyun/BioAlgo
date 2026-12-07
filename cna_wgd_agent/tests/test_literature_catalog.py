import hashlib
import json
from pathlib import Path
import pytest

from bioalgo import literature_catalog as module


def pubmed_xml(count=3):
    records = []
    for index in range(count):
        pmid = str(1000 + index)
        records.append(f"""<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article>
<ArticleTitle>Method {index} copy number</ArticleTitle><Journal><Title>Test Journal</Title>
<JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
<Abstract><AbstractText Label="METHODS">{"Algorithm uses RNA counts and states limitations. "*5}</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
</Article></MedlineCitation><PubmedData><ArticleIdList>
<ArticleId IdType="pubmed">{pmid}</ArticleId><ArticleId IdType="doi">10.0000/test{index}</ArticleId>
<ArticleId IdType="pmc">PMC{pmid}</ArticleId></ArticleIdList></PubmedData></PubmedArticle>""")
    return ("<PubmedArticleSet>"+"".join(records)+"</PubmedArticleSet>").encode()


def fake_request(self, endpoint, **params):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"+endpoint+".fcgi?db="+params["db"]
    if endpoint == "esearch":
        return json.dumps({"esearchresult": {"count": "3", "idlist": ["1000","1001","1002"]}}).encode(), url
    if params["db"] == "pmc":
        pmid = params["id"]
        index = int(pmid)-1000
        return (f"<pmc-articleset><article><front><article-meta>"
                f"<article-id pub-id-type='pmcid'>PMC{pmid}</article-id>"
                f"<article-id pub-id-type='pmid'>{pmid}</article-id>"
                f"<article-id pub-id-type='doi'>10.0000/test{index}</article-id>"
                f"<title-group><article-title>Method {index} copy number</article-title></title-group>"
                "</article-meta></front><body><sec sec-type='methods'><title>Methods</title>"
                "<p>Robust algorithm and ablation.</p></sec></body></article></pmc-articleset>").encode(), url
    return pubmed_xml(), url


def test_freeze_load_hash_bound_primary_cards_and_compact_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(module._EntrezClient, "request", fake_request)
    manifest = module.freeze_literature_catalog(tmp_path/"catalog", queries=["test"], max_sources=3)
    context, files = module.load_literature_catalog(manifest)
    assert context["source_count"] == 3
    assert len(files) == 5
    assert set(files) == {"sources/index.json", "sources/reading-packet.md", "sources/PMID-1000.json", "sources/PMID-1001.json", "sources/PMID-1002.json"}
    assert len(context["file_bindings"]) == 9
    assert not any(name.startswith("provenance/") for name in files)
    assert all(Path(row["path"]).is_file() for row in context["file_bindings"])
    assert all(hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() == row["sha256"] for row in context["file_bindings"])
    card = json.loads(files["sources/PMID-1000.json"])
    assert card["methods"]["status"] == "retrieved_excerpt"
    assert "Robust algorithm" in card["methods"]["text"]
    assert card["journal"] == "Test Journal"
    assert "impact_factor" not in card
    assert all(len(value.encode("utf-8")) < 256000 for value in files.values())
    with pytest.raises(FileExistsError):
        module.freeze_literature_catalog(tmp_path/"catalog", queries=["test"], max_sources=3)


def test_tampered_source_card_rejected_before_model(tmp_path, monkeypatch):
    monkeypatch.setattr(module._EntrezClient, "request", fake_request)
    manifest = module.freeze_literature_catalog(tmp_path/"catalog", queries=["test"], max_sources=3)
    card = manifest.parent/"sources/PMID-1000.json"
    card.write_text(card.read_text()+" ")
    with pytest.raises(module.LiteratureCatalogError, match="hash or size"):
        module.load_literature_catalog(manifest)


def test_network_failure_is_explicit_preflight_and_cannot_continue(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise module.LiteratureCatalogError("offline")
    monkeypatch.setattr(module._EntrezClient, "request", offline)
    with pytest.raises(module.LiteratureCatalogError, match="Fewer than three"):
        module.freeze_literature_catalog(tmp_path/"catalog", queries=["test"], max_sources=3)
    failure = json.loads((tmp_path/"catalog/preflight-failure.json").read_text())
    assert failure["usable_sources"] == 0
    assert failure["required_sources"] == 3


def test_fewer_than_three_usable_sources_fails(tmp_path, monkeypatch):
    def limited(self, endpoint, **params):
        if endpoint == "esearch":
            return b'{"esearchresult":{"count":"2","idlist":["1000","1001"]}}', "source"
        return pubmed_xml(count=2), "source"
    monkeypatch.setattr(module._EntrezClient, "request", limited)
    with pytest.raises(module.LiteratureCatalogError, match="Fewer than three"):
        module.freeze_literature_catalog(tmp_path/"catalog", queries=["test"], max_sources=3)


def test_missing_fulltext_is_recorded_not_invented(tmp_path, monkeypatch):
    def no_fulltext(self, endpoint, **params):
        if params.get("db") == "pmc":
            raise module.LiteratureCatalogError("not open")
        return fake_request(self, endpoint, **params)
    monkeypatch.setattr(module._EntrezClient, "request", no_fulltext)
    manifest = module.freeze_literature_catalog(tmp_path/"catalog", queries=["test"], max_sources=3)
    _, files = module.load_literature_catalog(manifest)
    card = json.loads(files["sources/PMID-1000.json"])
    assert card["methods"]["status"] == "unavailable"
    assert card["methods"]["text"] == ""


def test_bounded_source_excerpt_marks_omission_and_preserves_exact_source_hash():
    raw = ("<article><front><article-meta><article-id pub-id-type='pmcid'>PMC1000</article-id>"
           "<article-id pub-id-type='pmid'>1000</article-id><title-group><article-title>Test</article-title>"
           "</title-group></article-meta></front><body><sec><title>Methods</title><p>"
           +"text "*5000+"</p></sec></body></article>").encode()
    value = module._pmc_methods(raw, "primary-source", expected={"pmid": "1000", "pmcid": "PMC1000", "title": "Test"})
    assert value["complete"] is False
    assert value["original_characters"] > value["excerpt_characters"]
    assert len(value["text"]) <= 8500
    assert value["source_response_sha256"] == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("title,abstract", [
    ("Cell-free chemoenzymatic starch synthesis from carbon dioxide.", "Spatial methods convert carbon into starch."),
    ("A zebrafish module for genetic problem-solving.", "The casper fish has pigment genes and alleles."),
])
def test_algorithm_name_collisions_are_excluded(title, abstract):
    assert module._topic_support({"title": title, "abstract": {"text": abstract}}) == []


def test_required_topic_support_comes_from_actual_source_text():
    assert module._topic_support({"title": "RNA copy-number inference", "abstract": {"text": "CNA from single-cell transcriptomes"}}) == ["rna_copy_number_inference"]
    assert module._topic_support({"title": "Integrating histology with spatial transcriptomics", "abstract": {"text": "Image methods"}}) == ["histology_spatial_transcriptomics"]


def test_reading_packet_contains_every_source_and_is_bounded_with_unicode():
    cards = module._pubmed_cards(pubmed_xml(count=32), "source")
    for card in cards.values():
        card["title"] = "标题" * 1000
        card["abstract"]["text"] = "中文摘要 " * 2000
        card["methods"]["text"] = "中文方法 " * 2000
    packet = module._reading_packet(cards)
    assert len(packet.encode("utf-8")) <= 24000
    assert all("SOURCE "+card["source_id"] in packet for card in cards.values())
    assert "[excerpt]" in packet


def test_entrez_transport_reads_bounded_chunks(monkeypatch):
    chunks = [b'{"id":', b'"source"}', b""]
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read1(self, n): return chunks.pop(0)
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    raw, url = module._EntrezClient().request("esearch", db="pubmed", term="copy number")
    assert raw == b'{"id":"source"}'
    assert "term=copy+number" in url


def test_entrez_transport_stops_at_wire_limit(monkeypatch):
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read1(self, n): return b"x" * n
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    with pytest.raises(module.LiteratureCatalogError, match="4 MiB"):
        module._EntrezClient().request("efetch", db="pmc", id="123")


def test_entrez_transport_checks_elapsed_budget_between_chunks(monkeypatch):
    client = module._EntrezClient()
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read1(self, n):
            client.deadline = module.time.monotonic() - 1
            return b"x"
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    with pytest.raises(module.LiteratureCatalogError, match="deadline"):
        client.request("efetch", db="pmc", id="123")
