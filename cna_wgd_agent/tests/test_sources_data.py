import hashlib
import json
from pathlib import Path
import pytest
from bioalgo.knowledge import SourceRegistry
from bioalgo.datasets import safe_member, _wanted, RangeReader, fetch_dataset, dataset_registry
from bioalgo.baseline import inspect_baseline, run_baseline

def record(id='source1'):
    return dict(id=id,title='Actual source about spatial CNA simulation',identifier='test-fixture',url='https://example.org/source',version='test-v1',access_state='engineering_fixture',inspected_scope='metadata_discovered',license='fixture',added_reason='test source provenance',informs_decision='test only')

def test_registry_provenance_and_no_fabricated_results(tmp_path):
    with SourceRegistry(tmp_path) as r:
        assert r.search('unseen source')==[]
        r.add_source(record(),'negative binomial mean variance simulation')
        rows=r.search('binomial')
        assert len(rows)==1 and rows[0]['id']=='source1'
        assert rows[0]['identifier']=='test-fixture'
        assert rows[0]['retrieval_mode']=='local_fts_offline'
        assert rows[0]['content_sha256']==hashlib.sha256(b'negative binomial mean variance simulation').hexdigest()
        with pytest.raises(ValueError,match='not registered'):
            r.add_evidence(dict(id='e',source_id='made-up',claim='Unsupported citation',locator='p1',origin='author_claim',inspected_scope='abstract'))
        with pytest.raises(ValueError,match='public'):
            r.add_evidence(dict(id='e',source_id='source1',claim='private answer',locator='p1',origin='local_experimental_finding',inspected_scope='sealed',information_tier='sealed'))

@pytest.mark.parametrize('folder',['Evaluator_Only','EVALUATION_TRUTH','Private_Truth','Sealed','truth'])
def test_private_paths_rejected_before_ingestion(tmp_path,folder):
    private=tmp_path/folder/'private.pdf'
    # Deliberately nonexistent: refusal must happen before file IO/parser errors.
    with SourceRegistry(tmp_path/'public_registry') as r:
        with pytest.raises(ValueError,match='Private evaluation'):
            r.ingest_local_pdf(private,'should never read this')
        with pytest.raises(ValueError,match='Private evaluation'):
            r.add_source(dict(record(),cached_artifact=str(private)),'sealed answer')
        assert r.search('sealed answer')==[]

def test_frozen_snapshot_is_bounded_and_immutable(tmp_path):
    with SourceRegistry(tmp_path/'registry') as r:
        r.add_source(record(),'spatial simulation '*300)
        r.add_evidence(dict(id='e',source_id='source1',claim='Inspectable equation',locator='Methods Eq1',origin='author_claim',inspected_scope='full_methods'))
        p=tmp_path/'snapshot.json'; a=r.freeze_package('simulation',p,max_chars=3000)
        assert a['selected_chars']<=3000 and a['entries'][0]['evidence'][0]['locator']=='Methods Eq1'
        assert r.freeze_package('simulation',p,max_chars=3000)['snapshot_sha256']==a['snapshot_sha256']
        r.add_source(record(),'changed spatial simulation')
        with pytest.raises(ValueError,match='Frozen'): r.freeze_package('simulation',p,max_chars=3000)

def test_discovery_uses_actual_endpoint_records(monkeypatch,tmp_path):
    class Response:
        url='https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=real'
        content=b'{"hitCount":1}'
        def raise_for_status(self): pass
        def json(self): return {'hitCount':1,'resultList':{'result':[{'source':'MED','id':'123','doi':'10.fake/fixture','title':'Engineered API test fixture','abstractText':'Only fixture content'}]}}
    seen=[]
    def get(url,**kw): seen.append((url,kw)); return Response()
    monkeypatch.setattr('bioalgo.knowledge.requests.get',get)
    with SourceRegistry(tmp_path) as r:
        result=r.discover('real',limit=3)
        assert result['status']=='completed' and result['results'][0]['id']=='epmc-MED-123'
        assert seen[0][1]['params']['pageSize']==3
        assert seen[0][1]['params']['resultType']=='core'

@pytest.mark.parametrize('name',['../evil','/tmp/evil','C:/evil','a\\b','a/../../x'])
def test_archive_traversal_rejected(name):
    with pytest.raises(ValueError): safe_member(name)

def test_archive_selects_data_not_serialization():
    assert _wanted('P6_vis/P6_vis_rep1/filtered_feature_bc_matrix/matrix.mtx.gz')
    assert _wanted('P6_vis/P6_vis_rep1/spatial/tissue_hires_image.png')
    assert not _wanted('P6_vis/P6_vis_rep1/filtered_feature_bc_matrix/exploit.pkl')
    assert not _wanted('P6_vis/P6_vis_rep1/possorted_genome_bam.bam')
    assert not _wanted('P6_vis/GT/DNA.vcf')

def test_transfer_budget_is_checked_before_network():
    r=RangeReader('https://example.org',10,{'transferred_bytes':9},lambda:None)
    with pytest.raises(ValueError,match='budget'): r.get(0,2)


@pytest.mark.parametrize('header,body,error', [('bytes 0-3/10', b'ab', 'Truncated'), ('bytes 0-2/10', b'abc', 'Content-Range')])
def test_range_reader_rejects_incomplete_member(monkeypatch, header, body, error):
    class Response:
        status_code = 206
        headers = {'Content-Range': header}
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def iter_content(self, *args): yield body
    reader = RangeReader('https://example.org', 100, {'transferred_bytes': 0}, lambda: None)
    monkeypatch.setattr(reader.session, 'get', lambda *a, **k: Response())
    with pytest.raises(ValueError, match=error):
        reader.get(0, 4)

def test_completed_intake_resume_validates_hash(tmp_path):
    d=tmp_path/'data'/'P6_vis_rep1'; d.mkdir(parents=True)
    (d/'file.tsv').write_bytes(b'abc')
    record={'status':'completed','files':[{'path':'file.tsv','size':3,'sha256':hashlib.sha256(b'abc').hexdigest()}]}
    (d/'acquisition.json').write_text(json.dumps(record))
    assert fetch_dataset(tmp_path)['status']=='completed'
    (d/'file.tsv').write_bytes(b'bad')
    assert fetch_dataset(tmp_path)['status']=='blocked'

def test_registry_preserves_access_and_dna_resolution(tmp_path):
    rows={r['id']:r for r in dataset_registry(tmp_path)}
    assert rows['P6_vis_rep1']['matching_resolution'].startswith('patient bulk')
    assert 'controlled' in rows['prostate_multisection']['availability']
    assert not any(r['wgd_truth_available'] for r in rows.values())

def test_external_baseline_blocks_without_approved_environment(tmp_path):
    info=inspect_baseline(tmp_path,rscript=str(tmp_path/'absent_Rscript'))
    assert info['status']=='blocked' and info['upstream_commit']
    result=run_baseline(tmp_path,rscript=str(tmp_path/'absent_Rscript'))
    assert result['status']=='blocked'
    assert (tmp_path/'runs'/'external_copykat'/'status.json').exists()
