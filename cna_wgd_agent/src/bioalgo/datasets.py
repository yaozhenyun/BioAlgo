"""Bounded public-data intake with selective HTTP-range TAR acquisition.

Downloaded code, RDS and pickle are never executed or deserialized. Evaluation
files remain outside prepared observations. This module is not a sandbox.
"""
from __future__ import annotations
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time
from typing import Any
from .paths import resolve_artifact
import requests

GIB = 1024 ** 3
P6_URL = 'https://drive.usercontent.google.com/download?id=1WvsmmnYYDYwAq87ZdIw50NHOyNNwXhEp&export=download&confirm=t'
BENCH_COMMIT = 'e0112d1a67572c95ecc1b227c72de7fef575c070'

COHORTS = [
    dict(id='P6_vis_rep1',cohort='cSCC',accession='GSE144240',patient='P6',section='P6_vis_rep1',platform='Visium',availability='public_processed_demo',url=P6_URL,reference_derivation='marker and SPACET consensus; calibration only',matching_resolution='patient bulk WES; not per-spot truth',eligible_tasks=['E1 aggregate exploratory'],genome_build='GRCh38'),
    dict(id='slide_pair',cohort='Human colorectal cancer (CRC)',accession='PRJNA768453',platform='Slide-DNA-seq and Slide-seq v2',sections_expected=2,availability='public accession lead; processed pairing unverified',matching_resolution='registered adjacent serial spatial pair; correspondence and uncertainty must be inspected',eligible_tasks=['E3 conditional']),
    dict(id='slide_mouse_auxiliary',cohort='Auxiliary mouse liver metastasis',accession='PRJNA768453',platform='Slide-DNA-seq and Slide-seq v2',sections_expected=2,availability='study accession lead; exact sample identifiers uninspected',matching_resolution='unregistered adjacent serial pair; clone-profile comparison only, no transferred spot labels',eligible_tasks=['E3 clone-profile exploratory conditional']),
    dict(id='prostate_multisection',cohort='PRAD',accession='EGAS00001006124',platform='Visium',sections_expected=7,patients_expected=1,availability='controlled EGA request',matching_resolution='multi-section with pathology grading as soft reference, not evolutionary tree truth',eligible_tasks=['E4 conditional']),
    dict(id='hcc',cohort='HCC',accession='HRA000437',platform='Visium',sections_expected=21,patients_expected=7,availability='controlled NGDC request',matching_resolution='bulk WES except patient HCC-5; pathology annotation from original study',eligible_tasks=['E1 aggregate conditional','E2 pathology conditional']),
    dict(id='ccrcc',cohort='ccRCC',accession='EGAD00001008781',dna_accession='EGAD00001008029',platform='Visium',sections_expected=16,patients_expected=8,availability='controlled Sanger EGA request',reference_derivation='marker and SPACET consensus; calibration only',matching_resolution='LCM bulk WES',eligible_tasks=['E1 aggregate conditional']),
    dict(id='ov',cohort='OV',accession='GSE288483',platform='Visium FFPE',sections_expected=8,patients_expected=8,availability='ST public; WES original authors approved request',reference_derivation='marker and SPACET consensus; calibration only',matching_resolution='bulk WES; FFPE excluded from allele-assisted benchmark',eligible_tasks=['E1 aggregate conditional']),
    dict(id='high_resolution_panel',cohort='exploratory colon adenocarcinoma panel',accession='HRA011129',platform='CosMx 6K, Xenium 5K, Visium HD FFPE, Stereo-seq v1.3',patients_expected=1,availability='public processed SPATCH data; raw archive acquisition separate',matching_resolution='patient-matched scRNA-derived CNA proxy; no matched DNA',eligible_tasks=['applicability descriptive']),
]

def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf-8')
    tmp.replace(path)

def dataset_registry(root: str | Path) -> list[dict]:
    rows=[dict(x,source='benchmark-paper',source_locator='Methods, datasets; Data availability (PDF pp14-15,21)',wgd_truth_available=False) for x in COHORTS]
    root = Path(root)
    full_p6 = root / 'data/st_cnabench/observations/P6_vis_rep1_full/catalog.json'
    if full_p6.exists():
        from .util import sha256
        catalog = json.loads(full_p6.read_text())
        if catalog.get('status') != 'verified':
            raise ValueError('Full P6 catalog is not verified')
        target = next(row for row in rows if row['id'] == 'P6_vis_rep1')
        for item in catalog['datasets']:
            manifest = resolve_artifact(item['manifest'], base=root)
            verification = resolve_artifact(item['verification'], base=root)
            preparation = resolve_artifact(item['preparation'], base=root)
            check = json.loads(verification.read_text())
            if (sha256(manifest) != item['manifest_sha256'] or sha256(verification) != item['verification_sha256']
                    or sha256(preparation) != item['preparation_sha256'] or check.get('status') != 'completed'
                    or check.get('manifest_sha256') != item['manifest_sha256'] or check.get('shape') != item['shape']):
                raise ValueError('Full P6 discovery receipt mismatch')
            target.setdefault('local_inputs', []).append(dict(item, candidate_input_format='bioalgo_csr_v1',
                independent_dna_truth_available=False, scope='Uncapped prepared view of the existing P6 section; not an extra patient'))
        target['preferred_input'] = 'P6_vis_rep1_full'
    p6_truth_catalog = root / 'data/st_cnabench/truth/P6_facets/catalog.json'
    if p6_truth_catalog.exists():
        from .real_benchmark import checked_facets_truth
        from .util import sha256
        catalog = json.loads(p6_truth_catalog.read_text())
        if catalog.get('status') != 'verified':
            raise ValueError('P6 DNA catalog is not verified')
        target = next(row for row in rows if row['id'] == 'P6_vis_rep1')
        target['local_dna_references'] = []
        for case in catalog['cases']:
            path = resolve_artifact(case['truth'], base=root)
            truth, _ = checked_facets_truth(path, require_minor=False)
            receipt = resolve_artifact(truth['source_acquisition'], base=root)
            if (sha256(path) != case['truth_sha256'] or truth['dataset_id'] != case['dataset_id']
                    or sha256(receipt) != truth['source_acquisition_sha256']):
                raise ValueError('P6 DNA provenance changed')
            target['local_dna_references'].append(dict(case, reference_scope=truth['reference_scope'],
                missing_minor_copy_records=catalog['missing_minor_copy_records']))
            for item in target.get('local_inputs', []):
                if item['id'] == case['dataset_id'] and item['manifest_sha256'] == case['observation_manifest_sha256']:
                    item['independent_dna_truth_available'] = True
                    item['dna_truth_scope'] = 'Matched bulk WES total-copy reference only; no per-spot or WGD truth'
        target['independent_bulk_dna_available'] = True
    identity_catalog = root / 'data/st_cnabench/identities/GEO/catalog.json'
    if identity_catalog.exists():
        from .sample_identity import checked_identity
        from .util import sha256
        identity_rows = json.loads(identity_catalog.read_text())
        if identity_rows.get('status') != 'verified':
            raise ValueError('GEO identity catalog is not verified')
        for item in identity_rows['datasets']:
            manifest = resolve_artifact(item['observation'], base=root)
            identity_path = resolve_artifact(item['identity'], base=root)
            meta, _ = checked_identity(root, identity_path, manifest)
            if (sha256(identity_path) != item['identity_sha256'] or sha256(manifest) != item['observation_manifest_sha256']
                    or any(item.get(k) != meta.get(k) for k in ('study_id', 'dataset_id', 'patient_id', 'section_id'))):
                raise ValueError('GEO discovery identity mismatch')
            target_id = 'ov' if item['study_id'] == 'GSE288483' else 'cscc_st_array'
            target = next((row for row in rows if row['id'] == target_id), None)
            if target is None:
                target = {'id': target_id, 'cohort': 'cSCC ST-array sections', 'accession': 'GSE144240',
                    'source': 'Official GEO metadata and verified prepared observations',
                    'availability': 'public_processed', 'wgd_truth_available': False}
                rows.append(target)
            target.setdefault('local_inputs', []).append(dict(item,
                identity_verification='Official GEO SOFT plus observation and identity manifest hashes; use inspect-observations for full counts verification',
                independent_dna_truth_available=False))
    variants = []
    for variant, folder in [('source_qc', 'SPATCH_COAD'), ('paper_qc100', 'SPATCH_COAD_QC100')]:
        catalog_path = root / 'data/st_cnabench/observations' / folder / 'catalog.json'
        if not catalog_path.exists():
            continue
        from .util import sha256
        catalog = json.loads(catalog_path.read_text())
        inputs = []
        for item in catalog['datasets']:
            path = resolve_artifact(item['manifest'], base=root)
            verification_path = resolve_artifact(item['verification'], base=root)
            verification = json.loads(verification_path.read_text())
            if (sha256(path) != item['manifest_sha256'] or verification.get('status') != 'completed'
                    or verification.get('manifest_sha256') != item['manifest_sha256']):
                raise ValueError('Local SPATCH discovery receipt mismatch')
            inputs.append({k: item[k] for k in ('id', 'platform', 'resolution', 'shape', 'manifest', 'manifest_sha256', 'verification')})
        variants.append({'variant': variant, 'catalog': str(catalog_path), 'catalog_sha256': sha256(catalog_path),
            'catalog_status': catalog['status'], 'datasets': inputs,
            'source_quality_policy': catalog.get('source_quality_policy', 'Source high_quality==1 only'),
            'panel_scope': 'Full tissue extension; exact paper ROI coordinates not reproduced',
            'evidence_scope': 'Manifest hashes and completed reader receipts checked; use inspect-observations for a fresh full count check',
            'candidate_input_format': 'bioalgo_csr_v1', 'independent_dna_truth_available': False})
    if variants:
        target = next(row for row in rows if row['id'] == 'high_resolution_panel')
        target['local_input_variants'] = variants
        target['local_inputs'] = next((v for v in variants if v['variant'] == 'paper_qc100' and v['catalog_status'] == 'complete'), variants[0])
    # References are discoverable separately from candidate count inputs.
    # Published comparison bins do not establish raw-data or spot-truth access.
    for folder in ('published_dna_figures', 'published_clone_loh_figures_v2', 'published_mouse_clones'):
        catalog_path = root / 'data/st_cnabench/references' / folder / 'catalog.json'
        if not catalog_path.exists():
            continue
        from .util import sha256
        catalog = json.loads(catalog_path.read_text())
        if catalog.get('status') != 'verified':
            raise ValueError('Published reference catalog is not verified')
        for case in catalog['cases']:
            reference = resolve_artifact(case['reference'], base=root)
            if sha256(reference) != case['reference_sha256']:
                raise ValueError('Published reference manifest changed')
            dataset = case['dataset_id']
            cohort = ('slide_mouse_auxiliary' if dataset == 'published_mouse_liver_metastasis_bin05'
                else 'slide_pair' if dataset == 'SlideRNAseq_human_colon' else 'ccrcc' if dataset.startswith('ccRCC') else 'hcc')
            target = next(r for r in rows if r['id'] == cohort)
            target.setdefault('local_published_references', []).append({
                'dataset_id': dataset, 'catalog': str(catalog_path), 'catalog_sha256': sha256(catalog_path),
                'reference': str(reference), 'reference_sha256': case['reference_sha256'],
                'task': case.get('task') or ('normal_diploid_rmse' if case.get('normal') else 'published_dna_correlation'),
                'n_bins': case['n_bins'], 'raw_observations_available_from_this_reference': False,
                'scope': 'Published genomic comparison subset; not original spot labels or raw caller execution'})
    _write(Path(root)/'data'/'registry.json',rows)
    return rows

def safe_member(name: str) -> PurePosixPath:
    if '\\' in name or '\x00' in name:
        raise ValueError('Unsafe archive path')
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or any(':' in x for x in p.parts):
        raise ValueError('Unsafe archive path')
    return p

def _wanted(name: str) -> bool:
    n=name.lower()
    if any(n.endswith(x) for x in ('.bam','.bai','.fastq','.fastq.gz','.fq','.fq.gz','.rds','.rda','.pkl','.pickle','.py','.r','.sh','.exe')):
        return False
    if 'p6_vis_rep1' not in n:
        return False
    return any(k in n for k in ('filtered_feature_bc_matrix','tissue_positions','tissue_hires_image','tissue_lowres_image','scalefactors','tumor_normal','gene_pos','gene_order'))

class RangeReader:
    def __init__(self,url: str,budget: int,record: dict,save):
        self.url=url; self.budget=budget; self.record=record; self.save=save
        self.session=requests.Session(); self.total=None
    def get(self,start: int,length: int) -> bytes:
        if self.record['transferred_bytes']+length > self.budget:
            raise ValueError('Data transfer budget exhausted')
        with self.session.get(self.url,headers={'Range':f'bytes={start}-{start+length-1}'},stream=True,timeout=(15,45)) as r:
            if r.status_code!=206: raise ValueError(f'Server range unsupported: HTTP {r.status_code}; no full archive fallback')
            cr=r.headers.get('Content-Range','')
            m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',cr)
            if not m or int(m[1])!=start or int(m[2])!=start+length-1 or int(m[3])<=int(m[2]): raise ValueError('Invalid Content-Range')
            self.total=int(m[3]); self.record['archive_bytes']=self.total
            data=bytearray()
            for chunk in r.iter_content(1024*1024):
                self.record['transferred_bytes']+=len(chunk)
                if self.record['transferred_bytes']>self.budget or len(data)+len(chunk)>length:
                    self.save(); raise ValueError('Transfer exceeds authorized bound')
                data.extend(chunk)
            self.save()
            if len(data) != length:
                raise ValueError('Truncated range response; partial member not accepted')
            return bytes(data)

def fetch_dataset(root: str | Path,dataset_id: str='P6_vis_rep1',max_bytes: int=8*GIB) -> dict:
    root=Path(root); dataset_registry(root)
    if dataset_id!='P6_vis_rep1': return {'status':'blocked','reason':'Only P6 processed public adapter implemented; see dataset registry'}
    dest=root/'data'/dataset_id; dest.mkdir(parents=True,exist_ok=True)
    status_path=dest/'acquisition.json'
    rec=json.loads(status_path.read_text()) if status_path.exists() else dict(dataset_id=dataset_id,url=P6_URL,benchmark_commit=BENCH_COMMIT,status='pending',transferred_bytes=0,archive_offset=0,members=[],files=[],started_at=time.time(),notes=['Selective TAR byte ranges; raw BAM and executable serialization excluded.'])
    if rec.get('status')=='completed':
        invalid=[f for f in rec['files'] if not (dest/f['path']).is_file() or (dest/f['path']).stat().st_size!=f['size'] or hashlib.sha256((dest/f['path']).read_bytes()).hexdigest()!=f['sha256']]
        if not invalid: return rec
        rec.update(status='blocked',reason='Acquired artifact hash mismatch; restore verified bytes or use a fresh intake directory before resume')
        _write(status_path,rec); return rec
    probe=dest/'probe.json'
    rec['probe_transferred_bytes']=json.loads(probe.read_text()).get('probe_bytes',0) if probe.exists() else 0
    rec['disk_free_bytes']=shutil.disk_usage(dest).free; rec['budget_bytes']=max_bytes
    if rec['disk_free_bytes']<min(max_bytes,512*1024**2):
        rec.update(status='blocked',reason='Insufficient disk space'); _write(status_path,rec); return rec
    save=lambda:_write(status_path,rec)
    reader=RangeReader(P6_URL,max_bytes-rec['probe_transferred_bytes'],rec,save)
    try:
        rec['status']='running'; save()
        offset=rec.get('archive_offset',0)
        for _ in range(10000):
            if reader.total is not None and offset>=reader.total: break
            header=reader.get(offset,512)
            if not header.strip(b'\0'): break
            member=tarfile.TarInfo.frombuf(header,encoding='utf-8',errors='strict')
            safe_member(member.name)
            if member.issym() or member.islnk() or member.isdev(): raise ValueError('Unsafe archive link/device')
            if member.type in (tarfile.GNUTYPE_LONGNAME,tarfile.XHDTYPE,tarfile.XGLTYPE): raise ValueError('Extended tar headers unsupported; explicit preparation required')
            info={'name':member.name,'size':member.size,'header_offset':offset,'selected':_wanted(member.name) and member.isfile()}
            if not any(x['header_offset']==offset for x in rec['members']): rec['members'].append(info)
            if info['selected']:
                if shutil.disk_usage(dest).free < member.size+256*1024**2:
                    raise ValueError('Insufficient disk space for selected archive member plus reserve')
                target=dest/'acquired'/Path(*safe_member(member.name).parts)
                target.parent.mkdir(parents=True,exist_ok=True)
                part=target.with_suffix(target.suffix+'.part')
                if target.exists() and target.stat().st_size==member.size:
                    pass
                else:
                    existing=part.stat().st_size if part.exists() else 0
                    if existing>member.size: raise ValueError('Partial download larger than member')
                    with part.open('ab') as f:
                        for pos in range(existing,member.size,4*1024*1024):
                            b=reader.get(offset+512+pos,min(4*1024*1024,member.size-pos))
                            f.write(b); f.flush()
                    part.replace(target)
                fileinfo={'path':str(target.relative_to(dest)),'size':member.size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
                rec['files']=[x for x in rec['files'] if x['path']!=fileinfo['path']]+[fileinfo]
            offset+=512+math.ceil(member.size/512)*512
            rec['archive_offset']=offset; save()
        else: raise ValueError('Archive member-count limit reached')
        rec.update(status='completed',finished_at=time.time(),reason=None,actual_experimental_transfer_bytes=rec['transferred_bytes']+rec['probe_transferred_bytes']); save()
    except Exception as e:
        rec.update(status='blocked',reason=f'{type(e).__name__}: {e}'); save()
    return rec

def inspect_dataset(root: str | Path,dataset_id: str='P6_vis_rep1') -> dict:
    dest=Path(root)/'data'/dataset_id
    acquisition=dest/'acquisition.json'
    if not acquisition.exists(): return {'status':'blocked','reason':'Acquisition has not run'}
    rec=json.loads(acquisition.read_text())
    files=[resolve_artifact(x['path'], root=Path(root), base=dest) for x in rec['files']]
    result={'dataset_id':dataset_id,'status':rec['status'],'files':[str(x) for x in files],'runtime_model_received_raw_patient_data':False,'count_files':[], 'images':[],'missing':[]}
    for p in files:
        if p.suffix.lower()=='.png':
            from PIL import Image
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im: result['images'].append({'path':str(p),'size':list(im.size),'format':im.format,'inspection':'decoded only; no human or model review'})
        if 'matrix' in p.name: result['count_files'].append(str(p))
    if not result['count_files']: result['missing'].append('counts')
    if not result['images']: result['missing'].append('H&E')
    result['evaluation_eligibility']='Exploratory application only; no independent per-spot genomic or WGD truth acquired'
    _write(dest/'inspection.json',result)
    return result

def prepare_dataset(root: str | Path,dataset_id: str='P6_vis_rep1',max_genes: int=6000,max_spots: int=2000) -> dict:
    """Read safe matrix + explicit gene intervals; refuse fabricated genomic ordering."""
    import numpy as np
    from scipy import io as sio
    import gzip
    dest=Path(root)/'data'/dataset_id; inspected=inspect_dataset(root,dataset_id)
    files=[Path(x) for x in inspected.get('files',[])]
    result={'dataset_id':dataset_id,'status':'blocked','analysis_label':'real-data exploratory application','limitations':[]}
    find=lambda s:next((x for x in files if x.name in s),None)
    mtx=find(['matrix.mtx.gz','matrix.mtx']); features=find(['features.tsv.gz','features.tsv','genes.tsv.gz','genes.tsv']); barcodes=find(['barcodes.tsv.gz','barcodes.tsv'])
    if not all((mtx,features,barcodes)):
        result['reason']='Required safe 10x MTX, features and barcode inputs missing'; _write(dest/'preparation.json',result); return result
    opener=lambda p:gzip.open(p,'rt') if p.suffix=='.gz' else p.open()
    with opener(features) as f: genes=list(csv.reader(f,delimiter='\t'))
    with opener(barcodes) as f: ids=[x.strip() for x in f]
    with (gzip.open(mtx,'rb') if mtx.suffix=='.gz' else mtx.open('rb')) as f: counts=sio.mmread(f).tocsr().T
    if counts.shape!=(len(ids),len(genes)): raise ValueError('10x ID alignment failed')
    # Official prepared H5AD often contains gene annotation. Inspect without pickle.
    annotations={}
    h5ad=next((p for p in files if p.name.endswith('.h5ad')),None)
    if h5ad:
        import h5py
        with h5py.File(h5ad,'r') as f:
            if 'var' in f:
                group=f['var']; names=set(group.keys())
                def strings(node):
                    if isinstance(node,h5py.Group) and 'codes' in node and 'categories' in node:
                        cat=node['categories'].asstr()[:]; return [str(cat[c]) if c>=0 else '' for c in node['codes'][:]]
                    vals=node[:]; return [v.decode() if isinstance(v,bytes) else str(v) for v in vals]
                idkey=group.attrs.get('_index','_index'); idkey=idkey.decode() if isinstance(idkey,bytes) else idkey
                keys={k:next((c for c in opts if c in names),None) for k,opts in {'chr':['chromosome','chr','chrom','chromosome_name'],'start':['start','start_position','gene_start'],'end':['end','end_position','gene_end']}.items()}
                if all(keys.values()) and idkey in names:
                    cols={k:strings(group[v]) for k,v in keys.items()}
                    for i,g in enumerate(strings(group[idkey])):
                        try: annotations[g]=(cols['chr'][i],int(float(cols['start'][i])),int(float(cols['end'][i])))
                        except ValueError: pass
    annotation_path=dest/'annotation.tsv'
    if annotation_path.exists():
        with annotation_path.open() as f:
            for r in csv.DictReader(f,delimiter='\t'): annotations[r['gene_id']]=(r['chromosome'],int(r['start']),int(r['end']))
    benchmark_annotation=Path(root)/'sources'/'cache'/'YangLabHKUST_ST-CNABench'/'refs'/'hg38_genome_info'/'hg38_genes_simple.txt'
    if not annotations and benchmark_annotation.exists():
        with benchmark_annotation.open() as f:
            for r in csv.reader(f,delimiter='\t'):
                if len(r)==4 and r[1] in [str(x) for x in range(1,23)]:
                    annotations[r[0]]=(r[1],int(r[2])-1,int(r[3]))
        result['limitations'].append('Benchmark Ensembl gene starts interpreted as 1-based inclusive and converted to 0-based half-open; annotation release unspecified by repository. No fine-boundary genomic accuracy claimed.')
    total_expression=np.asarray(counts.sum(axis=0)).ravel()
    supported=[i for i,g in enumerate(genes) if g[0] in annotations and annotations[g[0]][2]>annotations[g[0]][1] and total_expression[i]>=10]
    if not supported:
        result.update(reason='Actual genomic annotation unavailable: provide data/P6_vis_rep1/annotation.tsv (gene_id, chromosome, start, end; GRCh38 0-based half-open). Counts and images retained; genomic scoring not fabricated.',counts_shape=list(counts.shape),gene_columns=len(genes[0]) if genes else 0)
        _write(dest/'preparation.json',result); return result
    supported=sorted(supported,key=lambda i:(int(annotations[genes[i][0]][0].removeprefix('chr')) if annotations[genes[i][0]][0].removeprefix('chr').isdigit() else 99,annotations[genes[i][0]][1]))
    if len(supported)>max_genes: supported=[supported[i] for i in np.linspace(0,len(supported)-1,max_genes,dtype=int)]
    pos=find(['tissue_positions.csv','tissue_positions_list.csv'])
    if not pos: result['reason']='Actual spatial coordinates unavailable'; _write(dest/'preparation.json',result); return result
    with pos.open() as f: rows=list(csv.reader(f))
    if rows and rows[0][0].lower() in ('barcode','barcodes'): rows=rows[1:]
    positions={r[0]:(float(r[-1]),float(r[-2])) for r in rows if len(r)>=6}
    selected=[i for i,x in enumerate(ids) if x in positions][:max_spots]
    if not selected: raise ValueError('No aligned count and spatial IDs')
    references=set(); metadata=next((p for p in files if 'tumor_normal' in p.name),None)
    if metadata:
        with metadata.open() as f:
            rows=list(csv.reader(f,delimiter='\t'))
            for r in rows[1:]:
                if len(r)>=2 and any(v.lower() in ('normal','non-malignant','nontumor','non-tumor') for v in r[1:]): references.add(r[0])
    a=counts[selected][:,supported].toarray()
    if np.any(a<0) or np.any(a!=np.floor(a)): raise ValueError('Counts must be nonnegative integers')
    prep=dest/'prepared'; prep.mkdir(exist_ok=True)
    gids=[genes[i][0] for i in supported]; sid=np.asarray([ids[i] for i in selected],dtype=str)
    coords=np.asarray([positions[x] for x in sid]); image=next((p for p in files if p.name=='tissue_hires_image.png'),None)
    scale_path=find(['scalefactors_json.json']); scale=json.loads(scale_path.read_text()).get('tissue_hires_scalef',None) if scale_path else None
    extra={}
    if image and scale:
        from PIL import Image
        with Image.open(image) as im:
            im=im.convert('RGB'); vals=[]
            for x,y in coords*float(scale):
                box=(max(0,int(x)-8),max(0,int(y)-8),min(im.width,int(x)+9),min(im.height,int(y)+9))
                if box[0]>=box[2] or box[1]>=box[3]: vals.append([np.nan]*4)
                else:
                    patch=np.asarray(im.crop(box))/255.; vals.append([*patch.mean((0,1)),patch.std()])
            extra['morphology_features']=np.asarray(vals)
    np.savez_compressed(prep/'observations.npz',counts=a.astype(np.int64),spot_ids=sid,section_ids=np.full(len(sid),dataset_id),gene_ids=np.asarray(gids),chromosomes=np.asarray([annotations[g][0] for g in gids]),starts=np.asarray([annotations[g][1] for g in gids]),ends=np.asarray([annotations[g][2] for g in gids]),coordinates=coords,reference_mask=np.asarray([x in references for x in sid]),count_mask=np.ones(a.shape,dtype=bool),**extra)
    manifest={'arrays_file':'observations.npz','dataset_id':dataset_id,'genome_build':'GRCh38','interval_convention':'0-based half-open','coordinate_units':'full_resolution_image_pixel','information_tier':'supplied_reference' if references else 'reference_free','reference_provenance':'marker/SPACET derived; calibration, not tumor truth','morphology_kind':'real_he' if extra else 'none','image_path':str(image.resolve()) if image else None,'coordinate_to_hires_scale':scale,'real_data':True,'relative_signal_units':'log2_relative_expression','annotation_source':str(benchmark_annotation),'limitations':result['limitations']+['First aligned spots and evenly sampled genomic-order expressed annotated genes bounded by declared caps','No independent per-spot DNA or real WGD truth; descriptive application only','Image features are RGB moments; not a validated pathology encoder']}
    manifest.update(id=dataset_id,origin='real',schema_version='1.0',interval_convention='0-based-half-open',morphology_kind='actual_he' if extra else 'absent',source_count_shape=list(counts.shape))
    _write(prep/'manifest.json',manifest)
    result.update(status='completed',observation_manifest=str(prep/'manifest.json'),spots=len(sid),genes=len(gids),normal_references=int(np.sum([x in references for x in sid])),limits={'max_genes':max_genes,'max_spots':max_spots},image_decoded=bool(extra))
    _write(dest/'preparation.json',result); return result

def apply_dataset(root: str | Path,dataset_id: str='P6_vis_rep1') -> dict:
    """Execute build-time references on acquired real observations; no invented truth."""
    import numpy as np
    from .reference import run_reference
    root=Path(root).resolve(); dest=root/'data'/dataset_id
    result_path=dest/'application.json'; prep_path=dest/'preparation.json'
    prep=json.loads(prep_path.read_text()) if prep_path.exists() else prepare_dataset(root,dataset_id)
    result={'dataset_id':dataset_id,'origin':'real','candidate_origin':'build_time_reference','status':'blocked','predictions':{},'evaluation_eligibility':{f'E{i}':'unsupported: independent applicable evaluation truth not acquired' for i in range(1,6)},'claims':'Descriptive application; no real genomic accuracy, WGD accuracy or inferred tumor truth claimed.'}
    if prep.get('status')!='completed': result['reason']=prep.get('reason'); _write(result_path,result); return result
    obs=resolve_artifact(prep['observation_manifest'], root=root)
    manifest=json.loads(obs.read_text()); manifest.setdefault('id',dataset_id)
    if manifest.get('interval_convention')=='0-based half-open': manifest['interval_convention']='0-based-half-open'
    if manifest.get('morphology_kind')=='real_he': manifest['morphology_kind']='actual_he'
    manifest.setdefault('origin','real'); _write(obs,manifest)
    result['provenance']={'observation_manifest_sha256':hashlib.sha256(obs.read_bytes()).hexdigest(),'observation_arrays_sha256':hashlib.sha256((obs.parent/manifest['arrays_file']).read_bytes()).hexdigest(),'reference_code_sha256':hashlib.sha256((Path(__file__).parent/'reference.py').read_bytes()).hexdigest(),'information_tier':manifest['information_tier'],'normal_labels_role':'supplied reference only','prediction_parameters':'Fixed build-time reference implementation; see code hash','evaluator_run':False}
    out=root/'runs'/'real_p6'
    for method in ('rna','spatial','morphology'):
        try:
            prediction=run_reference(obs,out/method,method=method)
            result['predictions'][method]={'status':'completed','manifest':str(Path(prediction).resolve()),'arrays_sha256':hashlib.sha256((Path(prediction).parent/'predictions.npz').read_bytes()).hexdigest()}
        except Exception as e: result['predictions'][method]={'status':'failed','reason':f'{type(e).__name__}: {e}'}
        _write(result_path,result)
    if manifest.get('image_path') and manifest.get('coordinate_to_hires_scale'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from PIL import Image
        arrays=np.load(obs.parent/manifest['arrays_file'],allow_pickle=False)
        coords=arrays['coordinates']*manifest['coordinate_to_hires_scale']
        image=Image.open(manifest['image_path']).convert('RGB')
        fig,ax=plt.subplots(1,2,figsize=(12,6))
        for a in ax: a.imshow(image); a.set_axis_off()
        ax[0].scatter(coords[:,0],coords[:,1],s=3,facecolors='none',edgecolors='cyan',linewidths=.3)
        ax[0].set_title('Actual P6 H&E with aligned count spots')
        if result['predictions'].get('spatial',{}).get('status')=='completed':
            p=np.load(out/'spatial'/'predictions.npz',allow_pickle=False)
            color=ax[1].scatter(coords[:,0],coords[:,1],c=np.mean(np.abs(p['relative_cna']),axis=1),s=4,cmap='magma',alpha=.8)
            fig.colorbar(color,ax=ax[1],shrink=.65,label='Mean absolute fitted RNA log2 shift')
        ax[1].set_title('Descriptive RNA CNA signal; no genomic truth')
        fig.tight_layout(); overlay=dest/'image_overlay.png'; fig.savefig(overlay,dpi=160); plt.close(fig)
        with Image.open(overlay) as im: im.verify()
        result['image_overlay']=str(overlay)
        result['image_events']={'actual_image_acquired':True,'image_decoded':True,'overlay_rendered':True,'human_review':False,'runtime_model_visual_inspection':False}
    result['status']='completed' if all(x['status']=='completed' for x in result['predictions'].values()) else 'partial'
    result['observation_manifest']=str(obs); _write(result_path,result); return result
