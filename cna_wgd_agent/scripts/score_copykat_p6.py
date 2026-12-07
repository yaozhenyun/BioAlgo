"""Native CopyKAT score comparison, with explicit units and matched spot domain.

Does not alter the original log2-only evaluator or historical qualification.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from bioalgo.real_benchmark import upstream, checked_facets_truth
from bioalgo.util import sha256, write_json

def matched_profile(arr, spots, gene_ids, retained, selected_genes=None):
    """Reject axis drift and missing calls before aggregating a matched population."""
    assert len(retained)==len(set(retained)) and set(retained)<=set(spots)
    assert len(retained)>0
    assert np.array_equal(arr['spot_ids'].astype(str),np.asarray(spots,dtype=str))
    assert np.array_equal(arr['gene_ids'].astype(str),np.asarray(gene_ids,dtype=str))
    mask = np.isin(spots,retained)
    chosen = np.ones(len(gene_ids),dtype=bool) if selected_genes is None else np.isin(gene_ids,list(selected_genes))
    assert chosen.any()
    if selected_genes is not None:
        assert chosen.sum()==len(set(selected_genes))
    assert arr['callable_mask'][mask][:,chosen].all()
    values = arr['relative_cna'][mask][:,chosen]
    assert values.shape==(len(retained),int(chosen.sum())) and np.isfinite(values).all()
    return values.mean(axis=0,dtype=np.float64)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--comparison-name', default='comparison')
    args = parser.parse_args()
    run = args.run.resolve()
    protocol = json.loads((run / 'protocol.json').read_text())
    for name, digest in protocol['input_files'].items():
        assert sha256(run/'input'/name) == digest, name
    assert sha256(Path(protocol['observation'])) == protocol['observation_sha256']
    cid = (run/'container-id.txt').read_text().strip()
    state = json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
    assert state['State']['Status']=='exited' and state['State']['ExitCode']==0
    assert not state['State']['OOMKilled']
    assert (run/'output/inference_completed.txt').read_text().strip()=='completed'
    assert Path(args.comparison_name).name==args.comparison_name
    out = run/args.comparison_name
    out.mkdir(exist_ok=False)
    write_json(out/'container-terminal.json',state)
    (out/'inference.log').write_bytes(subprocess.check_output(['docker','logs',cid],stderr=subprocess.STDOUT))
    mapping = pd.read_csv(run/'input/gene_mapping.tsv',sep='\t',dtype={'ID':str,'Chromosome':str,'ensembl_gene_id':str})
    raw = pd.read_csv(run/'output/profile_native.tsv',sep='\t')
    assert raw.ensembl_gene_id.is_unique and mapping.ensembl_gene_id.is_unique
    joined = mapping.merge(raw,on='ensembl_gene_id',validate='one_to_one')
    assert len(joined)==len(raw)>0 and np.isfinite(joined.CN_Score).all()
    assert (joined.N_Called >= 1239).all() and (joined.N_Eligible==2478).all()
    frames = {'CopyKAT':joined[['Chromosome','Start','End','ID','CN_Score']].copy()}
    spots = (run/'input/spots.txt').read_text().splitlines()
    refs = set((run/'input/normal_spots.txt').read_text().splitlines())
    retained = (run/'output/called_nonreference_spots.txt').read_text().splitlines()
    assert len(retained)==len(set(retained)) and set(retained)<=set(spots)-refs
    gene_domain = set(joined.ID)
    source = ROOT/'runs/autonomous-qualified-20260924-a7'
    evidence = {}
    for method, stage in [('Bioalgo-a7','round-003-real'),('Pooled-v4-1','baseline-real')]:
        receipt_path = source/'stages'/stage/'complete.json'
        receipt = json.loads(receipt_path.read_text())
        result = receipt['result']
        pm = Path(result['prediction'])
        assert sha256(pm)==receipt['files'][str(pm.relative_to(receipt_path.parent))]
        metadata = json.loads(pm.read_text())
        arrpath = pm.parent/metadata['arrays_file']
        # Prediction files are already hash-bound by the completed stage receipt.
        relative = str(arrpath.relative_to(receipt_path.parent))
        assert sha256(arrpath)==receipt['files'][relative]
        with np.load(arrpath,allow_pickle=False) as arr:
            values = matched_profile(arr,spots,mapping.ID.to_numpy(str),retained,gene_domain)
        frame = mapping.loc[mapping.ID.isin(gene_domain),['Chromosome','Start','End','ID']].copy()
        frame['CN_Score'] = values
        frames[method] = frame
        assert len(frames[method])==len(joined)
        evidence[method]={'receipt_sha256':sha256(receipt_path),'prediction_sha256':sha256(arrpath),
                          'native_units':'log2_relative_expression'}
    for name,frame in frames.items():
        frame.to_csv(out/(name+'.profile.tsv'),sep='\t',index=False)
    upstream(ROOT)
    GTLoader = importlib.import_module('st_cnabench.evaluate.loaders.gt').GTLoader
    mapping_fn = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.mapping').run_mapping
    metrics_fn = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.metrics').run_metrics
    truth = ROOT/'data/st_cnabench/truth/P6_facets/P6_vis_rep1_full.truth.json'
    tm,path = checked_facets_truth(truth,require_minor=False)
    gt = GTLoader('cna_profile','GT',str(path.parent),str(out)).extract_cna_profile(str(path)).drop(columns=['LOH_Status'])
    aligned = mapping_fn({'CN_Profile':{'GT':gt,**frames}},bin_size=100000)
    # Presence track ONLY for the original input's coordinate coverage denominator.
    # Never scored, exported as a method prediction, or used to fill missing calls.
    domain = mapping[['Chromosome','Start','End']].copy()
    domain['CN_Score'] = 1.0
    full_aligned = mapping_fn({'CN_Profile':{'GT':gt,'Input_coverage':domain}},bin_size=100000)
    assert set(aligned['CN_Profile'].BinID) <= set(full_aligned['CN_Profile'].BinID)
    aligned['CN_Profile'].to_csv(out/'aligned_cn.tsv',sep='\t',index=False)
    metrics = metrics_fn(aligned,save_dir=str(out))
    raw_metrics = json.loads(metrics.to_json(orient='records'))
    selected = [m for m in raw_metrics if m['Metric'] in ('PCC','Gain_AUC','Loss_AUC') and m['Level']=='CN_Profile']
    result = {'status':'completed','scope':'P6 shared retained spots AND genes; not original full-domain qualification',
              'scores':selected,'spots_eligible':2478,'spots_retained':len(retained),
              'genes_input':19755,'genes_retained':len(joined),'common_bins':len(aligned['CN_Profile']),
              'full_gene_domain_bins':len(full_aligned['CN_Profile']),
              'bin_coverage_fraction':len(aligned['CN_Profile'])/len(full_aligned['CN_Profile']),
              'eligible_spot_coverage_fraction':len(retained)/2478,
              'reference_spots_retained':len((run/'output/retained_reference_spots.txt').read_text().splitlines()),
              'CopyKAT_units':protocol['signal_units'],'other_method_evidence':evidence,
              'protocol_sha256':sha256(run/'protocol.json'),'truth_sha256':sha256(truth),
              'native_summary_sha256':sha256(run/'output/profile_native.tsv'),
              'scoring_script_sha256':sha256(Path(__file__)),
              'historical_qualification_changed':False,'active_baseline_changed':False,
              'limitations':['CopyKAT-native scale is not log2, no RMSE or fixed-amplitude F1 comparison.',
                             'Filtered spots and genes are missing, not zero; narrower domain scores do not prove full-domain superiority.',
                             'One previously used public patient; no independent patient or WGD validation.',
                             'Resources differ from historical execution; no speed comparison.']}
    write_json(out/'result.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    main()
