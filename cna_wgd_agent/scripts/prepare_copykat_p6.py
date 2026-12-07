"""Export complete P6 counts and freeze a CopyKAT run before DNA scoring."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy import sparse, io
from bioalgo.observations import ObservationReader
from bioalgo.util import sha256, write_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / 'input'
    inputs.mkdir()
    obs = ROOT / 'data/st_cnabench/observations/P6_vis_rep1_full/manifest.json'
    with ObservationReader(obs) as reader:
        counts = sparse.vstack([block for _, _, block in reader.blocks()], format='csr')
        axes = reader.axes
        genes = pd.read_csv(obs.parent / 'gene_selection.tsv', sep='\t').set_index('source_index').loc[reader.cols]
        ids = genes.gene_id.astype(str).to_numpy()
        assert len(set(ids)) == len(ids) == counts.shape[1]
        spots = axes['spot_ids'].astype(str)
        refs = axes['reference_mask']
        assert counts.shape == (3712, 19755) and refs.sum() == 1234
        assert np.all(counts.data >= 0)
        io.mmwrite(inputs / 'counts.mtx', counts.T, field='integer')
        reread = io.mmread(inputs / 'counts.mtx').T.tocsr()
        assert reread.shape == counts.shape and (reread != counts).nnz == 0
        pd.Series(ids).to_csv(inputs / 'genes.txt', index=False, header=False)
        pd.Series(spots).to_csv(inputs / 'spots.txt', index=False, header=False)
        pd.Series(spots[refs]).to_csv(inputs / 'normal_spots.txt', index=False, header=False)
        pd.DataFrame({'ID':axes['gene_ids'], 'ensembl_gene_id':ids,
                      'Chromosome':axes['chromosomes'], 'Start':axes['starts'], 'End':axes['ends']}).to_csv(inputs / 'gene_mapping.tsv', sep='\t', index=False)
    shutil.copyfile(ROOT / 'scripts/run_copykat_p6.R', inputs / 'run.R')
    lock = json.loads((ROOT / 'external/copykat-source-lock.json').read_text())
    for name, digest in lock['files'].items():
        assert sha256(ROOT / 'external/copykat' / name) == digest
    protocol = {
        'status':'frozen_before_inference_and_scoring', 'method':'CopyKAT-1-2-5',
        'commit':lock['commit'], 'image':'sha256:0003b986883391da657fcfebc5f6163cf7261226b626f01c6cfc15125f60a85f',
        'observation':str(obs), 'observation_sha256':sha256(obs),
        'shape':[3712,19755], 'supplied_reference_spots':1234, 'eligible_spots':2478,
        'parameters':{'id.type':'E','ngene.chr':5,'min.gene.per.cell':200,'LOW.DR':0.05,'UP.DR':0.1,'win.size':25,'KS.cut':0.1,'distance':'euclidean','genome':'hg20','n.cores':2,'cell.line':'no'},
        'output_selection':'P6_copykat_raw_results_gene_by_cell.txt before final automatic baseline readjustment; upstream officially documents this intermediate for supplied references',
        'signal_units':'CopyKAT_native_centered_log_Freeman_Tukey_not_log2_ratio',
        'aggregation':'unweighted mean across retained non-calibration spots; require at least 50% of the original 2478 eligible spots',
        'comparison':'CNA profile PCC and gain/loss AUC on joint 100kb bins with a7 and pooled-v4-1; also report original-domain coverage; no RMSE or +/-0.25 gate for native score',
        'resources':{'cpus':2,'memory':'6g','memory_plus_swap':'8g','R_GC_MEM_GROW':'0','timeout_seconds':7200},
        'runtime_revision':'a2 exceeded its 6g cgroup limit during final classification; enable existing swap, early GC, avoid globally retained dense input, use 2 cores. No DNA scores inspected.',
        'resource_note':'No runtime ranking against historical 8g a7; performance comparison only',
        'missing_policy':'no invented predictions for upstream filtered genes or spots',
        'input_files':{p.name:sha256(p) for p in sorted(inputs.iterdir())},
        'dna_given_to_inference':False,'model_calls':0,
    }
    write_json(out / 'protocol.json', protocol)
    print(json.dumps({k:protocol[k] for k in ('status','shape','supplied_reference_spots')},ensure_ascii=False))

if __name__ == '__main__':
    main()
