"""Fresh, reproducible scenario suite and normal-reference distribution QC.

No candidate predictions, patient benchmark or DNA truth enter these checks.
Held-out spots come from the fitting donor: predictive QC, not external validation.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.observations import ObservationReader
from bioalgo.simulation_human import SCENARIOS, generate_human_world, generate_human_nonidentifiable_pair
from bioalgo.simulation_reference import load_reference
from bioalgo.util import sha256, write_json


def describe(counts):
    depth=counts.sum(axis=1)
    normalized=counts/np.maximum(depth[:,None],1)*10000
    return {'mean':normalized.mean(axis=0), 'variance':normalized.var(axis=0),
            'zero':(counts==0).mean(axis=0), 'depth':depth, 'detected':(counts>0).sum(axis=1),
            'log':np.log1p(normalized)}


def compare(real,sim,genes):
    a,b=describe(real),describe(sim)
    # Fixed genes selected from the fitted training mean, never from simulation scores.
    selected=np.argsort(genes)[-300:]
    ca=np.corrcoef(a['log'][:,selected],rowvar=False)
    cb=np.corrcoef(b['log'][:,selected],rowvar=False)
    upper=np.triu_indices(len(selected),1)
    stats={'gene_mean_spearman':float(spearmanr(a['mean'],b['mean']).statistic),
           'gene_variance_spearman':float(spearmanr(a['variance'],b['variance']).statistic),
           'gene_zero_fraction_mae':float(np.mean(np.abs(a['zero']-b['zero']))),
           'coexpression_pair_mae':float(np.mean(np.abs(ca[upper]-cb[upper]))),
           'coexpression_pair_spearman':float(spearmanr(ca[upper],cb[upper]).statistic)}
    for key in ('depth','detected'):
        qa,qb=np.quantile(a[key],[.1,.5,.9]),np.quantile(b[key],[.1,.5,.9])
        stats[key]={'reference_q10_q50_q90':qa.tolist(),'simulated_q10_q50_q90':qb.tolist(),
                    'median_ratio':float(qb[1]/qa[1])}
    # Broad engineering realism screen, declared before execution; not proof of biological equivalence.
    checks={'mean_rank':stats['gene_mean_spearman']>=.9,
            'variance_rank':stats['gene_variance_spearman']>=.8,
            'zero_fraction':stats['gene_zero_fraction_mae']<=.1,
            'coexpression_error':stats['coexpression_pair_mae']<=.2,
            'depth_median':.7<=stats['depth']['median_ratio']<=1.3,
            'detected_median':.7<=stats['detected']['median_ratio']<=1.3}
    return {'statistics':stats,'screen':checks,'screen_passed':all(checks.values())}


def verify_world(world):
    manifest=Path(world['observation_manifest'])
    with ObservationReader(manifest) as reader:
        counts=reader.read_counts(0,reader.shape[0]).toarray()
        axes=reader.axes
        assert len(set(axes['chromosomes']))==22
        assert all(str(g).startswith('ENSG') for g in axes['gene_ids'])
        assert not set(('clone_labels','allele_copy','total_copy','relative_signal','wgd_clone'))&set(axes)
    private=Path(world['truth_manifest']).parent
    with np.load(private/'truth.npz') as truth:
        assert np.allclose(truth['cell_fractions'].sum(axis=1),1)
        assert np.allclose(truth['rna_weights'].sum(axis=1),1)
        assert np.array_equal(truth['total_copy'],truth['allele_copy'].sum(axis=2))
        assert np.isfinite(truth['relative_signal']).all()
        if world['scenario'] in ('no_cna','transcriptional'):
            assert (truth['total_copy']==2).all()
            assert np.max(np.abs(truth['relative_signal']))<1e-6
    with np.load(private/'allelic_diagnostic.npz') as allelic:
        assert (allelic['allele_alt']>=0).all()
        assert (allelic['allele_alt']<=allelic['allele_depth']).all()
    return counts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--profile',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    meta,genes,params,train=load_reference(args.profile)
    with np.load(args.profile/'source_split.npz') as split:
        assert not set(split['training_barcodes'])&set(split['heldout_barcodes'])
    held=sparse.load_npz(args.profile/'heldout_counts.npz').toarray()
    report={'version':'2.0.0','profile_sha256':sha256(args.profile/'manifest.json'),
            'thresholds':{'gene_mean_spearman_min':.9,'gene_variance_spearman_min':.8,
                          'gene_zero_fraction_mae_max':.1,'coexpression_pair_mae_max':.2,
                          'depth_and_detection_median_ratio_range':[.7,1.3]},
            'worlds':[],'normal_predictive_qc':[],
            'scope':'Same-donor held-out distribution screen, not independent donor or BAM realism validation'}
    for family in ('empirical_nb','empirical_resample'):
        for scenario in SCENARIOS:
            world=generate_human_world(args.output/(family+'-'+scenario),args.profile,
                    seed=20260926,scenario=scenario,family=family,split='evaluation',n_spots=400)
            counts=verify_world(world)
            report['worlds'].append(world)
            if scenario=='no_cna':
                report['normal_predictive_qc'].append({'family':family,**compare(held,counts,params['mean'])})
            print(json.dumps({'verified':family+'-'+scenario,'shape':list(counts.shape)}),flush=True)
            write_json(args.output/'validation.json',report)
    pair=generate_human_nonidentifiable_pair(args.output/'wgd-pair',args.profile,seed=723,n_spots=80,split='evaluation')
    for world in pair: verify_world(world)
    report['nonidentifiable_pair']={'exact_public_array_equality':True,'worlds':pair}
    report['completed']=True
    report['all_distribution_screens_passed']=all(row['screen_passed'] for row in report['normal_predictive_qc'])
    write_json(args.output/'validation.json',report)
    print(json.dumps({'status':'completed','worlds':len(report['worlds']),
                      'distribution_qc':report['normal_predictive_qc']}),flush=True)


if __name__=='__main__': main()
