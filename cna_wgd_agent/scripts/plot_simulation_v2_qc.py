"""Standalone scientific QC figure; uses previously generated evaluation worlds."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate_simulation_v2 import describe


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    real=describe(sparse.load_npz(a.profile/'heldout_counts.npz').toarray())
    sims=[]
    for family in ['empirical_nb','empirical_resample']:
        with np.load(a.validation/(family+'-no_cna')/'observations/observations.npz') as data:
            sims.append(describe(data['counts']))
    colors=['#276FBF','#E07A36']
    fig,axes=plt.subplots(2,3,figsize=(13,7.4))
    for sim,label,color in zip(sims,['Empirical NB','Empirical resampling'],colors):
        axes[0,0].scatter(np.log10(real['mean']+.001),np.log10(sim['mean']+.001),s=2,alpha=.16,color=color,rasterized=True,label=label)
        axes[0,1].hist(np.log10(sim['depth']),bins=30,histtype='step',density=True,color=color,label=label)
        axes[0,2].hist(sim['detected'],bins=30,histtype='step',density=True,color=color,label=label)
        axes[1,0].scatter(real['zero'],sim['zero'],s=2,alpha=.13,color=color,rasterized=True)
        axes[1,1].scatter(np.log10(real['variance']+.001),np.log10(sim['variance']+.001),s=2,alpha=.13,color=color,rasterized=True)
    axes[0,0].plot([-3,3],[-3,3],color='grey',lw=1)
    axes[1,0].plot([0,1],[0,1],color='grey',lw=1)
    axes[1,1].plot([-3,5],[-3,5],color='grey',lw=1)
    axes[0,1].hist(np.log10(real['depth']),bins=30,histtype='step',density=True,color='black',label='Held-out normal')
    axes[0,2].hist(real['detected'],bins=30,histtype='step',density=True,color='black',label='Held-out normal')
    axes[0,0].set(xlabel='Real gene mean (log10 CP10K)',ylabel='Simulated gene mean',title='Gene expression means')
    axes[0,1].set(xlabel='Library size (log10 UMI)',ylabel='Density',title='Sequencing depth')
    axes[0,2].set(xlabel='Detected genes / spot',ylabel='Density',title='Detection complexity')
    axes[1,0].set(xlabel='Real fraction of zeros',ylabel='Simulated fraction of zeros',title='Gene sparsity')
    axes[1,1].set(xlabel='Real variance (log10 CP10K)',ylabel='Simulated variance',title='Gene dispersion')
    axes[0,1].legend(fontsize=8)
    with np.load(a.validation/'empirical_nb-mixed/observations/observations.npz') as obs, np.load(a.validation/'empirical_nb-mixed/evaluator_only/truth.npz') as truth:
        keep=obs['section_ids']==obs['section_ids'][0]
        sc=axes[1,2].scatter(obs['coordinates'][keep,0],obs['coordinates'][keep,1],c=truth['cell_fractions'][keep,1:].sum(axis=1),s=17,cmap='viridis',vmin=0,vmax=1)
        axes[1,2].set(xlabel='x (micrometres)',ylabel='y (micrometres)',title='Example mixed spatial section')
        fig.colorbar(sc,ax=axes[1,2],label='True tumor cell fraction')
    fig.suptitle('Simulator v2: held-out normal-reference QC\nSame donor; not independent tumor or patient validation',fontsize=13)
    fig.tight_layout()
    fig.savefig(a.output.with_suffix('.png'),dpi=170)
    fig.savefig(a.output.with_suffix('.pdf'))


if __name__=='__main__': main()
