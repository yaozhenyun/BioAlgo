import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='2'
import argparse
import json
import math
from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy.special import expit,logsumexp
from scipy.cluster.hierarchy import linkage,cut_tree

U_GRID=np.array([.25,.5,.75,1.])
LN2=math.log(2)

def diag(mid,selected,eligible,changed,**extra):
    print('[bioalgo-diagnostic] '+json.dumps(dict(stage='intervention',mechanism_id=mid,selected=int(selected),eligible=int(eligible),changed=int(changed),**extra),allow_nan=False))

def runs(chrom):
    edges=np.r_[0,np.flatnonzero(chrom[1:]!=chrom[:-1])+1,len(chrom)]
    return list(zip(edges[:-1],edges[1:]))

def windows(rs,w):
    return [(i,min(i+w,b)) for a,b in rs for i in range(a,b,w)]

def batches(n,b,limit=64):
    step=max(1,min(limit,32768//max(1,b)))
    for i in range(0,n,step):
        yield slice(i,min(i+step,n))

class Genes:
    def __init__(self,archive,b):
        self.x,self.m=archive['counts'],archive['count_mask']
        self.s,self.g=self.x.shape
        self.b=b
        mapping=archive['gene_to_bin']
        self.order=np.lexsort((archive['gene_ids'],mapping))
        self.bin=mapping[self.order]
        self.edges=np.searchsorted(self.bin,np.arange(b+1))
        self.tiles=[]
        for a in range(0,self.g,1024):
            z=min(a+1024,self.g)
            seg=np.r_[0,np.flatnonzero(self.bin[a+1:z]!=self.bin[a:z-1])+1]
            self.tiles.append((slice(a,z),self.order[a:z],self.bin[a+seg],seg))

    def raw(self):
        y=np.zeros((self.s,self.b),np.float64)
        a=np.zeros(self.s,np.int64)
        for sl in batches(self.s,1024,32):
            for _,jj,bb,seg in self.tiles:
                m=self.m[sl,jj]
                x=np.where(m,self.x[sl,jj],0)
                y[sl,bb]+=np.add.reduceat(x,seg,axis=1,dtype=np.float64)
                a[sl]+=m.sum(axis=1)
        return y,y.sum(axis=1),a

    def exact_bin(self,i,b):
        jj=self.order[self.edges[b]:self.edges[b+1]]
        return sum(int(v) for v in self.x[i,jj[self.m[i,jj]]])

    def rate(self,rows,scale,prior,pseudo):
        v=np.empty(self.g,np.float64)
        for ss,jj,_,_ in self.tiles:
            totals=np.zeros(len(jj))
            assays=np.zeros(len(jj),np.int64)
            for sl in batches(len(rows),1024,32):
                idx=np.ix_(rows[sl],jj)
                m=self.m[idx]
                x=np.where(m,self.x[idx],0).astype(np.float64)
                x/=scale[sl,None]
                totals+=x.sum(axis=0)
                assays+=m.sum(axis=0)
            v[ss]=(totals+pseudo*prior[ss])/(assays+pseudo)
        return v/v.sum()

    def exposure(self,q,rows=None,out=None):
        n=self.s if rows is None else len(rows)
        if out is None:
            out=np.zeros((n,self.b),np.float32)
        else:
            out.fill(0)
        for sl in batches(n,1024,32):
            for ss,jj,bb,seg in self.tiles:
                m=self.m[sl,jj] if rows is None else self.m[np.ix_(rows[sl],jj)]
                out[sl,bb]+=np.add.reduceat(m*q[ss],seg,axis=1)
        return out

    def ref_support(self,rows,q,bin_counts):
        frac=np.zeros(len(rows))
        support=np.zeros(self.b,np.int64)
        for sl in batches(len(rows),max(self.b,1024),32):
            n=np.zeros((sl.stop-sl.start,self.b),np.uint16)
            for ss,jj,bb,seg in self.tiles:
                m=self.m[np.ix_(rows[sl],jj)]
                frac[sl]+=(m*q[ss]).sum(axis=1)
                n[:,bb]+=np.add.reduceat(m,seg,axis=1,dtype=np.uint16)
            support+=(5*n>=4*bin_counts).sum(axis=0)
        return frac,support

@dataclass
class Roles:
    all_d: np.ndarray
    d: np.ndarray
    v: np.ndarray
    c: np.ndarray
    block: np.ndarray
    rank: np.ndarray
    sections: tuple
    discovery_sections: tuple = ()

def cap_role(queues,rank,b,is_discovery):
    cap=min(4096,max(1,(1200000 if is_discovery else 600000)//b))
    todo=deque((x,0) for x in sorted(queues,key=lambda x:rank[x[0]]))
    picked=[]
    while todo and len(picked)<cap:
        x,j=todo.popleft()
        picked.append(x[j])
        if j+1<len(x):
            todo.append((x,j+1))
    picked=np.asarray(picked,np.int64)
    return picked[np.argsort(rank[picked])]


def source_discovery(roles,section_rows,b):
    all_d=roles.all_d[np.isin(roles.all_d,section_rows)]
    if not len(all_d):
        return all_d,all_d
    order=np.argsort(roles.block[all_d],kind='stable')
    grouped=all_d[order]
    blocks=roles.block[grouped]
    queues=np.split(grouped,np.flatnonzero(blocks[1:]!=blocks[:-1])+1)
    return all_d,cap_role(queues,roles.rank,b,True)


def make_roles(depth,key_order,section,b):
    # key_order is the metadata-defined population (source-only for replay).
    rank=np.full(len(depth),len(depth),np.int64)
    rank[key_order]=np.arange(len(key_order))
    groups={}
    for i in key_order:
        groups.setdefault(section[i],[]).append(i)
    sections=tuple(np.asarray(groups[k],np.int64) for k in sorted(groups))
    q=[[],[],[]]
    block=np.full(len(depth),-1,np.int64)
    block_n=0
    discovery_sections=[]
    for rows in sections:
        first_discovery=len(q[0])
        step=min(32,max(1,len(rows)//5))
        for j,a in enumerate(range(0,len(rows),step)):
            this=rows[a:a+step]
            q[(0,1,0,2,0)[j%5]].append(this)
            block[this]=block_n
            block_n+=1
        # The first block of each nonempty section always belongs to discovery.
        discovery_sections.append(np.concatenate(q[0][first_discovery:]))
    # Screen depth inside already fixed roles; never move a row across roles.
    positive=[]
    for queues in q:
        retained=[rows[depth[rows]>0] for rows in queues]
        positive.append([rows for rows in retained if len(rows)])
    q=positive
    ans=[cap_role(qq,rank,b,k==0) for k,qq in enumerate(q)]
    all_d=np.concatenate(q[0]) if q[0] else np.empty(0,np.int64)
    return Roles(all_d[np.argsort(rank[all_d])],*ans,block,rank,sections,tuple(discovery_sections))

def z_window(y,f,d,fs):
    e=d*(f.sum(axis=1,dtype=np.float64)/fs)
    z=np.log2((y.sum(axis=1)+4)/(e+4))
    z[e<5]=np.nan
    return z

@dataclass
class Calibration:
    used: np.ndarray
    qg: np.ndarray
    qb: np.ndarray
    refs80: np.ndarray

def calibrate(genes,y,depth,assays,roles,supplied,screen,bin_counts,f_out=None,source_rows=None,swap=False,*,final_shared=False,endpoint_rs=None,endpoint_roles=None):
    all_d,d_fit=(roles.all_d,roles.d) if source_rows is None else source_rows
    if endpoint_roles is not None and not supplied.any() and source_rows is None and not final_shared:
        rows,provisional,eligible,attempted,scored,replicated=endpoint_reference(
            genes,y,depth,assays,roles,endpoint_rs,endpoint_roles,f_out)
        # The discovery-wide prior first enters after the reciprocal decision.
        uniform=np.full(genes.g,1/genes.g)
        q0=genes.rate(all_d,depth[all_d]*genes.g/assays[all_d],uniform,1)
        used=np.zeros(genes.s,bool)
        used[rows]=True
        if len(rows):
            frac,support=genes.ref_support(rows,q0,bin_counts)
            q=genes.rate(rows,depth[rows]/frac,q0,4)
        else:
            q,support=q0,np.zeros(genes.b,np.int64)
        qb=np.bincount(genes.bin,weights=q,minlength=genes.b)
        endpoint_diagnostic(eligible,attempted,scored,replicated,bool(len(rows)),
                            endpoint_tv(qb,provisional) if provisional is not None else 0.)
        return Calibration(used,q,qb,support)
    # Keep the expression prior discovery-only even on the final supplied basis.
    # Only post-lock calibration may draw supplied rows from across the archive.
    has_supplied=bool(supplied.any()) if final_shared else bool(supplied[all_d].any())
    uniform=np.full(genes.g,1/genes.g)
    q0=genes.rate(all_d,depth[all_d]*genes.g/assays[all_d],uniform,1)
    if final_shared and has_supplied:
        rows=np.flatnonzero(supplied & (depth>0))
    else:
        rows=all_d[supplied[all_d]] if has_supplied else d_fit
    if f_out is None:
        f0=genes.exposure(q0,rows)
        fs=f0.sum(axis=1,dtype=np.float64)
    else:
        f0=genes.exposure(q0,out=f_out)
        fs=np.zeros(len(rows))
        for sl in batches(len(rows),genes.b):
            fs[sl]=f0[rows[sl]].sum(axis=1,dtype=np.float64)
    d=depth[rows]
    def column(i,j):
        f=f0[:,i:j] if f_out is None else f0[rows,i:j]
        return z_window(y[rows,i:j],f,d,fs)
    keep=np.full(len(rows),has_supplied,bool)
    if (has_supplied and len(rows)>=5) or (not has_supplied and len(rows)>=16):
        n=np.zeros(len(rows),np.int64)
        sr,sc=np.zeros(len(rows)),np.zeros(len(rows))
        for i,j,_ in screen:
            z=column(i,j)
            ok=np.isfinite(z)
            if ok.sum()>=3:
                zz=z[ok]
                n[ok]+=1
                sr[ok]+=zz**2
                sc[ok]+=(zz-np.median(zz))**2
        if has_supplied:
            valid=n>=2
            if valid.sum()>=5:
                rms=np.sqrt(sc[valid]/n[valid])
                med=np.median(rms)
                keep[valid]=rms<=med+max(.20,3*np.median(np.abs(rms-med)))
        else:
            valid=n>=4
            quiet=valid&(np.maximum(sr,sc)<=.30**2*n)
            nonquiet=valid&~quiet
            if quiet.sum()>=8 and nonquiet.sum()>=8 and len(np.unique(roles.block[rows[quiet]]))>=2:
                prior=(-1,0)
                for i,j,ch in screen:
                    z=column(i,j)
                    ok=np.isfinite(z)
                    a,b=z[quiet&ok],z[nonquiet&ok]
                    sign=0
                    if len(a)>=4 and len(b)>=4:
                        center=np.median(a)
                        delta=np.median(b)-center
                        if abs(center)<=.15 and abs(delta)>=.25:
                            sign=np.sign(delta)
                    if sign and prior==(ch,sign):
                        keep=nonquiet if swap else quiet
                        break
                    prior=(ch,sign)
    used=np.zeros(genes.s,bool)
    rows=rows[keep]
    used[rows]=True
    if len(rows):
        frac,support=genes.ref_support(rows,q0,bin_counts)
        q=genes.rate(rows,depth[rows]/frac,q0,4)
    else:
        q,support=q0,np.zeros(genes.b,np.int64)
    return Calibration(used,q,np.bincount(genes.bin,weights=q,minlength=genes.b),support)

# Cross-fitted endpoint experiment. These types are local to calibration;
# no endpoint labels or dilution states are passed to clone search.
@dataclass
class EndpointEvent:
    lo: int
    hi: int
    sign: int
    members: int

@dataclass
class EndpointModel:
    mass: np.ndarray
    events: tuple

@dataclass
class EndpointFold:
    scoreable: bool
    model: object
    rows: np.ndarray
    replicated: tuple


def endpoint_blocks(roles, coordinates, spatial_ok):
    # Define inner sides on metadata discovery before intersecting positive depth.
    side=np.full(len(roles.rank),-1,np.int8)
    block=np.full(len(side),-1,np.int64)
    if len(roles.discovery_sections)>1:
        for j,rows in enumerate(roles.discovery_sections):
            side[rows]=j%2
            block[rows]=roles.block[rows]
    elif roles.discovery_sections:
        rows=roles.discovery_sections[0]
        ok=spatial_ok[rows]&np.isfinite(coordinates[rows]).all(axis=1)
        good,bad=rows[ok],rows[~ok]
        if len(good)>=2:
            xy=coordinates[good]
            order=np.lexsort((roles.rank[good],xy[:,1],xy[:,0]))
            order=np.concatenate((good[order],bad))
        else:
            order=rows
        step=max(1,min(24,len(rows)//10))
        ib=np.arange(len(rows))//step
        block[order]=ib
        side[order]=ib%2
    return side[roles.all_d],block


def endpoint_halves(genes,y,rows,rank):
    return thin(genes,y,rows,rank,7)


def endpoint_chunks(genes,y,rows,q,Q,scratch):
    # Reuse production's not-yet-populated exposure buffer, not another S*B
    # array. Only compute exposure on the role passed by the caller.
    for sl in batches(len(rows),genes.b):
        rr=rows[sl]
        x=y[rr]
        a=scratch[rr].astype(np.float64)
        np.divide(a,Q,out=a,where=Q>0)
        np.clip(a,0.,1.,out=a)
        yield sl,x,a


def endpoint_exposure(genes,rows,q,scratch):
    for sl in batches(len(rows),genes.b):
        rr=rows[sl]
        scratch[rr]=genes.exposure(q,rr)


def endpoint_states(mass):
    mix=np.zeros((1+4*(len(mass)-1),len(mass)))
    mix[0,0]=1.
    for k in range(1,len(mass)):
        span=slice(1+4*(k-1),1+4*k)
        mix[span,0]=1-U_GRID
        mix[span,k]=U_GRID
    prior=np.full(len(mix),.75/max(1,len(mix)-1))
    prior[0]=.25 if len(mix)>1 else 1.
    profile=mix@mass
    return mix,profile,np.log(np.maximum(profile,1e-300)),np.log(prior)


def endpoint_posterior(x,a,state):
    _,p,lp,lprior=state
    z=a@p.T
    depth=x.sum(axis=1)
    # Callers use the same positive-depth/mask domain across contenders.
    z=np.maximum(z,1e-300)
    joint=x@lp.T-depth[:,None]*np.log(z)+lprior
    norm=logsumexp(joint,axis=1)
    return np.exp(joint-norm[:,None]),z,depth,norm


def endpoint_pool(genes,y,rows,q,Q,scratch,mass,groups=None):
    O,E=np.zeros_like(mass),np.zeros_like(mass)
    support=np.zeros(genes.b,np.int64)
    objective=0.
    if groups is None:
        state=endpoint_states(mass)
        mix,p=state[:2]
        share=np.divide(1.,p,out=np.zeros_like(p),where=p>0)
    for sl,x,a in endpoint_chunks(genes,y,rows,q,Q,scratch):
        if groups is None:
            w,z,d,norm=endpoint_posterior(x,a,state)
            # Bayes molecule attribution inside the pre-mask mixture.
            O+=mass*(mix.T@((w.T@x)*share))
            E+=mass*(mix.T@((w*(d[:,None]/z)).T@a))
            objective+=norm.sum()
        else:
            d=x.sum(axis=1)
            z=a@mass[0]
            e=a*(d/np.maximum(z,1e-300))[:,None]*mass[0]
            for k in range(len(mass)):
                g=groups[sl]==k
                O[k]+=x[g].sum(axis=0)
                E[k]+=e[g].sum(axis=0)
        support+=(a>0).sum(axis=0)
    return O,E,support,objective


def endpoint_segments(observed,expected,old,Q,support,rs):
    # Fit a piecewise constant log2 multiplier on Q. E0 is the exposure
    # with the old bin multiplier removed, at the current conditioning.
    inv=np.divide(Q,old,out=np.zeros_like(Q),where=old>0)
    E0=expected*inv
    new=Q.copy()
    coeff=np.zeros(len(Q))
    edges=[]
    ok=(support>=3)&(expected>=5.)&(E0>0)
    for lo,hi in rs:
        idx=np.flatnonzero(ok[lo:hi])+lo
        for rr in np.split(idx,np.flatnonzero(np.diff(idx)!=1)+1):
            if len(rr)<2:
                continue
            base=int(rr[0]); end=int(rr[-1])+1
            x=np.r_[0.,np.cumsum(observed[base:end])]
            e=np.r_[0.,np.cumsum(E0[base:end])]
            prev=np.r_[0.,np.cumsum(expected[base:end])]
            todo=[(0,end-base,0)]
            while todo:
                a,b,level=todo.pop()
                xx,ee=x[b]-x[a],e[b]-e[a]
                # Profile likelihood improvement for a rate change in this run.
                if b-a>=4 and level<7:
                    k=np.arange(a+2,b-1)
                    u=x[k]-x[a]; v=x[b]-x[k]
                    ue=e[k]-e[a]; ve=e[b]-e[k]
                    gain=(u*np.log((u+1e-12)/ue)+v*np.log((v+1e-12)/ve)
                          -xx*np.log((xx+1e-12)/ee))
                    j=int(np.argmax(gain))
                    if gain[j]>8.+math.log(b-a):
                        k=int(k[j])
                        todo.extend(((k,b,level+1),(a,k,level+1)))
                        continue
                old_expected=prev[b]-prev[a]
                delta=np.log2((xx+8.)/(old_expected+8.))
                shift=np.clip(np.log2(old_expected/ee)+delta,-2.,2.)
                i,j=base+a,base+b
                coeff[i:j]=shift
                edges.append((i,j))
    new*=np.exp2(coeff)
    return new/new.sum(),edges


def endpoint_features(x,a,Q,lo,hi):
    depth=x.sum(axis=1)
    expected=a*Q
    z=expected.sum(axis=1)
    expected*= (depth/np.maximum(z,1e-300))[:,None]
    cs=np.column_stack((np.zeros(len(x)),np.cumsum(x,axis=1)))
    es=np.column_stack((np.zeros(len(x)),np.cumsum(expected,axis=1)))
    e=np.maximum(0.,es[:,hi]-es[:,lo])
    v=np.maximum(0.,cs[:,hi]-cs[:,lo])
    return np.clip(np.log2((v+4.)/(e+4.)),-2.,2.)*np.sqrt(e/(e+8.))


def endpoint_starts(genes,y,rows,q,Q,scratch,rs):
    cap=min(len(rows),192,max(12,262144//genes.b))
    pick=np.linspace(0,len(rows)-1,cap,dtype=np.int64)
    sub=rows[pick]
    lo,hi=np.asarray(windows(rs,2)+windows(rs,8),np.int64).T
    a=scratch[sub].astype(np.float64)
    np.divide(a,Q,out=a,where=Q>0)
    feat=endpoint_features(y[sub],np.clip(a,0.,1.),Q,lo,hi)
    del a
    # Ward on a tiled genomic feature sketch, and on signed high-variance
    # projections of distinct windows (negative and positive values retained).
    whole=np.linspace(0,len(lo)-1,min(len(lo),384),dtype=np.int64)
    var=np.var(feat,axis=0)
    lead=int(np.argmax(var))
    other=np.flatnonzero((hi<=lo[lead])|(lo>=hi[lead]))
    choices=[whole]
    if len(other):
        centered=feat-feat.mean(axis=0)
        corr=(centered[:,lead]@centered[:,other])/np.maximum(cap*np.sqrt(var[lead]*var[other]),1e-12)
        v=var[other]*np.maximum(0.,1.-corr**2)
        choices.append(np.array([lead,other[np.argmax(v)]]))
    starts=[]
    for cols in choices:
        z=feat[:,cols]
        if np.max(np.var(z,axis=0))<1e-8:
            continue
        g=cut_tree(linkage(z,method='ward'),n_clusters=[3])[:,0]
        if np.min(np.bincount(g,minlength=3))<3:
            continue
        center=np.stack([z[g==k].mean(axis=0) for k in range(3)])
        group=np.empty(len(rows),np.int8)
        for sl,x,a in endpoint_chunks(genes,y,rows,q,Q,scratch):
            zz=endpoint_features(x,a,Q,lo[cols],hi[cols])
            group[sl]=np.argmin(((zz[:,None,:]-center)**2).sum(axis=2),axis=1)
        if np.min(np.bincount(group,minlength=3))>=4:
            starts.append(group)
    return starts


def endpoint_fit(genes,y,rows,q,Q,scratch,rs,mass,spans):
    pooled=endpoint_pool(genes,y,rows,q,Q,scratch,mass)
    # Bound optimization; keep the previous iterate on a decline or tie.
    for _ in range(4):
        O,E,support,obj=pooled
        upd=[endpoint_segments(o,e,p,Q,support,rs) for o,e,p in zip(O,E,mass)]
        estimate=np.stack([v for v,_ in upd])
        nxt=endpoint_pool(genes,y,rows,q,Q,scratch,estimate)
        if nxt[3]-obj<=max(1e-5,1e-10*abs(obj)):
            break
        mass,spans,pooled=estimate,[segs for _,segs in upd],nxt
    return mass,spans


def endpoint_events(mass,spans,Q):
    lr=np.log2(np.maximum(mass,1e-300))-np.log2(np.maximum(mass[0],1e-300))
    # Reject parallel and antiparallel daughter departures on the observable
    # fitted domain; probability-mass normalization is not a CNA breakpoint.
    use=np.zeros(len(Q),bool)
    for segs in spans:
        for a,b in segs:
            use[a:b]=True
    use&=Q>0
    if not use.any():
        return ()
    # Affine dilution lines live in probability-mass space, not log space.
    delta=mass[1:]-mass[0]
    vec=delta[:,use]/np.sqrt(Q[use])
    norms=np.linalg.norm(vec,axis=1)
    if min(norms)<.10 or abs(vec[0]@vec[1])>=.94*norms.prod():
        return ()
    found=[]
    for k in (1,2):
        ranked=[]
        # Compare effects on the common segment refinement. No physical
        # nonoverlap condition is imposed on the host bin bounds.
        edges=np.unique(np.asarray(spans[3-k],dtype=np.int64).ravel())
        n=0
        for lo,hi in spans[k]:
            while n<len(spans[0]) and spans[0][n][1]<=lo:
                n+=1
            j=n
            while j<len(spans[0]) and spans[0][j][0]<hi:
                a=max(lo,spans[0][j][0]); b=min(hi,spans[0][j][1])
                if b-a>=2:
                    inner=edges[(edges>a)&(edges<b)]
                    cuts=np.r_[a,inner,b]
                    for i,jj in zip(cuts[:-1],cuts[1:]):
                        effect=lr[k,i]
                        sign=1 if effect>0 else -1
                        if jj-i>=2 and abs(effect)>=.20 and sign*(effect-lr[3-k,i])>=.12:
                            ranked.append((abs(effect)*math.sqrt(Q[i:jj].sum()),int(i),int(jj),sign))
                j+=1
        ranked.sort(key=lambda e:(-e[0],e[1],e[2],e[3]))
        found.append(tuple(EndpointEvent(a,b,sign,0) for _,a,b,sign in ranked[:4]))
    return tuple(found) if all(found) else ()


def endpoint_train_support(genes,y,rows,q,Q,scratch,mass,events):
    if not events:
        return ()
    state=endpoint_states(mass)
    n=[np.zeros(len(ev),np.int64) for ev in events]
    for sl,x,a in endpoint_chunks(genes,y,rows,q,Q,scratch):
        w,z,d,_=endpoint_posterior(x,a,state)
        for k,ev in enumerate(events):
            strong=w[:,3+4*k:5+4*k].sum(axis=1)>=.65
            for j,event in enumerate(ev):
                span=slice(event.lo,event.hi)
                e=d*(a[:,span]@mass[0,span])/z[:,0]
                n[k][j]+=np.count_nonzero(strong&(e>=1.))
    locked=tuple(tuple(EndpointEvent(ev.lo,ev.hi,ev.sign,int(c))
                       for ev,c in zip(group,counts) if c>=3)
                 for group,counts in zip(events,n))
    return locked if all(locked) else ()


def endpoint_tv(a,b):
    return .5*np.abs(a-b).sum()


def endpoint_score(genes,y,score_rows,q,Q,scratch,models,rank,block):
    states=[endpoint_states(m.mass) for m in models]
    totals=np.zeros(len(states))
    observed=[np.zeros((len(e),3)) for m in models for e in m.events]
    near=[[] for _ in models]
    scored=0
    for sl in batches(len(score_rows),genes.b):
        rr,x,t=endpoint_halves(genes,y,score_rows[sl],rank)
        if not len(rr):
            continue
        a=genes.exposure(q,rr).astype(np.float64)
        np.divide(a,Q,out=a,where=Q>0)
        np.clip(a,0.,1.,out=a)
        # All contenders have positive mass on Q>0, hence the same domain.
        domain=(a@Q)>0
        rr,x,t,a=rr[domain],x[domain],t[domain],a[domain]
        if not len(rr):
            continue
        scored+=len(rr)
        d=t.sum(axis=1)
        # Cancel the common a on assayed bins in the LL contrast against Q.
        # The sum still includes the full scoring molecule total.
        base=Q/ (a@Q)[:,None]
        offset=0
        for j,(model,state) in enumerate(zip(models,states)):
            w,z,_,_=endpoint_posterior(x,a,state)
            pred=(w/z)@state[1]
            ratio=np.divide(pred,base,out=np.ones_like(pred),where=base>0)
            totals[j]+=np.einsum('ij,ij->',t,np.log(np.maximum(ratio,1e-300)))
            if not model.events:
                continue
            near[j].append(rr[w[:,0]>=.80])
            N=model.mass[0]
            dz=d/(a@N)
            for k,events in enumerate(model.events):
                strong=w[:,(3+4*k):(5+4*k)].sum(axis=1)>=.65
                for idx,event in enumerate(events):
                    span=slice(event.lo,event.hi)
                    expected=dz*(a[:,span]@N[span])
                    g=strong&(expected>=1.)
                    observed[offset+k][idx]+=(t[g,span].sum(),expected[g].sum(),int(g.sum()))
            offset+=len(model.events)
    empty=np.empty(0,np.int64)
    if scored<12 or not np.isfinite(totals).all():
        return EndpointFold(False,None,empty,())
    # The winner must beat both nulls and every distinct endpoint; a
    # different start converging to the same endpoint is not another axis.
    j=int(np.argmax(totals))
    model=models[j]
    if not model.events:
        return EndpointFold(True,None,empty,())
    rival=[i for i,m in enumerate(models) if i!=j and
           (len(m.mass)<3 or endpoint_tv(model.mass[0],m.mass[0])>.025)]
    if totals[j]-max(totals[rival])<=math.log(max(2,scored)):
        return EndpointFold(True,None,empty,())
    selected=np.concatenate(near[j])
    if len(selected)<4 or len(np.unique(block[selected]))<2:
        return EndpointFold(True,None,empty,())
    start=sum(len(m.events) for m in models[:j])
    replicated=[]
    for k,events in enumerate(model.events):
        keep=[]
        for event,(o,e,n) in zip(events,observed[start+k]):
            effect=np.log2((o+4.)/(e+4.))
            if n>=3 and e>=12. and event.sign*effect>=.12 and event.sign*(o-e)>=1.64*np.sqrt(e):
                keep.append(EndpointEvent(event.lo,event.hi,event.sign,int(n)))
        replicated.append(tuple(keep))
    if not all(replicated):
        return EndpointFold(True,None,empty,())
    return EndpointFold(True,model,selected,tuple(replicated))


def endpoint_fold(genes,y,depth,assays,rows,test,rs,rank,block,scratch):
    uniform=np.full(genes.g,1/genes.g)
    q=genes.rate(rows,depth[rows]*genes.g/assays[rows],uniform,1)
    Q=np.bincount(genes.bin,weights=q,minlength=genes.b)
    endpoint_exposure(genes,rows,q,scratch)
    groups=endpoint_starts(genes,y,rows,q,Q,scratch,rs)
    pooled,spans=endpoint_fit(genes,y,rows,q,Q,scratch,rs,Q[None,:],[[]])
    models=[EndpointModel(Q[None,:],()),EndpointModel(pooled,())]
    for trial,group in enumerate(groups):
        seed=np.broadcast_to(Q,(3,len(Q)))
        O,E,support,_=endpoint_pool(genes,y,rows,q,Q,scratch,seed,group)
        init=[endpoint_segments(o,e,Q,Q,support,rs) for o,e in zip(O,E)]
        if trial==0:
            # Include a one-tumor dilution alternative, initialized using the
            # most distinct training seed. It can win but cannot orient two rays.
            far=max(range(3),key=lambda k:endpoint_tv(Q,init[k][0]))
            one,_=endpoint_fit(genes,y,rows,q,Q,scratch,rs,
                               np.stack((Q,init[far][0])),[[],init[far][1]])
            models.append(EndpointModel(one,()))
        # Keep each vertex as a competing background orientation of the
        # same partition, even if its final event geometry cannot qualify.
        for a in range(3):
            order=[a]+[k for k in range(3) if k!=a]
            mass,spans=endpoint_fit(genes,y,rows,q,Q,scratch,rs,
                                    np.stack([init[k][0] for k in order]),[init[k][1] for k in order])
            events=endpoint_events(mass,spans,Q)
            locked=endpoint_train_support(genes,y,rows,q,Q,scratch,mass,events)
            models.append(EndpointModel(mass,locked))
    # Freeze every fit before touching held-out molecules or assay exposures.
    return endpoint_score(genes,y,test,q,Q,scratch,models,rank,block)


def endpoint_reciprocal(first,second):
    if first.model is None or second.model is None:
        return False
    if endpoint_tv(first.model.mass[0],second.model.mass[0])>.08:
        return False
    def agrees(left,right):
        return any(x.sign==z.sign and
                   min(x.hi,z.hi)-max(x.lo,z.lo)>=max(2,.5*max(x.hi-x.lo,z.hi-z.lo))
                   for x in left for z in right)
    return any(all(agrees(first.replicated[j],second.replicated[k]) for j,k in enumerate(order))
               for order in ((0,1),(1,0)))


def endpoint_reference(genes,y,depth,assays,roles,rs,blocks,scratch):
    side,block=blocks
    rows=[roles.all_d[side==k] for k in (0,1)]
    eligible=min(map(len,rows))>=12 and any(hi-lo>=2 for lo,hi in rs)
    if not eligible:
        return np.empty(0,np.int64),None,False,0,0,0
    # Only locked profiles, interval summaries and row indices survive a fold.
    first=endpoint_fold(genes,y,depth,assays,rows[0],rows[1],rs,roles.rank,block,scratch)
    second=endpoint_fold(genes,y,depth,assays,rows[1],rows[0],rs,roles.rank,block,scratch)
    scoreable=int(first.scoreable)+int(second.scoreable)
    replicated=int(first.model is not None)+int(second.model is not None)
    if not endpoint_reciprocal(first,second):
        return np.empty(0,np.int64),None,True,2,scoreable,replicated
    selected=np.sort(np.concatenate((first.rows,second.rows)))
    return selected,(first.model.mass[0]+second.model.mass[0])*.5,True,2,scoreable,replicated


def endpoint_diagnostic(eligible=False,attempted=0,scored=0,replicated=0,adopted=False,distance=0.):
    # The incumbent occupies intervention IDs 0..31; use the one unkeyed
    # intervention record rather than changing the incumbent identities.
    gate_counts=(replicated,scored,attempted)
    print('[bioalgo-diagnostic] '+json.dumps(dict(stage='intervention',eligible=int(eligible),
          selected=int(adopted),changed=int(adopted),statistic_min=min(gate_counts),
          statistic_median=sorted(gate_counts)[1],statistic_max=max(gate_counts),
          mean_absolute_change=float(2*distance)),allow_nan=False))


@dataclass
class Data:
    ids: np.ndarray
    y: np.ndarray
    f: np.ndarray
    refs: np.ndarray
    test: np.ndarray=None

def thin(genes,y,rows,rank,role):
    a=np.empty((len(rows),genes.b),np.float64)
    t=np.empty_like(a)
    for j,i in enumerate(rows):
        rng=np.random.default_rng(np.random.SeedSequence([4061,role,int(rank[i])]))
        if np.all(y[i]<2**53):
            raw=y[i].astype(np.int64)
            draw=rng.binomial(raw,.5)
            a[j],t[j]=draw,raw-draw
        else:
            for b,count in enumerate(y[i]):
                raw=int(count) if count<2**53 else genes.exact_bin(i,b)
                left,draw=raw,0
                while left:
                    chunk=min(left,2**60)
                    draw+=int(rng.binomial(chunk,.5))
                    left-=chunk
                a[j,b],t[j,b]=draw,raw-draw
    ok=(a.sum(axis=1)>0)&(t.sum(axis=1)>0)
    return rows[ok],a[ok],t[ok]

import heapq

@dataclass
class Template:
    r: np.ndarray
    c: np.ndarray
    u: np.ndarray
    pieces: tuple
    cuts: int

@dataclass
class Fit:
    templates: tuple
    h: np.ndarray
    hard: np.ndarray
    objective: float

@dataclass
class Seed:
    h: np.ndarray
    ratios: tuple
    pair: tuple
    reverse: bool
    recipe: tuple
    parent: int

@dataclass(frozen=True)
class Event:
    lo: int
    hi: int
    sign: int
    strength: float

@dataclass
class Move:
    old: Fit
    new: Fit
    pair: tuple
    reverse: bool
    events: tuple
    recipe: tuple


def pieces(mask,rs):
    for a,b in rs:
        edge=np.flatnonzero(np.diff(np.r_[False,mask[a:b],False]))+a
        yield from zip(edge[::2],edge[1::2])


def classes(h):
    return np.column_stack((h[:,0],h[:,1:].reshape(len(h),(h.shape[1]-1)//4,4).sum(axis=2)))


def dilution(ts,b):
    f=np.ones((1+4*len(ts),b),np.float64)
    for k,t in enumerate(ts):
        f[1+4*k:5+4*k]=1+U_GRID[:,None]*(t.r-1)
    return f


def common_edges(ts,b):
    starts=np.zeros(b,bool)
    starts[0]=True
    for t in ts:
        starts[1:] |= t.r[1:]!=t.r[:-1]
    return np.flatnonzero(starts)


def infer(y,f,refs,multipliers,edge):
    ff=np.add.reduceat(f,edge,axis=1,dtype=np.float64)
    yy=np.add.reduceat(y,edge,axis=1,dtype=np.float64)
    depth=yy.sum(axis=1)
    beta=np.minimum(1.,300/depth)
    levels=multipliers[:,edge]
    z=ff@levels.T
    score=(yy@np.log(levels).T-depth[:,None]*np.log(z))*beta[:,None]
    if score.shape[1]>1:
        score[:,0]+=math.log(.5)
        score[:,1:]-=math.log(2*(score.shape[1]-1))
        score[refs,1:]=-np.inf
    norm=logsumexp(score,axis=1)
    return np.exp(score-norm[:,None]),z,depth,beta,norm


def evaluate(data,ts,penalty):
    b=data.y.shape[1]
    ff=dilution(ts,b)
    edge=common_edges(ts,b)
    h=np.empty((len(data.ids),len(ff)))
    score=-penalty*sum(t.cuts for t in ts)
    for sl in batches(len(h),b):
        h[sl],_,_,_,norm=infer(data.y[sl],data.f[sl],data.refs[sl],ff,edge)
        score+=norm.sum()
    return Fit(ts,h,np.argmax(classes(h),axis=1),float(score))


def seg_value(c,u):
    r=np.clip((c+8)/(u+8),.25,4.)
    return r,(c+8)*np.log(r)-(u+8)*(r-1)


def segment(c,u,q,rs,penalty):
    heap=[]
    active=set()
    def enqueue(lo,hi,pc,pu,base):
        active.add((lo,hi))
        if hi-lo<4:
            return
        i=np.arange(lo+2,hi-1)
        x,y=pc[i-base],pu[i-base]
        a,b=pc[lo-base],pu[lo-base]
        d,e=pc[hi-base],pu[hi-base]
        g=seg_value(x-a,y-b)[1]+seg_value(d-x,e-y)[1]-seg_value(d-a,e-b)[1]
        j=int(np.argmax(g))
        if g[j]>penalty:
            heapq.heappush(heap,(-g[j],int(i[j]),lo,hi,base,pc,pu))
    for lo,hi in pieces(u>0,rs):
        enqueue(lo,hi,np.r_[0.,np.cumsum(c[lo:hi])],np.r_[0.,np.cumsum(u[lo:hi])],lo)
    n=0
    while heap and n<12:
        _,i,lo,hi,base,pc,pu=heapq.heappop(heap)
        active.remove((lo,hi))
        enqueue(lo,i,pc,pu,base)
        enqueue(i,hi,pc,pu,base)
        n+=1
    r=np.ones(len(q))
    bounds=tuple(sorted(active))
    for a,b in bounds:
        r[a:b]=seg_value(c[a:b].sum(),u[a:b].sum())[0]
    return Template(r/(q@r),c,u,bounds,n)


def pool(data,h,ratios,q,rs,penalty):
    k=len(ratios)
    cs=np.zeros((k,len(q)))
    us=np.zeros_like(cs)
    for j,r in enumerate(ratios):
        rr=1+U_GRID[:,None]*(r-1)
        for sl in batches(len(h),len(q)):
            y,f=data.y[sl],data.f[sl]
            d=y.sum(axis=1)
            hs=h[sl,1+4*j:5+4*j]*np.minimum(1.,300/d)[:,None]*U_GRID
            z=f@rr.T
            cs[j]+=((hs.T@y)*r/rr).sum(axis=0)
            us[j]+=((hs*d[:,None]/z).T@f).sum(axis=0)
    return tuple(segment(c,u,q,rs,penalty) for c,u in zip(cs,us))


def refit(data,seed,q,rs,penalty,updates=4):
    if not seed.ratios:
        return evaluate(data,(),penalty),0
    h,r=seed.h,seed.ratios
    best=None
    visited=set()
    changed=0
    for _ in range(1+updates):
        ts=pool(data,h,r,q,rs,penalty)
        cur=evaluate(data,ts,penalty)
        if np.any(classes(cur.h)[~data.refs,1:].sum(axis=0)<3):
            break
        if best is not None and cur.objective<=best.objective:
            break
        if best is None:
            first_hard=cur.hard
        changed=int(np.count_nonzero(first_hard!=cur.hard))
        best=cur
        sig=cur.hard.tobytes()
        if sig in visited:
            break
        visited.add(sig)
        h,r=cur.h,tuple(t.r for t in ts)
    return best,changed


def proposal_features(data,ws):
    d=data.y.sum(1)
    fs=data.f.sum(1,dtype=np.float64)
    return np.column_stack([z_window(data.y[:,a:b],data.f[:,a:b],d,fs) for a,b in ws])


def reset_rows(h,rows):
    h[rows]=0
    h[rows,0]=.25


def one_seed(old,rows,b,tag):
    h=np.zeros((len(old.h),5))
    h[:,0]=1
    reset_rows(h,rows)
    h[rows,3]=.75
    return Seed(h,(np.ones(b),),(1,0),False,('one',tag),0)


def split_seed(old,k,groups,recipe,b):
    a,other,missing=groups
    n=len(old.templates)
    nnew=n+1 if n else 2
    h=np.zeros((len(old.h),1+4*nnew))
    h[:,:old.h.shape[1]]=old.h
    base=k if n else 1
    daughter=nnew
    affected=np.r_[a,other,missing]
    if n:
        sl=slice(1+4*(k-1),1+4*k)
        h[:,sl]*=.5
        h[:,1+4*(daughter-1):1+4*daughter]=h[:,sl]
    reset_rows(h,affected)
    x=3+4*(base-1)
    y=3+4*(daughter-1)
    h[a,x]=.75
    h[other,y]=.75
    h[missing,x]=h[missing,y]=.375
    r=[t.r for t in old.templates]+[np.ones(b)]*(nnew-n)
    r[base-1]=np.ones(b)
    return Seed(h,tuple(r),(base,daughter),False,recipe,k)


def split_groups(parent,z,tail):
    ok=parent[np.isfinite(z[parent])]
    missing=parent[~np.isfinite(z[parent])]
    order=ok[np.argsort(z[ok],kind='stable')]
    n=len(order)//(2 if tail==0 else 4)
    if min(n,len(order)-n)<3:
        return None
    if tail==2:
        return order[-n:],order[:-n],missing
    return order[:n],order[n:],missing


def ranked_one_eligible(old,n_nonreference):
    return not old.templates and n_nonreference//2>=3


def ranked_one_seed(old,rows,b,z):
    if not ranked_one_eligible(old,len(rows)):
        return None
    ok=np.isfinite(z)
    zz=np.square(z,out=np.zeros_like(z),where=ok)
    rms=np.sqrt(zz.sum(axis=1)/np.maximum(1,ok.sum(axis=1)))
    rms[~ok.any(axis=1)]=-np.inf
    order=rows[np.argsort(-rms[rows],kind='stable')]
    return one_seed(old,order[:len(order)//2],b,1)


def propose(data,old,q,ws,z):
    k=len(old.templates)
    b=len(q)
    una=np.flatnonzero(~data.refs)
    if not k:
        if len(una)>=3:
            yield one_seed(old,una,b,0)
        ranked=ranked_one_seed(old,una,b,z)
        if ranked is not None:
            yield ranked
    if k<6:
        primary,rest=[],[]
        for a in (range(1,k+1) if k else (0,)):
            par=una[old.hard[una]==a] if k else una
            counts=np.isfinite(z[par]).sum(axis=0)
            js=np.flatnonzero(counts>=6)
            if not len(js):
                continue
            var=np.nanvar(z[np.ix_(par,js)],axis=0,ddof=1)
            top=sorted(zip(var,js),key=lambda x:(-x[0],ws[x[1]],x[1]))[:2]
            options=[]
            for variance,j in top:
                for tail in range(3):
                    gr=split_groups(par,z[:,j],tail)
                    if gr is not None:
                        options.append(((-variance,tail,ws[j],tuple(gr[0]),a,j),a,j,tail,gr))
            options.sort(key=lambda x:x[0])
            if options:
                primary.append(options[0])
                rest.extend(options[1:])
        ranked=sorted(primary,key=lambda x:x[0])+sorted(rest,key=lambda x:x[0])
        for _,a,j,tail,gr in ranked[:6]:
            yield split_seed(old,a,gr,('split',ws[j],tail),b)
    if k==1:
        yield Seed(np.ones((len(data.ids),1)),(),(1,0),True,('remove',),1)
    if k>1:
        dist=[]
        for a in range(k):
            for b_ in range(a+1,k):
                x,y=old.templates[a],old.templates[b_]
                support=(x.u>0)&(y.u>0)
                mass=q[support].sum()
                if mass>0:
                    dist.append((float(q[support]@np.log2(x.r[support]/y.r[support])**2/mass),a,b_))
        if dist:
            _,a,b_=min(dist)
            h=old.h.copy()
            h[:,1+4*a:5+4*a]+=h[:,1+4*b_:5+4*b_]
            h=np.delete(h,np.s_[1+4*b_:5+4*b_],axis=1)
            r=[t.r for t in old.templates]
            g=np.sqrt(r[a]*r[b_])
            r[a]=g/(q@g)
            del r[b_]
            yield Seed(h,tuple(r),(a+1,b_+1),True,('merge',),a+1)

def select_events(fit,pair,q,rs,ws):
    a,b=pair
    ta=fit.templates[a-1]
    tb=fit.templates[b-1] if b else None
    support=ta.u>0
    contrast=np.log2(ta.r)
    ca,cb=ta.c,ta.u
    if tb is not None:
        support=support&(tb.u>0)
        contrast-=np.log2(tb.r)
        cb=tb.c
    cuts=set(x for ab in ta.pieces for x in ab)
    if tb is not None:
        cuts.update(x for ab in tb.pieces for x in ab)
    cuts.update(x for ab in ws for x in ab)
    cuts=np.array(sorted(cuts),np.int64)
    candidates=set()
    for a,b in pieces(support,rs):
        mid=cuts[np.searchsorted(cuts,a,'right'):np.searchsorted(cuts,b,'left')]
        edge=np.r_[a,mid,b]
        candidates.update(zip(edge[:-1],edge[1:]))
    for a,b in ws:
        candidates.update(pieces(support,[(a,b)]))
    ranked=[]
    for a,b in candidates:
        delta=float(q[a:b]@contrast[a:b]/q[a:b].sum())
        if abs(delta)>=.18:
            s=math.sqrt(.01+(1/(ca[a:b].sum()+8)+1/(cb[a:b].sum()+8))/LN2**2)
            ranked.append(Event(a,b,1 if delta>0 else -1,abs(delta)/s))
    keep=[]
    for event in sorted(ranked,key=lambda e:(-e.strength,e.lo,e.hi)):
        if all(event.hi<=e.lo or event.lo>=e.hi for e in keep):
            keep.append(event)
            if len(keep)==3:
                break
    return tuple(keep)


def score_move(data,old,new,pair,reverse,events):
    # The common F factor cancels in the global mixture ratio.
    if not len(data.ids) or not events:
        return None,[]
    b=data.y.shape[1]
    mul=[dilution(f.templates,b) for f in (old,new)]
    edges=[common_edges(f.templates,b) for f in (old,new)]
    table=np.zeros((len(events),8))
    global_num=0.
    a,daughter=pair
    orientation=0 if reverse else 1
    for sl in batches(len(data.ids),b):
        ys,f,t=data.y[sl],data.f[sl],data.test[sl]
        factors=[]
        norm_h=[]
        for m,edge in zip(mul,edges):
            h,z,_,_,_=infer(ys,f,data.refs[sl],m,edge)
            factors.append((h/z)@m)
            norm_h.append(h)
        global_num+=np.sum(t*np.log(factors[1]/factors[0]))
        wa=classes(norm_h[orientation])
        total=t.sum(axis=1)
        fs=f.sum(axis=1,dtype=np.float64)
        for j,event in enumerate(events):
            lo,hi=event.lo,event.hi
            fx=f[:,lo:hi].sum(axis=1,dtype=np.float64)
            fo=f[:,:lo].sum(axis=1,dtype=np.float64)+f[:,hi:].sum(axis=1,dtype=np.float64)
            ok=(fx>0)&(fo>0)
            if not np.any(ok):
                continue
            tj=t[ok,lo:hi].sum(axis=1)
            ot=t[ok,:lo].sum(axis=1)+t[ok,hi:].sum(axis=1)
            dl=total[ok]
            ef=dl*fx[ok]/fs[ok]
            da=wa[ok,a]
            db=wa[ok,daughter] if daughter else np.zeros_like(da)
            w=da+db
            lr=[]
            for factor in factors:
                px=(f[ok,lo:hi]*factor[ok,lo:hi]).sum(axis=1)
                po=(f[ok,:lo]*factor[ok,:lo]).sum(axis=1)+(f[ok,hi:]*factor[ok,hi:]).sum(axis=1)
                norm=px+po
                lr.append((np.log(px/norm),np.log(po/norm)))
            l=tj*(lr[1][0]-lr[0][0])+ot*(lr[1][1]-lr[0][1])
            if reverse:
                l=-l
            table[j]+=[w@l,w@dl,da.sum(),db.sum(),da@tj,da@ef,db@tj,db@ef]
    global_gain=float(global_num/data.test.sum())
    rows=[]
    for e,t in zip(events,table):
        num,den,ma,mb,ya,ea,yb,eb=t
        if den<=0 or ma<3 or (daughter and mb<3):
            rows.append((e,None,False))
            continue
        delta=math.log2((ya+4)/(ea+4))-math.log2((yb+4)/(eb+4))
        rows.append((e,float(num/den),bool(e.sign*delta>=.10)))
    return global_gain,rows


def qualification(data,old,new,pair,reverse,events):
    gg,rows=score_move(data,old,new,pair,reverse,events)
    scoreable=[(e,l,s) for e,l,s in rows if l is not None]
    recurrent=sum(s for _,_,s in scoreable)
    local=[(l,e) for e,l,s in scoreable if s and l>.001]
    qc=(len(scoreable),recurrent)
    if gg is None or gg<-.0005:
        return None,qc
    if reverse and scoreable and not local:
        return ((1,gg,0.,-len(new.templates)),events),qc
    if not reverse and local:
        gain,e=max(local,key=lambda x:(x[0],-x[1].lo,-x[1].hi))
        return ((0,gain,gg,-len(new.templates)),(e,)),qc
    return None,qc


def partition(fit):
    renumber={0:0}
    return tuple(renumber.setdefault(int(k),len(renumber)) for k in fit.hard)


def search(d,v,c,q,rs,ws,updates=4,*,max_moves=3):
    penalty=6*math.log(2+len(q))
    null=evaluate(d,(),penalty)
    if not len(d.ids) or not len(v.ids) or not ws:
        return null,[],np.zeros(13,np.int64)
    z=proposal_features(d,ws)
    old=null
    seen={partition(null)}
    moves=[]
    counts=np.zeros(13,np.int64)
    for _ in range(max_moves):
        best=None
        best_key=None
        for seed in propose(d,old,q,ws,z):
            counts[0]+=1
            fit,changed=refit(d,seed,q,rs,penalty,updates)
            if fit is None:
                continue
            counts[1]+=1
            counts[2]+=bool(changed)
            counts[11]+=changed
            sig=partition(fit)
            if sig in seen and fit.templates:
                continue
            events=select_events(old if seed.reverse else fit,seed.pair,q,rs,ws)
            counts[3]+=len(events)
            result,qc=qualification(v,old,fit,seed.pair,seed.reverse,events)
            counts[4:6]+=qc
            if result is None:
                continue
            counts[6]+=1
            key,ev=result
            # Equal model scores: host interval position, then deterministic seed order.
            if ev:
                key=key+(-ev[0].lo,-ev[0].hi)
            if best is None or key>best_key:
                best_key=key
                best=Move(old,fit,seed.pair,seed.reverse,ev,(seed.recipe,seed.parent))
        if best is None:
            break
        moves.append(best)
        old=best.new
        seen.add(partition(old))
        if not old.templates:
            break  # Terminal return to the original null, not a search restart.
    counts[7]=len(moves)
    confirmed=[]
    old=null
    for move in moves:
        counts[8]+=1
        counts[12]+=len(move.events)
        result,qc=qualification(c,move.old,move.new,move.pair,move.reverse,move.events)
        counts[9]+=qc[0]
        if result is None:
            break
        confirmed.append(move)
        old=move.new
    counts[10]=len(confirmed)
    return old,confirmed,counts

def assign(data,ts):
    out=np.full(len(data.ids),-1,np.int32)
    if not ts:
        return out
    b=data.y.shape[1]
    mul=dilution(ts,b)
    edge=common_edges(ts,b)
    for sl in batches(len(out),b):
        h,_,_,_,_=infer(data.y[sl],data.f[sl],data.refs[sl],mul,edge)
        w=classes(h)
        win=w.argmax(axis=1)
        rows=np.flatnonzero((win>0)&(w[np.arange(len(w)),win]>=.75)&~data.refs[sl])
        if len(rows):
            hu=h[:,1:].reshape(len(h),len(ts),4)[rows,win[rows]-1]
            purity=(hu@U_GRID)/w[rows,win[rows]]
            keep=purity>=.55
            out[sl.start+rows[keep]]=win[rows[keep]]-1
    return out


def full_assign(ids,y,f,refs,ts):
    out=np.full(len(refs),-1,np.int32)
    if ts:
        for sl in batches(len(ids),y.shape[1]):
            ii=ids[sl]
            out[ii]=assign(Data(ii,y[ii],f[ii],refs[ii]),ts)
    return out


def freeze(ids,y,f,refs,fit,key_order):
    ts=fit.templates
    original=np.arange(len(ts))
    before=full_assign(ids,y,f,refs,ts)
    last=before
    while ts:
        kept=np.unique(last[last>=0])
        if len(kept)==len(ts):
            break
        ts=tuple(ts[k] for k in kept)
        original=original[kept]
        last=full_assign(ids,y,f,refs,ts)
    restored=last.copy()
    ok=last>=0
    restored[ok]=original[last[ok]]
    selected=len(fit.templates)-len(ts)
    changed=np.count_nonzero(before!=restored)
    canonical={}
    for i in key_order:
        k=int(last[i])
        if k>=0:
            last[i]=canonical.setdefault(k,len(canonical))
    return tuple(ts[k] for k in canonical),last,selected,changed


def rna_cna(ids,y,f,refs,ts,rs,two=True):
    b=y.shape[1]
    call=f>0
    if len(ids)!=len(y):
        positive=np.zeros(len(y),bool)
        positive[ids]=True
        call[~positive]=False
    l=np.full(y.shape,np.nan,np.float32)
    mul,edge=mix_basis(ts,b,rs)
    boundary=np.zeros(b,bool)
    boundary[edge]=True
    for sl in batches(len(ids),b):
        ii=ids[sl]
        yy,ff=y[ii],f[ii].astype(np.float64)
        mask=call[ii]
        d=yy.sum(1)
        fs=ff.sum(1)
        g=1.
        if ts:
            a,z,_,_,_,_=mix_infer(yy,ff,refs[ii],mul,edge,two)
            g=((a/z)@mul)*fs[:,None]
            g[a[:,0]==1.]=1.
        e=ff*np.divide(d,fs,out=np.zeros_like(d),where=fs>0)[:,None]
        wy,we=yy.copy(),e.copy()
        adj=mask[:,:-1]&mask[:,1:]&~boundary[None,1:]
        for offset,ok in ((1,adj),(2,adj[:,:-1]&adj[:,1:])):
            if offset>=b:
                continue
            wy[:,offset:]+=yy[:,:-offset]*ok
            wy[:,:-offset]+=yy[:,offset:]*ok
            we[:,offset:]+=e[:,:-offset]*ok
            we[:,:-offset]+=e[:,offset:]*ok
        ans=np.log2((wy+20*g)/(we+20))
        ans[~mask]=np.nan
        l[ii]=ans
    return l,call


def transition(m,j,rho):
    d=np.abs(np.arange(1,m+1)-j)
    w=np.exp(-d.astype(float))
    w[d==0]=0.
    w*=rho/w.sum()
    w[j-1]=1-rho
    return w


def history(t,cal,rs):
    if np.count_nonzero(cal.used)<4:
        return np.nan
    support=(t.u>0)&(cal.refs80>=2)
    x,sig=[],[]
    used_chr=set()
    starts=np.asarray([a for a,_ in rs])
    level_edges=sorted(set([len(t.r)]+[a for a,_ in rs]+list(np.flatnonzero(t.r[1:]!=t.r[:-1])+1)))
    for a,b in pieces(support,zip(level_edges[:-1],level_edges[1:])):
        u=t.u[a:b].sum()
        if b-a>=2 and u>=20:
            c=t.c[a:b].sum()
            x.append(np.log2(t.r[a]))
            sig.append(math.sqrt(.12**2+(1/(c+8)+1/(u+8))/LN2**2))
            used_chr.add(np.searchsorted(starts,a,side='right')-1)
    if len(x)<3 or len(used_chr)<2:
        return np.nan
    x,sig=np.asarray(x),np.asarray(sig)
    if np.ptp(x)<.18:
        return .5
    offsets=-2+.125*np.arange(41)
    levels=np.log2(np.arange(1,9)/2)
    guard=np.ones(33,bool)
    for sl in batches(len(x),41*8):
        diff=x[sl,None,None]+offsets[None,:33,None]-levels[None,None,:4]
        guard &= np.all(np.min(np.abs(diff),axis=2)<=np.minimum(.10,sig[sl,None]),axis=0)
    if guard.any():
        return .5
    prob=[]
    for rho,pre in ((.15,.06),(.30,.12)):
        h0=transition(8,2,rho)
        h1=transition(4,2,pre)@np.array([transition(8,2*d,rho) for d in range(1,5)])
        lw=np.log(np.stack((h0,h1)))
        for scale in (1.,1.5):
            acc=np.zeros((2,41))
            for sl in batches(len(x),41*8):
                zz=(x[sl,None,None]+offsets[None,:,None]-levels[None,None,:])/(scale*sig[sl,None,None])
                for j in range(2):
                    acc[j]+=logsumexp(-.5*zz**2+lw[j],axis=2).sum(axis=0)
            ll=logsumexp(acc,axis=1)
            prob.append(expit(ll[1]-ll[0]))
    if max(prob)<.35 or min(prob)>.65:
        return float(np.mean(prob))
    return .5

def make_descriptors(rgb,xy,mask):
    desc=np.full((len(mask),14),np.nan,np.float32)
    h,w=rgb.shape[:2]
    od=-np.log((np.arange(256)+1)/256)/np.log(256)
    grids=[np.floor(np.linspace(-r,r,12)+.5).astype(int) for r in (12,32)]
    for i in np.flatnonzero(mask&np.isfinite(xy).all(axis=1)):
        x,y=np.floor(xy[i]+.5)
        if not (0<=x<w and 0<=y<h):
            continue
        x,y=int(x),int(y)
        vals=[]
        for offset in grids:
            xx,yy=x+offset,y+offset
            ix=(xx>=0)&(xx<w)
            iy=(yy>=0)&(yy<h)
            inside=iy[:,None]&ix[None,:]
            dens=od[rgb[np.clip(yy,0,h-1)[:,None],np.clip(xx,0,w-1)[None,:]]]
            mean=dens.mean(axis=2)
            hemi=np.clip((dens[:,:,0]+dens[:,:,1])*.5-dens[:,:,2],0,1)
            tissue=(mean>=.025)&inside
            horiz=tissue[:,:-1]&tissue[:,1:]
            vert=tissue[:-1,:]&tissue[1:,:]
            if tissue.sum()<16 or horiz.sum()<4 or vert.sum()<4:
                break
            vals.extend(dens[tissue].mean(axis=0))
            vals.extend(((hemi[tissue]>=.15).mean(),(mean[tissue]>=.25).mean(),
                         np.abs(np.diff(hemi,axis=1))[horiz].mean(),np.abs(np.diff(hemi,axis=0))[vert].mean()))
        if len(vals)==14:
            desc[i]=vals
    return desc


def image_correct(l,call,desc,xy,spatial,roles,labels,split_intervals):
    out=None
    covered=np.isfinite(desc[:,0])
    anycall=call.any(axis=1)
    spatial=spatial&np.isfinite(xy).all(axis=1)&anycall
    changed_rows=changed_bins=edge_replaced=edge_total=corrected=0
    shift_sum=0.
    spot_fraction=np.zeros(len(l))
    cross=np.zeros((len(split_intervals),2,2),np.int64)
    eligible=[]
    for a,b,event in split_intervals:
        x,y=event.lo,event.hi
        inside=call[:,x:y].any(axis=1)
        outside=call[:,:x].any(axis=1)|call[:,y:].any(axis=1)
        eligible.append(inside&outside&((labels==a)|(labels==b)))
    for group in roles.sections:
        ids=group[spatial[group]]
        if not np.any(covered[ids]):
            continue
        coords=xy[ids].astype(np.float64)
        origin=coords.min(axis=0)
        with np.errstate(over='ignore',under='ignore'):
            span=np.max(coords.max(axis=0)-origin)
            cell=span/math.ceil(math.sqrt(len(ids))) if span>0 else 1.
            if not np.isfinite(cell) or cell<=0:
                coords=coords/np.max(np.abs(coords))
                origin=coords.min(axis=0)
                span=np.max(coords.max(axis=0)-origin)
                cell=span/math.ceil(math.sqrt(len(ids))) if span>0 else 1.
        pos=(coords-origin)/cell
        block=np.floor(pos).astype(np.int64)
        grid={}
        for i,(x,y) in enumerate(block):
            ls=grid.setdefault((x,y),[])
            if len(ls)<13:
                ls.append(i)
        for i,(x,y) in enumerate(block):
            near=[]
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    near.extend(grid.get((x+dx,y+dy),()))
            jj=np.asarray(near,np.int64)
            jj=jj[jj!=i]
            dd=np.hypot(*(pos[jj]-pos[i]).T)
            ok=dd<=2.
            jj,dd=jj[ok],dd[ok]
            by=np.lexsort((jj,dd))[:12]
            js,ds=ids[jj[by]],dd[by]
            if not len(js):
                continue
            src=ids[i]
            penalty=np.zeros(len(js))
            if covered[src]:
                ok=covered[js]
                penalty[ok]=1.25*np.abs(desc[src]-desc[js[ok]]).mean(axis=1)
            chosen=np.lexsort((roles.rank[js],ds,ds+penalty))[:6]
            edge_total+=min(6,len(js))
            edge_replaced+=np.count_nonzero(chosen>=6)
            for k,ok in enumerate(eligible):
                if ok[src]:
                    for side,neigh in enumerate((js[:6],js[chosen])):
                        neigh=neigh[ok[neigh]]
                        cross[k,side,0]+=np.count_nonzero(labels[neigh]!=labels[src])
                        cross[k,side,1]+=len(neigh)
            js,ds=js[chosen],ds[chosen]
            nbin=l.shape[1]
            row_changed=row_corrected=0
            for a in range(0,nbin,512):
                sl=slice(a,min(nbin,a+512))
                good=call[js,sl]&call[src,sl]
                if not good.any():
                    continue
                row_corrected=1
                if out is None:
                    out=l.copy()
                delta=np.where(good,np.clip(l[js,sl]-l[src,sl],-.5,.5),0.)
                w=good/(1+ds[:,None])
                den=w.sum(axis=0)
                use=den>0
                new=l[src,sl][use]+.20*(w*delta).sum(axis=0)[use]/den[use]
                new=new.astype(np.float32)
                shifts=np.abs(new-l[src,sl][use])
                row_changed+=int(np.count_nonzero(shifts>1e-6))
                shift_sum+=shifts.sum(dtype=np.float64)
                out[src,sl][use]=new
            corrected+=row_corrected
            changed_rows+=row_changed>0
            changed_bins+=row_changed
            if row_changed:
                spot_fraction[src]=row_changed/call[src].sum()
    return (l if out is None else out), (int(covered.sum()),int((covered&anycall).sum()),int(anycall.sum()),corrected,changed_rows,changed_bins,edge_replaced,edge_total,shift_sum,spot_fraction,cross)

def holdout(genes,y,roles,idx,role):
    ids,a,t=thin(genes,y,idx,roles.rank,role)
    return (ids,a,t)


def hold_data(thinned,f,used):
    ids,a,t=thinned
    return Data(ids,a,f[ids],used[ids],t)


def make_data(roles,y,f,cal):
    ii=roles.d
    return Data(ii,y[ii],f[ii],cal.used[ii])


def localized_seed(move,old,data,q,ws):
    recipe,parent=move.recipe
    name=recipe[0]
    rows=np.flatnonzero(~data.refs)
    if name=='one':
        if recipe==('one',1):
            if not ranked_one_eligible(old,len(rows)):
                return None
            return ranked_one_seed(old,rows,len(q),proposal_features(data,ws))
        return one_seed(old,rows,len(q),recipe[1]) if len(rows)>=3 else None
    if name=='split':
        lo,hi=recipe[1]
        if parent:
            rows=rows[old.hard[rows]==parent]
        z=z_window(data.y[:,lo:hi],data.f[:,lo:hi],data.y.sum(1),data.f.sum(1,dtype=np.float64))
        gr=split_groups(rows,z,recipe[2])
        return None if gr is None else split_seed(old,parent,gr,recipe,len(q))
    for seed in propose(data,old,q,[],np.empty((len(data.ids),0))):
        if seed.recipe==recipe and seed.pair==move.pair:
            return seed
    return None


def transfer_pairs(moves,d,roles,thinned):
    todo=[]
    for j,move in enumerate(moves):
        if move.reverse:
            continue
        a,b=move.pair
        w=classes(move.new.h)
        capable=[]
        for group in roles.sections:
            rows=np.isin(d.ids,group)&~d.refs
            if w[rows,a].sum()>=3 and (not b or w[rows,b].sum()>=3):
                capable.append(group)
        targets=[g for g in capable if all(np.isin(t[0],g).sum()>=(6 if b else 3) for t in thinned)]
        pick=next(((src,dst) for src in capable for dst in targets if src is not dst),None)
        if pick is not None:
            todo.append((j,*pick))
    return todo


def transfer(genes,todo,moves,roles,thinned,y,depth,assays,supplied,screen,bin_counts,rs,ws):
    viable=passed=0
    available_rows=sampled_rows=0
    ranked_eligible=ranked_formed=ranked_changed=0
    for j,src,dst in todo:
        local=source_discovery(roles,src,genes.b)
        all_local,ii=local
        available_rows+=len(all_local)
        sampled_rows+=len(ii)
        cal=calibrate(genes,y,depth,assays,roles,supplied,screen,bin_counts,source_rows=local)
        q=cal.qb
        penalty=6*math.log(2+len(q))
        data=Data(ii,y[ii],genes.exposure(cal.qg,ii),cal.used[ii])
        fit=evaluate(data,(),penalty)
        n_nonreference=int(np.count_nonzero(~data.refs))
        for mv in moves[:j+1]:
            recipe,_=mv.recipe
            attempt=recipe==('one',1) and ranked_one_eligible(fit,n_nonreference)
            ranked_eligible+=int(attempt)
            seed=localized_seed(mv,fit,data,q,ws)
            if attempt and seed is not None:
                ranked_formed+=1
                ranked_changed+=int(np.any(seed.h[:,1:]>0))
            if seed is None:
                break
            fit_new,_=refit(data,seed,q,rs,penalty)
            if fit_new is None:
                break
            if mv is moves[j]:
                viable+=1
                success=True
                for hh in thinned:
                    i,a,t=hh
                    keep=np.isin(i,dst)
                    i=i[keep]
                    val=Data(i,a[keep],genes.exposure(cal.qg,i),cal.used[i],t[keep])
                    result,_=qualification(val,fit,fit_new,mv.pair,False,mv.events)
                    success &= result is not None
                passed+=success
            fit=fit_new
    diag(25,ranked_formed,ranked_eligible,ranked_changed)
    return viable,passed,sampled_rows,available_rows


def living_splits(moves,confirmed,ts):
    lineage=[]
    tests=[]
    token=0
    for mv in moves:
        a,b=mv.pair
        if mv.reverse:
            if b:
                lineage[a-1]=token
                del lineage[b-1]
                token+=1
            else:
                lineage=[]
        elif b:
            if not lineage:
                lineage=[None]
            lineage[a-1]=token
            lineage.append(token+1)
            tests.append((token,token+1,mv.events[0]))
            token+=2
        else:
            lineage=[token]
            token+=1
    by_id={id(t):k for k,t in enumerate(ts)}
    labels={tag:by_id[id(t)] for tag,t in zip(lineage,confirmed.templates) if id(t) in by_id}
    return [(labels[a],labels[b],e) for a,b,e in tests if a in labels and b in labels]


def save(path,l,call,labels,used,wgd):
    with open(path,'wb') as stream:
        np.savez_compressed(stream,relative_cna=l,callable_mask=call,clone_labels=labels,
                            normal_reference_mask=used,wgd_clone_ids=np.arange(len(wgd),dtype=np.int32),wgd_score=wgd)


@dataclass
class LockedContrast:
    event: tuple
    comparison: tuple
    direction: int
    pair: tuple
    effective: tuple
    cross_chrom: bool
    strength: float


@dataclass
class LockedTrial:
    fit: Fit
    base: Fit
    event: LockedContrast
    validation: tuple


@dataclass
class Bank:
    null: Fit
    one: object
    one_trial: object
    direct: object
    extension: object
    pooled_attempts: int
    split_attempts: int
    split_scoreable: int
    viable_comparators: int
    extension_attempts: int
    extension_scoreable: int
    merged: int
    reassignments: int


FIT_PENALTY=8.
ODDS_MOLECULES=1.
FULL_LOSS=.002
ALL_MIDS=tuple(range(32))


def ward_groups(z,rows,cap=384):
    if len(rows)<6:
        return None
    take=np.linspace(0,len(rows)-1,min(cap,len(rows)),dtype=int)
    picked=rows[take]
    x=z[picked].astype(np.float64,copy=True)
    x[~np.isfinite(x)]=0.
    if not x.shape[1] or not np.any(np.ptp(x,axis=0)>1e-10):
        return None
    group=cut_tree(linkage(x,method='ward'),n_clusters=[2]).ravel()
    if min(np.bincount(group,minlength=2))<3:
        return None
    centers=np.stack([x[group==j].mean(0) for j in range(2)])
    answer=np.zeros(len(rows),np.int8)
    for sl in batches(len(rows),x.shape[1]):
        a=z[rows[sl]]
        ok=np.isfinite(a)
        ds=[np.square(np.where(ok,a-center,0.)).sum(1) for center in centers]
        answer[sl]=np.asarray(ds[1])<ds[0]
        answer[sl][~ok.any(1)]=-1
    answer[take]=group
    return tuple(rows[answer==j] for j in (0,1,-1)) if min(np.count_nonzero(answer==j) for j in (0,1))>=3 else None


def split_starts(data,anchor,z,ws,q):
    rows=np.flatnonzero(~data.refs)
    for parent in range(1,len(anchor.templates)+1) if anchor.templates else (0,):
        pop=rows[anchor.hard[rows]==parent] if parent else rows
        ward=ward_groups(z,pop)
        if ward is not None:
            yield split_seed(anchor,parent,ward,('ward',),len(q))
        if len(pop)<6:
            continue
        n=np.isfinite(z[pop]).sum(0)
        js=np.flatnonzero(n>=6)
        if not len(js):
            continue
        spread=np.nanvar(z[np.ix_(pop,js)],axis=0)
        for jj in sorted(range(len(js)),key=lambda j:(-spread[j],ws[js[j]],int(js[j])))[:2]:
            j=js[jj]
            for tail in (0,1,2):
                gr=split_groups(pop,z[:,j],tail)
                if gr is not None:
                    yield split_seed(anchor,parent,gr,('split',ws[j],tail),len(q))


def lock_contrast(disc,fit,pair,q,rs,ws):
    a,b=pair
    ta=fit.templates[a-1]
    tb=fit.templates[b-1] if b else None
    rb=tb.r if tb is not None else np.ones_like(q)
    ok=(q>0)&(ta.u>0)
    if tb is not None:
        ok&=tb.u>0
    mass=np.r_[0.,np.cumsum(q*ok)]
    ra=np.r_[0.,np.cumsum(q*ta.r*ok)]
    rr=np.r_[0.,np.cumsum(q*rb*ok)]
    cc=np.r_[0.,np.cumsum(ta.c*ok)]
    dd=np.r_[0.,np.cumsum((tb.c if tb is not None else ta.u)*ok)]
    candidates=set()
    for ia,ib in rs:
        cuts=sorted({ia,ib}|{int(i) for t in (ta,tb) if t is not None for ab in t.pieces for i in ab if ia<i<ib})
        candidates.update(pieces(ok,list(zip(cuts[:-1],cuts[1:]))))
    candidates.update(pieces(ok,ws))
    ch=np.empty(len(q),np.int32)
    for chromosome,(lo,hi) in enumerate(rs):
        ch[lo:hi]=chromosome
    rank=[]
    controls=[]
    for lo,hi in sorted(candidates):
        aa,bb=ra[hi]-ra[lo],rr[hi]-rr[lo]
        if min(aa,bb,mass[hi]-mass[lo])<=0:
            continue
        delta=math.log2(aa/bb)
        ca,cb=cc[hi]-cc[lo],dd[hi]-dd[lo]
        if min(ca,cb)<8:
            continue
        if abs(delta)<=.12:
            controls.append((lo,hi,delta,min(ca,cb)))
        if abs(delta)>=.18:
            se=math.sqrt(.01+(1/(ca+8)+1/(cb+8))/LN2**2)
            rank.append((abs(delta)/se,lo,hi,delta))
    h=classes(fit.h)
    for strength,lo,hi,delta in sorted(rank,key=lambda x:(-x[0],x[1],x[2]))[:8]:
        options=[(ch[i]!=ch[lo],abs(d),-n,i,j,d) for i,j,d,n in controls if j<=lo or i>=hi]
        for cross,_,_,i,j,d in sorted(options)[:4]:
            use=~disc.refs & (disc.f[:,lo:hi].sum(1)>0) & (disc.f[:,i:j].sum(1)>0)
            effective=(float(h[use,a].sum()),float(h[use,b].sum()))
            if min(effective)>=3:
                return LockedContrast((lo,hi),(i,j),1 if delta>d else -1,pair,effective,bool(cross),strength)
    return None


def score_locked(data,trial,*,base=None):
    # Return (conditional nats/molecule, full-domain nats/molecule, signed log2 odds).
    if trial is None or trial.event is None:
        return None
    if base is None:
        base=trial.base
    if base is None:
        return None
    event=trial.event
    a,b=event.pair
    lo,hi=event.event
    i,j=event.comparison
    nbin=data.y.shape[1]
    mp=dilution(trial.fit.templates,nbin)
    mb=dilution(base.templates,nbin)
    ep=common_edges(trial.fit.templates,nbin)
    eb=common_edges(base.templates,nbin)
    pooled=np.zeros((4,2),np.float64)
    eff=np.zeros(2,np.float64)
    ll=full=den=full_den=0.
    for sl in batches(len(data.ids),nbin):
        y,f,t=data.y[sl],data.f[sl],data.test[sl]
        keep=(y.sum(1)>0)&(f.sum(1)>0)&(t.sum(1)>0)&~data.refs[sl]
        if not keep.any():
            continue
        y,f,t=y[keep],f[keep],t[keep]
        refs=np.zeros(len(y),bool)
        hp,zp,*_=infer(y,f,refs,mp,ep)
        hb,zb,*_=infer(y,f,refs,mb,eb)
        pp=f*((hp/zp)@mp)
        pb=f*((hb/zb)@mb)
        common=(pp>0)&(pb>0)
        # A row with a test observation outside the common assayed domain is not comparable.
        good=~((t>0)&~common).any(1)
        if good.any():
            full+=float(np.sum(t[good]*(np.log(np.maximum(pp[good],1e-300))-np.log(np.maximum(pb[good],1e-300)))))
            full_den+=float(t[good].sum(dtype=np.float64))
        ae=f[:,lo:hi].sum(1,dtype=np.float64)
        ac=f[:,i:j].sum(1,dtype=np.float64)
        te=t[:,lo:hi].sum(1,dtype=np.float64)
        tc=t[:,i:j].sum(1,dtype=np.float64)
        pe,pc=pp[:,lo:hi].sum(1),pp[:,i:j].sum(1)
        be,bc=pb[:,lo:hi].sum(1),pb[:,i:j].sum(1)
        use=good&(ae>0)&(ac>0)&(te+tc>0)&(pe>0)&(pc>0)&(be>0)&(bc>0)
        if not use.any():
            continue
        pe,pc,be,bc,ae,ac,te,tc=(x[use] for x in (pe,pc,be,bc,ae,ac,te,tc))
        total=te+tc
        norm=np.log((pe+pc)/(be+bc))
        ll+=float(te@np.log(pe/be)+tc@np.log(pc/bc)-total@norm)
        den+=float(total.sum())
        w=classes(hp[use])[:,[a,b]]
        eff+=w.sum(0)
        pooled+=np.stack([te,tc,total*ae/(ae+ac),total*ac/(ae+ac)])@w
    if min(den,full_den)<=0 or np.min(eff)<3:
        return None
    if np.min(pooled[2:].sum(0))<8:
        return None
    v=np.log2(pooled+ODDS_MOLECULES)
    res=v[0]-v[1]-v[2]+v[3]
    result=(ll/den,full/full_den,event.direction*float(res[0]-res[1]))
    return result if np.isfinite(result).all() else None


def qualifies_locked(result):
    return result is not None and result[0]>0 and result[1]>=-FULL_LOSS and result[2]>.05


def locked_candidate(disc,valid,fit,base,pair,q,rs,ws):
    event=lock_contrast(disc,fit,pair,q,rs,ws)
    if event is None:
        return None
    trial=LockedTrial(fit,base,event,())
    score=score_locked(valid,trial)
    if score is None:
        return None
    trial.validation=score
    return trial


def choose_bank(disc,valid,q,rs,ws,extend):
    null=evaluate(disc,(),FIT_PENALTY)
    result=Bank(null,None,None,None,None,0,0,0,0,0,0,0,0)
    rows=np.flatnonzero(~disc.refs)
    if len(rows)<3:
        return result
    z=proposal_features(disc,ws)
    # Only the all-nonreference pooled start is the direct split's comparator.
    seeds=(one_seed(null,rows,len(q),0),ranked_one_seed(null,rows,len(q),z))
    for j,seed in enumerate(seeds):
        if seed is None:
            continue
        result.pooled_attempts+=1
        fit,changed=refit(disc,seed,q,rs,FIT_PENALTY)
        result.reassignments+=changed
        if j==0:
            result.one=fit
        if fit is not None:
            trial=locked_candidate(disc,valid,fit,null,(1,0),q,rs,ws)
            if trial is not None and qualifies_locked(trial.validation):
                if result.one_trial is None or trial.validation>result.one_trial.validation:
                    result.one_trial=trial
    result.viable_comparators=int(result.one is not None)
    for k,anchor in enumerate((null,None)):
        if k:
            if not extend or result.direct is None:
                break
            anchor=result.direct.fit
        for idx,seed in enumerate(split_starts(disc,anchor,z,ws,q)):
            if idx>=6:
                break
            if k:
                result.extension_attempts+=1
            else:
                result.split_attempts+=1
            fit,changed=refit(disc,seed,q,rs,FIT_PENALTY)
            result.reassignments+=changed
            base=anchor if k else result.one
            if fit is None or base is None:
                continue
            trial=locked_candidate(disc,valid,fit,base,seed.pair,q,rs,ws)
            if trial is None:
                continue
            if k:
                result.extension_scoreable+=1
            else:
                null_score=score_locked(valid,trial,base=null)
                if null_score is None:
                    continue
                result.split_scoreable+=1
                if not qualifies_locked(null_score):
                    continue
            if not qualifies_locked(trial.validation):
                continue
            old=result.extension if k else result.direct
            if old is None or trial.validation>old.validation:
                if k:
                    result.extension=trial
                else:
                    result.direct=trial
        # A proposed daughter pair without validation support is consolidated into
        # its previously refitted unsplit parent, not retained as a new group.
        if k and result.extension is None:
            result.merged=int(result.extension_attempts>0)
    return result


def confirm_bank(bank,confirm):
    one=bank.one_trial
    fall=one.fit if one is not None and qualifies_locked(score_locked(confirm,one)) else bank.null
    direct=bank.direct
    if (direct is None or not qualifies_locked(score_locked(confirm,direct)) or
            not qualifies_locked(score_locked(confirm,direct,base=bank.null))):
        return fall,bank.null,(),(),0
    direct_lock=(direct.event,direct.fit)
    ext=bank.extension
    if ext is not None and qualifies_locked(score_locked(confirm,ext)):
        extension_lock=(ext.event,ext.fit)
        return ext.fit,direct.fit,(extension_lock,),(direct_lock,extension_lock),0
    return direct.fit,fall,(direct_lock,),(direct_lock,),int(ext is not None)


def joint_discovery_support(disc):
    rows=(~disc.refs)&(disc.y.sum(axis=1,dtype=np.float64)>0)
    if np.count_nonzero(rows)<6:
        return False
    assayed=disc.f[rows]>0
    bins=np.flatnonzero(np.count_nonzero(assayed,axis=0)>=6)
    if len(bins)<2:
        return False
    # Marginal support only screens columns; each surviving pair needs six shared rows.
    packed=np.packbits(assayed[:,bins].T,axis=1)
    del assayed
    popcount=np.array([bin(i).count('1') for i in range(256)],dtype=np.uint8)
    for j in range(len(packed)-1):
        for sl in batches(len(packed)-j-1,packed.shape[1],limit=1024):
            common=packed[j]&packed[j+1+sl.start:j+1+sl.stop]
            if np.any(popcount[common].sum(axis=1,dtype=np.int64)>=6):
                return True
    return False


def adequate_world(disc,data,*other_heldouts):
    if not joint_discovery_support(disc):
        return False
    for held in (data,*other_heldouts):
        n=0
        for sl in batches(len(held.ids),held.y.shape[1]):
            n+=np.count_nonzero(~held.refs[sl] & (held.y[sl].sum(1)>0) &
                                (held.test[sl].sum(1)>0) & ((held.f[sl]>0).sum(1)>=2))
            if n>=6:
                break
        if n<6:
            return False
    return True


def replay_scope(sections,order,coords,spatial):
    groups=[order[sections[order]==j] for j in np.unique(sections)]
    groups=sorted((x for x in groups if len(x)>=24),key=lambda x:(-len(x),int(x[0])))
    if len(groups)>=2:
        return groups[0],groups[1],1
    finite=order[spatial[order]&np.isfinite(coords[order]).all(1)]
    if len(finite)>=72:
        axis=int(np.argmax(np.ptp(coords[finite],axis=0)))
        if np.ptp(coords[finite,axis])>0:
            order=finite[np.argsort(coords[finite,axis],kind='stable')]
            n=len(order)//3
            if coords[order[n-1],axis]<coords[order[-n],axis]:
                return order[:n],order[-n:],2
    n=len(order)//3
    if n>=24:
        return order[:n],order[-n:],3
    return None


def replay_data(genes,y,rows,cal,seed=None):
    observed=y[rows]
    f=genes.exposure(cal.qg,rows)
    test=None
    if seed is not None:
        train=np.empty_like(observed)
        for sl in batches(len(rows),y.shape[1]):
            g=np.random.default_rng(np.random.SeedSequence([seed,int(sl.start)]))
            train[sl]=g.binomial(np.rint(observed[sl]).astype(np.int64),.5)
        test=observed-train
        observed=train
    return Data(ids=rows,y=observed,f=f,refs=cal.used[rows],test=test)


def independent_replay(scope,genes,y,depth,assays,supplied,sections,order,screen,bin_counts,rs,ws):
    if scope is None:
        return 0,0,0,0,0
    source,target,kind=scope
    sd=np.zeros_like(depth)
    sd[source]=depth[source]
    sf=np.zeros(len(depth),bool)
    sf[source]=supplied[source]
    source_order=order[np.isin(order,source)]
    roles=make_roles(sd,source_order,sections,y.shape[1])
    if len(roles.d)<6 or len(roles.v)<6:
        return kind,0,0,0,0
    cal=calibrate(genes,y,sd,assays,roles,sf,screen,bin_counts)
    disc=replay_data(genes,y,roles.d,cal)
    valid=replay_data(genes,y,roles.v,cal,881)
    bank=choose_bank(disc,valid,cal.qb,rs,ws,False)
    trial,null=bank.direct,bank.null
    del bank,disc,valid
    if trial is None:
        return kind,1,0,0,0
    # No target depth, counts or mask enters pair choice, training or interval lock.
    target=target[np.linspace(0,len(target)-1,min(len(target),256),dtype=int)]
    target=target[depth[target]>0]
    data=replay_data(genes,y,target,cal,883)
    result=score_locked(data,trial)
    null_score=score_locked(data,trial,base=null)
    return (kind,1,1,int(result is not None and null_score is not None),
            int(qualifies_locked(result) and qualifies_locked(null_score)))


def refit_locked_basis(disc,fit,fallback,cal,rs):
    empty=evaluate(disc,(),FIT_PENALTY)
    for attempt,old in enumerate((fit,fallback)):
        if not old.templates:
            return empty,attempt,0
        start=evaluate(disc,old.templates,FIT_PENALTY)
        seed=Seed(start.h,tuple(t.r for t in old.templates),(1,0),False,('basis',),0)
        updated,_=refit(disc,seed,cal.qb,rs,FIT_PENALTY,updates=4)
        if updated is not None and all(np.any(t.u>0) for t in updated.templates):
            shift=int(np.count_nonzero(start.hard!=updated.hard))
            return updated,attempt,shift
    return empty,2,0


def final_intervals(locks,fit,ts,cols,q,rs):
    result=[]
    for event,old in locks:
        if len(old.templates)!=len(fit.templates):
            continue
        a,b=event.pair
        if min(a,b)<1:
            continue
        ta,tb=fit.templates[a-1],fit.templates[b-1]
        ai=next((i for i,t in enumerate(ts) if t is ta),-1)
        bi=next((i for i,t in enumerate(ts) if t is tb),-1)
        if min(ai,bi)<0:
            continue
        lo,hi=event.event
        i,j=event.comparison
        support=(ta.u>0)&(tb.u>0)
        if not support[i:j].all():
            continue
        comp=math.log2((q[i:j]@ta.r[i:j])/(q[i:j]@tb.r[i:j]))
        for x,y in pieces(support,[(lo,hi)]):
            d=math.log2((q[x:y]@ta.r[x:y])/(q[x:y]@tb.r[x:y]))-comp
            if event.direction*d>0:
                result.append((x,y,ai,bi))
    return result[:3]


def control_partition(profile,rows,b):
    labels=np.full(len(profile),-1,np.int32)
    groups=ward_groups(profile,rows)
    if groups is not None:
        # A relative second group must improve within-group sum of squares
        # beyond the observation-count penalty, without access to biological K.
        x=[]
        sizes=[]
        for rr in groups[:2]:
            take=rr[np.linspace(0,len(rr)-1,min(192,len(rr)),dtype=int)]
            xx=np.nan_to_num(profile[take],nan=0.).astype(np.float64,copy=False)
            x.append(xx)
            sizes.append(len(xx))
        between=np.square(x[0].mean(0)-x[1].mean(0)).sum()*sizes[0]*sizes[1]/sum(sizes)
        within=sum(np.square(xx-xx.mean(0)).sum() for xx in x)
        if between>within*math.log(sum(sizes))/sum(sizes):
            for j,rr in enumerate(groups[:2]):
                labels[rr]=j
            return labels,2
    if len(rows)>=3:
        labels[rows]=0
        return labels,1
    return labels,0


# Production sparse count model. Legacy dilution-state routines above are not
# mixture callers; calibration and the WGD/image consumers remain shared.
MIX_FIRST=2.
MIX_SECOND=3.
MIX_CUT=8.
MIX_MAX=3

@dataclass
class MixMove:
    templates: tuple
    bases: tuple
    parent: int
    children: tuple
    events: tuple


def mix_basis(ts,b,rs):
    r=np.stack([np.ones(b)]+[t.r for t in ts])
    edge=np.unique(np.r_[0,[a for a,_ in rs],np.flatnonzero(np.any(r[:,1:]!=r[:,:-1],axis=0))+1]).astype(np.int64)
    return r,edge


def mix_line(w,j,k,h,y):
    # Exact convex-face direction; bracket its monotone count-score derivative.
    v=h[k]-h[j]
    base=sum(w[:,t,None]*h[t] for t in range(len(h)))
    left,right=-w[:,k].copy(),w[:,j].copy()
    for _ in range(12):
        half=(left+right)*.5
        slope=(y*v/np.maximum(base+half[:,None]*v,1e-30)).sum(axis=1)
        go=slope>0
        left=np.where(go,half,left)
        right=np.where(go,right,half)
    trial=np.stack((left,right,np.clip(np.zeros(len(left)),left,right),-w[:,k],w[:,j]),axis=1)
    best=np.zeros(len(left))
    score=np.sum(y*np.log(np.maximum(base,1e-30)),axis=1)
    for jtr in range(trial.shape[1]):
        x=trial[:,jtr]
        ll=np.sum(y*np.log(np.maximum(base+x[:,None]*v,1e-30)),axis=1)
        take=ll>score+1e-9
        best[take],score[take]=x[take],ll[take]
    w[:,j]-=best
    w[:,k]+=best
    return score


def mix_infer(y,f,refs,r,edge,two):
    n,b=y.shape
    k=len(r)
    ff=np.add.reduceat(f,edge,axis=1,dtype=np.float64)
    yy=np.add.reduceat(y,edge,axis=1,dtype=np.float64)
    d=yy.sum(1)
    z=ff@r[:,edge].T
    ok=(d>0)&(z[:,0]>0)&~refs
    z=np.where(z>0,z,1.)
    a=np.zeros((n,k))
    a[:,0]=1.
    best=np.zeros(n)
    # Column j stores the best penalized score when component j is absent.
    excluded=np.zeros((n,k))
    eligible=np.zeros(n,bool)
    ii=np.flatnonzero(ok)
    if k==1 or not len(ii):
        return a,z,d,best,np.full(n,-1,np.int32),eligible
    yy=yy[ii]
    mass=ff[ii]/z[ii,:1]
    h=[np.ones_like(yy)]+[r[j,edge][None,:]*(z[ii,0]/z[ii,j])[:,None] for j in range(1,k)]
    single=[]
    strength=[np.zeros(len(ii))]+[.5*np.sum(mass*np.abs(h[j]-1),axis=1) for j in range(1,k)]

    def record(ii,s,w,cols):
        take=s>best[ii]+1e-8
        rr=ii[take]
        a[rr]=0.
        a[np.ix_(rr,cols)]=w[take]
        best[rr]=s[take]
        for j in range(1,k):
            if j not in cols:
                excluded[ii,j]=np.maximum(excluded[ii,j],s)

    for j in range(1,k):
        w=np.column_stack((np.ones(len(ii)),np.zeros(len(ii))))
        ll=mix_line(w,0,1,(h[0],h[j]),yy)
        single.append((w[:,1].copy(),ll))
        record(ii,ll-MIX_FIRST,w,(0,j))
    for j in range(1,k):
        for l in range(j+1,k):
            diff=.5*np.sum(mass*np.abs(h[j]-h[l]),axis=1)
            take=np.flatnonzero((diff>1e-6)&(strength[j]>1e-6)&(strength[l]>1e-6))
            eligible[ii[take]]=True
            if not two or not len(take):
                continue
            u,s=single[j-1]
            v,t=single[l-1]
            pick=s[take]>=t[take]
            x=np.where(pick,u[take],0.)
            v=np.where(pick,0.,v[take])
            w=np.column_stack((1.-x-v,x,v))
            hh=(h[0][take],h[j][take],h[l][take])
            yr=yy[take]
            for _ in range(5):
                prev=w.copy()
                for m,nxt in ((0,1),(0,2),(1,2)):
                    ll=mix_line(w,m,nxt,hh,yr)
                if np.max(np.abs(w-prev))<.002:
                    break
            ll=np.where((w[:,1]>1e-6)&(w[:,2]>1e-6),ll-MIX_FIRST-MIX_SECOND,-np.inf)
            record(ii[take],ll,w,(0,j,l))
    win=np.argmax(a,axis=1)
    row=np.arange(n)
    hard=np.where(ok&(win>0)&(a[row,win]>=.60)&(best-excluded[row,win]>=.75),win-1,-1).astype(np.int32)
    return a,z,d,best,hard,eligible


def mix_accumulate(y,f,r,a,z,d,c,u):
    # q/f factors cancel in allocation, including valid observed zeros.
    wz=a/z
    denom=wz@r
    alloc=np.divide(y,denom,out=np.zeros_like(denom),where=denom>0)
    c+=(wz[:,1:].T@alloc)*r[1:]
    u+=((wz[:,1:]*d[:,None]).T@f)


def mix_discovery(data,ts,rs,two,seed=None):
    b=data.y.shape[1]
    r,edge=mix_basis(ts,b,rs)
    k=len(ts)
    c=np.zeros((k,b))
    u=np.zeros_like(c)
    a_all=np.zeros((len(data.ids),k+1))
    hard=np.full(len(data.ids),-1,np.int32)
    value=-MIX_CUT*sum(t.cuts for t in ts)
    for sl in batches(len(data.ids),b,128):
        y,f=data.y[sl],data.f[sl]
        if seed is None:
            a,z,d,ll,hard[sl],_=mix_infer(y,f,data.refs[sl],r,edge,two)
            value+=ll.sum()
        else:
            a=seed[sl].copy()
            a[data.refs[sl]]=0.
            a[data.refs[sl],0]=1.
            z=f@r.T
            z=np.where(z>0,z,1.)
            d=y.sum(1)
        a_all[sl]=a
        mix_accumulate(y,f,r,a,z,d,c,u)
    return float(value),a_all,hard,c,u


def mix_segment(c,u,q,rs,anchor,locked=None):
    # Six pseudo-exposure molecules per bin with the unsplit expected rate.
    # These select/refit boundaries; they do not enter the WGD counts.
    supported=u>0
    runs0=list(pieces(supported,rs))
    if locked is not None:
        bounds=tuple((lo,hi) for a,b in locked for lo,hi in pieces(supported,[(a,b)]))
    else:
        bounds=set(runs0)
        pc=np.r_[0.,np.cumsum(c+6.*anchor)]
        pu=np.r_[0.,np.cumsum(u+6.)]
        # Best-first split in the frozen-normalizer Poisson surrogate.
        queue=[]
        def value(x,e):
            r=np.clip(x/e,.25,4.)
            return x*np.log(r)-e*r
        def add(lo,hi):
            if hi-lo<4:
                return
            j=np.arange(lo+2,hi-1)
            gain=value(pc[j]-pc[lo],pu[j]-pu[lo])+value(pc[hi]-pc[j],pu[hi]-pu[j])-value(pc[hi]-pc[lo],pu[hi]-pu[lo])
            i=int(gain.argmax())
            if gain[i]>MIX_CUT:
                heapq.heappush(queue,(-float(gain[i]),int(j[i]),lo,hi))
        for lo,hi in runs0:
            add(lo,hi)
        for _ in range(12):
            if not queue:
                break
            _,i,lo,hi=heapq.heappop(queue)
            bounds.remove((lo,hi))
            bounds.update(((lo,i),(i,hi)))
            add(lo,i)
            add(i,hi)
        bounds=tuple(sorted(bounds))
    r=np.ones(len(q))
    for lo,hi in bounds:
        r[lo:hi]=np.clip((c[lo:hi].sum()+6.*anchor[lo:hi].sum())/(u[lo:hi].sum()+6.*(hi-lo)),.25,4.)
    r/=q@r
    return Template(r,c,u,bounds,max(0,len(bounds)-len(runs0)))


def mix_supported(a,hard):
    return all(np.count_nonzero(hard==j)>=3 and a[:,j+1].sum()>=3. for j in range(a.shape[1]-1))


def mix_fit(data,base,q,rs,two,seed,anchors,locked=None):
    # Seed allocations start the proposal, not the accepted optimization path.
    cur=mix_discovery(data,base,rs,two)
    ts=base
    viable=mix_supported(cur[1],cur[2])
    seeded=None if seed is None else mix_discovery(data,base,rs,two,seed)
    for step in range(6):
        stats=seeded if step==0 and seeded is not None else cur
        trial=tuple(mix_segment(c,u,q,rs,anchor,None if locked is None else locked[j])
                    for j,(c,u,anchor) in enumerate(zip(stats[3],stats[4],anchors)))
        nxt=mix_discovery(data,trial,rs,two)
        if not mix_supported(nxt[1],nxt[2]) or nxt[0]<=cur[0]+max(1e-5,1e-8*abs(cur[0])):
            break
        ts,cur,viable=trial,nxt,True
    if not viable:
        return None
    value,a,hard,c,u=cur
    ts=tuple(Template(t.r,c[j],u[j],t.pieces,t.cuts) for j,t in enumerate(ts))
    return ts,value,a,hard


def mix_events(ts,children,rs):
    x=ts[children[0]]
    y=ts[children[1]] if len(children)==2 else None
    r=x.r if y is None else x.r/y.r
    keys=set([0,len(r)]+[a for a,_ in rs])
    for t in (x,) if y is None else (x,y):
        keys.update(i for bounds in t.pieces for i in bounds)
    edges=sorted(keys)
    events=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        if hi-lo<2:
            continue
        level=float(np.log(r[lo]))
        u=x.u[lo:hi].sum()
        if y is not None:
            u=min(u,y.u[lo:hi].sum())
        if abs(level)>=.085 and u>=15. and np.all(x.u[lo:hi]>0) and (y is None or np.all(y.u[lo:hi]>0)):
            events.append(Event(lo,hi,1 if level>0 else -1,abs(level)*math.sqrt(u)))
    return tuple(sorted(events,key=lambda e:(-e.strength,e.lo))[:8])


def mix_order_null(move,rs,q):
    # Reverse order (not values/sign) on each jointly supported chromosome run.
    ts=list(move.templates)
    parents=move.bases
    support=np.logical_and.reduce([ts[j].u>0 for j in move.children])
    for j in move.children:
        t=ts[j]
        parent=np.ones_like(q) if move.parent<0 else parents[move.parent].r
        effect=t.r/parent
        r=t.r.copy()
        for lo,hi in pieces(support,rs):
            r[lo:hi]=parent[lo:hi]*effect[lo:hi][::-1]
        r/=q@r
        ts[j]=Template(r,t.c,t.u,t.pieces,t.cuts)
    return tuple(ts)


def mix_score(data,move,rs,q,two):
    if not len(data.ids) or not move.events:
        return None
    b=len(q)
    models=[mix_basis(ts,b,rs) for ts in (move.templates,move.bases,mix_order_null(move,rs,q))]
    selected=np.zeros(b,bool)
    for e in move.events:
        selected[e.lo:e.hi]=True
    full=np.zeros(2)
    local=np.zeros(2)
    sep=np.zeros((len(move.events),len(move.children),4))
    total=event_total=0.
    supports=np.zeros(len(move.children),int)
    for sl in batches(len(data.ids),b,128):
        ya,f,test=data.y[sl],data.f[sl],data.test[sl]
        keep=~data.refs[sl]
        preds=[]
        for r,edge in models:
            a,z,_,_,hard,_=mix_infer(ya,f,data.refs[sl],r,edge,two)
            preds.append((f*((a/z)@r),hard))
        pp,hard=preds[0]
        po=preds[1][0]
        for j,(p,_) in enumerate(preds[1:]):
            diff=test[keep]*np.log(np.maximum(pp[keep],1e-30)/np.maximum(p[keep],1e-30))
            full[j]+=diff.sum()
            local[j]+=diff[:,selected].sum()
        d=test.sum(1)
        total+=d[keep].sum()
        event_total+=test[keep][:,selected].sum()
        for j,child in enumerate(move.children):
            rows=keep&(hard==child)
            supports[j]+=np.count_nonzero(rows)
            for m,e in enumerate(move.events):
                it=slice(e.lo,e.hi)
                om=po[rows,it].sum(1)*d[rows]
                nm=pp[rows,it].sum(1)*d[rows]
                obs=test[rows,it].sum()
                sep[m,j]+=(obs,om.sum(),nm.sum(),np.count_nonzero(om>0))
    if min(supports)<2 or total<=0 or event_total<=0:
        return None
    directional=[]
    for e,stat in zip(move.events,sep):
        obs,old,new,n=stat.T
        if min(n)<2 or min(old)<8.:
            continue
        g=e.sign*(obs-old)/old
        fitted=e.sign*(new-old)/old
        signed=g[0] if len(g)==1 else g[0]-g[1]
        pred=fitted[0] if len(g)==1 else fitted[0]-fitted[1]
        if pred>0:
            directional.append(float(signed/math.sqrt(np.sum(1./old))))
    if not directional:
        return None
    # The locked local gain is raw count log predictive density per event
    # molecule; the domain safeguard is per full-domain molecule.
    return min(local/event_total),min(full/total),max(directional)


def mix_pass(score):
    return score is not None and score[0]>0 and score[1]>=-.002 and score[2]>=1.


def mix_starts(disc,a,hard,parent,rs):
    pop=np.flatnonzero((~disc.refs)&((hard==parent-1)|(a[:,parent]>=.35)))
    if len(pop)<6:
        return
    ws=windows(rs,2)+windows(rs,8)
    z=proposal_features(disc,ws)
    g=ward_groups(z,pop)
    if g is not None:
        yield g[:2]
    split=len(windows(rs,2))
    for cols in (range(0,split),range(split,len(ws))):
        ranked=[]
        for j in cols:
            rows=pop[np.isfinite(z[pop,j])]
            if len(rows)>=6:
                ranked.append((float(np.var(z[rows,j]))*len(rows)/len(pop),j,rows))
        for var,j,rows in sorted(ranked,key=lambda item:(-item[0],item[1]))[:2]:
            if var<=1e-12:
                continue
            rr=rows[np.argsort(z[rows,j],kind='stable')]
            mid=len(rr)//2
            if z[rr[mid-1],j]<z[rr[mid],j]:
                yield rr[:mid],rr[mid:]


def mix_search(disc,valid,confirm,q,rs,two):
    # With just one independent block role, choose starts on discovery
    # alone and use the available role once. With neither role, abstain.
    has_v,has_c=bool(len(valid.ids)),bool(len(confirm.ids))
    selection=valid if has_v and has_c else None
    judge=confirm if has_c else valid
    attempted=scoreable=proposed=confirmed=0
    if not len(judge.ids) or np.count_nonzero(~disc.refs)<6:
        return [],(attempted,scoreable,proposed,confirmed,0)
    b=len(q)
    one=np.ones(b)
    r0=Template(one,np.zeros(b),np.zeros(b),tuple(rs),0)
    seed=np.tile((.15,.85),(len(disc.ids),1))
    fit=mix_fit(disc,(r0,),q,rs,two,seed,(one,))
    if fit is None:
        return [],(attempted,scoreable,proposed,confirmed,0)
    ts,value,a,hard=fit
    root=MixMove(ts,(),-1,(0,),mix_events(ts,(0,),rs))
    if not root.events:
        return [],(attempted,scoreable,proposed,confirmed,0)
    validation_roles=0
    if selection is not None:
        validation_roles+=1
        if not mix_pass(mix_score(selection,root,rs,q,two)):
            return [],(attempted,scoreable,proposed,confirmed,validation_roles)
    chain=[root]
    for _ in range(1,MIX_MAX):
        winner=None
        for j in range(len(ts)):
            anchors=tuple(t.r for t in ts)+(ts[j].r,)
            for left,right in mix_starts(disc,a,hard,j+1,rs):
                attempted+=1
                init=np.column_stack((a,.5*a[:,j+1]))
                init[:,j+1]*=.5
                init[left,j+1]=.95*a[left,j+1]
                init[left,-1]=.05*a[left,j+1]
                init[right,j+1]=.05*a[right,j+1]
                init[right,-1]=.95*a[right,j+1]
                # If there is no free tumor slot, route the whole parental mass.
                # Keep background and all unsplit components unchanged.
                support_limit=2 if two else 1
                saturated=np.count_nonzero(a[:,1:]>0.,axis=1)>=support_limit
                to_new=np.zeros(len(a),bool)
                to_new[right]=True
                init[saturated,j+1]=a[saturated,j+1]*(~to_new[saturated])
                init[saturated,-1]=a[saturated,j+1]*to_new[saturated]
                cand=mix_fit(disc,ts+(ts[j],),q,rs,two,init,anchors)
                if cand is None or cand[1]<=value or not (events:=mix_events(cand[0],(j,len(ts)),rs)):
                    continue
                scoreable+=1
                move=MixMove(cand[0],ts,j,(j,len(ts)),events)
                score=None if selection is None else mix_score(selection,move,rs,q,two)
                if selection is not None and not mix_pass(score):
                    continue
                merit=(cand[1],) if score is None else (score[0],score[1],cand[1])
                if winner is None or merit>winner[0]:
                    winner=(merit,move,cand)
        if winner is None:
            break
        _,move,(ts,value,a,hard)=winner
        chain.append(move)
    proposed=len(chain)-1
    good=[]
    # The nonempty chain guarantees at least one scoring call on the judge role.
    validation_roles+=1
    for move in chain:
        if not mix_pass(mix_score(judge,move,rs,q,two)):
            break
        good.append(move)
    confirmed=max(0,len(good)-1)
    return good,(attempted,scoreable,proposed,confirmed,validation_roles)


def mix_rebase(chain,disc,q,rs,two):
    out=[]
    for m in chain:
        prev=() if not out else out[-1].templates
        anchors=tuple(t.r for t in prev)
        anchors=anchors+((np.ones(len(q)) if m.parent<0 else prev[m.parent].r),)
        locked=tuple(t.pieces for t in m.templates)
        base=tuple(Template(t.r/(q@t.r),t.c,t.u,t.pieces,t.cuts) for t in m.templates)
        new=mix_fit(disc,base,q,rs,two,None,anchors,locked)
        if new is None:
            break
        ts=new[0]
        direction=ts[m.children[0]].r.copy()
        if len(m.children)==2:
            direction/=ts[m.children[1]].r
        if any(np.any(e.sign*(direction[e.lo:e.hi]-1.)<=0) for e in m.events):
            break
        out.append(MixMove(ts,prev,m.parent,m.children,m.events))
    return out


def mix_freeze(chain,ids,y,f,refs,rs,two,key_order):
    b=y.shape[1]
    labels=np.full(len(y),-1,np.int32)
    changes=select=eligible=0
    initial=len(chain[-1].templates) if chain else 0
    for move in reversed(chain):
        ts=move.templates
        r,edge=mix_basis(ts,b,rs)
        c=np.zeros((len(ts),b))
        u=np.zeros_like(c)
        select=eligible=changes=0
        for sl in batches(len(ids),b,128):
            ii=ids[sl]
            a,z,d,_,hard,ok=mix_infer(y[ii],f[ii],refs[ii],r,edge,two)
            labels[ii]=hard
            mix_accumulate(y[ii],f[ii],r,a,z,d,c,u)
            if two and ok.any():
                jj=ii[ok]
                _,_,_,_,single,_=mix_infer(y[jj],f[jj],refs[jj],r,edge,False)
                eligible+=len(jj)
                changes+=np.count_nonzero(hard[ok]!=single)
                select+=np.count_nonzero(np.sum(a[ok,1:]>1e-6,axis=1)==2)
        if len(np.unique(labels[labels>=0]))==len(ts):
            ts=tuple(Template(t.r,c[j],u[j],t.pieces,t.cuts) for j,t in enumerate(ts))
            canonical=np.unique(labels[key_order][labels[key_order]>=0],return_index=True)
            order=canonical[0][np.argsort(canonical[1])]
            mapping=np.empty(len(ts),np.int32)
            mapping[order]=np.arange(len(ts))
            good=labels>=0
            labels[good]=mapping[labels[good]]
            intervals=[]
            # Only report surviving locked daughter interval/canonical ID pairs.
            for m in chain[:len(ts)]:
                if len(m.children)==2:
                    for e in m.events:
                        intervals.append((e.lo,e.hi,int(mapping[m.children[0]]),int(mapping[m.children[1]])))
            return tuple(ts[j] for j in order),labels,initial-len(ts),(select,eligible,changes),tuple(intervals[:3])
    labels.fill(-1)
    return (),labels,initial,(0,0,0),()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--membership-control',choices=('ward','coordinates','single'))
    args=p.parse_args()
    with np.load(args.input,allow_pickle=False) as archive:
        supplied=archive['reference_mask']
        # Archive-level routing is fixed before calibration or supplied cleaning.
        archive_has_reference_flags=bool(supplied.any())
        s=len(supplied)
        b=len(archive['bin_ids'])
        if s and b:
            genes=Genes(archive,b)
            y,depth,assays=genes.raw()
            ids=np.flatnonzero(depth>0)
        else:
            ids=np.empty(0,np.int64)
        if not len(ids):
            if s and b:
                del genes,y
            covered=0
            if s and bool(archive['image_available']):
                rgb=archive['image_rgb']
                if rgb.size:
                    desc=make_descriptors(rgb,archive['image_coordinates'],archive['image_mask'])
                    covered=np.count_nonzero(np.isfinite(desc[:,0]))
                    del desc
                del rgb
            for mid in ALL_MIDS:
                extra={'statistic_max':0} if mid==19 else {}
                diag(mid,covered if mid==8 else 0,s if mid==8 else 0,0,**extra)
            if not archive_has_reference_flags:
                endpoint_diagnostic()
            save(args.output,np.full((s,b),np.nan,np.float32),np.zeros((s,b),bool),
                 np.full(s,-1,np.int32),np.zeros(s,bool),np.empty(0,np.float64))
            return
        rs=runs(archive['bin_chromosomes'])
        screen=[(i,j,k) for k,r in enumerate(rs) for i,j in windows([r],4)]
        fit_membership=args.membership_control not in ('ward','coordinates')
        two=args.membership_control != 'single'
        key_order=np.argsort(archive['spot_ids'],kind='stable')
        sections=archive['section_ids']
        roles=make_roles(depth,key_order,sections,b)
        bin_counts=archive['bin_gene_counts'].astype(np.int64)
        f=np.empty((s,b),np.float32)
        # Discovery calibration sees only flags on its positive-depth role.
        train_supplied=np.zeros_like(supplied)
        train_supplied[roles.all_d]=supplied[roles.all_d]
        training_refs=np.count_nonzero(train_supplied)
        blocks=None
        if training_refs==0:
            blocks=endpoint_blocks(roles,archive['coordinates'],archive.get('spatial_valid_mask',np.ones(s,bool)))
        train_cal=calibrate(genes,y,depth,assays,roles,train_supplied,screen,bin_counts,f_out=f,
                            endpoint_rs=rs,endpoint_roles=blocks)
        del blocks,train_supplied
        genes.exposure(train_cal.qg,out=f)
        chain=[]
        attempted=scoreable=proposed=confirmed=validation_roles=0
        print('[bioalgo-diagnostic] '+json.dumps(dict(
            stage='branch_coverage',mechanism_id=0,
            selected=int(archive_has_reference_flags),eligible=1),allow_nan=False))
        if fit_membership:
            disc=make_data(roles,y,f,train_cal)
            valid=hold_data(holdout(genes,y,roles,roles.v,1),f,train_cal.used)
            confirm=hold_data(holdout(genes,y,roles,roles.c,2),f,train_cal.used)
            chain,counts=mix_search(disc,valid,confirm,train_cal.qb,rs,two)
            attempted,scoreable,proposed,confirmed,validation_roles=counts
            del disc,valid,confirm
        diag(0,attempted,15 if fit_membership else 0,0)
        diag(1,scoreable,attempted,0)
        diag(2,proposed,scoreable,0)
        diag(3,confirmed,proposed,0)
        diag(19,len(chain)>0,int(fit_membership),0,statistic_max=validation_roles)
        # The archive may add usable references outside discovery, or require
        # supplied-mode abstention when all its flags are on unusable rows.
        archive_refs=np.count_nonzero(supplied & (depth>0))
        archive_only_refs=archive_has_reference_flags and (training_refs==0 or archive_refs>training_refs)
        cal=train_cal
        calibration_changed=False
        rebase_n=rebase_lost=0
        if archive_only_refs:
            cal=calibrate(genes,y,depth,assays,roles,supplied,screen,bin_counts,f_out=f,final_shared=True)
            genes.exposure(cal.qg,out=f)
            calibration_changed=(not np.array_equal(cal.used,train_cal.used) or
                                 not np.array_equal(cal.qg,train_cal.qg))
            if calibration_changed and chain:
                disc=make_data(roles,y,f,cal)
                rebase_n=len(chain)
                chain=mix_rebase(chain,disc,cal.qb,rs,two)
                rebase_lost=rebase_n-len(chain)
                del disc
        diag(26,archive_only_refs,1,calibration_changed)
        diag(29,rebase_n,rebase_n,rebase_lost)
        del train_cal,genes
        pruned=0
        comparison=(0,0,0)
        if fit_membership:
            ts,labels,pruned,comparison,split_intervals=mix_freeze(chain,ids,y,f,cal.used,rs,two,key_order)
            wgd=np.array([history(t,cal,rs) for t in ts],np.float64)
            l,call=rna_cna(ids,y,f,cal.used,ts,rs,two)
        else:
            ts=()
            split_intervals=()
            l,call=rna_cna(ids,y,f,cal.used,ts,rs,two)
            rows=key_order[(call.any(1)&~cal.used)[key_order]]
            if args.membership_control=='coordinates':
                coords=archive['coordinates']
                ok=archive.get('spatial_valid_mask',np.ones(s,bool))&np.isfinite(coords).all(1)
                labels,k=control_partition(coords,rows[ok[rows]],b)
            else:
                labels,k=control_partition(l,rows,b)
            wgd=np.full(k,np.nan,np.float64)
        del y,f,chain
        diag(4,pruned,len(ts)+pruned,pruned)
        diag(5,np.count_nonzero(labels>=0),np.count_nonzero(~cal.used[ids]),0)
        diag(20,*comparison)
        diag(7,np.count_nonzero(np.isfinite(wgd)),len(wgd),0)
        diag(23,np.count_nonzero(np.isfinite(wgd)&(wgd!=.5)),len(wgd),0)
        anycall=call.any(axis=1)
        numcall=int(anycall.sum())
        denom=int(call.sum())
        im=(0,0,numcall,0,0,0,0,0,0.,np.zeros(s),np.zeros((len(split_intervals),2,2),np.int64))
        out=l
        if bool(archive['image_available']):
            rgb=archive['image_rgb']
            if rgb.size:
                desc=make_descriptors(rgb,archive['image_coordinates'],archive['image_mask'])
                del rgb
                out,im=image_correct(l,call,desc,archive['coordinates'],archive.get('spatial_valid_mask',np.ones(s,bool)),roles,labels,())
            else:
                del rgb
        covered,covered_call,_,corrected,rowchanges,binchanges,replaced,edges,shifts,frac,cross=im
        diag(8,covered,s,0)
        diag(9,covered_call,numcall,rowchanges,mean_absolute_change=float(frac.sum()/max(1,numcall)))
        diag(10,replaced,edges,replaced)
        diag(11,binchanges,denom,binchanges,threshold=1e-6,mean_absolute_change=float(shifts/max(1,denom)))
        diag(12,corrected,numcall,rowchanges)
        for j in range(3):
            for side in range(2):
                num=den=0
                if j<len(split_intervals):
                    x,y,a,b_=split_intervals[j]
                    label=(a,b_)[side]
                    for sl in batches(s,y-x):
                        use=call[sl,x:y]&(labels[sl,None]==label)
                        den+=np.count_nonzero(use)
                        if out is not l:
                            num+=np.count_nonzero(use&(np.abs(out[sl,x:y]-l[sl,x:y])>1e-6))
                diag(13+2*j+side,num,den,num,threshold=1e-6)
        save(args.output,out,call,labels,cal.used,wgd)


if __name__=='__main__':
    main()
