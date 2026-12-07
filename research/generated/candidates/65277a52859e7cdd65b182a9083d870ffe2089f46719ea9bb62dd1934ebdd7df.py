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


def make_roles(depth,supplied,key_order,section,b):
    rank=np.empty(len(depth),np.int64)
    rank[key_order]=np.arange(len(depth))
    groups={}
    for i in key_order:
        groups.setdefault(section[i],[]).append(i)
    sections=tuple(np.asarray(groups[k],np.int64) for k in sorted(groups))
    q=[[],[],[]]
    block=np.full(len(depth),-1,np.int64)
    block_n=0
    for rows in sections:
        pos=rows[depth[rows]>0]
        ref,other=pos[supplied[pos]],pos[~supplied[pos]]
        if len(ref):
            q[0].append(ref)
            block[ref]=block_n
            block_n+=1
        step=min(32,max(1,len(other)//5))
        for j,a in enumerate(range(0,len(other),step)):
            this=other[a:a+step]
            q[(0,1,0,2,0)[j%5]].append(this)
            block[this]=block_n
            block_n+=1
    ans=[cap_role(qq,rank,b,k==0) for k,qq in enumerate(q)]
    all_d=np.concatenate(q[0]) if q[0] else np.empty(0,np.int64)
    return Roles(all_d[np.argsort(rank[all_d])],*ans,block,rank,sections)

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

def calibrate(genes,y,depth,assays,roles,supplied,screen,bin_counts,f_out=None,source_rows=None,swap=False,*,final_shared=False):
    all_d,d_fit=(roles.all_d,roles.d) if source_rows is None else source_rows
    # Only the final output calibration honors unusable archive-wide flags.
    # Model selection and source replay decide mode inside their own discovery domain.
    has_supplied=bool(supplied.any()) if final_shared else bool(supplied[all_d].any())
    uniform=np.full(genes.g,1/genes.g)
    q0=genes.rate(all_d,depth[all_d]*genes.g/assays[all_d],uniform,1)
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


def search(d,v,c,q,rs,ws,updates=4):
    penalty=6*math.log(2+len(q))
    null=evaluate(d,(),penalty)
    if not len(d.ids) or not len(v.ids) or not ws:
        return null,[],np.zeros(13,np.int64)
    z=proposal_features(d,ws)
    old=null
    seen={partition(null)}
    moves=[]
    counts=np.zeros(13,np.int64)
    for _ in range(3):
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


def rna_cna(ids,y,f,refs,ts,rs):
    b=y.shape[1]
    call=f>0
    if len(ids)!=len(y):
        positive=np.zeros(len(y),bool)
        positive[ids]=True
        call[~positive]=False
    l=np.full(y.shape,np.nan,np.float32)
    edge=common_edges(ts,b)
    boundary=np.zeros(b,bool)
    boundary[edge]=True
    boundary[[a for a,_ in rs]]=True
    mul=dilution(ts,b)
    for sl in batches(len(ids),b):
        ii=ids[sl]
        yy,ff=y[ii],f[ii].astype(np.float64)
        mask=call[ii]
        h,z,d,_,_=infer(yy,ff,refs[ii],mul,edge)
        fs=ff.sum(axis=1)
        g=((h/z)@mul)*fs[:,None] if ts else 1.
        if ts:
            g[refs[ii]]=1.
        e=ff*(d/fs)[:,None]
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


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    with np.load(args.input,allow_pickle=False) as archive:
        supplied=archive['reference_mask']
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
            for mid in (*range(13),19,20,21,22,23,24,25,26):
                diag(mid,covered if mid==8 else 0,s if mid==8 else 0,0)
            save(args.output,np.full((s,b),np.nan,np.float32),np.zeros((s,b),bool),
                 np.full(s,-1,np.int32),np.zeros(s,bool),np.empty(0,np.float64))
            return
        rs=runs(archive['bin_chromosomes'])
        screen=[(i,j,k) for k,r in enumerate(rs) for i,j in windows([r],4)]
        ws=windows(rs,2)+windows(rs,8)
        key_order=np.argsort(archive['spot_ids'],kind='stable')
        roles=make_roles(depth,supplied,key_order,archive['section_ids'],b)
        bin_counts=archive['bin_gene_counts'].astype(np.int64)
        f=np.empty((s,b),np.float32)
        train_cal=calibrate(genes,y,depth,assays,roles,supplied,screen,bin_counts,f_out=f)
        genes.exposure(train_cal.qg,out=f)
        thinned=(holdout(genes,y,roles,roles.v,1),holdout(genes,y,roles,roles.c,2))
        del genes
        disc=make_data(roles,y,f,train_cal)
        valid,confirm=(hold_data(t,f,train_cal.used) for t in thinned)
        fit,moves,counts=search(disc,valid,confirm,train_cal.qb,rs,ws)
        del valid,confirm
        todo=transfer_pairs(moves,disc,roles,thinned)
        # Do not feed archive-wide mode back into held-out search or transfer scheduling.
        archive_only_refs=bool(supplied.any()) and not bool(supplied[roles.all_d].any())
        cal=train_cal
        calibration_changed=False
        if archive_only_refs:
            genes=Genes(archive,b)
            cal=calibrate(genes,y,depth,assays,roles,supplied,screen,bin_counts,f_out=f,final_shared=True)
            genes.exposure(cal.qg,out=f)
            del genes
            calibration_changed=(not np.array_equal(cal.used,train_cal.used) or
                                 not np.array_equal(cal.qg,train_cal.qg))
        diag(26,archive_only_refs,1,calibration_changed)
        del train_cal
        ts,labels,pruned,changed=freeze(ids,y,f,cal.used,fit,key_order)
        wgd=np.array([history(t,cal,rs) for t in ts],np.float64)
        split_intervals=living_splits(moves,fit,ts)
        viable=passed=sampled_rows=available_rows=0
        if todo:
            genes=Genes(archive,b)
            viable,passed,sampled_rows,available_rows=transfer(genes,todo,moves,roles,thinned,y,depth,assays,supplied,screen,bin_counts,rs,ws)
            del genes
        else:
            diag(25,0,0,0)
        del thinned,disc,moves,fit
        l,call=rna_cna(ids,y,f,cal.used,ts,rs)
        del y,f
        diag(0,counts[1],counts[0],counts[2],mean_absolute_change=float(counts[11]/max(1,counts[1])))
        diag(1,counts[4],counts[3],0)
        diag(2,counts[7],counts[6],counts[7])
        diag(3,counts[10],counts[8],counts[8]-counts[10])
        diag(19,counts[5],counts[4],0)
        diag(20,counts[6],counts[1],0)
        diag(21,counts[9],counts[12],0)
        diag(4,pruned,len(ts)+pruned,pruned)
        diag(5,np.count_nonzero(labels>=0),len(ids),changed)
        diag(6,viable,len(todo),0)
        diag(22,passed,viable,0)
        diag(24,sampled_rows,available_rows,available_rows-sampled_rows)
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
                out,im=image_correct(l,call,desc,archive['coordinates'],archive.get('spatial_valid_mask',np.ones(s,bool)),roles,labels,split_intervals)
            else:
                del rgb
        covered,covered_call,_,corrected,rowchanges,binchanges,replaced,edges,shifts,frac,cross=im
        diag(8,covered,s,0)
        diag(9,covered_call,numcall,rowchanges,mean_absolute_change=float(frac.sum()/max(1,numcall)))
        diag(10,replaced,edges,replaced)
        diag(11,binchanges,denom,binchanges,threshold=1e-6,mean_absolute_change=float(shifts/max(1,denom)))
        diag(12,corrected,numcall,rowchanges)
        for j,cv in enumerate(cross):
            for side,(num,den) in enumerate(cv):
                diag(13+2*j+side,num,den,0)
        save(args.output,out,call,labels,cal.used,wgd)


if __name__=='__main__':
    main()
