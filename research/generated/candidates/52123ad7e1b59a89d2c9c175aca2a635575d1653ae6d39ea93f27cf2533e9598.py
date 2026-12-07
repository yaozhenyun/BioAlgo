#!/usr/bin/env python3
"""Host-bin relative CNA, RNA-only clonal refit and conditional history scoring."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import argparse
import json
import sys
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp

LN2 = np.log(2.)
FRACTIONS = np.array([.2, .4, .6, .8, 1.], dtype=np.float64)
SCALES = np.array([1.6, 2., 2.5, 3., 4., 5., 6.])


def diag(stage, mechanism, **fields):
    print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism, **fields), allow_nan=False), file=sys.stderr)


def require(test, message):
    if not test:
        raise ValueError(message)


def edges(chrom):
    return np.r_[0, 1 + np.flatnonzero(chrom[1:] != chrom[:-1]), chrom.size] if chrom.size else np.array([0])


def runs(mask, limit):
    for l, r in zip(limit[:-1], limit[1:]):
        z = np.flatnonzero(np.diff(np.r_[False, mask[l:r], False])) + l
        yield from zip(z[::2], z[1::2])


def batches(rows, width, limit=192):
    step = max(1, min(limit, 480000 // max(width, 1)))
    for i in range(0, len(rows), step):
        yield rows[i:i+step]


def nanmedian(x, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=axis)


class Data:
    def __init__(self, d):
        self.x, self.m = d['counts'], d['count_mask']
        require(self.x.ndim == 2 and self.x.dtype.kind in 'iu', 'counts must be a 2D integer array')
        self.s, self.g = self.x.shape
        require(self.m.shape == self.x.shape and self.m.dtype == bool, 'invalid count_mask')
        self.ref = d['reference_mask']
        require(self.ref.shape == (self.s,) and self.ref.dtype == bool, 'invalid reference_mask')
        bi = d['bin_ids']
        require(bi.ndim == 1 and np.unique(bi).size == bi.size, 'invalid bin IDs')
        self.b = bi.size
        bc, lo, hi, ng = (d[k] for k in ('bin_chromosomes','bin_starts','bin_ends','bin_gene_counts'))
        require(all(z.shape == (self.b,) for z in (bc, lo, hi, ng)), 'invalid bin axes')
        require(lo.dtype.kind in 'iuf' and hi.dtype.kind in 'iuf' and ng.dtype.kind in 'iu', 'invalid bin metadata types')
        require(np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(hi >= lo), 'invalid bin bounds')
        self.br = edges(bc)
        require(np.unique(bc[self.br[:-1]]).size == len(self.br)-1 and np.all((bc[1:] != bc[:-1]) | (lo[1:] >= lo[:-1])), 'unordered host bins')
        gb, gc, gl, gh, gid = (d[k] for k in ('gene_to_bin','chromosomes','starts','ends','gene_ids'))
        require(all(z.shape == (self.g,) for z in (gb,gc,gl,gh,gid)), 'invalid gene axes')
        require(gb.dtype.kind in 'iu' and np.all(gb >= 0) and np.all(gb < self.b), 'invalid gene_to_bin')
        gb = gb.astype(np.intp, copy=False)
        require(gl.dtype.kind in 'iuf' and gh.dtype.kind in 'iuf' and np.all(np.isfinite(gl)) and np.all(np.isfinite(gh)) and np.all(gh >= gl), 'invalid gene bounds')
        require(np.unique(gid).size == self.g, 'gene IDs must be unique')
        require(np.all(gc == bc[gb]) and np.all(gl >= lo[gb]) and np.all(gh <= hi[gb]), 'gene incompatible with host bin')
        require(np.array_equal(np.bincount(gb, minlength=self.b), ng) and np.all((ng > 0) & (ng <= 25)), 'invalid bin_gene_counts')
        # No comparison of a prior bin's end to the next bin's start.
        self.order = np.lexsort((gid, gh, gl, gb))
        self.ind = np.r_[0, np.cumsum(ng, dtype=np.intp)]
        self.rows = np.arange(self.s)
        self.depth = np.zeros(self.s)
        # Canonical reduction even when tied coordinates and all gene axes are permuted.
        for a in range(0, self.g, 1024):
            ix = self.order[a:a+1024]
            for rr in batches(self.rows, len(ix), 512):
                mask, raw = self.m[np.ix_(rr, ix)], self.x[np.ix_(rr, ix)]
                observed = np.where(mask, raw, 0)
                require(not np.any(observed < 0), 'negative observed count')
                self.depth[rr] += observed.sum(axis=1, dtype=np.float64)
        self.spots, self.section = d['spot_ids'], d['section_ids']
        require(self.spots.shape == self.section.shape == (self.s,), 'invalid spot axes')
        self.xy = d['coordinates']
        self.valid = d['spatial_valid_mask'] if 'spatial_valid_mask' in d.files else np.ones(self.s, bool)
        require(self.xy.shape == (self.s,2) and self.xy.dtype.kind in 'iuf' and self.valid.shape == (self.s,) and self.valid.dtype == bool, 'invalid spatial inputs')
        self.im_xy, self.im_mask, self.im = (d[k] for k in ('image_coordinates','image_mask','image_rgb'))
        avail = d['image_available']
        require(avail.shape == () and avail.dtype == bool and self.im_xy.shape == (self.s,2) and self.im_xy.dtype.kind in 'iuf' and self.im_mask.shape == (self.s,) and self.im_mask.dtype == bool, 'invalid image inputs')
        require(self.im.ndim == 3 and self.im.shape[2] == 3 and self.im.dtype == np.uint8, 'invalid image_rgb')
        self.available = bool(avail)

    def profile(self, rows):
        p, support = np.zeros(self.g), np.zeros(self.g, np.int64)
        if not len(rows):
            return p, support
        dw = self.depth[rows, None]
        tile = max(1, min(512, 720000 // len(rows)))
        for a in range(0, self.g, tile):
            ix = self.order[a:a+tile]
            iy = np.ix_(rows, ix)
            mask = self.m[iy]
            counts = np.where(mask, self.x[iy], 0)
            z = counts / dw
            n = np.count_nonzero(mask, axis=0)
            mean = z.sum(axis=0) / np.maximum(n, 1)
            z[~mask] = np.nan
            med = nanmedian(z)
            p[ix] = np.where(med > 0, med, mean)
            support[ix] = n
        total = p[self.order].sum()
        if total > 0:
            p /= total
        return p, support

    def aggregate(self, rows, p):
        c = np.zeros((len(rows),self.b), np.float32)
        e = np.zeros_like(c)
        # a:assayed bins (regardless of profile support), e:positive profile mass or exposure.
        a = np.zeros(c.shape, bool)
        for loc in batches(np.arange(len(rows)), min(self.b, 100)*25, 384):
            rr = rows[loc]
            for b in range(0, self.b, 100):
                t = min(self.b, b+100)
                ix = self.order[self.ind[b]:self.ind[t]]
                start = self.ind[b:t]-self.ind[b]
                iy = np.ix_(rr, ix)
                m = self.m[iy]
                a[loc,b:t] = np.logical_or.reduceat(m, start, axis=1)
                m &= p[ix] > 0
                c[loc,b:t] = np.add.reduceat(np.where(m, self.x[iy], 0), start, axis=1, dtype=np.float64)
                e[loc,b:t] = np.add.reduceat(m*p[ix], start, axis=1)
            d = c[loc].sum(axis=1, dtype=np.float64)
            mass = e[loc].sum(axis=1, dtype=np.float64)
            e[loc] *= (d / np.maximum(mass, np.finfo(np.float32).tiny))[:,None]
        return c,e,a


def windows(br, size):
    return [(l,min(l+size,r),h) for h,(a,r) in enumerate(zip(br[:-1],br[1:])) for l in range(a,r,size)]


def broad(c, e, br, size=6):
    ws = windows(br, size)
    z = np.full((c.shape[0],len(ws)), np.nan, np.float32)
    for rr in batches(np.arange(len(c)), max(1,c.shape[1])):
        for j,(l,r,_) in enumerate(ws):
            # A missing bin never supplies evidence that two assayed flanks form a run.
            ee = e[rr,l:r]
            cc = c[rr,l:r]
            valid = np.all(ee > 0, axis=1)
            z[rr[valid],j] = np.log2((cc[valid].sum(axis=1)+.5)/(ee[valid].sum(axis=1)+.5))
    return z, ws


def views(br):
    # Alternate whole chromosomes; only a one-chromosome input needs a within-chromosome cut.
    q = np.zeros(br[-1], bool)
    for h,(l,r) in enumerate(zip(br[:-1],br[1:])):
        if h % 2:
            q[l:r] = True
    if len(br) == 2:
        q[br[-1]//2:] = True
    return q


def inferred_group(z, ws, br):
    n, w = z.shape
    if n < 16 or w < 4:
        return np.zeros(n,bool), 1
    view = views(br)
    v = np.array([view[l] == view[r-1] and view[l] for l,r,_ in ws])
    good = np.array([view[l] == view[r-1] for l,r,_ in ws])
    if min(np.sum(good & v),np.sum(good & ~v)) < 2:
        return np.zeros(n,bool), 1
    # Identify oriented signed-event groups independently in two genomic views.
    # Cross-fit the event and validate the second, unseen view on independent spot folds.
    predictions = np.full((n,2), -1, np.int8)
    for fi in (0,1):
        tr = np.arange(fi,n,2); te = np.arange(1-fi,n,2)
        for vi in (0,1):
            va = np.flatnonzero(good & (v == vi)); vb = np.flatnonzero(good & (v != vi))
            zz = z[np.ix_(tr,va)]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                lo, hi = np.nanquantile(zz,[.2,.8],axis=0)
            spread = np.where(np.isfinite(hi-lo),hi-lo,0.)
            j = int(np.argmax(spread))
            if spread[j] < .25:
                return np.zeros(n,bool), 2
            mid = .5*(hi[j]+lo[j]); jj = va[j]
            zz = z[:,jj]
            a = tr[np.isfinite(zz[tr]) & (zz[tr] <= mid)]
            b = tr[np.isfinite(zz[tr]) & (zz[tr] > mid)]
            ta = te[np.isfinite(zz[te]) & (zz[te] <= mid)]
            tb = te[np.isfinite(zz[te]) & (zz[te] > mid)]
            if min(len(a),len(b),len(ta),len(tb)) < 3:
                return np.zeros(n,bool), 2
            orient = []
            for ia,ib,idx in ((a,b,va),(a,b,vb),(ta,tb,vb)):
                ma = nanmedian(z[np.ix_(ia,idx)]); mb = nanmedian(z[np.ix_(ib,idx)])
                ok = np.isfinite(ma) & np.isfinite(mb)
                if np.sum(ok) < 2:
                    return np.zeros(n,bool), 1
                ma,mb = ma[ok],mb[ok]
                contrast = np.abs(ma-mb)
                if np.count_nonzero(contrast > .19) < 2:
                    return np.zeros(n,bool), 2
                iaa = np.sqrt(np.mean(np.minimum(np.abs(ma),1.)**2)); ibb = np.sqrt(np.mean(np.minimum(np.abs(mb),1.)**2))
                if min(iaa,ibb) > .62*max(iaa,ibb) or abs(iaa-ibb) < .055:
                    return np.zeros(n,bool), 3
                orient.append(iaa < ibb)
            if not (orient[0] == orient[1] == orient[2]):
                return np.zeros(n,bool), 3
            predictions[ta,vi] = int(orient[0]); predictions[tb,vi] = int(not orient[0])
    both = np.all(predictions >= 0,axis=1)
    low = np.all(predictions == 1,axis=1)
    high = np.all(predictions == 0,axis=1)
    if both.sum() < .6*n or (low.sum()+high.sum()) < .8*both.sum() or min(low.sum(),high.sum()) < 6:
        return np.zeros(n,bool), 3
    return low, 0


def calibrate(d, domain):
    good = domain[d.depth[domain] > 0]
    proposed = good[d.ref[good]]
    mode = bool(np.any(d.ref))
    used = np.empty(0,np.intp)
    fit = used
    reason = 1
    if len(proposed):
        p, _ = d.profile(proposed)
        used = proposed
        reason = 0
        if len(used) >= 5:
            c,e,a = d.aggregate(used,p)
            del a
            z,_ = broad(c,e,d.br)
            del c,e
            mid = nanmedian(z)
            residual = np.abs(z-mid)
            sig = np.maximum(.16, 2.8*1.4826*nanmedian(residual))
            hit = (residual > sig) & (np.abs(z) > .21)
            bad = np.sum(hit,axis=1) >= np.maximum(2, np.ceil(.12*np.sum(np.isfinite(z),axis=1)))
            if np.sum(~bad) >= max(2,(len(used)+1)//2):
                used = used[~bad]
            elif np.any(bad):
                reason = 4
        fit = used
    elif len(good):
        pilot,_ = d.profile(good)
        c,e,a = d.aggregate(good,pilot)
        del a
        z,ws = broad(c,e,d.br)
        del c,e
        dev = nanmedian(np.abs(z),axis=1)
        dev = np.where(np.isfinite(dev),dev,np.inf)
        keep = max(1,int(np.ceil(.8*len(good))))
        fit = good[np.argsort(dev,kind='stable')[:keep]]
        if not mode:
            # Re-evaluate departures from the trimmed virtual baseline, not a normal label.
            virtual,_ = d.profile(fit)
            c,e,a = d.aggregate(good,virtual)
            del a,z
            z,ws = broad(c,e,d.br)
            del c,e
            low,reason = inferred_group(z,ws,d.br)
            if np.any(low):
                used = good[low]
                fit = used
        proposed = good if not mode else proposed
    p,support = d.profile(fit)
    return p,support,used,fit,int(len(proposed)),reason


def noise(c,e,refs):
    # Empirical residual scatter. In-sample shrinkage is countered by a sparse/pooled floor.
    b = c.shape[1]
    raw = np.full(b,np.nan)
    disp = np.full(b,np.nan)
    for j in range(0,b, max(1,min(128,360000//max(1,len(refs))))):
        t = min(b,j+max(1,min(128,360000//max(1,len(refs)))))
        if len(refs) < 3:
            break
        cc,ee = c[refs,j:t],e[refs,j:t]
        ok = ee > 0
        n = ok.sum(axis=0)
        z = np.where(ok,np.log2((cc+.5)/(ee+.5)),np.nan)
        s = 1.4826*nanmedian(np.abs(z-nanmedian(z)))
        raw[j:t] = np.where(n >= 3,s,np.nan)
        pvar = nanmedian(np.where(ok,ee/((cc+.5)*LN2)**2,np.nan))
        disp[j:t] = np.where(n >= 3,np.clip(LN2**2*(s*s-pvar),0.,.25),np.nan)
    pool = float(np.nanmedian(raw[np.isfinite(raw)])) if np.any(np.isfinite(raw)) else .15
    ph = float(np.nanmedian(disp[np.isfinite(disp)])) if np.any(np.isfinite(disp)) else .01
    scatter = np.maximum(np.where(np.isfinite(raw),raw,pool),max(.085,.7*pool))
    phi = np.where(np.isfinite(disp),.6*disp+.4*ph,ph)
    return scatter,phi


def cna_map(c,e,call,br,scatter,phi):
    out = np.zeros(c.shape,np.float32)
    for rr in batches(np.arange(len(c)),c.shape[1]):
        for l,r in zip(br[:-1],br[1:]):
            ee = e[rr,l:r]; cc = c[rr,l:r]; ok = call[rr,l:r]
            v = (ee+phi[l:r]*ee**2)/((cc+.5)*LN2)**2
            w = np.where(ok,1./np.maximum(v,scatter[l:r]**2),0.)
            z = np.log2((cc+.5)/(ee+.5)); weighted = w*z
            num = weighted.copy(); den = w.copy(); reach = ok.copy()
            for j in (1,2):
                if r-l <= j:
                    break
                reach[:,:-j] = reach[:,:-j] & ok[:,j:]
                use = reach[:,:-j]
                k = 1./(1+j)
                num[:,:-j] += k*use*weighted[:,j:]; den[:,:-j] += k*use*w[:,j:]
                num[:,j:] += k*use*weighted[:,:-j]; den[:,j:] += k*use*w[:,:-j]
            zz = num/np.maximum(den,1e-20)
            tau = .48*scatter[l:r]
            out[rr,l:r] = np.where(ok,np.sign(zz)*np.maximum(0.,np.abs(zz)-tau),0.)
    return out


@dataclass
class Template:
    rate: np.ndarray
    breaks: list


def segment(c,e,br,scatter):
    # Greedy penalized Poisson deviance improvement, one globally best accepted cut at a time.
    support = e > 0
    rr = list(runs(support,br))
    rate = np.ones(e.size)
    rng = np.log(np.clip((c+.5)/(e+.5),.12,8.))
    ep = np.r_[0.,np.cumsum(e)]
    cp = np.r_[0.,np.cumsum(c)]
    def fitloss(cc,ee):
        return (cc+.5)*np.log((cc+.5)/(ee+.5))
    def proposal(l,r):
        if r-l < 4:
            return (0.,l)
        s = np.arange(l+2,r-1)
        cl,cr = cp[s]-cp[l],cp[r]-cp[s]
        el,er = ep[s]-ep[l],ep[r]-ep[s]
        diff = np.abs(np.log((cl+.5)/(el+.5))-np.log((cr+.5)/(er+.5)))
        bar = max(.11,.8*float(np.median(scatter[l:r]))*LN2)
        gain = fitloss(cl,el)+fitloss(cr,er)-fitloss(cl+cr,el+er)
        gain = np.where((diff >= bar) & (np.minimum(el,er) >= 15),gain,0.)
        at = int(np.argmax(gain))
        return (float(gain[at]),int(s[at]))
    queue = [proposal(l,r) for l,r in rr]
    for _ in range(16):
        if not queue:
            break
        k = max(range(len(queue)),key=lambda j:queue[j][0])
        g,s = queue[k]
        if g <= 2.5 + np.log(max(2,e.size)):
            break
        l,r = rr[k]; rr[k:k+1] = [(l,s),(s,r)]
        queue[k:k+1] = [proposal(l,s),proposal(s,r)]
    for l,r in rr:
        if r-l == 1:
            u = rng[l]
        else:
            u = np.log(np.clip((cp[r]-cp[l]+.5)/(ep[r]-ep[l]+.5),.12,8.))
        rate[l:r] = np.exp(u)
    if np.any(support):
        rate[support] /= np.average(rate[support],weights=e[support])
    return Template(rate,rr)


def pooling(c,e,rows,labels,k):
    cs,es = np.zeros((k,c.shape[1])), np.zeros((k,c.shape[1]))
    for ix in batches(np.arange(len(rows)),c.shape[1]):
        rr = rows[ix]
        for j in range(k):
            a = rr[labels[ix] == j]
            cs[j] += c[a].sum(axis=0,dtype=np.float64)
            es[j] += e[a].sum(axis=0,dtype=np.float64)
    return cs,es


def starts(c,e,rows,br,scatter):
    # Disjoint broad windows, signed high/low event tails, hierarchical supported splits.
    zero = np.zeros(len(rows),int)
    cc,ee = pooling(c,e,rows,zero,1)
    base = [segment(cc[0],ee[0],br,scatter)]
    if len(rows) < 8:
        return [base,None,None], (0,0,0)
    ws = windows(br,4)
    z = np.full((len(rows),len(ws)),np.nan,np.float32)
    for j,(l,r,_) in enumerate(ws):
        for ix in batches(np.arange(len(rows)),r-l,4096):
            rr = rows[ix]; xx = c[rr,l:r]; ex = e[rr,l:r]
            use = np.all(ex>0,axis=1) & (ex.sum(axis=1)>=12)
            z[ix[use],j] = np.log2((xx[use].sum(axis=1)+.5)/(ex[use].sum(axis=1)+.5))
    groups = zero.copy(); alt = [base,None,None]
    nmin = max(4,int(np.ceil(.025*len(rows))))
    tried = 0
    for k in range(1,4):
        best = None
        for a in range(k):
            idx = np.flatnonzero(groups==a)
            if len(idx) < 2*nmin:
                continue
            for b in range(len(ws)):
                values = z[idx,b]
                good = np.isfinite(values)
                if good.sum() < max(2*nmin,.8*len(idx)):
                    continue
                lo,hi = np.quantile(values[good],[.25,.75]); gap = hi-lo
                if gap < .27:
                    continue
                t = .5*(lo+hi)
                right = good & (values > t)
                if min(right.sum(),good.sum()-right.sum()) < nmin:
                    continue
                merit = gap*np.sqrt(min(right.sum(),good.sum()-right.sum())/len(rows))
                if best is None or merit > best[0]:
                    best = merit,idx[right]
        tried += 1
        if best is None:
            break
        groups[best[1]] = k
        cc,ee = pooling(c,e,rows,groups,k+1)
        tm = [segment(x,y,br,scatter) for x,y in zip(cc,ee)]
        if k == 1:
            alt[1] = tm
        else:
            alt[2] = tm
    return alt,(0, int(alt[1] is not None), tried)


def posterior(cc,ee,tm):
    # Conditional on the total in THIS view, not on the full row library size.
    n = len(cc); k = len(tm)
    logits = np.full((n,1+k*len(FRACTIONS)),-np.inf)
    logits[:,0] = 0. if not k else np.log(.5)
    if not k:
        return np.ones_like(logits), logits[:,0]
    et = ee.sum(axis=1)
    # Depth tempering limits pseudoreplication of correlated gene expression.
    ct = cc.sum(axis=1)
    temp = np.minimum(1.,np.sqrt(450./np.maximum(ct,1.)))
    for j,t in enumerate(tm):
        m = (ee@t.rate)/np.maximum(et,1e-30)
        rr = t.rate[None,:]/np.maximum(m[:,None],1e-10)
        for h,f in enumerate(FRACTIONS):
            q = np.maximum(1-f+f*rr,1e-12)
            logits[:,1+5*j+h] = np.sum(cc*np.log(q),axis=1)*temp+np.log(.5/(5*k))
    logits[ct<=0,1:] = -np.inf
    z = logsumexp(logits,axis=1)
    return np.exp(logits-z[:,None]),z


def masses(p,k):
    return np.column_stack((p[:,0],p[:,1:].reshape(len(p),k,5).sum(axis=2)))


def hard(p,k):
    q = masses(p,k)
    if not k:
        return np.full(len(p),-1,np.int32)
    j = np.argmax(q[:,1:],axis=1)+1
    top = q[np.arange(len(q)),j]
    q[np.arange(len(q)),j] = -1
    return np.where((top>=.66) & (top-np.max(q,axis=1)>=.23),j-1,-1).astype(np.int32)


@dataclass
class Stats:
    objective: float
    c: np.ndarray
    e: np.ndarray
    f: np.ndarray
    support: np.ndarray
    labels: np.ndarray


def sufficient(c,e,rows,tm):
    k = len(tm); b = c.shape[1]
    cp = np.zeros((k,b)); ep = cp.copy(); fsum = np.zeros((k,3)); sup = np.zeros(k)
    label = np.full(len(rows),-1,np.int32); obj = 0.
    for ii in batches(np.arange(len(rows)),b):
        cc = np.asarray(c[rows[ii]],np.float64); ee = np.asarray(e[rows[ii]],np.float64)
        p,z = posterior(cc,ee,tm)
        obj += float(z.sum())
        label[ii] = hard(p,k)
        et = np.maximum(ee.sum(axis=1),1e-30)
        temp = np.minimum(1.,np.sqrt(450./np.maximum(cc.sum(axis=1),1.)))
        for j,t in enumerate(tm):
            m = np.maximum((ee@t.rate)/et,1e-10)
            rr = t.rate[None,:]/m[:,None]
            sup[j] += p[:,1+5*j:6+5*j].sum()
            for h,f in enumerate(FRACTIONS):
                w = p[:,1+5*j+h]*temp
                u = cc*(f*rr/np.maximum(1-f+f*rr,1e-12))
                cp[j] += w@u
                ep[j] += (w*u.sum(axis=1)/(et*m))@ee
                fsum[j] += np.array([1.,f,f*f])*p[:,1+5*j+h].sum()
    return Stats(obj,cp,ep,fsum,sup,label)


def supported(tm,stats,n,scatter):
    ok = []
    for j,t in enumerate(tm):
        m = stats.e[j]>0
        if not np.any(m) or np.sum(stats.labels==j) < max(3,int(np.ceil(.015*n))):
            continue
        z = np.log2(t.rate[m]); z -= np.median(z)
        if np.count_nonzero(np.abs(z)>np.maximum(.12,.72*scatter[m])) < 2:
            continue
        duplicate = False
        for k in ok:
            x = m & (stats.e[k]>0)
            if x.sum() >= 2:
                delta = np.log2(t.rate[x]/tm[k].rate[x]); delta -= np.median(delta)
                if np.sqrt(np.mean(delta**2)) < .07:
                    duplicate = True
        if not duplicate:
            ok.append(j)
    return ok


def fit_start(c,e,rows,tm,br,scatter):
    old = sufficient(c,e,rows,tm)
    best,bstat = tm,old
    for _ in range(3):
        new = [segment(x,y,br,scatter) for x,y in zip(old.c,old.e)]
        stat = sufficient(c,e,rows,new)
        if stat.objective <= old.objective+1e-5*max(1,len(rows)):
            break
        best,bstat = new,stat
        old = stat
    return best,bstat


def eligible_rows(c,e,rows,v):
    out = []
    if min(int(v.sum()),int((~v).sum())) < 2:
        return np.empty(0,np.intp)
    for rr in batches(rows,c.shape[1]):
        cc,ee = c[rr],e[rr]
        ok = np.ones(len(rr),bool)
        for m in (v,~v):
            ok &= ((ee[:,m]>0).sum(axis=1)>=2) & (cc[:,m].sum(axis=1)>=8)
        out.extend(rr[ok].tolist())
    return np.asarray(out,dtype=np.intp)


def predictive(c,e,rows,assign,tm):
    ai,si = np.flatnonzero(assign), np.flatnonzero(~assign)
    scores = np.zeros(len(rows)); labels = np.full(len(rows),-1,np.int32)
    confidence = np.ones(len(rows))
    for ii in batches(np.arange(len(rows)),c.shape[1]):
        a = rows[ii]
        ca,ea = c[np.ix_(a,ai)].astype(np.float64),e[np.ix_(a,ai)].astype(np.float64)
        cs,es = c[np.ix_(a,si)].astype(np.float64),e[np.ix_(a,si)].astype(np.float64)
        p,_ = posterior(ca,ea,[Template(t.rate[ai],[]) for t in tm])
        labels[ii] = hard(p,len(tm))
        confidence[ii] = np.max(masses(p,len(tm)),axis=1)
        et = np.maximum(es.sum(axis=1),1e-30)
        mix = np.broadcast_to(p[:,0,None],es.shape).copy()
        for j,t in enumerate(tm):
            r = t.rate[si]; m = np.maximum((es@r)/et,1e-10)
            pp = p[:,1+5*j:6+5*j]
            fw = pp@FRACTIONS
            mix += (pp.sum(axis=1)-fw)[:,None]+(fw/m)[:,None]*r
        scores[ii] = (cs*np.log(np.maximum(mix,1e-12))).sum(axis=1)/np.maximum(cs.sum(axis=1),1.)
    return scores,labels,confidence


class FrozenControl:
    def __init__(self):
        self.sums = np.zeros(3, dtype=float)
        self.count = np.zeros(3, dtype=np.int64)
        self.folds = np.zeros(3, dtype=np.int64)
        self.attempts = 0
        self.failures = 0


def comparison(d,v,control=None):
    if control is None:
        control = FrozenControl()
    observations = np.zeros((2,3))
    count = np.zeros(3,np.int64)
    diff = np.zeros(3,np.int64)
    sumchange = np.zeros(3)
    attempted = 0
    for fold in (0,1):
        train = d.rows[fold::2]
        test = d.rows[1-fold::2]
        p,_,anchor,fit,_,_ = calibrate(d,train)
        if not len(anchor):
            return observations,count,diff,sumchange,False,attempted
        c,e,a = d.aggregate(d.rows,p)
        del a
        held = eligible_rows(c,e,test,v)
        tr = train[~np.isin(train,anchor) & (d.depth[train]>0)]
        if len(held)<4 or len(tr)<6:
            return observations,count,diff,sumchange,False,attempted
        scatter,_ = noise(c,e,fit)
        initial,_ = starts(c,e,tr,d.br,scatter)
        for ix,tm in enumerate(initial):
            if tm is None:
                continue
            # Score the frozen control on both held views before testing refit support.
            frozen = [(block, *predictive(c,e,held,block,tm)) for block in (v,~v)]
            control.sums[ix] += sum(a0.sum() for _,a0,_,_ in frozen)
            control.count[ix] += 2*len(held)
            control.folds[ix] += 1
            tuned,st = fit_start(c,e,tr,tm,d.br,scatter)
            if len(tm)>1:
                attempted += len(tm)-1
                control.attempts += 1
                if len(supported(tuned,st,len(tr),scatter)) != len(tuned):
                    control.failures += 1
                    continue
            for block,a0,l0,p0 in frozen:
                a1,l1,p1 = predictive(c,e,held,block,tuned)
                observations[:,ix] += [a0.sum(),a1.sum()]
                count[ix] += len(held)
                diff[ix] += np.sum((l0!=l1) | (np.abs(p0-p1)>.02))
                sumchange[ix] += np.abs(a1-a0).sum()
        del c,e
    return observations,count,diff,sumchange,True,attempted


def build_tree(x):
    # Average linkage from relative CNA leaves. Increasing node number is postorder.
    k = len(x); active = [[i] for i in range(k)]; nodes = list(range(k)); edge = []
    dist = np.mean((x[:,None,:]-x[None,:,:])**2,axis=2)
    while len(nodes)>1:
        i,j = min(((i,j) for i in range(len(nodes)) for j in range(i+1,len(nodes))),key=lambda v:dist[np.ix_(active[v[0]],active[v[1]])].mean())
        u = k+len(edge)//2
        edge.extend([(u,nodes[i]),(u,nodes[j])]); active[i] += active[j]; nodes[i] = u
        del active[j],nodes[j]
    edge.append((2*k-1,nodes[0]))
    return edge


def history_fit(tm,stat,scatter,br):
    k = len(tm)
    answer = np.full(k,np.nan)
    if not k:
        return answer
    masks = stat.e >= 4
    # Fit a joint history only where every clone contributes. Otherwise eligible
    # individual leaves may have singleton fits, not branch-vs-trunk interpretations.
    def one(ids):
        m = len(ids)
        ok = np.all(masks[ids],axis=0)
        breaks = sorted(set(br.tolist()) | {int(v) for i in ids for ab in tm[i].breaks for v in ab})
        eligible = np.sum(masks[ids],axis=1)
        if np.min(eligible)<6:
            return None
        candidates = []
        for l,r in runs(ok,breaks):
            weight = float(np.min(stat.e[ids,l:r].sum(axis=1)))
            if weight >= 16:
                candidates.append((l,r,weight))
        seg = sorted(sorted(candidates,key=lambda p:(-p[2],p[0]))[:48])
        represented = sum(r-l for l,r,_ in seg)
        retained = represented/np.maximum(eligible,1)
        if len(seg)<3 or np.min(retained)<.60:
            return None
        x = np.zeros((m,len(seg))); err = x.copy(); weights = np.array([r-l for l,r,_ in seg],float)
        for i,j in enumerate(ids):
            f0,f1,f2 = stat.f[j]
            ef = f1/max(f0,1e-10)
            vf = max(0.,f2/max(f0,1e-10)-ef**2)
            for h,(l,r,_) in enumerate(seg):
                c0 = stat.c[j,l:r].sum(); e0 = stat.e[j,l:r].sum()
                x[i,h] = np.log2((c0+.5)/(e0+.5))
                err[i,h] = np.sqrt(max(.105,float(np.median(scatter[l:r]))/np.sqrt(max(1.,min(r-l,4))))**2 + 1./((c0+.5)*LN2**2) + (.35*np.sqrt(vf)/max(ef,.2))**2 + (.22*(1-retained[i]))**2)
            x[i] -= np.average(x[i],weights=weights)
        if np.any(np.sqrt(np.average(x*x,axis=1,weights=weights)) < .14):
            return None
        edge = build_tree(x)
        root = 2*m-1
        target = [-1,len(edge)-1]+([j for j,(_,b) in enumerate(edge) if b<m] if m>1 else [])
        anc = []
        for t in target:
            lineage = np.zeros(m,bool)
            if t>=0:
                clade = {edge[t][1]}
                for a,b in reversed(edge):
                    if a in clade:
                        clade.add(b)
                for a in clade:
                    if a<m:
                        lineage[a] = True
            anc.append(lineage)
        states = np.arange(9)
        # Floor at near-deletion residual RNA; not an absolute expression prediction.
        pred = np.log2(np.maximum(states,.16)[None,:]/SCALES[:,None])
        em = .5*((x[:,None,:,None]-pred[None,:,None,:])/err[:,None,:,None])**2
        dt0 = np.abs(states[:,None]-states[None,:]); dt1 = np.abs(2*states[:,None]-states[None,:])
        transition = [np.where(dt0<=4,.52*dt0,np.inf),np.where(dt1<=4,.52*dt1,np.inf)]
        def dp(choice,t,pure):
            work = np.zeros((2*m,len(seg),9))
            for j,u in enumerate(choice):
                work[j] = em[j,u]
            for h,(a,b) in enumerate(edge):
                cost = transition[int(h==t)]
                cost = np.where(np.isfinite(cost),0.,cost) if pure else cost
                work[a] += np.min(work[b][:,None,:]+cost[None,:,:],axis=2)
            return float(work[root,:,2].sum())
        def prof(t,pure):
            choice = np.full(m,1 if t<0 else 4,int)
            last = None
            for _ in range(2):
                for j in range(m):
                    vals = np.empty(7)
                    for s in range(7):
                        choice[j] = s
                        vals[s] = dp(choice,t,pure)
                    choice[j] = int(np.argmin(vals))
                last = choice.copy()
            center = dp(last,t,pure)
            # Integrate each conditional scale slice about the coordinate fit.
            correction = 0.
            for j in range(m):
                q = last.copy()
                vals = []
                for s in range(7):
                    q[j] = s
                    vals.append(dp(q,t,pure))
                correction += -logsumexp(center-np.asarray(vals))+np.log(7.)
            return center+correction
        penalty = np.array([prof(t,False) for t in target]); pure = np.array([prof(t,True) for t in target])
        prior = np.r_[.5,np.full(len(target)-1,.5/(len(target)-1))]
        l = np.log(prior)-penalty
        mass = np.exp(l-logsumexp(l))
        anc = np.asarray(anc)
        probability = anc.T@mass
        for j in range(m):
            has = anc[:,j]
            # Penalty-independent support must agree in sign; identical relative
            # emissions do not identify history just because paths have unequal costs.
            delta = np.min(pure[~has])-np.min(pure[has])
            if abs(delta)<1.7 or delta*(probability[j]-.5)<=0:
                probability[j] = .5
            else:
                probability[j] = .5+(probability[j]-.5)*min(1.,np.min(retained))
        return np.clip(probability,0.,1.)
    joint = one(list(range(k)))
    if joint is not None:
        return joint
    if k>1:
        for j in range(k):
            s = one([j])
            if s is not None:
                answer[j] = s[0]
    return answer


def features(d):
    z = np.full((d.s,12),np.nan,np.float32)
    if not d.available or not d.im.size:
        return z
    ysize,xsize = d.im.shape[:2]
    for i in np.flatnonzero(d.im_mask & d.valid):
        x,y = d.im_xy[i]
        if not np.isfinite(x) or not np.isfinite(y) or not (0<=x<xsize and 0<=y<ysize):
            continue
        x,y = int(x),int(y)
        f = []
        for rad in (7,19):
            a,b = max(0,y-rad),min(ysize,y+rad+1); l,r = max(0,x-rad),min(xsize,x+rad+1)
            if min(b-a,r-l)<rad+1:
                break
            od = -np.log((d.im[a:b,l:r].astype(np.float32)+1.)/256.)
            tissue = od.mean(axis=2)>.11
            if tissue.sum()<max(12,.15*tissue.size):
                break
            h = np.maximum(0.,od@np.array([.62,.72,.30],np.float32)-.4*od[:,:,0]); g = od[:,:,0]-od[:,:,2]
            dh = np.abs(np.diff(h,axis=1)); adjacent = tissue[:,1:] & tissue[:,:-1]
            f.extend([np.mean(h[tissue]),np.std(h[tissue]),np.mean(g[tissue]),np.std(g[tissue]),np.mean(dh[adjacent]) if adjacent.any() else 0.,np.mean(tissue)])
        if len(f)==12:
            z[i] = f
    return z


def morphology(d,out,call,report):
    final = out.copy()
    z = features(d); valid = d.valid & np.all(np.isfinite(d.xy),axis=1)
    nimg = 0; changed = 0; shuffled = 0; eligible = 0; diff = 0.; sd = 0.
    graph_rows = graph_changed = 0
    for section in np.unique(d.section):
        rows = np.flatnonzero((d.section==section)&valid)
        if len(rows)<2:
            continue
        xy = np.asarray(d.xy[rows],float)
        kd = cKDTree(xy)
        distance,idx = kd.query(xy,k=min(9,len(rows)),workers=1)
        first = distance[:,1]
        scale = np.median(first[first>0]) if np.any(first>0) else 1.
        feats = z[rows].copy(); good = np.all(np.isfinite(feats),axis=1)
        nimg += int(good.sum())
        sh = feats.copy()
        if np.any(good):
            med = np.median(feats[good],axis=0)
            ds = np.maximum(.06,1.4826*np.median(np.abs(feats[good]-med),axis=0))
            feats[good] = (feats[good]-med)/ds
            sh[good] = np.roll(feats[good],max(1,int(good.sum())//3),axis=0)
        for j,i in enumerate(rows):
            # The ninth distance bounds the eighth nonself distance, even
            # when the query omits self at a tie. Retrieve the entire cutoff tie.
            cutoff = min(distance[j,-1], 2.5*scale)
            neigh = np.asarray(kd.query_ball_point(xy[j], np.nextafter(cutoff,np.inf)), dtype=np.intp)
            neigh = neigh[neigh != j]
            dx = xy[neigh]-xy[j]
            dist = np.sqrt(np.sum(dx*dx,axis=1))
            within = dist <= 2.5*scale
            neigh,dist = neigh[within],dist[within]
            order = np.lexsort((rows[neigh],dist))[:8]
            neigh,dist = neigh[order],dist[order]
            if report:
                graph_rows += 1
                legacy = idx[j,(idx[j]!=j)&(distance[j]<=2.5*scale)]
                graph_changed += int(not np.array_equal(np.sort(neigh),np.sort(legacy)))
            if not len(neigh) or not call[i].any():
                continue
            n = rows[neigh]; joint = call[n] & call[i]
            delta = out[n]-out[i]; tot = joint.sum(axis=1)
            rm = np.sqrt(np.sum(joint*delta**2,axis=1)/np.maximum(tot,1))
            base = np.exp(-.5*(dist/max(scale,1e-12))**2-(rm/.32)**2)*(tot>0)
            ww = base[:,None]*joint*np.exp(-np.abs(delta)/.37)
            use = good[j] & good[neigh]
            aa = np.ones(len(n)); ss = aa.copy()
            aa[use] = .22+.78*np.exp(-.6*np.mean((feats[neigh[use]]-feats[j])**2,axis=1))
            ss[use] = .22+.78*np.exp(-.6*np.mean((sh[neigh[use]]-sh[j])**2,axis=1))
            def update(f):
                w = f[:,None]*ww
                # Unit self-loop keeps unsupported/poorly supported updates small.
                return .21*np.sum(w*delta,axis=0)/(1.+np.sum(w,axis=0))
            step = update(aa)
            final[i] = out[i]+step
            bins = np.any(ww>0,axis=0)
            eligible += int(bins.sum())
            if report and np.any(use):
                u0 = update(np.ones(len(n)))
                da = np.abs(final[i]-(out[i]+u0)); ds0 = np.abs((out[i]+update(ss))-(out[i]+u0))
                changed += int(np.count_nonzero(da>1e-7)); shuffled += int(np.count_nonzero(ds0>1e-7))
                diff += float(da.sum()); sd += float(ds0.sum())
    if report:
        diag('intervention',8,selected=graph_changed,eligible=graph_rows,changed=graph_changed)
        diag('branch_coverage',5,selected=nimg,eligible=int(valid.sum()))
        diag('intervention',5,selected=changed,eligible=eligible,changed=changed,mean_absolute_change=diff/max(eligible,1))
        diag('intervention',6,selected=shuffled,eligible=eligible,changed=shuffled,mean_absolute_change=sd/max(eligible,1))
    return final


def estimate(d, refit=True, report=True):
    p,gs,used,fit,nprop,reason = calibrate(d,d.rows)
    refs = np.zeros(d.s,bool); refs[used] = True
    v = views(d.br)
    # Define eligibility before any fitting, then release C/E before cross-fit calibration.
    c,e,assay = d.aggregate(d.rows,p)
    nonref = d.rows[~refs & (d.depth>0)]
    elrows = eligible_rows(c,e,nonref,v) if len(used) else np.empty(0,np.intp)
    eligible = len(used)>0 and min(np.sum(elrows%2==0),np.sum(elrows%2==1))>=4
    scatter,phi = noise(c,e,fit)
    for rr in batches(d.rows,d.b):
        assay[rr] &= e[rr]>0
    rawmap = cna_map(c,e,assay,d.br,scatter,phi)
    if report:
        med = float(np.median(p)) if len(p) else 0.
        diag('baseline',0,reference_count=int(len(used)),genes=int(d.g),median=med,mad=float(np.median(np.abs(p-med))) if len(p) else 0.,zero_genes=int(np.sum((p==0)&(gs>0))))
        diag('intervention',1 if np.any(d.ref) else 2,eligible=nprop,selected=int(len(used)),changed=int(len(proposed_removed(d,used))) if np.any(d.ref) else int(len(used)),statistic_median=reason)
    del c,e
    gain = count = delta = absolute = None
    complete = False
    split_attempts = 0
    control = FrozenControl()
    if eligible:
        sums,count,delta,absolute,complete,split_attempts = comparison(d,v,control)
        gain = sums/np.maximum(count,1)
    frozen_ready = bool(control.folds[0]==2 and control.count[0]>0)
    frozen_gain = control.sums/np.maximum(control.count,1)
    labels = np.full(d.s,-1,np.int32)
    ids = np.empty(0,np.int32); wgd = np.empty(0,np.float32)
    tried = accepted = changed = nassigned = 0
    pick = 0
    compared = bool(complete and count[0]>0)
    if len(used) and len(nonref)>=4:
        c,e,a = d.aggregate(d.rows,p)
        del a
        init,trials = starts(c,e,nonref,d.br,scatter)
        tried = trials[2]
        paired_pick = False
        if frozen_ready:
            possible = [j for j in range(3) if init[j] is not None and control.folds[j]==2 and control.count[j]==control.count[0]]
            # Start selection is frozen-only. A failed refit cannot remove its control.
            pick = max(possible,key=lambda j:frozen_gain[j]-.0015*(len(init[j])-1),default=-1)
            if pick>=0:
                paired_pick = bool(compared and count[pick]==control.count[pick])
                if frozen_gain[pick] <= 0. and (not paired_pick or gain[1,pick] <= 0.):
                    pick = -1
        if pick>=0 and init[pick] is not None:
            initial = init[pick]; base = sufficient(c,e,nonref,initial)
            tuned,after = fit_start(c,e,nonref,initial,d.br,scatter)
            use_refit = refit and ((paired_pick and gain[1,pick]>gain[0,pick]+.00015) or (not frozen_ready and not compared and len(initial)==1 and after.objective>base.objective))
            changed = int(np.count_nonzero(after.labels!=base.labels)) if use_refit else 0
            tm,st = (tuned,after) if use_refit else (initial,base)
            keep = supported(tm,st,len(nonref),scatter)
            # Merge/drop unsupported components and recompute memberships using the smaller model.
            for _ in range(4):
                if len(keep)==len(tm):
                    break
                tm = [tm[j] for j in keep]
                st = sufficient(c,e,nonref,tm)
                keep = supported(tm,st,len(nonref),scatter)
            labels[nonref] = st.labels
            ids = np.arange(len(tm),dtype=np.int32)
            wgd = history_fit(tm,st,scatter,d.br).astype(np.float32)
            nassigned = int(np.count_nonzero(labels>=0)); accepted = max(0,len(tm)-1)
        del c,e
    if report:
        # When the frozen winner has no full pair, report the complete one-clone pair, not a partial gain.
        audit = (pick if pick>=0 and compared and count[pick]==control.count[pick] else 0)
        diag('branch_coverage',7,selected=control.failures,eligible=control.attempts)
        cv = dict(eligible=int(eligible),selected=int(compared),changed=int(compared and delta[audit]>0))
        if compared:
            cv['statistic_median'] = float(gain[1,audit]-gain[0,audit])
            cv['mean_absolute_change'] = float(absolute[audit]/count[audit])
        diag('intervention',3,**cv)
        diag('branch_coverage',3,selected=int(count[audit]) if compared else 0,eligible=int(2*len(elrows)),reference_depth=int(len(used)))
        diag('branch_coverage',4,selected=int(accepted),eligible=int(tried),reference_depth=int(split_attempts))
        diag('intervention',4,eligible=int(len(nonref)),selected=nassigned,changed=min(changed,nassigned),threshold=.66)
    # Invariance: no clone or history result enters the spatial/CNA update.
    rel = morphology(d,rawmap,assay,report)
    return dict(relative_cna=rel,callable_mask=assay,clone_labels=labels,wgd_clone_ids=ids,wgd_score=wgd,normal_reference_mask=refs)


def proposed_removed(d,used):
    return np.setdiff1d(d.rows[d.ref & (d.depth>0)],used,assume_unique=True)


def main(argv=None):
    cli = argparse.ArgumentParser()
    cli.add_argument('--input',required=True)
    cli.add_argument('--output',required=True)
    args = cli.parse_args(argv)
    try:
        with np.load(args.input,allow_pickle=False) as archive:
            d = Data(archive)
        result = estimate(d)
        r,m = result['relative_cna'],result['callable_mask']
        labels,ids,w = result['clone_labels'],result['wgd_clone_ids'],result['wgd_score']
        n = result['normal_reference_mask']
        require(r.shape==m.shape==(d.s,d.b) and labels.shape==n.shape==(d.s,) and ids.shape==w.shape, 'invalid output axes')
        require(np.array_equal(np.unique(labels[labels>=0]),ids) and np.all(labels[n]<0), 'invalid clone/reference domain')
        require(not len(ids) or n.any(), 'nonempty histories without a used anchor')
        require(np.all(np.isnan(w)|((w>=0)&(w<=1))), 'invalid history probability')
        for rr in batches(d.rows,d.b):
            require(np.all(np.isfinite(r[rr])), 'nonfinite CNA output')
        np.savez_compressed(args.output,**result)
    except (ValueError,TypeError,KeyError,OSError) as e:
        print(f'input or output rejected: {e}',file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
