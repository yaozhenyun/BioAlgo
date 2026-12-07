import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import argparse
import hashlib
import itertools
import json
import math
import warnings
from collections import defaultdict
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom

F = np.array([.35, .65, 1.])
FP = np.array([.25, .5, .25])
LN2 = math.log(2)
STRUCTURED_REPORTS = ContextVar('structured_reports', default=True)


def report(stage, mechanism_id, **kw):
    if STRUCTURED_REPORTS.get():
        print('[bioalgo-diagnostic] ' + json.dumps(dict(stage=stage, mechanism_id=mechanism_id, **kw), allow_nan=False))


def track(**kw):
    print('[event-refit] ' + json.dumps(kw, allow_nan=False))


def h64(value, salt='row'):
    b = value if isinstance(value, bytes) else str(value).encode('utf-8', 'surrogatepass')
    return int.from_bytes(hashlib.blake2b(b, digest_size=8, person=('ev1-' + salt).encode()).digest(), 'little')


def nzruns(mask):
    z = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(z[::2].tolist(), z[1::2].tolist())


def tiles(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i:i+size]


def medcols(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(x, axis=0)


class Assay:
    def __init__(self, archive, load_stats):
        self.archive = archive
        self.names = set(archive.files)
        self.count = self.read('counts')
        load_stats['count_bytes'] = int(self.count.nbytes)
        self.mask = self.read('count_mask')
        load_stats['count_mask_bytes'] = int(self.mask.nbytes)
        self.S, self.G = self.count.shape
        self.B = len(self.read('bin_ids'))
        bc = self.read('bin_chromosomes')
        self.cuts = np.r_[0, 1 + np.flatnonzero(bc[1:] != bc[:-1]), self.B] if self.B else np.array([0])
        self.runs = list(zip(self.cuts[:-1].tolist(), self.cuts[1:].tolist()))
        self.chrindex = np.repeat(np.arange(len(self.runs)), np.diff(self.cuts))
        mapping = self.read('gene_to_bin')
        self.order = np.lexsort((self.read('gene_ids'), mapping))
        self.bin = mapping[self.order].astype(np.intp)
        self.gtiles = []
        for a in range(0, self.G, 2048):
            g = self.order[a:a+2048]
            b = self.bin[a:a+2048]
            ix = np.r_[0, 1 + np.flatnonzero(b[1:] != b[:-1])]
            self.gtiles.append((g, ix, b[ix]))
        self.flags = np.asarray(self.read('reference_mask'), dtype=bool)
        self.hash = np.fromiter((h64(s) for s in self.read('spot_ids')), dtype=np.uint64, count=self.S)
        sec, self.section = np.unique(self.read('section_ids'), return_inverse=True)
        self.section_order = sorted(range(len(sec)), key=lambda j: (h64(sec[j], 'section'), j))
        self.srank = {s: j for j, s in enumerate(self.section_order)}
        self.image_on = 'image_available' in self.names and bool(self.read('image_available').item())
        self.xy, self.valid = None, np.zeros(self.S, dtype=bool)
        if self.image_on:
            self.xy = self.read('coordinates')
            self.valid = np.isfinite(self.xy).all(axis=1)
            if 'spatial_valid_mask' in self.names:
                self.valid &= self.read('spatial_valid_mask')
        self.chunk = min(32, max(1, 65536 // max(1, self.B)))
        self.windows = []
        for width in (4, 16):
            win = [(a, min(a+width, h)) for l, h in self.runs for a in range(l, h, width)]
            self.windows.append(win)
        panel = [w if len(w) <= 128 else [w[((2*j+1)*len(w))//256] for j in range(128)] for w in self.windows]
        self.widths = (slice(0, len(panel[0])), slice(len(panel[0]), len(panel[0])+len(panel[1])))
        w = np.asarray(panel[0]+panel[1], dtype=np.intp).reshape(-1, 2)
        self.lo, self.hi = w.T
        self.Y = self.map('counts_bin', (self.S, self.B), 'f8')
        self.N = self.map('n_bin', (self.S, self.B), 'u1')
        self.depth = np.zeros(self.S)
        self.ng = np.zeros(self.S)
        for a in range(0, self.S, self.chunk):
            rows = np.arange(a, min(a+self.chunk, self.S))
            y = np.zeros((len(rows), self.B))
            n = np.zeros_like(y, dtype=np.uint8)
            for g, ix, b in self.gtiles:
                m = self.mask[np.ix_(rows, g)]
                y[:, b] += np.add.reduceat(np.where(m, self.count[np.ix_(rows, g)], 0), ix, axis=1, dtype=np.float64)
                n[:, b] += np.add.reduceat(m, ix, axis=1, dtype=np.uint8)
            self.Y[rows], self.N[rows] = y, n
            self.depth[rows], self.ng[rows] = y.sum(axis=1), n.sum(axis=1)
        self.pos = self.depth > 0

    def read(self, name):
        arr = self.archive[name]
        arr.setflags(write=False)
        return arr

    def map(self, name, shape, dtype):
        return np.zeros(shape, dtype=dtype)

    def ordered(self, rows):
        rows = np.asarray(rows, dtype=np.intp)
        return rows[np.lexsort((rows, self.hash[rows]))]

    def exposure(self, rows, rate):
        a = np.zeros((len(rows), self.B))
        for g, ix, b in self.gtiles:
            a[:, b] += np.add.reduceat(self.mask[np.ix_(rows, g)] * rate[g], ix, axis=1)
        mass = a.sum(axis=1)
        a *= np.divide(self.depth[rows], mass, out=np.zeros(len(rows)), where=mass>0)[:, None]
        return a

    def features(self, y, e):
        yp = np.pad(np.cumsum(y, axis=1), ((0,0),(1,0)))
        ep = np.pad(np.cumsum(e, axis=1), ((0,0),(1,0)))
        u = yp[:,self.hi]-yp[:,self.lo]
        v = ep[:,self.hi]-ep[:,self.lo]
        return np.where(v >= 8, np.clip(np.log2((u+1)/(v+1)), -3, 3), np.nan)

    def get_features(self, rows, rate):
        x = np.empty((len(rows), len(self.lo)))
        for j in range(0,len(rows),self.chunk):
            r = rows[j:j+self.chunk]
            x[j:j+len(r)] = self.features(self.Y[r], self.exposure(r, rate))
        return x


def folds(A, cross):
    if cross:
        if len(A.section_order) < 2:
            return None, None, 'unavailable_no_eligible_pair'
        # Designate the two roles before consulting reference flags or depth.
        train, held = A.section_order[:2]
        scope = A.section == train
        r = A.ordered(np.flatnonzero(scope & ~A.flags))[:1024]
        if len(r) < 2:
            return None, None, 'unavailable_insufficient_training_rows'
        held_rows = A.ordered(np.flatnonzero((A.section == held) & ~A.flags))[:512]
        # Keep the transfer training fit even if confirmation is unavailable.
        if len(held_rows) < 2:
            held_rows = held_rows[:0]
        return (r[::2], r[1::2], held_rows), scope, 'train_section_to_disjoint_section'
    # Reserve roles from metadata before inspecting either half of a count.
    pools = defaultdict(list)
    for i in A.ordered(np.flatnonzero(~A.flags)):
        pools[int(A.section[i])].append(i)
    held_rows = None
    scope = np.ones(A.S,dtype=bool)
    flagged = set(A.section[A.flags])
    available = sum(map(len,pools.values()))
    for s in A.section_order:
        n = len(pools[s])
        if n>=24 and available-n>=48 and s not in flagged:
            held_rows = np.asarray(pools.pop(s)[:512],dtype=np.intp)
            scope = A.section!=s
            break
    sample = []
    live = [iter(pools[s]) for s in A.section_order if pools[s]]
    while live and len(sample) < 1536:
        nxt = []
        for it in live:
            i = next(it, None)
            if i is not None:
                sample.append(i)
                nxt.append(it)
                if len(sample) == 1536:
                    break
        live = nxt
    panel = A.ordered(sample)
    roles = 3 if held_rows is None else 2
    groups = [[] for _ in range(roles)]
    if len(panel):
        selected = defaultdict(list)
        for i in panel:
            selected[int(A.section[i])].append(i)
        for s, rr in selected.items():
            rr = np.array(rr, dtype=np.intp)
            r = rr[A.valid[rr]]
            leaves = [r] if len(r) else []
            while len(leaves) < 8 and any(len(v)>1 for v in leaves):
                j = min(range(len(leaves)), key=lambda j: (-len(leaves[j]), A.xy[leaves[j],0].min(), int(A.hash[leaves[j]].min())))
                v = leaves.pop(j)
                xy = A.xy[v].astype(np.float64)
                # Scaling within axis calculation avoids overflowing finite coordinates.
                scale = max(1., float(np.max(np.abs(xy))))
                axis = int(np.argmax(np.ptp(xy/scale, axis=0)))
                v = v[np.lexsort((v, A.hash[v], xy[:,axis]))]
                a, b = np.array_split(v, 2)
                leaves.extend([a,b])
            leaves.sort(key=lambda v: (h64(int(A.hash[v].min()), 'leaf'), int(v.min())))
            offset = A.srank[s] % roles
            for j, v in enumerate(leaves):
                groups[(j+offset)%roles].extend(v)
            for j, v in enumerate(rr[~A.valid[rr]]):
                groups[(j+offset)%roles].append(v)
    if not all(groups):
        split = tuple(panel[j::roles][:512] for j in range(roles))
        name = 'disjoint_spot_blocks_hash'
    else:
        split = tuple(A.ordered(g)[:512] for g in groups)
        name = 'disjoint_spatial_blocks_and_missing_coordinate_hash'
    if held_rows is not None:
        return (*split,held_rows), scope, 'held_section_confirmation'
    return split, scope, name


def rna_dist(x, blocks):
    n = len(x)
    val = np.zeros((n,n))
    num = np.zeros((n,n), dtype=np.uint8)
    for block in blocks:
        v = x[:,block]
        for i in range(n):
            z = v-v[i]
            m = np.isfinite(z)
            c = m.sum(axis=1)
            d = np.sum(np.where(m, z, 0.)**2, axis=1)
            val[i] += np.divide(d,c,out=np.zeros(n),where=c>0)
            num[i] += c>0
    return np.divide(val, num, out=np.full_like(val,np.nan),where=num>0)


def scaled(d):
    v = d[np.isfinite(d) & (d>0)]
    return d/(np.median(v) if len(v) else 1.)


def cuts2(D, group):
    g = np.asarray(sorted(group), dtype=np.intp)
    if len(g)<12:
        return []
    ok = np.isfinite(D[np.ix_(g,g)])
    piv = g[ok.any(axis=1)]
    if not len(piv):
        return []
    ans = []
    def far(p):
        d = D[p,g]
        mask = np.isfinite(d)
        if not mask.any():
            return None
        if np.max(d[mask]) <= 0:
            return None
        return int(g[np.argmax(np.where(mask,d,-np.inf))])
    for p in (piv[0],piv[len(piv)//2]):
        a = far(p)
        b = far(a) if a is not None else None
        if b is None:
            continue
        if a>b:
            a,b=b,a
        da, db = D[a,g], D[b,g]
        aa, bb = np.isfinite(da), np.isfinite(db)
        left = aa & (~bb | (da<=db))
        sides = tuple(sorted((tuple(g[left]),tuple(g[~left & bb]))))
        if min(map(len,sides))>=6 and sides not in ans:
            ans.append(sides)
    return ans


def rate_sums(A, rows):
    sums, ct = np.zeros(A.G), np.zeros(A.G)
    for r in tiles(rows,32):
        f = A.ng[r]/A.depth[r]
        for g, _, _ in A.gtiles:
            m = A.mask[np.ix_(r,g)]
            sums[g] += np.sum(np.where(m, A.count[np.ix_(r,g)],0)*f[:,None], axis=0)
            ct[g] += m.sum(axis=0)
    return sums, ct


@dataclass
class Calibration:
    used: np.ndarray
    rate: np.ndarray
    alternate: np.ndarray
    supplied: bool


def calibrate(A, disc, scope):
    scoped_flags = A.flags & scope
    supplied = bool(scoped_flags.any())
    ref = A.ordered(np.flatnonzero(A.pos & scoped_flags))
    pilot = ref[:512]
    cohort = A.ordered(np.concatenate((disc,pilot)))
    total, nc = np.zeros(A.G), np.zeros(A.G)
    means = np.full((3,A.G),np.nan)
    strata = np.fromiter((h64(int(A.hash[i]), 'stratum')%3 for i in cohort),dtype=np.intp,count=len(cohort))
    for j in range(3):
        u, v = rate_sums(A,cohort[strata==j])
        np.divide(u,v,out=means[j],where=v>0)
        total += u
        nc += v
    q = medcols(means)
    q = np.maximum(1e-6,np.where(np.isfinite(q),q,1.))
    qb = np.maximum(1e-6,np.divide(total,nc,out=np.ones(A.G),where=nc>0))
    if supplied:
        r = ref
        if len(pilot)>=6:
            xp = A.get_features(pilot,q)
            center = medcols(xp)
            dp = medcols(np.abs(xp-center).T)
            fin = dp[np.isfinite(dp)]
            if len(fin)>=6:
                mid = np.median(fin)
                maxdist = mid+3*max(.1,1.4826*np.median(np.abs(fin-mid)))
                keep = []
                for rr in tiles(ref,A.chunk):
                    d = medcols(np.abs(A.get_features(rr,q)-center).T)
                    keep.extend(rr[~(d>maxdist)])
                r = np.asarray(keep,dtype=np.intp)
    else:
        fs = [A.get_features(disc,v) for v in (q,qb)]
        sets = {tuple(range(len(disc)))}
        for x in fs:
            for w in A.widths:
                for l,h in cuts2(rna_dist(x,[w]),range(len(x))):
                    sets.update((l,h))
        ranks = []
        for x in fs:
            rank = []
            for group in sorted(sets):
                sample = x[list(group)]
                m = np.isfinite(sample)
                if m.any(axis=1).sum()<6:
                    continue
                keep = m.sum(axis=0)>=3
                if keep.sum()>=2:
                    med = medcols(sample[:,keep])
                    rank.append((float(np.sqrt(np.mean(med**2))),group))
            ranks.append(sorted(rank))
        r = np.empty(0,dtype=np.intp)
        if all(len(rk)>1 and rk[0][0]<=.12 and rk[1][0]-rk[0][0]>=.06 for rk in ranks) and ranks[0][0][1]==ranks[1][0][1]:
            r = disc[list(ranks[0][0][1])]
    used = np.zeros(A.S,dtype=bool)
    used[r] = True
    u,v = rate_sums(A,A.ordered(r))
    return Calibration(used, np.maximum(1e-6,(q+u)/(1+v)), qb, supplied)


def image_features(A, anchors, mode, control_panels):
    dim = 6 if mode=='rgb' else 32
    emb = A.map('image_features',(A.S,dim),'f4')
    emb[:] = np.nan
    if not A.image_on:
        return emb, 0, 0
    if mode=='space':
        return emb, 0, int(np.count_nonzero(A.read('image_mask')))
    rgb = A.read('image_rgb')
    pix = A.read('image_coordinates')
    im = A.read('image_mask')
    H, W = rgb.shape[:2]
    offsets = [np.arange(-4,5)*s for s in (2,6)]
    HH, EE = np.array([.65,.70,.29]), np.array([.07,.99,.11])
    for ids in tiles(np.flatnonzero(im),32):
        for i in ids:
            x,y = pix[i]
            if not (0<=x<W and 0<=y<H):
                continue
            x,y = int(np.ceil(x-.5)),int(np.ceil(y-.5))
            if not (24<=x<W-24 and 24<=y<H-24):
                continue
            out = []
            for off in offsets:
                patch = rgb[np.ix_(y+off,x+off)].astype(np.float32)
                od = -np.log((patch+1.)/256.)
                if np.count_nonzero(od.sum(axis=2)>.3)<9:
                    break
                if mode=='rgb':
                    out.extend(patch.mean(axis=(0,1))/255.)
                else:
                    for sy in (slice(0,4),slice(5,9)):
                        for sx in (slice(0,4),slice(5,9)):
                            block = od[sy,sx]
                            h = block@HH
                            e = block@EE
                            mn = h.mean()
                            out.extend((mn,np.abs(h-mn).mean(),(np.abs(np.diff(h,axis=0)).mean()+np.abs(np.diff(h,axis=1)).mean())/2,e.mean()))
            if len(out)==dim:
                emb[i] = out
    train = emb[anchors]
    train = train[np.isfinite(train[:,0])]
    if not len(train):
        emb[:] = np.nan
        if mode=='shuffle':
            report('intervention',9,selected=0,eligible=0,changed=0)
        return emb,0,int(im.sum())
    center = np.median(train,axis=0)
    scale = np.maximum(.05,1.4826*np.median(np.abs(train-center),axis=0))
    for i in range(0,A.S,2048):
        emb[i:i+2048] = np.clip((emb[i:i+2048]-center)/scale,-3,3)
    valid = np.isfinite(emb[:,0])
    if mode=='shuffle':
        permute_control(A,emb,valid,control_panels,68291,9)
    return emb,int(valid.sum()),int(im.sum())


def permutation_swaps(p):
    visited = np.zeros(len(p),dtype=bool)
    for i in range(len(p)):
        if not visited[i]:
            j = i
            while not visited[j]:
                visited[j] = True
                k = p[j]
                if k != i:
                    yield j,k
                j = k


def permute_control(A, data, valid, panels, seed, mechanism_id):
    remaining = valid.copy()
    selected = changed = 0
    # Earlier panels own their rows; no source or destination crosses a panel.
    for panel in itertools.chain(panels, (None,)):
        rows = np.flatnonzero(remaining) if panel is None else panel[remaining[panel]]
        remaining[rows] = False
        by = defaultdict(list)
        for i in A.ordered(rows):
            by[int(A.section[i])].append(i)
        for group in by.values():
            members = np.asarray(group,dtype=np.intp)
            p = np.random.default_rng(seed).permutation(len(members))
            for t in tiles(np.flatnonzero(p != np.arange(len(members))),2048):
                selected += len(t)
                changed += int(np.count_nonzero(np.any(data[members[t]] != data[members[p[t]]],axis=1)))
            for a,b in permutation_swaps(p):
                i,j = members[a],members[b]
                tmp = data[i].copy()
                data[i],data[j] = data[j],tmp
    report('intervention',mechanism_id,selected=selected,eligible=int(valid.sum()),changed=changed)


def shuffle_coords(A, control_panels):
    xy = A.map('shuffle_xy',(A.S,2),'f8')
    xy[:] = A.xy
    permute_control(A,xy,A.valid,control_panels,92311,10)
    A.xy = xy


class Graph:
    def __init__(self,A,anchors,features,emb,used):
        self.A,self.rows,self.features,self.emb,self.used = A,anchors,features,emb,used
        self.index = {}
        groups = defaultdict(list)
        for j,i in enumerate(anchors):
            if A.valid[i] and A.pos[i]:
                groups[int(A.section[i])].append(j)
        for s, js in groups.items():
            js = np.asarray(js,dtype=np.intp)
            raw = np.asarray(A.xy[anchors[js]],dtype=np.float64)
            scale = max(1.,float(np.abs(raw).max()))
            xy = raw/scale
            origin = xy.min(axis=0)
            w = max(float(np.ptp(xy,axis=0).max()),1e-6/scale)/math.ceil(math.sqrt(len(js)))
            rel = (xy-origin)/w
            # Anchors arrive in hash order.
            index = defaultdict(list)
            for j,z in zip(js,rel):
                c = tuple(np.floor(z).astype(int))
                if len(index[c])<12:
                    index[c].append(j)
            self.index[s] = scale, origin, w, index

    def neighbors(self,i,x,final):
        A = self.A
        item = self.index.get(int(A.section[i]))
        if item is None or not A.valid[i] or not A.pos[i]:
            return np.empty(0,dtype=np.intp),np.empty(0),np.empty(0,dtype=bool)
        scale, o, w, index = item
        with np.errstate(over='ignore',invalid='ignore'):
            p = (A.xy[i]/scale-o)/w
        lim = math.ceil(math.sqrt(len(self.rows)))+2
        if not np.isfinite(p).all() or np.any(p < -1) or np.any(p > lim):
            return np.empty(0,dtype=np.intp),np.empty(0),np.empty(0,dtype=bool)
        u,v = np.floor(p).astype(int)
        j = np.array([k for a in range(u-1,u+2) for b in range(v-1,v+2) for k in index.get((a,b),())],dtype=np.intp)
        r = self.rows[j]
        keep = r!=i
        if final:
            keep &= self.used[r]==self.used[i]
        j,r = j[keep],r[keep]
        if not len(j):
            return j,np.empty(0),np.empty(0,dtype=bool)
        dist = np.linalg.norm((A.xy[r]/scale-o)/w-p,axis=1)
        if self.emb is None or not np.isfinite(self.emb[i,0]):
            d = np.zeros(len(j))
        else:
            d = np.nan_to_num(np.abs(self.emb[r]-self.emb[i]).mean(axis=1)/6.,nan=0.)
        rank = np.lexsort((r,A.hash[r],dist*(1+d)))[:6]
        j,dist,d = j[rank],dist[rank],d[rank]
        other = self.features[j]
        shared = np.isfinite(other) & np.isfinite(x)
        conflict = np.any(shared & (np.abs(other)>=.25) & (np.abs(x)>=.25) & (np.sign(other)!=np.sign(x)),axis=1)
        g = np.where(conflict,.25,1.)/((1+dist**2)*(1+d))
        return j,g,shared.any(axis=1)


def blend(x, neighbor, g):
    good = np.isfinite(neighbor)
    w = g[:,None]*good
    den = w.sum(axis=0)
    s = (np.where(good,neighbor,0)*w).sum(axis=0)
    ok = np.isfinite(x)&(den>0)
    y = x.copy()
    y[ok] = .75*x[ok]+.25*s[ok]/den[ok]
    return y


def proposal(A, disc, x, graph, kind, *, use_space=False):
    raw = scaled(rna_dist(x,A.widths))
    coord = np.full_like(raw,np.nan)
    if not use_space or kind=='rna':
        return raw,raw,coord
    v = A.valid[disc]
    xy = np.zeros((len(disc),2),dtype=np.float64)
    if v.any():
        # A common coordinate scale cancels from median normalization.
        valid_xy = np.asarray(A.xy[disc[v]],dtype=np.float64)
        xy[v] = valid_xy/max(1.,np.abs(valid_xy).max())
        for j in np.flatnonzero(v):
            ok = v & (A.section[disc]==A.section[disc[j]])
            coord[j,ok] = np.sum((xy[ok]-xy[j])**2,axis=1)
    coord = scaled(coord)
    if kind in ('geometry','strict_geometry'):
        hybrid = np.where(np.isfinite(coord),coord,raw)
        if kind=='strict_geometry':
            a,b = np.triu_indices(len(disc),k=1)
            removed = int(np.count_nonzero(np.isfinite(hybrid[a,b]) & ~np.isfinite(coord[a,b])))
            report('intervention',6,selected=removed,eligible=len(a),changed=removed)
            return coord,raw,coord
        return hybrid,raw,coord
    f = x.copy()
    for j,i in enumerate(disc):
        if graph is None or not v[j]:
            continue
        k,g,_ = graph.neighbors(i,x[j],False)
        if len(k):
            f[j] = blend(x[j],graph.features[k],g)
    d = scaled(rna_dist(f,A.widths))
    both = np.isfinite(d) & np.isfinite(coord)
    return np.where(both,.25*d+.75*coord,np.where(np.isfinite(coord),coord,d)),raw,coord


@dataclass
class Template:
    r: np.ndarray
    x: np.ndarray
    segments: tuple


def fit_segment(A,u,x):
    up,xp = np.r_[0.,np.cumsum(u)],np.r_[0.,np.cumsum(x)]
    def objective(l,h):
        a,b = up[h]-up[l]+2,xp[h]-xp[l]+2
        r = np.clip(a/b,.25,4.)
        return a*np.log(r)-b*r,r
    def best(l,h):
        splits = np.arange(l+2,h-1)
        if not len(splits):
            return (-np.inf,l,h,l)
        gain = objective(l,splits)[0]+objective(splits,h)[0]-objective(l,h)[0]
        j = int(np.argmax(gain))
        return (-float(gain[j]),l,h,int(splits[j]))
    import heapq
    seg = {(l+a,l+b) for l,h in A.runs for a,b in nzruns(x[l:h]>0)}
    heap = [best(l,h) for l,h in seg if h-l>=4]
    heapq.heapify(heap)
    for _ in range(16):
        if not heap or heap[0][0]>=-4.:
            break
        _,l,h,j = heapq.heappop(heap)
        seg.remove((l,h))
        for a,b in ((l,j),(j,h)):
            seg.add((a,b))
            if b-a>=4:
                heapq.heappush(heap,best(a,b))
    segments = tuple(sorted(seg))
    r = np.ones(A.B)
    for l,h in segments:
        r[l:h] = objective(l,h)[1]
    return Template(r,x,segments)


class States:
    def __init__(self, ts, B):
        self.K = len(ts)
        self.h = np.ones((1+3*self.K,B))
        self.fraction = np.zeros_like(self.h)
        self.fx = np.r_[0.,np.tile(F,self.K)]
        self.prior = np.array([1.])
        if self.K:
            self.prior = np.r_[.5,np.tile(.5*FP/self.K,self.K)]
        for j,t in enumerate(ts):
            sl = slice(1+3*j,4+3*j)
            self.h[sl] = (1-F[:,None])+F[:,None]*t.r
            self.fraction[sl] = F[:,None]*t.r/self.h[sl]
        self.logh = np.log(self.h)
        self.logprior = np.log(self.prior)

    def posterior(self,y,e,d,background=None):
        w = np.minimum(1.,128./np.maximum(d,1.))
        z = e@self.h.T
        z = np.divide(z,d[:,None],out=np.ones_like(z),where=d[:,None]>0)
        z[:,0] = 1.
        v = (y@self.logh.T - d[:,None]*np.log(z))*w[:,None]+self.logprior
        score = logsumexp(v,axis=1)
        p = np.exp(v-score[:,None])
        force = d<=0
        if background is not None:
            force |= background
        p[force] = 0.
        p[force,0] = 1.
        return p,z,w,score

    def groups(self,p):
        return np.column_stack((p[:,0],p[:,1:].reshape(len(p),self.K,3).sum(axis=2)))

    def addpool(self,u,x,y,e,p,z,w,labels=None):
        for j in range(self.K):
            sl = slice(1+3*j,4+3*j)
            weight = w[:,None]*p[:,sl]
            if labels is not None:
                weight *= (labels==j)[:,None]
            u[j] += np.einsum('is,ib,sb->b',weight,y,self.fraction[sl],optimize=True)
            x[j] += ((weight/z[:,sl])@F)@e


@dataclass(frozen=True)
class Event:
    a: tuple
    b: object
    l: int
    h: int
    sign: int
    strength: float


@dataclass
class Model:
    seeds: tuple
    ts: tuple
    effective: np.ndarray
    events: tuple = ()
    modal: object = None


class Panel:
    def __init__(self,A,rows,E,held=False,*,rate=None):
        self.rows = rows
        n = len(rows)
        self.E = A.map('panel_E',(n,A.B),'f8')
        self.Y = A.map('panel_A',(n,A.B),'f8')
        self.V = A.map('panel_V',(n,A.B),'f8') if held else None
        self.d = np.zeros(n)
        self.dv = np.zeros(n)
        for j in range(0,n,A.chunk):
            r = rows[j:j+A.chunk]
            sl = slice(j,j+len(r))
            self.E[sl] = E[r] if rate is None else A.exposure(r,rate)
            y = A.Y[r]
            if held:
                a = thin(y,A.hash[r])
                self.V[sl] = y-a
                self.dv[sl] = self.V[sl].sum(axis=1)
                y = a
            self.Y[sl] = y
            self.d[sl] = y.sum(axis=1)
        self.total = self.d+self.dv
        self.eligible = (self.d>0)&(self.dv>0)

    def data(self,sl):
        den = self.total[sl]
        frac = np.divide(self.d[sl],den,out=np.zeros_like(den),where=den>0)
        return self.Y[sl],self.E[sl]*frac[:,None],self.d[sl]


def thin(y,key):
    with np.errstate(over='ignore'):
        v = key[:,None]+np.uint64(0x9e3779b97f4a7c15)*(np.arange(y.shape[1],dtype=np.uint64)[None,:]+np.uint64(1))
        v = (v^(v>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        v = (v^(v>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        v = v^(v>>np.uint64(31))
    a = np.zeros_like(y)
    pos = y>0
    q = ((v[pos]>>np.uint64(12)).astype(np.float64)+.5)*2.**-52
    a[pos] = binom.ppf(q,y[pos],.5)
    return a


def trial(A,panel,seeds,retain,frozen):
    K = len(seeds)
    seedts = []
    for s in seeds:
        if s in retain:
            seedts.append(retain[s])
            continue
        u,x = np.zeros(A.B),np.zeros(A.B)
        for ii in tiles(s,A.chunk):
            i = list(ii)
            u += panel.Y[i].sum(axis=0)
            x += panel.E[i].sum(axis=0)
        seedts.append(fit_segment(A,u,x))
    ts = tuple(seedts)
    prevp, prevseg, hard = None,None,[]
    best = None
    for it in range(1 if frozen else 5):
        st = States(ts,A.B)
        u,x = np.zeros((K,A.B)),np.zeros((K,A.B))
        pfull = np.empty((len(panel.rows),1+3*K))
        score = 0.
        for j in range(0,len(panel.rows),A.chunk):
            sl = slice(j,j+A.chunk)
            y,e,d = panel.data(sl)
            p,z,w,s = st.posterior(y,e,d)
            score += s.sum()
            pfull[sl] = p
            if not frozen and it<4:
                st.addpool(u,x,y,e,p,z,w)
        group = st.groups(pfull)
        eff = group[:,1:].sum(axis=0)
        modal = group.argmax(axis=1)
        if frozen:
            modal[:] = 0
            for j,s in enumerate(seeds):
                modal[list(s)] = j+1
        if best is None or score>best[0]:
            best = score, Model(seeds,ts,eff,modal=modal)
        seg = tuple(t.segments for t in ts)
        hs = pfull.argmax(axis=1)
        if prevseg==seg and np.max(np.abs(prevp-pfull))<=.01:
            break
        if len(hard)>=2 and np.array_equal(hard[-2],hs) and not np.array_equal(hard[-1],hs):
            break
        hard.append(hs)
        prevseg,prevp = seg,pfull
        if not frozen and it<4:
            ts = tuple(fit_segment(A,u[j],x[j]) for j in range(K))
    m = best[1]
    return m if np.all(m.effective>=6) else None


def background_template(A, panel):
    e = np.zeros(A.B)
    for j in range(0,len(panel.rows),A.chunk):
        e += panel.E[j:j+A.chunk].sum(axis=0)
    seg = tuple((l+a,l+b) for l,h in A.runs for a,b in nzruns(e[l:h]>0))
    return Template(np.ones(A.B),e,seg)


def template(m,bg,q):
    return bg if q is None else m.ts[m.seeds.index(q)]


def nominate(A,m,bg,a,b):
    t1,t2 = template(m,bg,a),template(m,bg,b)
    common = (t1.x>0)&(t2.x>0)
    bounds = set(x for t in (t1,t2) for seg in t.segments for x in seg)
    cand = set(itertools.chain(*A.windows))
    for l,h in A.runs:
        for p,q in nzruns(common[l:h]):
            ends = sorted({l+p,l+q}|{x for x in bounds if l+p<x<l+q})
            cand.update(zip(ends[:-1],ends[1:]))
            cand.add((l+p,l+q))
    v = np.log2(t1.r/t2.r)
    w = t1.x+t2.x
    best = None
    for l,h in cand:
        if h-l<2 or not common[l:h].all():
            continue
        x = min(t1.x[l:h].sum(),t2.x[l:h].sum())
        effect = float(np.average(v[l:h],weights=w[l:h]))
        if abs(effect)<.18:
            continue
        key = (-abs(effect)*math.sqrt(min(64.,x)),l,h-l)
        if best is None or key<best[0]:
            best = key,Event(a,b,l,h,1 if effect>0 else -1,-key[0])
    return None if best is None else best[1]


def direction(m,bg,ev):
    a,b = (template(m,bg,q) for q in (ev.a,ev.b))
    sl = slice(ev.l,ev.h)
    both = (a.x[sl]>0)&(b.x[sl]>0)
    if not both.all():
        return False
    val = np.average(np.log2(a.r[sl]/b.r[sl]),weights=a.x[sl]+b.x[sl])
    return ev.sign*val>=.10


class View:
    def __init__(self,A,panel,model):
        self.model,self.P = model,panel
        self.st = States(model.ts,A.B)
        self.coef = np.empty((len(panel.rows),len(self.st.prior)))
        self.group = np.empty((len(panel.rows),1+self.st.K))
        glob = np.zeros(len(panel.rows))
        for j in range(0,len(panel.rows),A.chunk):
            sl = slice(j,j+A.chunk)
            y,e,d = panel.data(sl)
            p,z,_,_ = self.st.posterior(y,e,d)
            c = p/z
            self.coef[sl] = c
            self.group[sl] = self.st.groups(p)
            ratio = c@self.st.h
            glob[sl] = np.sum(panel.V[sl]*np.log(ratio),axis=1)/np.maximum(1.,panel.dv[sl])
        # The per-row background log score cancels on the common cohort.
        self.global_score = float(glob[panel.eligible].mean()) if panel.eligible.any() else None

    def interval(self,A,l,h):
        P = self.P
        rho = np.zeros(len(P.rows))
        eJ = np.zeros_like(rho)
        yJ = np.zeros_like(rho)
        for j in range(0,len(P.rows),A.chunk):
            sl = slice(j,j+A.chunk)
            er = P.E[sl,l:h]
            frac = er/np.maximum(1.,P.total[sl,None])
            eJ[sl] = frac.sum(axis=1)*P.dv[sl]
            yJ[sl] = P.V[sl,l:h].sum(axis=1)
            rho[sl] = np.sum((self.coef[sl]@self.st.h[:,l:h])*frac,axis=1)
        return rho,eJ,yJ


def verify_event(A, new, old, ev, alt=None):
    if ev is None:
        return False,None,None,(0,0)
    r,e,y = new.interval(A,ev.l,ev.h)
    d = new.P.dv
    base = new.P.eligible & (e>=8) & (d>e)
    p = new.group
    modal = p.argmax(axis=1)
    a = new.model.seeds.index(ev.a)+1
    b = 0 if ev.b is None else new.model.seeds.index(ev.b)+1
    arows = base & (modal==a) & (p[:,a]>=.65)
    brows = base & (modal==b) & (p[:,b]>=.65)
    na,nb = int(arows.sum()),int(brows.sum())
    counts = (na,nb)
    if na<3 or (ev.b is not None and nb<3):
        return False,None,None,counts
    if alt is not None:
        e = alt
    log = np.log2((y+1)/(e+1))
    signed = float(log[arows].mean()-(log[brows].mean() if nb>=3 else 0.))
    if old is None:
        return ev.sign*signed>=.10,None,signed,counts
    rr,_,_ = old.interval(A,ev.l,ev.h)
    ok = arows|brows
    def loc(prob):
        z = np.clip(prob[ok],1e-15,1-1e-15)
        yy,dd = y[ok],d[ok]
        return (yy*np.log(z)+(dd-yy)*np.log1p(-z))/dd
    gain = float(np.mean(loc(r)-loc(rr)))
    return ev.sign*signed>=.10 and gain>0,gain,signed,counts


@dataclass
class Move:
    model: Model
    prior: Model
    tests: tuple
    merge_event: object = None


LOSS_MARGIN = .01


def interval_blocks(A, rows):
    # Preassign disjoint spot-ID blocks within section, without counts or imaging.
    # The ev1- prefix plus this 11-byte tag fits BLAKE2b's 16-byte person field.
    keys = [(int(A.section[i]), h64(int(A.hash[i]), 'ivsup-block') % 4) for i in rows]
    slots = {key:j for j,key in enumerate(sorted(set(keys)))}
    return np.fromiter((slots[k] for k in keys),dtype=np.intp,count=len(keys))


def soft_event(A,new,old,ev,blocks):
    r,e,y = new.interval(A,ev.l,ev.h)
    rr,_,_ = old.interval(A,ev.l,ev.h)
    d = new.P.dv
    valid = (new.P.eligible & (e>0) & (e<d) & (r>0) & (r<1)
             & (rr>0) & (rr<1))
    if not valid.any():
        return None, 'opportunity', None
    a = new.model.seeds.index(ev.a)+1
    cols = (a,) if ev.b is None else (a,new.model.seeds.index(ev.b)+1)
    d,e,y,b = d[valid],e[valid],y[valid],blocks[valid]
    weights,ratios,support = [],[],[]
    for col in cols:
        w = new.group[valid,col]
        mass = float(w.sum())
        kish = mass*mass/max(1e-30,float(w@w))
        ey,ec = float(w@e),float(w@(d-e))
        block_mass = np.bincount(b,weights=w)
        block_e = np.bincount(b,weights=w*e)
        block_c = np.bincount(b,weights=w*(d-e))
        supported = int(np.count_nonzero((block_mass>=.5)&(block_e>=2)&(block_c>=2)))
        support.append(dict(mass=mass,kish=kish,expected=ey,expected_complement=ec,blocks=supported))
        if mass<2.5 or kish<3 or min(ey,ec)<10 or supported<2:
            return None, 'support', support
        weights.append(w)
        ratios.append(math.log2((float(w@y)+1.)/(ey+1.)))
    signed = ev.sign*(ratios[0]-(ratios[1] if len(cols)==2 else 0.))
    if signed<=0:
        return None, 'direction', support
    q = np.clip(r[valid],1e-9,1-1e-9)
    q0 = np.clip(rr[valid],1e-9,1-1e-9)
    j = np.log(q/q0)
    c = np.log1p(-q)-np.log1p(-q0)
    ll = y*j+(d-y)*c
    w = np.sum(weights,axis=0)
    net = float(w@ll)
    depth = float(w@d)
    # Variance of a weighted binomial contrast, plus a block dependence check.
    p0 = .5*(q+q0)
    var_count = float((w*w*d)@(p0*(1-p0)*(j-c)**2))
    by_ll = np.bincount(b,weights=w*ll)
    by_d = np.bincount(b,weights=w*d)
    active = by_d>0
    n = int(active.sum())
    if n<2 or np.count_nonzero(by_ll>0)<2:
        return None, 'blocks', support
    res = by_ll[active]-(net/depth)*by_d[active]
    var_block = float((res@res)*n/(n-1))
    lower = (net-1.645*math.sqrt(max(var_count,var_block)))/depth
    return (lower, 'ok', support) if lower>0 else (None, 'uncertainty', support)


def compare(A,P,move,confirm,blocks):
    # Every branch returns (merit or None, new reason, old veto reason, details).
    new = View(A,P,move.model)
    old = View(A,P,move.prior)
    if new.global_score is None or old.global_score is None:
        return None,'panel','panel',[]
    gain = new.global_score-old.global_score
    if move.merge_event is not None:
        if gain<0 or (not confirm and verify_event(A,old,None,move.merge_event)[0]):
            return None,'merge_veto','merge_veto',[]
        return (0.,gain),'ok','ok',[]
    old_veto = 'global' if gain<=0 else 'ok'
    reason = 'ok'
    local,details = [],[]
    for ev,competitor in move.tests:
        v = old if competitor is move.prior else View(A,P,competitor)
        if v.global_score is None:
            return None,'panel','panel',details
        diff = new.global_score-v.global_score
        if diff < -LOSS_MARGIN and reason=='ok':
            reason = 'predictive_loss'
        if old_veto=='ok':
            if diff<=0:
                old_veto = 'global'
            elif not verify_event(A,new,v,ev)[0]:
                old_veto = 'hard_interval'
        lower, why, support = soft_event(A,new,v,ev,blocks)
        details.append(dict(chromosome_run=int(A.chrindex[ev.l]),start_bin=ev.l,end_bin_exclusive=ev.h,sign=ev.sign,support=support,lower=lower,global_delta=diff,reason=why))
        if lower is None:
            if reason=='ok':
                reason = why
        else:
            local.append(lower)
    if reason!='ok' or not local:
        return None,reason,old_veto,details
    return (min(local),gain),'ok',old_veto,details


def ward_cut(x, rows):
    from scipy.cluster.hierarchy import cut_tree, linkage
    rows = np.asarray(sorted(rows),dtype=np.intp)
    if len(rows)<12:
        return []
    u = x[rows]
    center = medcols(u)
    u = np.where(np.isfinite(u),u,np.where(np.isfinite(center),center,0.))
    labels = cut_tree(linkage(u,method='ward'),n_clusters=[2]).ravel()
    sides = tuple(tuple(rows[labels==j].tolist()) for j in (0,1))
    return [sides] if min(map(len,sides))>=6 else []


def inherit(m,bg,old,mapping,extra):
    out = []
    for t in old.events:
        a,b = mapping.get(t.a,t.a),mapping.get(t.b,t.b)
        if a==b:
            continue
        e = Event(a,b,t.l,t.h,t.sign,t.strength)
        if direction(m,bg,e):
            out.append(e)
    for e in extra:
        if e is not None and e not in out:
            out.append(e)
    return tuple(out)


def search(A,P,T,V,x,D,raw,kind,frozen):
    null = Model((),(),np.empty(0),modal=np.zeros(len(P.rows),dtype=np.intp))
    bg = background_template(A,P)
    counters = dict(starts=0,surviving_fits=0,splits_attempted=0,merges_attempted=0,tuning_passed=0,confirmation_tested=0,confirmation_passed=0,event_nomination_failed=0,soft_pool_failed=0,tuning_failed=0,confirmation_failed=0)
    seen = set()
    allrows = tuple(range(len(P.rows)))
    blocks_t,blocks_v = interval_blocks(A,T.rows),interval_blocks(A,V.rows)
    audit = defaultdict(int)
    novel_confirmed = 0
    confirmed_local = []
    eligible_confirm = selected_confirm = 0
    matched = kind in ('rna_proposals','geometry_proposals','strict_geometry_proposals',
                       'fused_proposals','coordinate_shuffle','ward_proposals')
    domain = tuple(np.flatnonzero(A.valid[P.rows])) if matched else allrows
    if matched and not domain:
        domain = allrows
        kind = 'rna_proposals'
        D = raw  # Use RNA distances as well as the RNA discovery domain.
    def propose(rows):
        rows = sorted(set(rows).intersection(domain))
        return ward_cut(x,rows) if kind=='ward_proposals' else cuts2(D,rows)
    def fit(seeds,retain=None):
        seeds = tuple(sorted(seeds))
        if seeds in seen:
            return None
        seen.add(seeds)
        counters['starts'] += 1
        m = trial(A,P,seeds,retain or {},frozen)
        counters['surviving_fits'] += int(m is not None)
        counters['soft_pool_failed'] += int(m is None)
        return m
    def test(move,moves):
        if any(ev is None for ev,_ in move.tests):
            counters['event_nomination_failed'] += 1
            return
        val,reason,old_veto,_ = compare(A,T,move,False,blocks_t)
        if move.merge_event is None:
            audit['tuning_nominated'] += 1
            audit['tuning_nominated_intervals'] += len(move.tests)
            audit['tuning_'+reason] += 1
            audit['tuning_old_'+old_veto] += 1
            if val is not None and old_veto!='ok':
                audit['tuning_new_pass_old_veto'] += 1
        if val is None:
            counters['tuning_failed'] += 1
        else:
            counters['tuning_passed'] += 1
            moves.append((val,move))
    def choose(moves):
        return min(moves,key=lambda item:(-item[0][0],-item[0][1],len(item[1].model.seeds),item[1].model.seeds))[1]
    candidates = []
    initial = [domain]
    if matched:
        initial_cuts = propose(domain)
        for sides in initial_cuts:
            initial.extend(sides)
    else:
        for w in A.widths:
            pair = cuts2(rna_dist(x,[w]),allrows)
            if pair:
                initial.extend(pair[0])
        initial_cuts = cuts2(raw,allrows)+cuts2(D,allrows)
    pooled = {}
    for s in initial:
        if len(s)<6 or (s,) in seen:
            continue
        m = fit((s,))
        pooled[s] = m
        if m is not None:
            t = nominate(A,m,bg,s,None)
            m.events = (t,) if t is not None else ()
            test(Move(m,null,((t,null),)),candidates)
    for seeds in initial_cuts:
        if seeds in seen:
            continue
        counters['splits_attempted'] += 1
        m = fit(seeds)
        if m is None:
            continue
        union = tuple(sorted(set(seeds[0])|set(seeds[1])))
        if union not in pooled:
            pooled[union] = fit((union,))
        one = pooled[union]
        if one is None:
            continue
        e = nominate(A,m,bg,seeds[0],seeds[1])
        bg_ev = [ev for s in seeds if (ev:=nominate(A,m,bg,s,None)) is not None]
        top = min(bg_ev,key=lambda ev:(-ev.strength,ev.l,ev.h,ev.a)) if bg_ev else None
        if e is not None and top is not None:
            m.events = (top,e)
        test(Move(m,null,((top,null),(e,one))),candidates)
    path = []
    if candidates:
        path.append(choose(candidates))
    for _ in range(3):
        if not path:
            break
        cur = path[-1].model
        moves = []
        keep = dict(zip(cur.seeds,cur.ts))
        if len(cur.seeds)<5:
            for j,s in enumerate(cur.seeds):
                grp = np.flatnonzero(cur.modal==j+1)
                for a,b in propose(grp):
                    seeds = tuple(q for q in cur.seeds if q!=s)+(a,b)
                    if tuple(sorted(seeds)) in seen:
                        continue
                    counters['splits_attempted'] += 1
                    m = fit(seeds,keep)
                    if m is None:
                        continue
                    e = nominate(A,m,bg,a,b)
                    heir = min((a,b),key=lambda q:(-len(set(q)&set(s)),q))
                    m.events = inherit(m,bg,cur,{s:heir},(e,))
                    test(Move(m,cur,((e,cur),)),moves)
        for a,b in itertools.combinations(cur.seeds,2):
            union = tuple(sorted(set(a)|set(b)))
            seeds = tuple(q for q in cur.seeds if q not in (a,b))+(union,)
            if tuple(sorted(seeds)) in seen:
                continue
            counters['merges_attempted'] += 1
            m = fit(seeds,keep)
            if m is None:
                continue
            e = nominate(A,cur,bg,a,b)
            if e is None:
                counters['event_nomination_failed'] += 1
                continue
            m.events = inherit(m,bg,cur,{a:union,b:union},())
            test(Move(m,cur,(),e),moves)
        if not moves:
            break
        path.append(choose(moves))
    confirmed = null
    locked = []
    for move in path:
        counters['confirmation_tested'] += 1
        val,reason,old_veto,details = compare(A,V,move,True,blocks_v)
        if move.merge_event is None:
            eligible_confirm += 1
            audit['confirmation_'+reason] += 1
            audit['confirmation_old_'+old_veto] += 1
            confirmed_local.append(dict(result=reason,old_veto=old_veto,intervals=details))
            if val is not None:
                selected_confirm += 1
                novel_confirmed += int(old_veto!='ok')
        if val is None:
            counters['confirmation_failed'] += 1
            break
        counters['confirmation_passed'] += 1
        confirmed = move.model
        locked.append(move)
    records = []
    for ev in confirmed.events:
        rec = dict(chromosome_run=int(A.chrindex[ev.l]),start_bin=ev.l,end_bin_exclusive=ev.h,sign=ev.sign)
        rec['seed_counts'] = [len(q) if q is not None else 0 for q in (ev.a,ev.b)]
        rec['soft_members'] = [float(confirmed.effective[confirmed.seeds.index(q)]) if q is not None else None for q in (ev.a,ev.b)]
        records.append(rec)
    track(**counters,tuning_path=len(path),confirmed_splits=sum(len(v.model.seeds)>len(v.prior.seeds) and len(v.model.seeds)>1 for v in locked),confirmed_K=len(confirmed.seeds),locked_events=records)
    track(selector_counts=dict(audit),selector_confirmation=confirmed_local)
    report('intervention',1,selected=selected_confirm,eligible=eligible_confirm,changed=novel_confirmed)
    return confirmed,bg


def genomic(A,y,e,c):
    sy,se = y.copy(),e.copy()
    allowed = A.chrindex
    for shift in (-1,1):
        if A.B<2:
            continue
        if shift>0:
            q,j = slice(None,-1),slice(1,None)
        else:
            q,j = slice(1,None),slice(None,-1)
        link = c[:,q]&c[:,j]&(allowed[q]==allowed[j])
        sy[:,q] += np.where(link,y[:,j],0.)
        se[:,q] += np.where(link,e[:,j],0.)
        if A.B<3:
            continue
        if shift>0:
            q,j = slice(None,-2),slice(2,None)
            ok = link[:,:-1]&link[:,1:]
        else:
            q,j = slice(2,None),slice(None,-2)
            ok = link[:,1:]&link[:,:-1]
        sy[:,q] += np.where(ok,y[:,j],0.)
        se[:,q] += np.where(ok,e[:,j],0.)
    return np.where(c,np.clip(np.log2((sy+1)/(se+1)),-3,3),np.nan)


def pool_global(A,E,cal,ts,labels=None):
    K = len(ts)
    u,x = np.zeros((K,A.B)),np.zeros((K,A.B))
    eff = np.zeros(K)
    rows = np.flatnonzero(A.pos & ~cal.used & (True if labels is None else labels>=0))
    st = States(ts,A.B)
    for r in tiles(rows,A.chunk):
        y,e = A.Y[r],E[r]
        p,z,w,_ = st.posterior(y,e,A.depth[r])
        st.addpool(u,x,y,e,p,z,w,None if labels is None else labels[r])
        eff += st.groups(p)[:,1:].sum(axis=0)
    return u,x,eff


def final_graph(A,E,cal,anchor,emb):
    x = np.empty((len(anchor),len(A.lo)))
    gx = A.map('anchor_genomic',(len(anchor),A.B),'f4')
    for j in range(0,len(anchor),A.chunk):
        r = anchor[j:j+A.chunk]
        x[j:j+len(r)] = A.features(A.Y[r],E[r])
        gx[j:j+len(r)] = genomic(A,A.Y[r],E[r],E[r]>0)
    graph = Graph(A,anchor,x,emb,cal.used)
    idx = A.map('edges',(A.S,6),'i2')
    w = A.map('weights',(A.S,6),'f8')
    m = A.map('shared',(A.S,6),'?')
    idx[:] = -1
    w[:] = 0
    m[:] = False
    queries = np.flatnonzero(A.pos & A.valid)
    nedge = 0
    for r in tiles(queries,A.chunk):
        f = A.features(A.Y[r],E[r])
        for i,xi in zip(r,f):
            j,g,shared = graph.neighbors(i,xi,True)
            idx[i,:len(j)],w[i,:len(j)],m[i,:len(j)] = j,g,shared
            nedge += len(j)
    track(graph_eligible_rows=len(queries),graph_anchor_rows=int((A.valid[anchor]&A.pos[anchor]).sum()),directed_edges=nedge)
    return anchor,idx,w,m,gx


def hard(A,E,cal,model,gr):
    st = States(model.ts,A.B)
    labels = np.full(A.S,-1,dtype=np.int8)
    if not st.K:
        return labels,0,0
    if gr is not None:
        anchor,idx,w,shared,_ = gr
        pg = np.empty((len(anchor),1+st.K))
        for j in range(0,len(anchor),A.chunk):
            r = anchor[j:j+A.chunk]
            p,_,_,_ = st.posterior(A.Y[r],E[r],A.depth[r],cal.used[r])
            pg[j:j+len(r)] = st.groups(p)
    affected = changed = 0
    for r in tiles(np.flatnonzero(A.pos&~cal.used),A.chunk):
        p,_,_,_ = st.posterior(A.Y[r],E[r],A.depth[r])
        raw = st.groups(p)
        final = raw.copy()
        if gr is not None and len(anchor):
            g = w[r]*shared[r]
            den = g.sum(axis=1)
            ok = den>0
            f = np.sum(g[:,:,None]*pg[np.maximum(idx[r],0)],axis=1)
            final[ok] *= np.exp(.5*f[ok]/den[ok,None])
            final /= final.sum(axis=1,keepdims=True)
            affected += int(ok.sum())
            changed += int(np.count_nonzero(np.max(np.abs(final-raw),axis=1)>1e-12))
        tumor = final[:,1:].argmax(axis=1)
        ii = np.arange(len(r))
        mean_f = (p[:,1:].reshape(len(r),st.K,3)[ii,tumor]@F)/np.maximum(raw[ii,tumor+1],1e-300)
        ok = (raw[ii,tumor+1]>=.60)&(final[ii,tumor+1]>=.75)&(mean_f>=.65)
        for j,s in enumerate(model.seeds):
            rr = np.flatnonzero(ok & (tumor==j))
            covered = np.zeros(len(rr),dtype=bool)
            for ev in model.events:
                if s in (ev.a,ev.b):
                    covered |= (E[r[rr],ev.l:ev.h]>0).sum(axis=1)>=2
            labels[r[rr[covered]]] = j
    return labels,affected,changed


def final_inference(A,E,cal,m,bg,gr,frozen):
    k = len(m.ts)
    eligible = int(np.count_nonzero(A.pos&~cal.used))
    chosen = m
    selected = changed = 0
    if k and not frozen:
        u,x,eff = pool_global(A,E,cal,m.ts)
        ts = tuple(fit_segment(A,u[j],x[j]) for j in range(k))
        proposal_m = Model(m.seeds,ts,eff,m.events)
        if np.all(eff>=6) and all(direction(proposal_m,bg,e) for e in m.events):
            chosen = proposal_m
            selected = eligible
            for r in tiles(np.flatnonzero(A.pos&~cal.used),A.chunk):
                p = States(m.ts,A.B).posterior(A.Y[r],E[r],A.depth[r])[0]
                q = States(chosen.ts,A.B).posterior(A.Y[r],E[r],A.depth[r])[0]
                changed += int(np.count_nonzero(np.max(np.abs(p-q),axis=1)>1e-12))
    report('intervention',2,selected=selected,eligible=eligible,changed=changed)
    while True:
        labels,affected,neighbor_changed = hard(A,E,cal,chosen,gr)
        keep = np.unique(labels[labels>=0]).tolist()
        if len(keep)==len(chosen.ts):
            break
        chosen = Model(tuple(chosen.seeds[j] for j in keep),tuple(chosen.ts[j] for j in keep),chosen.effective[keep],chosen.events)
    if gr is not None:
        report('intervention',3,selected=affected,eligible=eligible,changed=neighbor_changed)
    track(confirmed_K=k,final_K=len(chosen.ts),lost_final_groups=k-len(chosen.ts),assigned=int((labels>=0).sum()),rows=A.S)
    return chosen,labels


def cna(A,E,cal,m,gr):
    out = A.map('relative_cna',(A.S,A.B),'f4')
    valid = A.map('callable_mask',(A.S,A.B),'?')
    st = States(m.ts,A.B)
    support = np.asarray([t.x>0 for t in m.ts],dtype=np.float64).reshape(st.K,A.B)
    graph_selected = graph_changed = beta_selected = beta_changed = entries = 0
    if gr is not None:
        anchor,idx,w,shared,gx = gr
        pg = np.empty((len(anchor),1+st.K))
        for j in range(0,len(anchor),A.chunk):
            r = anchor[j:j+A.chunk]
            p = st.posterior(A.Y[r],E[r],A.depth[r],cal.used[r])[0]
            pg[j:j+len(r)] = st.groups(p)
    for i in range(0,A.S,A.chunk):
        r = np.arange(i,min(i+A.chunk,A.S))
        e,y = E[r],A.Y[r]
        c = (A.N[r]>0)&A.pos[r,None]
        entries += int(c.sum())
        s = genomic(A,y,e,c)
        p,z,_,_ = st.posterior(y,e,A.depth[r],cal.used[r])
        if gr is not None and len(anchor):
            for j,k in enumerate(r):
                ok = idx[k]>=0
                ind,g = idx[k,ok],w[k,ok]
                if not len(ind):
                    continue
                nb = gx[ind]
                graph_selected += int((c[j]&np.isfinite(nb).any(axis=0)).sum())
                post = blend(s[j],nb,g)
                graph_changed += int(np.count_nonzero(c[j] & (np.abs(post-s[j])>1e-12)))
                s[j] = post
                b = shared[k,ok]
                if b.any():
                    v = np.exp(.5*np.average(pg[ind[b]],axis=0,weights=g[b]))
                    p[j] *= np.r_[v[0],np.repeat(v[1:],3)]
                    p[j] /= p[j].sum()
        if st.K:
            beta = .35*(st.groups(p)[:,1:]@support)*10./(10.+e)
            beta[cal.used[r]] = 0.
            t = np.clip(np.log2((p/z)@st.h),-3,3)
            v = (1.-beta)*s+beta*t
            beta_selected += int(np.count_nonzero(c & (beta>0)))
            beta_changed += int(np.count_nonzero(c & (np.abs(v-s)>1e-12)))
            s = v
        out[r] = np.where(c,s,np.nan)
        valid[r] = c
    if gr is not None:
        report('intervention',4,selected=graph_selected,eligible=entries,changed=graph_changed)
    report('intervention',5,selected=beta_selected,eligible=entries,changed=beta_changed)
    return out,valid


def history_posterior(obs,eta,inflation):
    K = len(obs)
    span = sorted(set().union(*(o.keys() for o in obs)))
    d = np.arange(1.,6.01,.5)
    n = np.arange(13)
    a = np.arange(7)
    lncopy = np.log2(np.maximum(.25,n)[None,:]/d[:,None])
    trunk = np.stack([-eta*np.abs(a-2*(1+z)) for z in (0,1)])
    trunk -= logsumexp(trunk,axis=1,keepdims=True)
    leaf = np.stack([-eta*np.abs(n[None,:]-a[:,None]*(1+z)) for z in (0,1)])
    leaf -= logsumexp(leaf,axis=2,keepdims=True)
    fam = 3 if K>=2 else 2
    subsets = list(itertools.product((0,1),repeat=K))[1:-1] if K>=2 else []
    paths = [(0,(0,)*K,0.),(1,(0,)*K,0.)]+[(0,s,-math.log(len(subsets))) for s in subsets]
    emiss = {}
    for k,o in enumerate(obs):
        for j,(L,v) in o.items():
            logG = -(L-lncopy)**2/(2*v*inflation)
            for z in (0,1):
                emiss[k,j,z] = logsumexp(logG[:,None,:]+leaf[z][None,:,:],axis=2)
    vals,events = [],[]
    for z0,zk,prior in paths:
        total = np.zeros((len(d),len(d)))
        for j in span:
            t = trunk[z0][None,None,:].copy()
            for k in range(K):
                e = emiss.get((k,j,zk[k]))
                if e is not None:
                    t = t+(e[None,:,:] if z0 or zk[k] else e[:,None,:])
            total += logsumexp(t,axis=2)
        vals.append(float(logsumexp(total)-2*math.log(len(d))+prior-math.log(fam)))
        events.append([bool(z0 or z) for z in zk])
    vals = np.asarray(vals)
    return np.clip(np.exp(vals-logsumexp(vals))@np.asarray(events),0.,1.)


def history(A,E,cal,model,labels):
    K = len(model.ts)
    scores = np.full(K,np.nan)
    if not K or cal.used.sum()<3:
        return scores
    ne,nc = np.zeros(A.B),np.zeros(A.B,dtype=np.int64)
    for i in tiles(np.flatnonzero(cal.used),A.chunk):
        e = E[i]
        ne += e.sum(axis=0)
        nc += (e>0).sum(axis=0)
    normal = (nc>=3)&(ne>=20.)
    u,x,_ = pool_global(A,E,cal,model.ts,labels)
    ends = set(A.cuts.tolist())
    for a,b in nzruns(normal):
        ends.update((a,b))
    for k,t in enumerate(model.ts):
        for a,b in itertools.chain(t.segments,nzruns(x[k]>0)):
            ends.update((a,b))
    ends = sorted(ends)
    proposals = [(a,b) for a,b in zip(ends[:-1],ends[1:]) if normal[a]]
    obs,ids = [],[]
    for k in range(K):
        if int((labels==k).sum())<3:
            continue
        segments = []
        for a,b in proposals:
            X = x[k,a:b].sum()
            if X>=20 and (x[k,a:b]>0).all():
                segments.append((-X,a,b))
        chosen = sorted(segments)[:32]
        if len(chosen)<4 or len({A.chrindex[a] for _,a,_ in chosen})<2:
            continue
        if sum(b-a for _,a,b in chosen)<.35*np.count_nonzero(x[k]>0):
            continue
        out = {}
        for neg,a,b in chosen:
            U,X,N = u[k,a:b].sum(),-neg,ne[a:b].sum()
            L = np.log2((U+2)/(X+2))
            v = .12**2+(1/(U+2)+1/(X+2))/LN2**2+1/(N+1)
            out[a,b] = L,v
        ids.append(k)
        obs.append(out)
    if ids:
        options = np.stack([history_posterior(obs,e,v) for e,v in ((.8,1.),(.5,1.),(1.1,1.),(.8,2.))])
        nominal = options[0]
        ambiguous = ((options.min(axis=0)<=.5)&(options.max(axis=0)>=.5))|((nominal>=1/3)&(nominal<=2/3))
        scores[ids] = np.where(ambiguous,np.clip(nominal,.35,.65),nominal)
    return scores


def diagnostics(A,m,P,cal):
    if not m.events:
        return
    x = View(A,P,m)
    out = []
    for ev in m.events:
        _,_,signed,ct = verify_event(A,x,None,ev)
        alt = None
        if not cal.supplied and ev.b is not None:
            ae = np.zeros(len(P.rows))
            for j in range(0,len(P.rows),A.chunk):
                sl = slice(j,j+A.chunk)
                e = A.exposure(P.rows[sl],cal.alternate)
                ae[sl] = e[:,ev.l:ev.h].sum(axis=1)*P.dv[sl]/P.total[sl]
            alt = verify_event(A,x,None,ev,alt=ae)[2]
        hits = [(i,l,h) for i,(l,h) in enumerate(A.runs) if l<=ev.l<ev.h<=h]
        shift = None
        if hits:
            i,l,h = hits[0]
            span = ev.h-ev.l
            aa = [a for a in range(l,h-span+1) if a!=ev.l and np.all(template(m,None,ev.a).x[a:a+span]>0) and (ev.b is None or np.all(template(m,None,ev.b).x[a:a+span]>0))]
            if aa:
                possible = [a for a in aa if np.all(template(m,None,ev.a).x[min(a,ev.l):max(a,ev.l)+span]>0) and (ev.b is None or np.all(template(m,None,ev.b).x[min(a,ev.l):max(a,ev.l)+span]>0))]
                if possible:
                    a = possible[h64(i,'shift')%len(possible)]
                    shifted = Event(ev.a,ev.b,a,a+span,ev.sign,ev.strength)
                    shift = verify_event(A,x,None,shifted)[2]
        out.append(dict(start_bin=ev.l,end_bin_exclusive=ev.h,side_rows=ct,confirmation_signed_log2=signed,alternate_signed_log2=alt,orientation_stable=None if signed is None or alt is None else bool(np.sign(signed)==np.sign(alt)),shifted_signed_log2=shift,model_background=ev.b is None))
    track(event_checks=out)


def fit_and_confirm(A,opt,mode,split,scope,scope_name,*,transfer=False):
    disc,tune,confirm = split
    disc = disc[A.pos[disc]]
    cal = calibrate(A,disc,scope)
    disc = disc[~cal.used[disc]]
    tune,confirm = (r[~cal.used[r]] for r in (tune,confirm))
    E = None
    if not transfer:
        E = A.map('exposure',(A.S,A.B),'f8')
        for j in range(0,A.S,A.chunk):
            r = np.arange(j,min(j+A.chunk,A.S))
            E[r] = A.exposure(r,cal.rate)
    report('baseline',0,reference_count=int(cal.used.sum()),genes=A.G,median=float(np.median(cal.rate)) if A.G else 0.,mad=float(np.median(np.abs(cal.rate-np.median(cal.rate)))) if A.G else 0.,zero_genes=0)
    track(validation_scope=scope_name,discovery=len(disc),tuning=len(tune),confirmation=len(confirm),virtual_reference=not cal.used.any(),supplied_reference_mode=cal.supplied,arm=mode)
    emb = None
    proposal_kind = {'geometry_proposals':'strict_geometry', 'strict_geometry_proposals':'strict_geometry',
                     'rna_proposals':'rna', 'ward_proposals':'rna'}.get(mode,'fused')
    proposal_control = mode in ('rna_proposals','geometry_proposals','strict_geometry_proposals',
                                'fused_proposals','coordinate_shuffle','ward_proposals')
    use_space = A.image_on or proposal_control
    control_panels = (disc, *split)
    if A.image_on:
        image_mode = 'aligned' if proposal_control else mode
        emb,ni,nm = image_features(A,A.ordered(split[0]),image_mode,control_panels if mode=='shuffle' else ())
        track(image_valid=ni,image_mask_true=nm,image_rows=A.S)
    x = A.get_features(disc,cal.rate)
    xy = A.xy
    try:
        if mode=='coordinate_shuffle':
            A.xy = xy.copy()
            shuffle_coords(A,split)
        g = Graph(A,disc,x,None if proposal_control else emb,cal.used) if use_space and proposal_kind=='fused' and len(disc) else None
        D,raw,coord = proposal(A,disc,x,g,proposal_kind,use_space=use_space)
    finally:
        A.xy = xy
    if use_space and opt.diagnostics:
        if proposal_kind=='rna':
            coord = proposal(A,disc,x,None,'geometry',use_space=True)[2]
        gc = cuts2(coord,np.flatnonzero(A.valid[disc]))
        track(pure_geometry_cuts=len(gc),pure_geometry_domain=int(A.valid[disc].sum()),pure_geometry_seed_sizes=[[len(a),len(b)] for a,b in gc])
    del g, coord
    panel_rate = cal.rate if transfer else None
    P,T,V = [Panel(A,rows,E,j>0,rate=panel_rate) for j,rows in enumerate((disc,tune,confirm))]
    m,bg = search(A,P,T,V,x,D,raw,mode,opt.frozen)
    del P, T, x, D, raw
    if opt.diagnostics:
        diagnostics(A,m,V,cal)
    del V
    return cal,disc,E,emb,m,bg


def run_transfer_check(A,opt,mode):
    split,scope,scope_name = folds(A,True)
    if split is None:
        track(transfer_check=scope_name)
        return False
    track(transfer_check='start',validation_scope=scope_name,confirmation_rows=len(split[2]))
    xy = A.xy
    token = STRUCTURED_REPORTS.set(False)
    try:
        fit_and_confirm(A,opt,mode,split,scope,scope_name,transfer=True)
    finally:
        A.xy = xy
        STRUCTURED_REPORTS.reset(token)
    track(transfer_check='completed',validation_scope=scope_name)
    return True


def execute(A,opt,mode):
    # This is the only producer of contract-bearing predictions, even with --cross-section.
    split,scope,scope_name = folds(A,False)
    cal,disc,E,emb,m,bg = fit_and_confirm(A,opt,mode,split,scope,scope_name)
    references = A.ordered(np.flatnonzero(cal.used))
    ra = references[:min(64,512)]
    anchor = A.ordered(np.r_[disc[:512-len(ra)],ra])
    gr = final_graph(A,E,cal,anchor,emb) if A.image_on else None
    del emb
    m,labels = final_inference(A,E,cal,m,bg,gr,opt.frozen)
    del bg
    wgd = history(A,E,cal,m,labels)
    out,valid = cna(A,E,cal,m,gr)
    del E, gr
    return out,valid,labels,np.arange(len(m.ts),dtype=np.int8),wgd,cal.used


def main():
    p = argparse.ArgumentParser(description='Event-refit relative CNA and clone historical WGD')
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--arm',choices=('aligned','space','rgb','shuffle','coordinate_shuffle','rna_proposals','geometry_proposals','strict_geometry_proposals','fused_proposals','ward_proposals'),default='aligned')
    p.add_argument('--frozen',action='store_true')
    p.add_argument('--diagnostics',action='store_true')
    p.add_argument('--cross-section',action='store_true',help='log a separate held-section check; save the ordinary full-input fit')
    opt = p.parse_args()
    load_stats = dict(scratch_input_bytes=0, count_bytes=0, count_mask_bytes=0, loader_completed=0)
    with np.load(opt.input, allow_pickle=False) as archive:
        try:
            A = Assay(archive, load_stats)
            load_stats['loader_completed'] = 1
        finally:
            track(loader_arm=opt.arm, **load_stats)
            report('intervention',8,selected=1,eligible=1,changed=0)
        mode = opt.arm
        if opt.cross_section:
            checked = int(run_transfer_check(A,opt,mode))
            report('intervention',7,selected=checked,eligible=1,changed=checked)
        pred = execute(A,opt,mode)
    del A
    keys = ('relative_cna','callable_mask','clone_labels','wgd_clone_ids','wgd_score','normal_reference_mask')
    with open(opt.output,'wb') as f:
        np.savez_compressed(f,**dict(zip(keys,pred)))


if __name__=='__main__':
    main()
